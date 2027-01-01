"""Đường tính gọn của SmolVLA phải ra đúng như đường gốc của LeRobot, trên model thật. Chạy trên CPU, cần khoảng 4 GB bộ nhớ trống."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.common.vla_utils import resize_with_pad
from record import CAMERAS
from test_liteva import make_demos
from train_act import ACTION, CHUNK, EYES, STATE, Demos
from train_smolvla import BASE, WIDE, SmolVLA, pilot, spread


def setUpModule():
    if not (BASE).exists():
        raise unittest.SkipTest("cần phần học sẵn, chạy hoc_san.py trước")


class Lean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.path, True)
        cls.demos = Demos(make_demos(cls.path / "bai"))
        cls.stats = spread(cls.demos, 1)
        cls.one = SmolVLA(cls.stats, "cpu", None, 20)
        cls.batch = cls.demos.batch([(0, 3), (1, 25)])  # mẫu sau có phần đệm ở cuối bài

    def original(self, noise, time=None):
        """Đầu vào cho đường gốc: hình 512 x 512 và câu lệnh độn tới 48 chữ như LeRobot vẫn làm."""
        one, batch = self.one, self.batch
        eyes = [resize_with_pad(batch[EYES[name]], 512, 512, pad_value=0) * 2 - 1 for name in CAMERAS]
        words = one.words.expand(2, -1)
        room = (0, 48 - words.shape[1])
        mean, std = one.number(STATE)
        return dict(images=eyes, img_masks=[torch.ones(2, dtype=torch.bool)] * 2, lang_tokens=F.pad(words, room, value=2),
                    lang_masks=F.pad(torch.ones_like(words, dtype=torch.bool), room), state=F.pad((batch[STATE] - mean) / std, (0, WIDE - 6)), noise=noise)

    def test_the_words_end_with_a_new_line_and_are_not_padded(self):
        self.assertEqual(self.one.policy.vlm_with_expert.processor.tokenizer.decode(self.one.words[0]), "Put the yellow block on the red block.\n")

    def test_only_about_100_million_numbers_learn(self):
        learned = self.one.learned()
        self.assertEqual(set(learned), {name for name, part in self.one.policy.named_parameters() if part.requires_grad})
        self.assertTrue(95e6 < sum(part.numel() for part in learned.values()) < 105e6)

    def test_same_loss_and_same_gradients_as_the_original(self):
        one, noise, time = self.one, torch.randn(2, CHUNK, WIDE), torch.tensor([0.3, 0.8])
        mean, std = one.number(ACTION)
        orders = F.pad((self.batch[ACTION] - mean) / std, (0, WIDE - 6))
        parts = list(one.learned().values())
        wrong = one.policy.forward(**self.original(noise), actions=orders, time=time)[..., :6][~self.batch["action_is_pad"]].mean()
        first = torch.cat([grad.flatten() for grad in torch.autograd.grad(wrong, parts, materialize_grads=True)])
        lean = one.loss(self.batch, noise, time)
        second = torch.cat([grad.flatten() for grad in torch.autograd.grad(lean, parts, materialize_grads=True)])
        self.assertAlmostEqual(wrong.item(), lean.item(), delta=1e-4 * wrong.item())
        self.assertLess(((first - second).norm() / first.norm()).item(), 1e-3)

    def test_same_orders_as_the_original(self):
        one, noise = self.one, torch.randn(2, CHUNK, WIDE, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            first = one.policy.sample_actions(**self.original(noise))[..., :6]
            second = one.guess(self.batch, torch.Generator().manual_seed(3))
        mean, std = one.number(ACTION)
        np.testing.assert_allclose(second, first * std + mean, atol=0.02)


class Keeping(unittest.TestCase):
    def test_learning_changes_only_the_learned_part_and_it_comes_back_from_disk(self):
        path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, path, True)
        demos = Demos(make_demos(path / "bai"))
        one, batch = SmolVLA(spread(demos, 1), "cpu", None, 20), demos.batch([(0, 3)])
        before = {name: part.detach().clone() for name, part in one.policy.named_parameters() if "layers.3." in name or "proj" in name and "vlm." not in name}
        one.learn(dict(batch))
        with contextlib.redirect_stdout(io.StringIO()):
            one.save(path / "model", "moc")
        for name, value in before.items():
            now = dict(one.policy.named_parameters())[name]
            self.assertEqual(torch.equal(now, value), ".vlm." in name, name)
        self.assertLess((path / "model" / "moc" / "model.pt").stat().st_size, 0.45e9)
        demo = demos.demos[0]
        pictures = {name: demo.picture(name, 0) for name in CAMERAS}
        expected = one.guess({key: batch[key] for key in (STATE, *EYES.values())}, torch.Generator().manual_seed(0)).detach()
        del one
        back = pilot(path / "model" / "moc", "cpu")
        got = back(batch[STATE][0].numpy(), {name: demo.picture(name, 3) for name in CAMERAS})
        np.testing.assert_allclose(got, expected[0], atol=0.02)
        self.assertEqual(pictures["overview"].shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
