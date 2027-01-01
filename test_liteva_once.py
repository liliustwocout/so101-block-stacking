"""LiteVA ra lệnh một lần: không bốc nhiễu, không tính lặp, còn lại giống LiteVA. Chỉ kiểm tra code: chạy vài bước trên CPU rồi bỏ."""
import contextlib
import io
import unittest
from unittest import mock

import numpy as np
import torch

import lesson
import score_model
import test_liteva
from record import CAMERAS
from train_act import ACTION, CHUNK, STATE
from train_liteva import LiteVA, bounds
from train_liteva_once import LiteVAOnce


def setUpModule():
    if not (lesson.LEARNED / "convnext-v2-atto").exists():
        raise unittest.SkipTest("cần phần học sẵn, chạy hoc_san.py trước")


class Once(test_liteva.Small):
    def setUp(self):
        super().setUp()
        self.stats = bounds(self.demos, 1)

    def fresh(self, steps=1):
        torch.manual_seed(0)
        return LiteVAOnce(self.stats, "cpu", None, steps)

    def near_the_end(self):
        """Một mẻ gồm cả thời điểm gần cuối bài, chỗ mà một phần đoạn lệnh không có thật."""
        batch = self.demos.batch([(0, 0), (0, 25), (1, 29)])
        self.assertTrue(batch["action_is_pad"].any())
        return batch

    def test_the_frame_is_the_same_as_liteva(self):
        once, flow = self.fresh().policy, LiteVA(self.stats, "cpu").policy
        mine, theirs = ({name: part.shape for name, part in policy.named_parameters()} for policy in (once, flow))
        self.assertEqual(mine, {name: shape for name, shape in theirs.items() if not name.startswith("source_prior.")})

    def test_the_chunk_comes_out_of_one_pass_without_noise(self):
        one, batch = self.fresh(), self.near_the_end()
        one.policy.eval()
        fusion = one.policy.fusion
        with torch.no_grad(), mock.patch.object(fusion, "decode_action", wraps=fusion.decode_action) as passes:
            orders = one.guess(batch, torch.Generator().manual_seed(1))
            self.assertEqual(passes.call_count, 1)
            torch.testing.assert_close(one.guess(batch, torch.Generator().manual_seed(2)), orders, rtol=0, atol=0)
        self.assertEqual(orders.shape, (3, CHUNK, 6))

    def test_the_loss_is_how_far_the_real_orders_are_missed(self):
        one, batch = self.fresh(), self.near_the_end()
        one.policy.eval()
        with torch.no_grad():
            wrong = (one.shrink(ACTION, one.guess(batch)) - one.shrink(ACTION, batch[ACTION])).abs()[~batch["action_is_pad"]].mean()
            self.assertAlmostEqual(one.loss(batch).item(), wrong.item(), places=5)

    def test_it_learns_one_batch(self):
        one, batch = self.fresh(40), self.demos.batch(self.demos.samples(1, True)[:4])
        before = one.miss(self.demos, self.demos.samples(1, True)[:4], 4)
        for _ in range(40):
            one.learn(dict(batch))
        self.assertLess(one.miss(self.demos, self.demos.samples(1, True)[:4], 4), 0.8 * before)

    def test_it_looks_at_the_pictures_and_the_joints(self):
        one, batch = self.fresh(5), self.near_the_end()
        for _ in range(5):  # lúc mới tạo, các cổng của khung đều đóng nên chưa nhìn gì
            one.learn(dict(batch))
        one.policy.eval()
        with torch.no_grad():
            orders = one.guess(batch)
            for key in (STATE, *(f"observation.images.{name}" for name in CAMERAS)):
                self.assertGreater((one.guess({**batch, key: batch[key].flip(0)}) - orders).abs().max().item(), 1e-4, key)

    def test_a_saved_model_drives_through_the_common_scorer(self):
        with contextlib.redirect_stdout(io.StringIO()):
            lesson.train(lambda demos: LiteVAOnce(bounds(demos, 1), "cpu", None, 2), self.path / "bai", (), self.path / "model", 2, 4, (2,), "cpu",
                         every=2, held_out=1)
        place, demo = self.path / "model" / "moc_000002", self.demos.demos[0]
        pictures = {name: demo.picture(name, 0) for name in CAMERAS}
        one, two = (score_model.open_pilot(place, "cpu") for _ in range(2))
        two.begin(7)
        np.testing.assert_allclose(one(demo.state[0], pictures), two(demo.state[0], pictures), rtol=1e-5)
        with self.assertRaisesRegex(SystemExit, "--flow"):
            score_model.open_pilot(place, "cpu", flow=4)


if __name__ == "__main__":
    unittest.main()
