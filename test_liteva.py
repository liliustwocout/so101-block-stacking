"""Luyện, lưu, học tiếp và lái bằng LiteVA. Chỉ kiểm tra code: chạy vài bước trên CPU rồi bỏ."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import lesson
import train_liteva
from record import CAMERAS, SIZE, save, write_settings
from train_act import ACTION, CHUNK, EYES, STATE, Demos
from train_liteva import LiteVA, bounds, pilot


def setUpModule():
    if not (lesson.LEARNED / "convnext-v2-atto").exists():
        raise unittest.SkipTest("cần phần học sẵn, chạy hoc_san.py trước")


SHOWN = contextlib.redirect_stdout


def make_demos(path, count=3, long=30, seed=0):
    """Bài giả: tay đi thẳng, hình là nhiễu. Đủ để chạy code, không dạy được gì."""
    path.mkdir(parents=True, exist_ok=True)
    with SHOWN(io.StringIO()):
        write_settings(path)
    rng = np.random.default_rng(seed)
    for number in range(1, count + 1):
        way = np.linspace(rng.uniform(-40, 40, 6), rng.uniform(-40, 40, 6), long + 1)
        pictures = {name: list(rng.integers(0, 255, (long, *SIZE, 3), np.uint8)) for name in CAMERAS}
        save(path / f"{number:05}.npz", way[:-1], way[1:], pictures, np.zeros((2, 3)))
    return path


class Small(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.path, True)
        self.demos = Demos(make_demos(self.path / "bai"))

    def train(self, steps, out="model", **more):
        with SHOWN(io.StringIO()) as said:
            lesson.train(lambda demos: LiteVA(bounds(demos, 1), "cpu", None, 4), self.path / "bai", (), self.path / out, steps, 4, (2,), "cpu",
                         every=2, held_out=1, **more)
        return said.getvalue()


class Shape(Small):
    def test_it_is_the_small_model_of_the_paper(self):
        policy = LiteVA(bounds(self.demos, 1), "cpu").policy
        self.assertTrue(8.5e6 < policy.parameter_counts()["total"] < 10e6, policy.parameter_counts())
        self.assertEqual(policy.vision_expert.grid_size, (8, 10))

    def test_the_pretrained_eyes_are_really_loaded(self):
        eyes = LiteVA(bounds(self.demos, 1), "cpu").policy.vision_expert.backbone.state_dict()
        from safetensors.torch import load_file
        kept = load_file(lesson.LEARNED / "convnext-v2-atto" / "model.safetensors")
        name = "encoder.stages.3.layers.0.pwconv1.weight"
        torch.testing.assert_close(eyes[name], kept[f"convnextv2.{name}"])


class Learning(Small):
    def test_shrunk_numbers_come_back_in_degrees(self):
        one = LiteVA(bounds(self.demos, 1), "cpu")
        orders = torch.from_numpy(self.demos.demos[0].action)
        low, high = one.number(ACTION)
        torch.testing.assert_close((one.shrink(ACTION, orders) + 1) / 2 * (high - low + 1e-6) + low, orders, atol=1e-3, rtol=1e-4)

    def test_the_loss_falls_on_one_batch(self):
        one = LiteVA(bounds(self.demos, 1), "cpu", None, 30)
        batch = self.demos.batch(self.demos.samples(1, True)[:4])

        def now():  # cùng một nhiễu thì trước và sau mới so được
            torch.manual_seed(5)
            with torch.no_grad():
                return np.mean([one.loss(batch).item() for _ in range(4)])

        before = now()
        for _ in range(20):
            one.learn(dict(batch))
        self.assertLess(now(), 0.95 * before)

    def test_the_eyes_wait_then_learn(self):
        one = LiteVA(bounds(self.demos, 1), "cpu", None, 150_000)
        eyes = one.policy.vision_expert.backbone
        one.step = 4999
        one.pace()
        self.assertFalse(any(part.requires_grad for part in eyes.parameters()))
        one.step = 5000
        one.pace()
        self.assertTrue(all(part.requires_grad for part in eyes.parameters()))
        self.assertEqual([group["lr"] for group in one.teacher.param_groups], [5e-5, 1e-5])

    def test_stopping_and_going_on_equals_learning_straight_through(self):
        self.train(4, "thang")
        self.train(2, "ngat")
        self.assertIn("học tiếp từ bước 2", self.train(4, "ngat"))
        straight, broken = (torch.load(self.path / name / "last" / "model.pt") for name in ("thang", "ngat"))
        for name, value in straight.items():
            torch.testing.assert_close(broken[name], value, msg=name)

    def test_milestones_best_and_log_are_kept(self):
        self.train(4)
        self.assertEqual({path.name for path in (self.path / "model").iterdir()}, {"last", "best", "moc_000002", "nhat_ky.csv"})
        self.assertEqual(json.loads((self.path / "model" / "moc_000002" / "buoc.json").read_text()), 2)

    def test_out_of_time_saves_and_stops(self):
        self.assertIn("Dừng ở bước 1", self.train(4, hours=1e-9))
        self.assertTrue((self.path / "model" / "last" / "hoc_tiep.pt").exists())

    def test_a_lost_machine_goes_on_from_the_backup(self):
        """Máy Colab mất giữa chừng: học tiếp từ bản cất trên Drive phải ra đúng model như học một mạch."""
        drive = self.path / "drive"
        self.train(4, "thang")
        self.train(3, "mat", backup=drive, copy_every=2)
        shutil.rmtree(self.path / "mat")
        self.assertEqual({path.name for path in drive.iterdir()}, {"luu_0", "luu_1", "best", "moc_000002", "nhat_ky.csv"})
        self.assertIn("học tiếp từ bước 3", self.train(4, "mat", backup=drive, copy_every=2))
        straight, broken = (torch.load(self.path / name / "last" / "model.pt") for name in ("thang", "mat"))
        for name, value in straight.items():
            torch.testing.assert_close(broken[name], value, msg=name)
        self.assertTrue((self.path / "mat" / "moc_000002" / "model.pt").exists())

    def test_out_of_time_also_reaches_the_backup(self):
        self.train(4, hours=1e-9, backup=self.path / "drive", copy_every=100)
        self.assertEqual(max(json.loads(path.read_text()) for path in (self.path / "drive").glob("luu_*/buoc.json")), 1)

    def test_checking_held_out_demos_also_splits_when_memory_runs_out(self):
        one, held = LiteVA(bounds(self.demos, 1), "cpu"), self.demos.samples(1, False)[:16]
        whole, real, sizes = one.miss(self.demos, held, 16), one.guess, []

        def tight(batch, noise=None):  # card chỉ chứa nổi 4 mẫu một lúc
            sizes.append(len(batch[STATE]))
            if sizes[-1] > 4:
                raise torch.cuda.OutOfMemoryError("hết chỗ")
            return real(batch, noise)

        one.guess = tight
        split = one.miss(self.demos, held, 16)
        self.assertEqual(sizes, [16, 8, 4, 4, 4, 4])
        self.assertAlmostEqual(split, whole, delta=0.05 * whole)

    def test_measuring_saves_nothing(self):
        self.assertIn("Chưa lưu gì", self.train(4, measure=3))
        self.assertFalse((self.path / "model").exists())

    def test_measuring_times_the_heavy_part_and_the_checks(self):
        """Lúc đầu phần nhìn đóng băng nên nhẹ hơn nhiều; đo ở đó thì hứa số giờ thấp hơn thật."""
        seen, learn, miss = [], LiteVA.learn, LiteVA.miss

        def spy(one, batch):
            total = learn(one, batch)
            seen.append(one.policy.vision_expert.backbone.embeddings.patch_embeddings.weight.requires_grad)
            return total

        with mock.patch.object(LiteVA, "learn", spy), mock.patch.object(LiteVA, "miss", autospec=True, side_effect=miss) as checked:
            said = self.train(1000, measure=3)
        self.assertEqual(seen, [True] * 3)
        checked.assert_called_once()
        self.assertIn("kiểm tra", said)


class Driving(Small):
    def test_a_saved_model_gives_the_same_orders_again(self):
        self.train(2)
        demo = self.demos.demos[0]
        pictures = {name: demo.picture(name, 0) for name in CAMERAS}
        one, two = (pilot(self.path / "model" / "last", "cpu") for _ in range(2))
        one.begin(7)
        two.begin(7)
        orders = one(demo.state[0], pictures)
        self.assertEqual(orders.shape, (CHUNK, 6))
        np.testing.assert_allclose(orders, two(demo.state[0], pictures), rtol=1e-5)
        self.assertGreater(np.abs(one(demo.state[0], pictures) - orders).max(), 1e-4)  # lần sau trong cùng cảnh thì bốc nhiễu khác


if __name__ == "__main__":
    unittest.main()
