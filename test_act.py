"""Ghi bài làm mẫu, luyện ACT và chấm điểm. Chỉ kiểm tra code: model ở đây bé tí, chạy vài bước rồi bỏ."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import record
from record import CAMERAS, FPS, SIZE, load, record_many, replay
from sim import REST

SHOWN = contextlib.redirect_stdout


class Folder(unittest.TestCase):
    def folder(self):
        path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, path, True)
        return path


class Recording(Folder):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.path, True)
        with SHOWN(io.StringIO()):
            record_many(1, cls.path, workers=1)
        cls.demo = load(cls.path / "00001.npz")

    def test_pictures_angles_and_orders_go_together(self):
        demo = self.demo
        count = len(demo.state)
        self.assertEqual(demo.state.shape, (count, 6))
        self.assertEqual(demo.action.shape, (count, 6))
        self.assertTrue(10 * FPS < count < 40 * FPS, count)
        for camera in CAMERAS:
            self.assertEqual(demo.picture(camera, count - 1).shape, (*SIZE, 3))
        np.testing.assert_allclose(demo.state[0][:5], REST, atol=8)
        np.testing.assert_allclose(demo.state[-1][:5], REST, atol=3)
        np.testing.assert_allclose(demo.state[1:, :5], demo.action[:-1, :5], atol=8)  # tay đi sau lệnh một chút, không đi trước

    def test_both_blocks_are_in_the_overview_picture_in_true_colors(self):
        tone = cv2.cvtColor(self.demo.picture("overview", 0), cv2.COLOR_RGB2HSV)
        vivid = tone[..., 1] > 130
        yellow, red = (tone[..., 0] > 20) & (tone[..., 0] < 35) & vivid, ((tone[..., 0] < 6) | (tone[..., 0] > 172)) & vivid
        self.assertGreater(yellow.sum(), 150)
        self.assertGreater(red.sum(), 150)

    def test_replaying_the_orders_stacks_the_blocks_again(self):
        self.assertTrue(replay(self.demo))

    def test_what_is_already_recorded_is_kept(self):
        before = (self.path / "00001.npz").stat().st_mtime_ns
        with mock.patch.object(record, "_record_one", side_effect=AssertionError("ghi lại từ đầu")), SHOWN(io.StringIO()):
            record_many(1, self.path, workers=1)
        self.assertEqual((self.path / "00001.npz").stat().st_mtime_ns, before)

    def test_different_settings_are_not_mixed_in_one_folder(self):
        with mock.patch.object(record, "FPS", 5), self.assertRaisesRegex(ValueError, "thư mục khác"):
            record_many(1, self.path, workers=1)


class Pushing(Folder):
    """Lúc ghi, tay bị đẩy lệch vài độ còn nhãn vẫn là lệnh đúng của thầy: model học được cách quay về."""

    def test_the_arm_is_off_track_but_the_teacher_still_stacks(self):
        path = self.folder()
        with SHOWN(io.StringIO()):
            record_many(1, path, workers=1, push=0)
            clean = load(path / "00001.npz")
            other = self.folder()
            record_many(1, other, workers=1, push=3)
        pushed = load(other / "00001.npz")
        rows = np.arange(len(clean.action))
        path = np.column_stack([np.interp(np.linspace(0, rows[-1], 50 * len(rows)), rows, joint) for joint in clean.action.T])

        def off(angles):  # cách đường đi của thầy bao xa; không so từng thời điểm vì tay bị đẩy thì thầy đợi thêm một nhịp
            return np.array([np.abs(path - row)[:, :5].max(1).min() for row in angles])

        self.assertLess(off(pushed.action).max(), 0.3)  # nhãn không dính độ lệch
        away = off(pushed.state)
        self.assertGreater(away.max(), 1.5)
        self.assertLess(away.max(), 5)
        self.assertGreater((away > 0.5).mean(), 0.1)

    def test_no_push_close_to_the_block(self):
        self.assertEqual(record.room_to_push(record.GRASP, holding=False), 0)
        self.assertEqual(record.room_to_push(record.PUT, holding=True), 0)
        self.assertEqual(record.room_to_push(record.HOVER, holding=True), 1)

    def test_no_push_while_letting_go_of_the_block(self):
        recorder = record.Recorder(None, None, push=3)
        heights = iter((record.HOVER, record.PUT, record.PUT, record.PUT + 10, record.HOVER, record.GRASP + 10))
        recorder.height = lambda angles: next(heights)
        rooms = [recorder._room(np.array([0] * 5 + [opening])) for opening in (0, 0, 30, 30, 30, 30)]
        np.testing.assert_allclose(rooms, [1, 0, 0, 0.4, 1, 0.4])

    def test_pushed_and_clean_demos_are_not_mixed_but_training_reads_both(self):
        path = self.folder()
        record.write_settings(path, push=3)
        record.write_settings(path)  # lúc luyện: không hỏi mức đẩy
        with self.assertRaisesRegex(ValueError, "thư mục khác"):
            record.write_settings(path, push=0)

    def test_a_failed_scene_is_replaced_by_the_next_one(self):
        path = self.folder()

        def one(folder, push, number):
            if number == 2:
                return 0
            fake_demo(Path(folder) / f"{number:05}.npz", 3, number)
            return 3

        with mock.patch.object(record, "_record_one", one), SHOWN(io.StringIO()):
            record_many(4, path, workers=1)
        self.assertEqual([file.stem for file in record.demo_files(path)], ["00001", "00003", "00004", "00005"])


def fake_demo(path, count, seed):
    """Một bài giả: hình ngẫu nhiên, lệnh tăng đều để dễ kiểm tra."""
    rng = np.random.default_rng(seed)
    pictures = {camera: [rng.integers(0, 255, (*SIZE, 3), np.uint8) for _ in range(count)] for camera in CAMERAS}
    steps = np.arange(count, dtype=np.float32)[:, None] + np.arange(6) * 100
    record.save(path, state=steps, action=steps + 1, pictures=pictures, layout=np.zeros((2, 3)))


class Training(Folder):
    TINY = dict(dim_model=32, n_heads=2, dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4,
                pretrained_backbone_weights=None)

    def setUp(self):
        import train_act

        self.lab = train_act
        self.demos, self.out = self.folder(), self.folder() / "model"
        for number in range(1, 4):
            fake_demo(self.demos / f"{number:05}.npz", 30, number)
        record.write_settings(self.demos)

    def train(self, **options):
        said = io.StringIO()
        with SHOWN(said):
            self.lab.train(self.demos, self.out, **{**dict(batch=4, device="cpu", every=2, held_out=1, model=self.TINY), **options})
        return said.getvalue()

    def test_orders_past_the_end_are_marked_as_padding(self):
        demos = self.lab.Demos(self.demos)
        batch = demos.batch([(0, 0), (0, 28)])
        chunk = self.lab.CHUNK
        np.testing.assert_allclose(batch["action"][0, :, 0], np.arange(1, chunk + 1))
        self.assertFalse(batch["action_is_pad"][0].any())
        np.testing.assert_array_equal(batch["action_is_pad"][1].numpy(), [False] * 2 + [True] * (chunk - 2))
        self.assertEqual(tuple(batch["observation.images.overview"].shape), (2, 3, *SIZE))
        self.assertLessEqual(float(batch["observation.images.overview"].max()), 1)

    def test_learning_stops_saves_and_goes_on_from_there(self):
        self.train(steps=2)
        self.assertEqual(self.lab.steps_done(self.out), 2)
        said = self.train(steps=4)
        self.assertIn("học tiếp từ bước 2", said)
        self.assertEqual(self.lab.steps_done(self.out), 4)
        self.assertIn("đã học đủ", self.train(steps=4))

    def test_a_saved_model_gives_orders_in_degrees(self):
        self.train(steps=2)
        pilot = self.lab.Pilot(self.out / "last", device="cpu")
        demo = load(self.demos / "00001.npz")
        seen = {camera: demo.picture(camera, 0) for camera in CAMERAS}
        orders = pilot(demo.state[0], seen)
        self.assertEqual(orders.shape, (self.lab.CHUNK, 6))
        np.testing.assert_allclose(orders, pilot(demo.state[0], seen))
        self.assertGreater(orders[:, 5].mean(), 300)  # khớp số 5 trong bài giả toàn quanh 500: đã đổi về đơn vị gốc

    def test_too_little_memory_halves_the_share_but_not_the_batch(self):
        import torch

        real, sizes = self.lab._loss, []

        def loss(policy, batch):
            sizes.append(len(batch["action"]))
            if sizes[-1] > 2:
                raise torch.cuda.OutOfMemoryError("hết")
            return real(policy, batch)

        with mock.patch.object(self.lab, "_loss", loss):
            said = self.train(steps=1)
        self.assertEqual(sizes[:3], [4, 2, 2])
        self.assertIn("chia nhỏ", said)

    def test_the_pace_of_learning_warms_up_then_fades(self):
        pace = self.lab.pace
        self.assertLess(pace(0, 10_000), 0.01)
        self.assertAlmostEqual(pace(1000, 10_000), 1, places=2)
        self.assertLess(pace(9_999, 10_000), 0.06)
        self.assertGreater(pace(9_999, 10_000), 0.04)

    def test_a_lost_machine_goes_on_from_the_backup(self):
        backup = self.folder() / "drive"
        self.train(steps=2, backup=backup, copy_every=2)
        self.train(steps=4, backup=backup, copy_every=2)
        self.assertEqual({path.name for path in backup.iterdir()}, {"luu_0", "luu_1", "best", "nhat_ky.csv"})
        shutil.rmtree(self.out)
        said = self.train(steps=6, backup=backup, copy_every=2)
        self.assertIn("học tiếp từ bước 4", said)
        self.assertEqual(self.lab.steps_done(self.out), 6)

    def test_a_half_copied_backup_is_not_used(self):
        backup = self.folder() / "drive"
        self.train(steps=2, backup=backup, copy_every=2)
        self.train(steps=4, backup=backup, copy_every=2)
        newest = max(backup.glob("luu_*"), key=lambda path: int((path / "buoc.json").read_text()))
        (newest / "buoc.json").write_text("0")  # đang chép dở thì rớt mạng
        shutil.rmtree(self.out)
        self.assertIn("học tiếp từ bước 2", self.train(steps=3, backup=backup, copy_every=2))

    def test_milestones_are_kept(self):
        with mock.patch.object(self.lab, "MARKS", (2,)):
            backup = self.folder() / "drive"
            self.train(steps=4, backup=backup, copy_every=100)
        self.assertTrue((self.out / "moc_000002" / "model.safetensors").exists())
        self.assertTrue((backup / "moc_000002" / "model.safetensors").exists())

    def test_measuring_saves_nothing(self):
        said = self.train(steps=100, measure=2)
        self.assertIn("giờ", said)
        self.assertFalse(self.out.exists())

    def test_without_a_usable_card_it_says_so_instead_of_crawling(self):
        import torch

        with mock.patch.object(torch.cuda, "is_available", lambda: False), self.assertRaisesRegex(SystemExit, "CUDA"):
            self.train(steps=1, device="cuda")

    def test_no_demos(self):
        with self.assertRaisesRegex(SystemExit, "record.py"):
            self.lab.train(self.folder(), self.out, device="cpu")


class Scoring(Folder):
    def test_a_good_pilot_passes_and_an_idle_one_fails(self):
        import score_act

        path = self.folder()
        with SHOWN(io.StringIO()):
            record_many(1, path, workers=1)
        demo, at = load(path / "00001.npz"), []

        def good(state, pictures):
            self.assertEqual(pictures["wrist"].shape, (*SIZE, 3))
            start = len(at) * score_act.AGAIN
            at.append(start)
            return demo.action[np.minimum(np.arange(start, start + 20), len(demo.action) - 1)]

        self.assertTrue(score_act.fly(good, 1)["đạt"])
        self.assertFalse(score_act.fly(lambda state, pictures: np.tile(state, (20, 1)), 1, longest=3)["đạt"])

    def test_scenes_can_be_chosen_and_shared_between_processes(self):
        import score_act

        path = self.folder() / "diem.csv"
        with mock.patch.object(score_act, "fly", lambda pilot, number: {"cảnh": number, "đạt": number % 2 == 0}), SHOWN(io.StringIO()):
            score_act.score(None, 4, path, first=200_001)
        self.assertIn("200004,True", path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
