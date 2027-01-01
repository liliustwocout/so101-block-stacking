"""Bài sự cố: thầy tự sửa được, lỗi không lọt vào bài dạy, và đổi cảnh thì trả lại được như cũ."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

import test_act
import trouble
from bench import place
from record import load, record_many, write_settings
from sim import REST
from stack import lying, measure, stacked
from test_act import Folder, fake_demo


class Measuring(unittest.TestCase):
    def test_a_cube_lying_on_another_face_is_still_stacked(self):
        robot, _, scene = trouble._stage()
        scene.dress(trouble.FIRST)
        for name in scene.KNOBS:
            getattr(robot.model, name)[:] = scene._usual[name]
        place(robot.data, "red", 250, 0, 20)
        for turn, up in (((1, 0, 0, 0), 30), ((np.sqrt(0.5), np.sqrt(0.5), 0, 0), 45)):
            joint = robot.data.joint("yellow")
            joint.qpos[:] = 0.25, 0, up / 1000, *turn
            mujoco.mj_forward(robot.model, robot.data)
            center, _, tilt = lying(robot.data, "yellow")
            self.assertAlmostEqual(center[2], 45, places=3)
            self.assertAlmostEqual(tilt, 0, places=3)
            joint.qpos[:3] += (np.array([250, 0, 45]) - center) / 1000
            mujoco.mj_forward(robot.model, robot.data)
            self.assertTrue(stacked(robot.data), measure(robot.data))


class Layouts(unittest.TestCase):
    def test_every_kind_gets_its_share(self):
        kinds = [trouble.kind_of(number) for number in range(trouble.FIRST, trouble.FIRST + 200)]
        self.assertEqual({kind: kinds.count(kind) for kind in trouble.SHARES}, {kind: 10 * share for kind, share in trouble.SHARES.items()})

    def test_spread_fills_the_gaps(self):
        for base in (2, 3, 5, 7, 11, 13):
            counts, _ = np.histogram([trouble._spread(i, base) for i in range(1, 501)], 10, (0, 1))
            self.assertLess(np.ptp(counts), 12)

    def test_scene_changes_are_undone_and_repeatable(self):
        robot, _, scene = trouble._stage()
        looks = []
        for number in (10_005, 10_006, 10_005):
            scene.dress(number)
            looks.append([getattr(robot.model, name).copy() for name in scene.KNOBS])
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(looks[0], looks[2])))
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(looks[0], looks[1])))


class Mishaps(Folder):
    """Mỗi kiểu một bài, ghi thật có hình."""

    @classmethod
    def setUpClass(cls):
        cls.path, cls.demos = Path(tempfile.mkdtemp()), {}
        cls.addClassCleanup(shutil.rmtree, cls.path, True)
        for number in range(trouble.FIRST, trouble.FIRST + 60):
            kind = trouble.kind_of(number)
            if kind not in cls.demos and trouble._record_one(cls.path, trouble.PUSH, number):
                cls.demos[kind] = cls.path / f"{number:05}.npz"

    def test_every_kind_can_be_recorded_and_replayed(self):
        self.assertEqual(set(self.demos), set(trouble.SHARES))
        for kind, path in self.demos.items():
            with self.subTest(kind):
                self.assertTrue(trouble.replay(path))

    def test_the_mistake_itself_is_not_in_the_lesson(self):
        """Bài mở đầu lúc đã hỏng rồi, và lệnh đầu tiên là sửa: kẹp rỗng không khép lại trước khi đã mở ra và tới khối."""
        for kind in ("hụt", "rơi"):
            with self.subTest(kind):
                demo = load(self.demos[kind])
                self.assertLess(demo.state[0][5], 8)  # kẹp khép, rỗng
                opened = np.flatnonzero(demo.action[:, 5] > 25)[0]
                shut = opened + np.flatnonzero(demo.action[opened:, 5] < 5)[0]
                held = demo.state[shut + 5:shut + 15, 5]
                self.assertGreater(held.min(), 10, "lần khép đầu tiên trong bài phải gắp trúng")

    def test_holding_and_empty_look_different_to_the_model(self):
        demo = load(self.demos["kẹp lệch"])
        self.assertGreater(demo.state[0][5], 10)
        self.assertLess(demo.action[0][5], 1)

    def test_lessons_end_at_rest(self):
        for kind, path in self.demos.items():
            with self.subTest(kind):
                np.testing.assert_allclose(load(path).state[-1][:5], REST, atol=3)


class TrainingOnBoth(Folder):
    setUp = test_act.Training.setUp

    def test_the_demos_kept_aside_stay_the_same(self):
        more = self.folder()
        for number in (10_001, 10_002):
            fake_demo(more / f"{number:05}.npz", 10, number)
        with contextlib.redirect_stdout(io.StringIO()):
            record_many(2, more, 1, 3, trouble=trouble.SHARES)
        both, alone = self.lab.Demos(self.demos, [more]), self.lab.Demos(self.demos)
        self.assertEqual(len(both.files), 5)
        last = both.samples(1, False)[0][0]
        self.assertEqual(both.files[last], alone.files[alone.samples(1, False)[0][0]])

    def test_a_trouble_folder_does_not_take_plain_demos(self):
        more = self.folder()
        write_settings(more, 3, trouble.SHARES)
        with self.assertRaisesRegex(ValueError, "thư mục khác"):
            write_settings(more, 3, {})


if __name__ == "__main__":
    unittest.main()
