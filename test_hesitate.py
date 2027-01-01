"""Kiểm tra hesitate.py: cách đếm số lần gắp, thầy lái thì ra đúng một lần gắp, và nhiễu của model chỉ tùy số cảnh."""
import unittest
from unittest import mock

import numpy as np

import score_act
from hesitate import SURE, one, spells
from record import _stage


class Spells(unittest.TestCase):
    def test_skips_flicker(self):
        self.assertEqual(spells([0] * 50 + [1] * 5 + [0] * 3 + [1] * 60 + [0] * 10 + [1] * 50 + [0] * 40 + [1] * 40), 2)

    def test_too_short_is_nothing(self):
        self.assertEqual(spells([1] * (SURE - 1)), 0)


class Teacher(unittest.TestCase):
    def test_teacher_grabs_once_and_passes_every_stage(self):
        row = one(None, 10, None, 300_001)
        self.assertTrue(row["đạt"])
        self.assertEqual((row["số lần gắp"], row["thả ra ngay ngắn (lần)"], row["khâu cuối"]), (1, 1, "rút tay về"))
        self.assertGreater(min(row[f"{name} (giây)"] for name in ("tới gắp", "mang tới", "hạ và thả", "rút tay về")), 0.5)


class Noisy:
    """Người lái giả: lệnh là nhiễu, như LiteVA và SmolVLA."""

    def __init__(self):
        self.said = []
        self.begin(0)

    def begin(self, number):
        self._rng = np.random.default_rng(number)

    def __call__(self, state, pictures):
        self.said.append(self._rng.normal(size=(20, 6)))
        return self.said[-1]


class Noise(unittest.TestCase):
    def said(self, *numbers):
        """Lệnh model ra ở cảnh cuối, sau khi đã chạy các cảnh trước trong cùng tiến trình."""
        pilot = Noisy()

        def fly(think, number):
            score_act.prepare(_stage()[0], number)
            think(None, None), think(None, None)
            return {"đạt": False}

        with mock.patch("score_model._opened", lambda *_: pilot), mock.patch("score_act.fly", fly), mock.patch("score_act.AGAIN", 10):
            for number in numbers:
                one("model giả", 10, None, number)
        return np.array(pilot.said[-2:])

    def test_noise_depends_on_the_scene_only(self):
        alone = self.said(300_002)
        np.testing.assert_array_equal(self.said(300_001, 300_002), alone)
        self.assertFalse(np.array_equal(self.said(300_001), alone))


if __name__ == "__main__":
    unittest.main()
