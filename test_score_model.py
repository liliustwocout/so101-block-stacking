"""Chấm chung ba model: nhận đúng loại model, và nhiễu chỉ phụ thuộc số cảnh."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import score_model


class Noisy:
    """Người lái giả: lệnh là nhiễu, như LiteVA và SmolVLA."""

    def begin(self, number):
        self._rng = np.random.default_rng(number)

    def __call__(self):
        return float(self._rng.random())


class Scoring(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.path, True)

    def test_each_model_is_told_apart(self):
        (self.path / "config.json").write_text(json.dumps({"type": "act"}))
        self.assertEqual(score_model.kind(self.path), "act")
        (self.path / "loai.json").write_text(json.dumps({"model": "liteva"}))
        self.assertEqual(score_model.kind(self.path), "liteva")
        with self.assertRaisesRegex(SystemExit, "Không thấy model"):
            score_model.kind(self.path / "khong_co")

    def test_a_scene_gives_the_same_noise_whatever_ran_before(self):
        flown = lambda pilot, number: {"cảnh": number, "đạt": True, "nhiễu": pilot()}
        with (mock.patch.object(score_model, "_opened", return_value=Noisy()), mock.patch.object(score_model, "fly", flown)):
            both = [score_model.fly_scene("x", None, None, number)["nhiễu"] for number in (1, 2)]
            self.assertEqual(score_model.fly_scene("x", None, None, 2)["nhiễu"], both[1])
            with contextlib.redirect_stdout(io.StringIO()) as said:
                score_model.score("x", 3, 100_101, self.path / "diem.csv")
        self.assertIn("3/3", said.getvalue())
        self.assertIn("100103", (self.path / "diem.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
