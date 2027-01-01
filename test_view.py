"""Video phải quay đúng những gì hai camera của robot nhìn thấy."""
import contextlib
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from bench import add_bench
from sim import SO101Sim
from view import video


@unittest.skipUnless(shutil.which("ffmpeg"), "ghi video cần ffmpeg")
class QuayVideo(unittest.TestCase):
    def test_quay_tu_camera_toan_canh_kem_hinh_camera_dau_tay(self):
        robot = SO101Sim(add=add_bench)
        robot.connect()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = str(Path(folder) / "thu.mp4")
            with contextlib.redirect_stdout(io.StringIO()), video(robot, path, "overview", inset="wrist_cam"):
                robot.wait(0.02)
            frame = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                   stdout=subprocess.PIPE, check=True).stdout
        frame = np.frombuffer(frame, np.uint8).reshape(720, 1280, 3)
        with mujoco.Renderer(robot.model, 720, 1280) as renderer:
            for camera, part, seen in (("overview", np.s_[300:], np.s_[300:]), ("wrist_cam", np.s_[21:261, 832:1259], np.s_[::3, ::3])):
                with self.subTest(camera):
                    renderer.update_scene(robot.data, camera)
                    self.assertLess(np.abs(frame[part] - renderer.render()[seen].astype(float)).mean(), 5)


if __name__ == "__main__":
    unittest.main()
