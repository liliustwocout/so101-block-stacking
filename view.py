"""Xem robot mô phỏng: mở cửa sổ 3D hoặc ghi video."""
import argparse
import subprocess
import time
from contextlib import contextmanager

import mujoco
import mujoco.viewer

from sim import FPS

VIEW = 145, -22, 0.6, (0.13, 0, 0.1)  # chỗ đứng nhìn: nhìn về hướng nào, chúc xuống bao nhiêu (độ), cách bao xa điểm nào (m)


def options(description, **more):
    """Các lựa chọn khi gõ lệnh, chung cho mọi bản trình diễn. `more` là lựa chọn riêng của một bản, viết như add_argument."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--times", type=int, help="gắp bấy nhiêu lần rồi dừng (không ghi thì chạy mãi, video là 3 lần)")
    parser.add_argument("--volts", type=float, default=12, help="nguồn điện của robot: 12, 7.4, 6 hoặc 5 (mặc định 12)")
    parser.add_argument("--delay", type=float, default=0, metavar="MS", help="độ trễ của máy tính, mili giây (mặc định 0)")
    parser.add_argument("--video", metavar="TEN.mp4", help="ghi video thay vì mở cửa sổ")
    for name, details in more.items():
        parser.add_argument(f"--{name}", **details)
    return parser.parse_args()


@contextmanager
def window(robot, view=VIEW):
    """Mở cửa sổ 3D và cho robot chạy đúng tốc độ thật. Đóng cửa sổ là dừng chương trình."""
    with mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False) as viewer:
        _aim(viewer.cam, view)
        start = 0  # đồng hồ thật chỉ mấy giờ khi thời gian mô phỏng bằng 0

        def show():
            nonlocal start
            if not viewer.is_running():
                raise SystemExit
            viewer.sync()
            start = max(start, time.perf_counter() - robot.data.time)
            # Giữ khoá trong lúc chờ để cửa sổ chỉ vẽ 50 hình mỗi giây, không chạy theo màn hình 144 Hz.
            with viewer.lock():
                time.sleep(max(0, start + robot.data.time - time.perf_counter()))

        with _every_frame(robot, show):
            yield


@contextmanager
def video(robot, path, view=VIEW, inset=None):
    """Ghi video 1280×720 cho tới hết khối with. Cần ffmpeg.

    view   chỗ đứng nhìn, viết như VIEW, hoặc tên một camera trong cảnh
    inset  tên camera chiếu thêm trong khung nhỏ ở góc trên bên phải
    """
    camera = view
    if not isinstance(view, str):
        camera = mujoco.MjvCamera()
        _aim(camera, view)
    robot.model.vis.global_.offwidth, robot.model.vis.global_.offheight = 1280, 720
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
               "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", path]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg, mujoco.Renderer(robot.model, 720, 1280) as renderer:

        def shoot():
            renderer.update_scene(robot.data, camera)
            picture = renderer.render()
            if inset:
                renderer.update_scene(robot.data, inset)
                small = renderer.render()[::3, ::3]
                height, width = small.shape[:2]
                picture[18:height + 24, -width - 24:-18] = 255  # viền trắng
                picture[21:height + 21, -width - 21:-21] = small
            ffmpeg.stdin.write(picture)

        with _every_frame(robot, shoot):
            yield
    print(f"Đã ghi {path}")


@contextmanager
def _every_frame(robot, draw):
    robot.on_frame = draw
    try:
        yield
    finally:
        robot.on_frame = lambda: None


def _aim(camera, view):
    camera.azimuth, camera.elevation, camera.distance, camera.lookat[:] = view
