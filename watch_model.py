"""Mở cửa sổ 3D xem model ACT tự lái, hết cảnh này sang cảnh khác. Đóng cửa sổ là dừng.

    .venv\\Scripts\\python watch_model.py                                 (model_act_1500/best, từ cảnh 200001)
    .venv\\Scripts\\python watch_model.py model_act_500\\moc_080000 --first 200008

Cửa sổ vẽ một bản cảnh riêng, đồ hoạ nhẹ. Cảnh thật mà camera của model nhìn vẫn giữ nguyên như lúc học và lúc chấm.
"""
import argparse
import itertools
import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from bench import add_blocks_bench
from record import _stage
from score_act import fly
from sim import SO101Sim
from train_act import Pilot
from view import VIEW, _aim

# Đóng cửa sổ là thoát luôn, ngay trong luồng của cửa sổ. Để MuJoCo tự dọn thì nó xoá bộ nhớ mà show() đang ghi dở, có khi văng lỗi.
mujoco.viewer._Simulate.destroy = lambda self: os._exit(0)

FIRST = 200_001  # dải để chọn bản, không đụng dải chấm điểm chính


def watch(path, first=FIRST, many=None):
    print("Đang mở model...", flush=True)
    robot, eyes = _stage()
    pilot, shown = Pilot(path), SO101Sim(light=True, add=add_blocks_bench)
    start, title, tally = 0, "", "0/0"
    with mujoco.viewer.launch_passive(shown.model, shown.data, show_left_ui=False, show_right_ui=False) as viewer:
        _aim(viewer.cam, VIEW)

        def show():
            nonlocal start
            with viewer.lock():
                shown.data.qpos[:] = robot.data.qpos
                mujoco.mj_forward(shown.model, shown.data)
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Canh\nDat", f"{title}\n{tally}"))  # phông của MuJoCo không có dấu
            viewer.sync()
            start = max(start, time.perf_counter() - robot.data.time)
            time.sleep(max(0, start + robot.data.time - time.perf_counter()))

        robot.on_frame = show
        done = 0
        try:
            for count, number in enumerate(itertools.count(first) if many is None else range(first, first + many), 1):
                title = str(number)
                start = 0  # cảnh mới thì đồng hồ mô phỏng về 0
                result = fly(pilot, number)
                done += result["đạt"]
                tally = f"{done}/{count}"
                print(f"Cảnh {number}: {'đạt' if result['đạt'] else 'hỏng'}, {result['thời gian (giây)']} giây. Tổng {tally}", flush=True)
        finally:
            for camera in eyes._cameras.values():
                camera._renderer.close()  # để tới lúc Python thoát mới đóng thì văng lỗi


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Xem model ACT tự lái trong cửa sổ 3D")
    options.add_argument("model", type=Path, nargs="?", default=Path(__file__).parent / "model_act_1500" / "best")
    options.add_argument("--first", type=int, default=FIRST, metavar="SỐ", help=f"cảnh đầu tiên (mặc định {FIRST})")
    options.add_argument("--many", type=int, metavar="N", help="xem bấy nhiêu cảnh rồi dừng (không ghi thì chạy mãi)")
    chosen = options.parse_args()
    watch(chosen.model, chosen.first, chosen.many)
