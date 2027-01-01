"""Chấm điểm model ACT trong mô phỏng: cho nó tự lái trên những cảnh chưa từng gặp, đếm số lần chồng được.

    .venv\\Scripts\\python score_act.py                   (100 cảnh, model tốt nhất trong model_act)
    .venv\\Scripts\\python score_act.py --first 200001 --many 25 --workers 4      (dải cảnh khác, chấm nhiều cảnh cùng lúc)
    .venv\\Scripts\\python score_act.py --video thu.mp4 --many 3
"""
import argparse
import csv
import functools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from arm import REST
from record import FPS, _stage, follow, prepare
from stack import measure, stacked
from view import video

FIRST = 100_001  # các cảnh từ số này trở đi record.py không bao giờ ghi, nên model chưa từng thấy
AGAIN = FPS  # cứ 1 giây lại nhìn và đoán lại
LONGEST = 40  # giây


def fly(pilot, number, longest=LONGEST):
    """Để `pilot` lái cảnh số `number` tới khi chồng xong và tay đã về, hoặc hết giờ."""
    robot, eyes = _stage()
    eyes.dress(number)
    prepare(robot, number)
    last = state = np.array(list(robot.get_observation().values()))
    start = robot.data.time
    while robot.data.time - start < longest:
        for order in np.asarray(pilot(state, eyes.read()), float)[:AGAIN]:
            order[5] = np.clip(order[5], 0, 100)
            follow(robot, last, order)
            last = order
        state = np.array(list(robot.get_observation().values()))
        if stacked(robot.data) and abs(state[:5] - REST).max() < 5:
            break
    robot.wait(1)
    aside, _, _ = measure(robot.data)
    return {"cảnh": number, "đạt": stacked(robot.data), "lệch ngang (mm)": round(float(aside), 1), "thời gian (giây)": round(robot.data.time - start, 1)}


@functools.cache
def _pilot(path):
    from train_act import Pilot

    return Pilot(path)


def _fly_saved(path, number):
    """Một cảnh, chạy trong tiến trình riêng: mỗi tiến trình tự mở model một lần."""
    return fly(_pilot(path), number)


def score(pilot, count, path, first=FIRST, workers=1):
    """Chấm `count` cảnh từ cảnh `first`. `workers` lớn hơn 1 thì `pilot` phải là đường dẫn tới model."""
    if workers > 1:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(workers) as pool:
            return _tally(pool.map(functools.partial(_fly_saved, pilot), range(first, first + count)), count, path)
    return _tally(map(functools.partial(fly, pilot), range(first, first + count)), count, path)


def _tally(results, count, path):
    rows = []
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        for row in results:
            rows.append(row)
            if len(rows) == 1:
                writer = csv.DictWriter(file, rows[0])
                writer.writeheader()
            writer.writerow(rows[-1])
            if len(rows) % 10 == 0:
                print(f"Đạt {sum(row['đạt'] for row in rows)}/{len(rows)} cảnh", flush=True)
    print(f"Model chồng được {sum(row['đạt'] for row in rows)}/{count} cảnh lạ. Kết quả từng cảnh: {path}")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Chấm điểm model ACT trong mô phỏng")
    options.add_argument("--model", type=Path, default=Path(__file__).parent / "model_act" / "best")
    options.add_argument("--many", type=int, default=100, metavar="N", help="số cảnh (mặc định 100)")
    options.add_argument("--first", type=int, default=FIRST, metavar="SỐ", help=f"cảnh đầu tiên (mặc định {FIRST})")
    options.add_argument("--workers", type=int, default=1, help="số cảnh chấm cùng lúc (mặc định 1)")
    options.add_argument("--out", type=Path, help="file kết quả (mặc định cham_diem.csv cạnh model)")
    options.add_argument("--video", help="ghi lại thành video, cần ffmpeg")
    chosen = options.parse_args()
    if not chosen.model.exists():
        raise SystemExit(f"Chưa có model ở {chosen.model}. Luyện bằng train_act.py trước.")
    from train_act import Pilot

    result = chosen.out or chosen.model.parent / "cham_diem.csv"
    pilot = chosen.model if chosen.workers > 1 and not chosen.video else Pilot(chosen.model)
    if chosen.video:
        with video(_stage()[0], chosen.video, "overview", inset="wrist_cam"):
            score(pilot, chosen.many, result, chosen.first)
    else:
        score(pilot, chosen.many, result, chosen.first, chosen.workers)
