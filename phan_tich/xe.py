"""Xê khối vàng 30 mm đúng lúc đầu kẹp đang hạ xuống gắp, một lần mỗi cảnh. Chọn được model và nhịp nhìn lại.

    .venv\\Scripts\\python phan_tich\\xe.py model_liteva_once/best 10
"""
import csv, functools, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
SIM = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SIM))
import mujoco
import numpy as np
import hesitate
from hesitate import Watch, one, report
from stack import BLOCKS, look, place


def run(model, again, number):
    moved = {}

    class W(Watch):
        def note(self):
            super().note()
            if moved or self.held[-1] or len(self.stage) < 25:
                return
            d = self.robot.data; b = look(d, BLOCKS); x, y, yaw = b["yellow"]; tip = self.tip[-1]
            if np.hypot(tip[0] - x, tip[1] - y) < 40 and tip[2] < 70:
                rng = np.random.default_rng([number, 77])
                for _ in range(50):
                    a = rng.uniform(0, 2 * np.pi); n = x + 30 * np.cos(a), y + 30 * np.sin(a)
                    far = np.hypot(n[0] - 39, n[1]); red = b["red"]
                    if 150 < far < 280 and np.hypot(n[0] - red[0], n[1] - red[1]) > 50 and np.hypot(n[0] - tip[0], n[1] - tip[1]) > np.hypot(x - tip[0], y - tip[1]):
                        break
                place(d, "yellow", *n, yaw); mujoco.mj_forward(self.robot.model, d); moved["lúc"] = len(self.stage) / 50

    hesitate.Watch = W
    return one(str(SIM / model), again, None, number) | {"xê lúc (giây)": moved.get("lúc", "")}


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    model, again = sys.argv[1], int(sys.argv[2])
    with ProcessPoolExecutor(2 if "smolvla" in model else 4) as pool:
        rows = list(pool.map(functools.partial(run, model, again), range(300141, 300181)))
    with open(Path(__file__).parent / f"so_lieu/xe_{model.split('/')[0]}_{again}.csv", "w", newline="", encoding="utf-8-sig") as file:
        out = csv.DictWriter(file, rows[0]); out.writeheader(); out.writerows(rows)
    print(f"{model} nhịp {again}: xê được {sum(row['xê lúc (giây)'] != '' for row in rows)}/40 cảnh"); report(rows)
