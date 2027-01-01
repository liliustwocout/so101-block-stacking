"""Đo model ngập ngừng ở khâu nào: mỗi khâu mất mấy giây, đổi ý bao nhiêu, đứng yên bao lâu, chồng xong rồi có làm hỏng không.

    .venv\\Scripts\\python hesitate.py model_act_1500\\best
    .venv\\Scripts\\python hesitate.py model_act_1500\\best --again 5      (cứ 5 lệnh thì nhìn lại, thay vì 10)
    .venv\\Scripts\\python hesitate.py --teacher                           (thầy stack.py, lấy làm mốc)

Khâu lấy từ vị trí thật của khối trong mô phỏng, model không được biết. Dải cảnh 300001 trở đi chỉ dùng để mổ xẻ, không dùng chấm điểm.
"""
import argparse
import collections
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import score_act
from record import _stage, prepare
from stack import measure, stack, stacked

HERE = Path(__file__).parent
FIRST, FRAMES = 300_001, 50
STAGES = "tới gắp", "mang tới", "hạ và thả", "thả mà chưa ngay", "rút tay về"
NEAR = 60  # mm, khối vàng cách khối đỏ theo chiều ngang dưới chừng này là đang hạ và thả
STILL = 5  # mm/giây, chậm hơn là đứng yên
SURE = FRAMES // 2  # giữ được nửa giây mới tính là thật: lúc kẹp mới chớm đóng mở, số đọc nhảy qua nhảy lại


def spells(flags):
    """Số đợt liền nhau mà `flags` đúng, bỏ các đợt và các quãng nghỉ ngắn hơn nửa giây."""
    state, run, count = False, 0, 0
    for flag in flags:
        run = 0 if flag == state else run + 1
        if run >= SURE:
            state, run = bool(flag), 0
            count += state
    return count


class Watch:
    """Mỗi khung hình ghi đang ở khâu nào, đầu kẹp ở đâu, khối đã chồng chưa."""

    def __init__(self, robot):
        self.robot, self.stage, self.tip, self.done, self.held = robot, [], [], [], []
        self.pilot, self.changes, self._old, self._been = None, collections.defaultdict(list), None, set()

    def note(self):
        robot = self.robot
        reads = (robot.data.qpos[robot._qpos[5]] - robot._zero[5]) / robot._scale[5]
        order = (robot.data.ctrl[robot._motors[5]] - robot._zero[5]) / robot._scale[5]
        held, done = order < 12 and reads > 10, stacked(robot.data)  # lệnh đóng mà đọc về không đóng hẳn: đang giữ khối
        self.held.append(held)
        if held:
            stage = "hạ và thả" if measure(robot.data)[0] < NEAR else "mang tới"
        else:
            stage = "rút tay về" if done else "thả mà chưa ngay" if "hạ và thả" in self._been else "tới gắp"
        self._been.add(stage)
        self.stage.append(stage)
        self.done.append(done)
        self.tip.append(robot.data.site("gripperframe").xpos * 1000)

    def think(self, state, pictures):
        """Lái như thường, và ghi đoạn lệnh mới khác phần còn lại của đoạn cũ bao nhiêu độ."""
        orders = np.asarray(self.pilot(state, pictures), float)
        if self._old is not None:
            rest = self._old[score_act.AGAIN:]
            if len(rest):
                self.changes[self.stage[-1]].append(float(abs(orders[:len(rest), :5] - rest[:, :5]).mean()))
        self._old = orders.copy()
        return orders

    def row(self, number, result):
        stage, done, held = np.array(self.stage), np.array(self.done), np.array(self.held)
        still = np.append(np.linalg.norm(np.diff(self.tip, axis=0), axis=1) * FRAMES < STILL, False)
        row = {"cảnh": number, "đạt": result, "số lần gắp": spells(held), "thả ra ngay ngắn (lần)": spells(done & ~held),
               "đúng chỗ mà chưa nhả (giây)": round(np.count_nonzero(done & held) / FRAMES, 1), "khâu cuối": stage[-1]}
        for name in STAGES:
            row[f"{name} (giây)"] = round(np.count_nonzero(stage == name) / FRAMES, 1)
            row[f"{name}: đứng yên (giây)"] = round(np.count_nonzero((stage == name) & still) / FRAMES, 1)
            row[f"{name}: đổi ý (độ)"] = round(float(np.mean(self.changes[name])), 2) if self.changes[name] else ""
        return row


def one(path, again, flow, number):
    robot, _ = _stage()
    watch = Watch(robot)
    if path is None:
        arm, blocks = prepare(robot, number)
        robot.on_frame = watch.note
        try:
            stack(arm, **blocks)
        finally:
            robot.on_frame = lambda: None
        return watch.row(number, stacked(robot.data))
    from score_model import _opened

    watch.pilot, score_act.AGAIN = _opened(path, None, flow), again
    if hasattr(watch.pilot, "begin"):
        watch.pilot.begin(number)  # nhiễu của LiteVA, SmolVLA chỉ tùy số cảnh, như score_model.fly_scene
    ready = score_act.prepare

    def begin(*scene):  # chỉ ghi từ lúc model bắt đầu lái, không ghi lúc bày cảnh
        laid = ready(*scene)
        robot.on_frame = watch.note
        watch.note()
        return laid

    score_act.prepare = begin
    try:
        result = score_act.fly(watch.think, number)["đạt"]
    finally:
        score_act.prepare, robot.on_frame = ready, lambda: None
    return watch.row(number, result)


def report(rows):
    good, bad = [row for row in rows if row["đạt"]], [row for row in rows if not row["đạt"]]
    print(f"Đạt {len(good)}/{len(rows)}. Gắp hơn một lần: {sum(row['số lần gắp'] > 1 for row in rows)} cảnh.")
    if bad:
        print(f"Trong cảnh hỏng: {sum(row['thả ra ngay ngắn (lần)'] > 0 for row in bad)} cảnh đã thả ngay ngắn rồi lại làm mất, "
              f"{sum(row['đúng chỗ mà chưa nhả (giây)'] >= 1 for row in bad)} cảnh có từ một giây khối nằm đúng chỗ mà kẹp chưa nhả.")
        print("Cảnh hỏng dừng ở khâu:", ", ".join(f"{name} {count}" for name, count in collections.Counter(row["khâu cuối"] for row in bad).most_common()))
    print(f"{'khâu':<18}{'giây, cảnh đạt':>16}{'giây, cảnh hỏng':>17}{'đứng yên đạt':>14}{'đứng yên hỏng':>15}{'đổi ý đạt':>11}{'đổi ý hỏng':>12}")
    for name in STAGES:
        cells = []
        for key in f"{name} (giây)", f"{name}: đứng yên (giây)", f"{name}: đổi ý (độ)":
            for group in good, bad:
                values = [row[key] for row in group if row[key] != ""]
                cells.append(f"{np.mean(values):.1f}" if values else "-")
        print(f"{name:<18}{cells[0]:>16}{cells[1]:>17}{cells[2]:>14}{cells[3]:>15}{cells[4]:>11}{cells[5]:>12}")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Đo model ngập ngừng ở khâu nào")
    options.add_argument("model", type=Path, nargs="?")
    options.add_argument("--teacher", action="store_true", help="để stack.py lái, lấy làm mốc")
    options.add_argument("--first", type=int, default=FIRST)
    options.add_argument("--many", type=int, default=60)
    options.add_argument("--again", type=int, default=score_act.AGAIN, help="chạy mấy lệnh thì nhìn lại (mặc định 10, tức 1 giây)")
    options.add_argument("--flow", type=int, help="số lần khử nhiễu của LiteVA, SmolVLA")
    options.add_argument("--workers", type=int, default=3, help="số cảnh chạy cùng lúc; SmolVLA nên để 1")
    options.add_argument("--out", type=Path)
    chosen = options.parse_args()
    if (chosen.model is None) != chosen.teacher:
        options.error("Ghi thư mục model, hoặc --teacher.")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    numbers = range(chosen.first, chosen.first + chosen.many)
    with ProcessPoolExecutor(chosen.workers) as pool:
        jobs = [pool.submit(one, None if chosen.teacher else chosen.model, chosen.again, chosen.flow, number) for number in numbers]
        rows = [job.result() for job in jobs]
    report(rows)
    out = chosen.out or (HERE / "ngap_ngung_thay.csv" if chosen.teacher else chosen.model.parent / f"ngap_ngung_{chosen.model.name}_{chosen.again}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Từng cảnh: {out}")
