"""Cho model lái như ngoài đời rồi đo tay giật tới đâu: 30 lệnh mỗi giây, và model nghĩ mất bao lâu thì tay chịu bấy lâu.

    .venv\\Scripts\\python live.py model_act_500\\moc_080000                    (đo model nghĩ bao lâu trên máy này, rồi lái 25 cảnh theo cả hai cách)
    .venv\\Scripts\\python live.py model_act_500\\moc_080000 --delay 436        (giả như model này nghĩ mất 436 mili giây)
    .venv\\Scripts\\python live.py model_act_500\\moc_080000 --video giat.mp4 --many 1 --way wait
    .venv\\Scripts\\python live.py --teacher                                   (thầy stack.py lái, để biết mượt là chừng nào)

Hai cách lái:
    wait     hết đoạn lệnh mới nhìn và nghĩ, trong lúc đó tay đứng yên. LeRobot chạy kiểu này.
    ahead    vừa chạy đoạn cũ vừa nghĩ đoạn mới, nghĩ xong thì chuyển sang ngay.

Đo nhiều mức một lượt: --delay 17 99 436

score_act.py coi như model nghĩ xong tức thì. Đây là phép đo thêm, không thay điểm chính.
"""
import argparse
import csv
import functools
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from arm import KEYS, REST
from record import CAMERAS, FPS, _stage, demo_files, load, prepare
from score_act import AGAIN, LONGEST
from stack import measure, stack, stacked
from view import video

HERE = Path(__file__).parent
RATE = 30  # số lệnh gửi cho robot mỗi giây, như LeRobot
BEAT = 1 / RATE
WAYS = {False: "wait", True: "ahead"}
FIRST = 200_001  # dải cảnh để chọn bản; không đụng tới dải chấm điểm chính
FRAMES = 50  # số lần mỗi giây ghi chỗ đầu kẹp
NEARBY = FRAMES // 2  # một cú khựng: nửa giây trước và nửa giây sau tay đều đang đi
MOVING, STUCK = 30, 0.5  # mm/giây trở lên là đang đi; tụt dưới chừng này phần tốc độ ở hai bên là khựng


@dataclass
class Ride:
    still: float = 0  # giây tay không có lệnh mới, vì đợi model
    jumps: list = field(default_factory=list)  # độ, mỗi lần đổi sang đoạn lệnh mới thì lệnh nhảy bao nhiêu so với đoạn cũ


def along(orders, since):
    """Lệnh vào lúc `since` giây sau khi nhìn. Dòng đầu của `orders` là lệnh ngay lúc nhìn, mỗi dòng sau cách nhau 1/FPS giây."""
    place = min(since * FPS, len(orders) - 1)
    row = min(int(place), len(orders) - 2)
    return orders[row] + (orders[row + 1] - orders[row]) * (place - row)


def drive(robot, see, pilot, pauses, ahead, done, longest=LONGEST):
    """Để `pilot` lái tới khi `done()` hoặc hết giờ. `see` trả về hình hai camera, `pauses` là số giây nghĩ của từng lần."""
    ride, start = Ride(), robot.data.time
    last = np.array(list(robot.get_observation().values()))

    def think():
        orders = np.asarray(pilot(np.array(list(robot.get_observation().values())), see()), float).copy()
        orders[:, 5] = np.clip(orders[:, 5], 0, 100)
        return np.vstack([last, orders])

    def send(order):
        nonlocal last
        robot.send_action(dict(zip(KEYS, order.tolist())))
        last = order

    def switch(old, old_since, new, new_since):
        if old is not None:
            ride.jumps.append(float(abs(along(new, new_since) - along(old, old_since))[:5].max()))

    def wait_turns():
        plan, long = None, AGAIN / FPS
        while robot.data.time - start < longest:
            old, plan, pause = plan, think(), next(pauses)
            switch(old, long + BEAT, plan, BEAT)
            robot.wait(pause)
            ride.still += max(0, pause - BEAT)
            for beat in range(1, round(long * RATE) + 1):
                send(along(plan, beat * BEAT))
                robot.wait(max(0, BEAT - pause) if beat == 1 else BEAT)
            if done():
                break

    def think_ahead():
        plan = coming = None
        looked = ready = -np.inf
        for beat in itertools.count():
            now = beat * BEAT
            if now >= longest:
                break
            if coming is None and now - looked > AGAIN / FPS - BEAT / 2:
                if done():
                    break
                coming, seen, ready = think(), now, now + next(pauses)
            if coming is not None and now > ready - 1e-6:
                switch(plan, now - looked + BEAT, coming, now - seen + BEAT)
                plan, looked, coming = coming, seen, None
            if plan is None or (now - looked) * FPS >= len(plan) - 1:
                ride.still += BEAT
            if plan is not None:
                send(along(plan, now - looked + BEAT))
            robot.wait(BEAT)

    think_ahead() if ahead else wait_turns()
    return ride


def speeds(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1) * FRAMES


def hitches(path):
    """Số lần đầu kẹp đang đi thì khựng lại rồi đi tiếp ngay."""
    speed = speeds(path)
    slow = [min(speed[max(0, i - NEARBY):i + 1].max(), speed[i:i + NEARBY + 1].max()) for i in range(len(speed))]
    stuck = (np.array(slow) > MOVING) & (speed < STUCK * np.array(slow))
    return int(np.count_nonzero(np.diff(stuck.astype(int), prepend=0) == 1))


def jerk(path):
    """Độ giật của đầu kẹp (m/s³): gia tốc đổi nhanh tới đâu, trung bình bình phương. Chỉ tính lúc tay đang đi: đứng đợi không làm tay mượt hơn."""
    sharp, speed = (np.diff(path, 3, axis=0) ** 2).sum(axis=1), speeds(path)
    going = np.max([speed[:-2], speed[1:-1], speed[2:]], axis=0) > MOVING / 3
    return float(np.sqrt(sharp[going].mean()) * FRAMES**3 / 1000) if going.any() else 0.0


class Tracker:
    """Ghi chỗ của đầu kẹp (mm) theo thời gian mô phỏng. Ai đang vẽ hình thì vẫn vẽ."""

    def __init__(self, robot):
        self.robot, self.path = robot, []

    def __enter__(self):
        self._draw = self.robot.on_frame
        self.robot.on_frame = self._note
        return self

    def __exit__(self, *_):
        self.robot.on_frame = self._draw

    def _note(self):
        self._draw()
        self.path.append(self.robot.data.site("gripperframe").xpos * 1000)


def _row(robot, number, way, think, start, path, ride=None):
    lasted, path = robot.data.time - start, np.array(path)
    robot.wait(1)
    return {"cảnh": number, "cách lái": way, "nghĩ (ms)": round(think * 1000), "đạt": stacked(robot.data), "lệch ngang (mm)": round(float(measure(robot.data)[0]), 1),
            "thời gian (giây)": round(lasted, 1), "đứng đợi (giây)": round(ride.still, 2) if ride else 0,
            "đường đi (m)": round(float(speeds(path).sum()) / FRAMES / 1000, 2), "khựng (lần)": hitches(path), "độ giật (m/s³)": round(jerk(path), 2),
            "lệnh nhảy (độ, giữa)": round(float(np.median(ride.jumps)), 2) if ride else 0,
            "lệnh nhảy (độ, 95%)": round(float(np.percentile(ride.jumps, 95)), 2) if ride else 0}


def pauses(spent, number):
    """Thời gian nghĩ của từng lần: bốc trong các lần đã đo, theo số cảnh nên chạy lại vẫn y như cũ."""
    rng = np.random.default_rng([number, 8])
    while True:
        yield float(rng.choice(spent))


def fly_live(pilot, number, spent, ahead):
    """Một cảnh, bày giống hệt score_act.py."""
    robot, eyes = _stage()
    eyes.dress(number)
    prepare(robot, number)
    start = robot.data.time

    def done():
        here = np.array(list(robot.get_observation().values()))
        return stacked(robot.data) and abs(here[:5] - REST).max() < 5

    with Tracker(robot) as tracker:
        ride = drive(robot, eyes.read, pilot, pauses(spent, number), ahead, done)
    return _row(robot, number, WAYS[ahead], np.median(spent), start, tracker.path, ride)


def fly_teacher(number):
    robot, _ = _stage()
    arm, blocks = prepare(robot, number)
    start = robot.data.time
    with Tracker(robot) as tracker:
        stack(arm, **blocks)
    return _row(robot, number, "teacher", 0, start, tracker.path)


def time_thoughts(pilot, folder, rounds=25, every=AGAIN / FPS):
    """Đo `rounds` lần nghĩ (giây) trên một bài mẫu, cứ `every` giây một lần như lúc lái: card nghỉ giữa hai lần thì chậm hơn chạy dồn dập."""
    demo, spent = load(demo_files(folder)[-1]), []
    for i in range(rounds + 2):  # hai lần đầu máy còn nạp model nên bỏ
        at = i * AGAIN % len(demo.state)
        state, pictures = demo.state[at], {name: demo.picture(name, at) for name in CAMERAS}
        begun = time.perf_counter()
        pilot(state, pictures)  # trả về mảng trên CPU nên đã chờ card tính xong
        spent.append(time.perf_counter() - begun)
        time.sleep(max(0, every - spent[-1]))
    return spent[2:]


def _time_saved(path, device, flow, folder):
    from score_model import _opened

    return time_thoughts(_opened(path, device, flow), folder)


def _fly_saved(path, device, flow, spent, ahead, number):
    from score_model import _opened

    pilot = _opened(path, device, flow)
    if hasattr(pilot, "begin"):
        pilot.begin(number)
    return fly_live(pilot, number, spent, ahead)


def summary(rows):
    """Một dòng cho mỗi cách lái và mỗi thời gian nghĩ. Khựng chia theo mét: chia theo phút thì model càng chậm số càng đẹp."""
    kinds = [(row["cách lái"], row["nghĩ (ms)"]) for row in rows]
    for way, think in dict.fromkeys(kinds):
        some = [row for row, each in zip(rows, kinds) if each == (way, think)]
        total = lambda name: sum(row[name] for row in some)
        print(f"{way:7} nghĩ {think:3} ms | đạt {total('đạt')}/{len(some)} | khựng {total('khựng (lần)') / total('đường đi (m)'):.1f} lần/m"
              f" | độ giật {total('độ giật (m/s³)') / len(some):.1f} m/s³ | đứng đợi {total('đứng đợi (giây)') / total('thời gian (giây)'):.0%} thời gian"
              f" | lệnh nhảy {total('lệnh nhảy (độ, giữa)') / len(some):.2f}°, có lúc {total('lệnh nhảy (độ, 95%)') / len(some):.2f}°")


def run(jobs, numbers, result, workers):
    """Chạy các `jobs` trên từng cảnh, ghi từng cảnh ra file rồi in tóm tắt."""
    rows = []
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        with open(result, "w", newline="", encoding="utf-8-sig") as file:
            for row in itertools.chain.from_iterable([(pool.map if pool else map)(job, numbers) for job in jobs]):
                if not rows:
                    writer = csv.DictWriter(file, row)
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
    finally:
        if pool:
            pool.shutdown()
    summary(rows)
    print(f"Từng cảnh: {result}")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Cho model lái như ngoài đời, 30 lệnh mỗi giây, và đo độ giật")
    options.add_argument("model", type=Path, nargs="?")
    options.add_argument("--teacher", action="store_true", help="để stack.py lái, lấy làm mốc mượt")
    options.add_argument("--way", choices=("wait", "ahead", "both"), default="both", help="đứng đợi model nghĩ, vừa chạy vừa nghĩ, hay cả hai")
    options.add_argument("--delay", type=float, nargs="+", metavar="MS", help="giả như model nghĩ mất chừng này mili giây, ghi được nhiều mức; không ghi thì đo thật trên máy này")
    options.add_argument("--many", type=int, default=25, metavar="N", help="số cảnh (mặc định 25)")
    options.add_argument("--first", type=int, default=FIRST, metavar="SỐ", help=f"cảnh đầu tiên (mặc định {FIRST})")
    options.add_argument("--workers", type=int, default=1, help="số cảnh chạy cùng lúc; SmolVLA nên để 1 trên card 4 GB")
    options.add_argument("--flow", type=int, help="số lần khử nhiễu của LiteVA, SmolVLA (mặc định 10)")
    options.add_argument("--device", choices=("cuda", "cpu"))
    options.add_argument("--folder", type=Path, default=HERE / "bai_mau_500_moi", help="bài mẫu dùng khi đo thời gian nghĩ")
    options.add_argument("--video", help="ghi lại thành video, cần ffmpeg")
    options.add_argument("--out", type=Path, help="file kết quả")
    chosen = options.parse_args()
    numbers = range(chosen.first, chosen.first + chosen.many)
    if chosen.teacher:
        jobs, name = [fly_teacher], HERE / "giat_thay.csv"
    elif chosen.model:
        from score_model import kind

        name = "_".join([chosen.model.name, *(f"{delay:g}ms" for delay in chosen.delay or ()), *([f"flow{chosen.flow}"] if chosen.flow else [])])
        name = chosen.model.parent / f"giat_{name}.csv"
        which = str(chosen.model), chosen.device, chosen.flow
        if chosen.delay:
            thoughts = [[delay / 1000] for delay in chosen.delay]
        else:
            with ProcessPoolExecutor(1) as pool:  # đo trong tiến trình riêng, đo xong là trả lại bộ nhớ card cho lúc lái
                thoughts = [pool.submit(_time_saved, *which, chosen.folder).result()]
            print(f"{kind(chosen.model)}: mỗi lần nghĩ {np.median(thoughts[0]) * 1000:.0f} ms, có lúc {np.percentile(thoughts[0], 95) * 1000:.0f} ms", flush=True)
        ways = [ahead for ahead, way in WAYS.items() if chosen.way in (way, "both")]
        jobs = [functools.partial(_fly_saved, *which, spent, ahead) for spent in thoughts for ahead in ways]
    else:
        options.error("ghi thư mục model, hoặc --teacher")
    if chosen.video:
        with video(_stage()[0], chosen.video, "overview", inset="wrist_cam"):
            run(jobs, numbers, chosen.out or name, 1)
    else:
        run(jobs, numbers, chosen.out or name, chosen.workers)
