"""Ghi bài làm mẫu để dạy ACT: stack.py làm thầy, ở đây ghi lại hình hai camera, góc khớp và lệnh đã gửi.

Ghi 500 bài:      .venv\\Scripts\\python record.py --many 500      (dừng giữa chừng cũng được, chạy lại là ghi tiếp)
Có đẩy lệch:      .venv\\Scripts\\python record.py --many 500 --push 3 --folder bai_mau_500      (dạy model cách quay về khi tay lệch)
Phát lại 20 bài:  .venv\\Scripts\\python record.py --check 20      (bỏ hình, chỉ gửi lại lệnh đã ghi xem có chồng được không)
"""
import argparse
import builtins
import contextlib
import functools
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mujoco
import numpy as np

from arm import KEYS, REST, Arm
from bench import add_blocks, add_blocks_bench, look, place
from eyes import SimCamera
from sim import SO101Sim
from stack import BLOCKS, GRASP, HOVER, PUT, Refused, lay_out, plan, stack, stacked  # HOVER: test_act.py cần

FOLDER = Path(__file__).parent / "bai_mau"
FPS = 10  # số hình ghi mỗi giây
HZ = 50  # số lệnh arm.py gửi mỗi giây
TICKS = HZ // FPS
SIZE = 240, 320  # cao, rộng của hình đưa cho model
# Tên camera trong MuJoCo, cỡ hình lúc vẽ, và phần cắt lấy (trái, trên, rộng, cao). Camera toàn cảnh chỉ lấy vùng làm việc.
CAMERAS = {"overview": ("overview", (720, 1280), (160, 40, 720, 540)), "wrist": ("wrist_cam", (480, 640), (0, 0, 640, 480))}
WORKERS = 4
PUSH_LASTS = 40, 100  # mỗi lần đẩy kéo dài bao nhiêu lệnh (0,8 tới 2 giây)
PUSH_OFTEN = 0.6  # phần thời gian có đẩy, còn lại để tay đi đúng đường
PUSH_FADES = 25  # còn cách chỗ gắp hoặc chỗ thả chừng này mm thì bắt đầu bớt đẩy


class Eyes:
    """Hai camera của robot mô phỏng. Mỗi bài một kiểu đèn, một kiểu ngả màu; mỗi hình một lớp nhiễu mới."""

    def __init__(self, robot):
        self.robot = robot
        self._cameras = {name: SimCamera(robot, inside, shape) for name, (inside, shape, _) in CAMERAS.items()}
        self.dress(0)

    def dress(self, number):
        self._number, self._noise = number, np.random.default_rng([number, 3])
        rng = np.random.default_rng([number, 4])
        self._tints = {name: rng.uniform(0.75, 1.25) * rng.uniform(0.95, 1.05, 3) * ((warm := rng.uniform(0.9, 1.12)), 1, 1 / warm)
                       for name in CAMERAS}
        self._grain = rng.uniform(0, 5)

    def read(self):
        pictures = {}
        for name, (_, _, (left, top, width, height)) in CAMERAS.items():
            camera = self._cameras[name]
            with camera._other_lights(np.random.default_rng([self._number, 5])):  # cùng số nên cả bài một kiểu đèn
                picture = camera._shoot()[top:top + height, left:left + width]
            picture = cv2.resize(picture, SIZE[::-1], interpolation=cv2.INTER_AREA) * self._tints[name]
            pictures[name] = np.clip(picture + self._noise.normal(0, self._grain, picture.shape), 0, 255).astype(np.uint8)
        return pictures


def room_to_push(height, holding):
    """Đầu kẹp ở độ cao này (mm) thì được đẩy lệch bao nhiêu phần: sát chỗ gắp, chỗ thả là 0, lên cao là 1."""
    return float(np.clip((height - (PUT if holding else GRASP)) / PUSH_FADES, 0, 1))


class Recorder:
    """Đứng giữa Arm và robot: lệnh và nhịp chờ đi qua đây thì được ghi lại.

    `push` khác 0: lúc ghi thỉnh thoảng đẩy năm khớp lệch dần tới chừng đó độ rồi thôi. Robot nhận lệnh đã lệch, còn bài ghi
    vẫn là lệnh đúng của thầy, nên model học được cách quay về đường đúng.
    """

    def __init__(self, robot, eyes, push=0, number=0):
        self.robot, self.eyes, self.on = robot, eyes, False
        self.push, self.height = push, None  # height: hàm cho biết độ cao đầu kẹp theo năm góc khớp
        self._rng, self._left, self._tight = np.random.default_rng([number, 7]), 0, True

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def start(self):
        self.on, self._orders, self._states, self._pictures = True, [], [], []
        self._goal = np.array(list(self.robot.get_observation().values()))

    def send_action(self, action):
        self._goal = np.array([action[key] for key in KEYS])
        if not (self.on and self.push):
            return self.robot.send_action(action)
        order = self._goal.copy()
        order[:5] += self._shove() * self._room(order)
        return self.robot.send_action(dict(zip(KEYS, order.tolist())))

    def _room(self, order):
        """Mở kẹp thả khối xong thì vẫn coi như đang giữ tới khi tay nhấc lên hẳn: đẩy ngay lúc vừa mở là hất lệch khối mới đặt."""
        height = self.height(order[:5])
        if order[5] < 5:
            self._tight = True
        elif height > PUT + PUSH_FADES - 1:
            self._tight = False
        return room_to_push(height, self._tight)

    def _shove(self):
        """Độ lệch lúc này của năm khớp: tăng dần rồi giảm dần về 0, hết thì bốc một kiểu đẩy mới."""
        if not self._left:
            self._lasts = self._left = int(self._rng.integers(*PUSH_LASTS))
            self._most = self._rng.uniform(-1, 1, 5) * self.push * (self._rng.random() < PUSH_OFTEN)
        self._left -= 1
        return self._most * np.sin(np.pi * self._left / self._lasts) ** 2

    def wait(self, seconds):
        if not self.on:
            return self.robot.wait(seconds)
        for _ in range(max(1, round(seconds * HZ))):
            if len(self._orders) % TICKS == 0:
                self._states.append(list(self.robot.get_observation().values()))
                self._pictures.append(self.eyes.read())
            self._orders.append(self._goal)
            self.robot.wait(1 / HZ)

    def stop(self):
        """Góc khớp lúc chụp hình, lệnh phải tới sau hình đó 0,1 giây, và hình của từng camera."""
        self.on = False
        count = len(self._orders) // TICKS
        return (np.array(self._states[:count], np.float32), np.array(self._orders[TICKS - 1::TICKS], np.float32),
                {name: [picture[name] for picture in self._pictures[:count]] for name in CAMERAS})


class Demo:
    """Một bài đã ghi. Hình để nguyên dạng JPEG, lúc nào cần mới mở ra."""

    def __init__(self, path):
        with np.load(path) as file:
            self.state, self.action, self.layout = file["state"], file["action"], file["layout"]
            self._packed = {name: (file[name], file[f"{name}_ends"]) for name in CAMERAS}

    def picture(self, camera, index):
        """Hình số `index`, theo RGB."""
        packed, ends = self._packed[camera]
        jpeg = packed[ends[index - 1] if index else 0:ends[index]]
        return cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


load = Demo


def save(path, state, action, pictures, layout, **more):
    """`more` là những thứ muốn lưu kèm, load() không đọc tới."""
    packed = dict(more)
    for name, frames in pictures.items():
        jpegs = [cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].ravel() for frame in frames]
        packed[name], packed[f"{name}_ends"] = np.concatenate(jpegs), np.cumsum([len(jpeg) for jpeg in jpegs])
    draft = Path(path).with_suffix(".dang_ghi")
    with open(draft, "wb") as file:
        np.savez(file, state=np.asarray(state, np.float32), action=np.asarray(action, np.float32), layout=layout, **packed)
    os.replace(draft, path)  # tắt máy giữa chừng thì không để lại bài hỏng


def follow(robot, last, order):
    """Đi từ lệnh `last` tới lệnh `order` trong 1/FPS giây, nối thẳng ở giữa."""
    for part in np.arange(1, TICKS + 1) / TICKS:
        robot.send_action(dict(zip(KEYS, (last + (order - last) * part).tolist())))
        robot.wait(1 / HZ)


def make_robot():
    robot = SO101Sim(light=False, add=add_blocks_bench)
    robot.connect()
    return robot


def prepare(robot, number):
    """Bày cảnh số `number` mà thầy làm được, tay ở tư thế nghỉ, kẹp đóng. Trả về cánh tay của thầy và chỗ hai khối."""
    robot.reset()
    arm = Arm(robot, add=add_blocks)
    for tries in itertools.count():
        lay_out(arm, number, tries)
        robot.wait(0.5)
        blocks = look(robot.data, BLOCKS)
        try:
            plan(arm, **blocks)
        except Refused:
            continue
        rng = np.random.default_rng([number, 6])
        arm.move_j(np.add(REST, rng.uniform(-1, 1, 5) * (4, 0, 0, 0, 5)))  # người đặt tay không lần nào y như lần nào
        arm.grip(0)
        return arm, blocks


def replay(demo, robot=None):
    """Gửi lại đúng các lệnh đã ghi, xem hai khối có chồng lên nhau như lúc ghi không."""
    robot = robot or make_robot()
    robot.reset(demo.state[0])
    for name, where in zip(BLOCKS, demo.layout):
        place(robot.data, name, *where)
    mujoco.mj_forward(robot.model, robot.data)
    last = demo.state[0]
    for order in demo.action:
        follow(robot, last, order)
        last = order
    return stacked(robot.data)


@functools.cache
def _stage():
    """Mỗi tiến trình chỉ dựng robot và camera một lần."""
    robot = make_robot()
    return robot, Eyes(robot)


def _record_one(folder, push, number):
    robot, eyes = _stage()
    eyes.dress(number)
    recorder = Recorder(robot, eyes, push, number)
    arm, blocks = prepare(recorder, number)
    recorder.height = lambda angles: arm.fk(angles)[0][2]
    recorder.start()
    stack(arm, **blocks)
    recorder.wait(1)  # xong thì đứng yên: cũng là điều phải học
    state, action, pictures = recorder.stop()
    if not stacked(robot.data):
        return 0  # bài làm hỏng thì không đem đi dạy
    save(Path(folder) / f"{number:05}.npz", state, action, pictures, np.array([blocks[name] for name in BLOCKS]))
    return len(state)


def write_settings(folder, push=None, trouble=None):
    """Ghi lại cách chụp. Thư mục đã có bài ghi kiểu khác thì từ chối: trộn hai kiểu là dạy sai.

    `push` là mức đẩy lệch lúc ghi, `trouble` là tỉ lệ các kiểu sự cố (trouble.py); None là không hỏi tới, để nguyên như của thư mục.
    """
    path = Path(folder) / "cach_ghi.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    push = kept.get("push", 0) if push is None else push
    trouble = kept.get("trouble") if trouble is None else trouble
    settings = json.loads(json.dumps(dict(fps=FPS, size=SIZE, cameras=CAMERAS, **({"push": push} if push else {}), **({"trouble": trouble} if trouble else {}))))
    if kept and kept != settings:
        raise ValueError(f"{folder} đang chứa bài ghi theo kiểu khác. Ghi vào thư mục khác, hoặc dọn thư mục đó đi.")
    path.write_text(json.dumps(settings), encoding="utf-8")


def demo_files(folder):
    return sorted(Path(folder).glob("[0-9]*.npz"))


def record_many(count, folder=FOLDER, workers=WORKERS, push=0, first=1, one=None, trouble=None):
    """Ghi cho đủ `count` bài, từ cảnh `first`. Cảnh ghi rồi thì bỏ qua, cảnh thầy làm hỏng thì lấy cảnh kế tiếp thay vào.

    `one` là hàm ghi một cảnh, không đưa thì ghi bài suôn sẻ.
    """
    write_settings(folder, push, trouble or {})
    done, bad = {int(path.stem) for path in demo_files(folder)}, []
    numbers = (number for number in itertools.count(first) if number not in done)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    work = functools.partial(one or _record_one, str(folder), push)
    with ProcessPoolExecutor(workers) if workers > 1 else contextlib.nullcontext() as pool:
        while missing := count - len(demo_files(folder)):
            if missing < 0:
                break
            todo = list(itertools.islice(numbers, missing))
            _collect((pool or builtins).map(work, todo), todo, bad)
    files = demo_files(folder)
    print(f"Có {len(files)} bài trong {folder}, tổng {sum(path.stat().st_size for path in files) / 1e9:.2f} GB.")
    if bad:
        print("Thầy làm hỏng nên không ghi:", *bad)


def _collect(results, todo, bad):
    for index, (number, length) in enumerate(zip(todo, results), 1):
        if not length:
            bad.append(number)
        if index % 20 == 0:
            print(f"Xong {index}/{len(todo)} bài", flush=True)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Ghi bài làm mẫu trong mô phỏng để dạy ACT")
    options.add_argument("--many", type=int, metavar="N", help="ghi các bài từ 1 tới N")
    options.add_argument("--push", type=float, default=0, metavar="ĐỘ", help="lúc ghi thỉnh thoảng đẩy các khớp lệch tới chừng này độ")
    options.add_argument("--check", type=int, metavar="N", help="phát lại N bài rải đều trong thư mục")
    options.add_argument("--folder", type=Path, default=FOLDER)
    options.add_argument("--workers", type=int, default=WORKERS, help=f"số bài ghi cùng lúc (mặc định {WORKERS})")
    chosen = options.parse_args()
    if chosen.many:
        record_many(chosen.many, chosen.folder, chosen.workers, chosen.push)
    if chosen.check:
        files = demo_files(chosen.folder)
        picked = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, chosen.check).astype(int))] if files else []
        robot, failed = make_robot(), []
        for path in picked:
            if not replay(load(path), robot):
                failed.append(path.stem)
        print(f"Phát lại chồng được {len(picked) - len(failed)}/{len(picked)} bài.", *(["Hỏng:", *failed] if failed else []))
    if not chosen.many and not chosen.check:
        options.print_help()
