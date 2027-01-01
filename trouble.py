"""Ghi bài sự cố để dạy ACT cách tự sửa: gắp hụt, lệch sát khối, rơi giữa đường, kẹp lệch, đặt lệch. record.py chỉ ghi bài suôn sẻ.

Ghi 1000 bài:     .venv\\Scripts\\python trouble.py --many 1000      (dừng giữa chừng cũng được, chạy lại là ghi tiếp)
Phát lại 40 bài:  .venv\\Scripts\\python trouble.py --check 40

Thầy cố ý gây sự cố lúc CHƯA ghi, rồi mới bắt đầu ghi đoạn tự sửa. Ghi cả lúc làm hỏng thì model học luôn cách làm hỏng.
Hai khối, góc xoay được rải đều theo mọi tổ hợp. Một phần bài có camera xê dịch, vật lạ trên bàn, khối to nhỏ hơn một chút.
"""
import argparse
import functools
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from arm import REST, Arm
from bench import CUBE_SIZE, add_blocks, add_blocks_bench, place
from bowl_to_box import ASIDE, SKEW
from record import KEYS, WORKERS, Eyes, Recorder, demo_files, follow, load, record_many, save
from sim import SO101Sim
from stack import (APART, AREA, BLOCKS, CLEAR, GRASP, HOVER, MAX_TWIST, OPEN, PUT, Refused, _aim_faces, _in_sight, _match, _put_down,
                   _reach_faces, _route, lying, measure, plan, stack, stacked)

FOLDER = Path(__file__).parent / "bai_mau_su_co"
FIRST = 10_001  # số bài bắt đầu từ đây, không trùng số nào của record.py và score_act.py
PUSH = 3
# Cứ 20 bài liên tiếp thì có chừng này bài mỗi kiểu. Gắp hụt nhiều nhất vì model hỏng ở đó nhiều nhất.
SHARES = {"hụt": 6, "sát khối": 3, "rơi": 2, "kẹp lệch": 3, "đặt lệch": 2, "thường": 4}
ORDER = [kind for i in range(max(SHARES.values())) for kind, share in SHARES.items() if i < share]
SAFE = 45  # đầu kẹp cao từ chừng này mm thì đi ngang không quệt khối nằm trên bàn
THINGS = 3  # số vật lạ có sẵn trong cảnh, lúc không dùng thì giấu dưới bàn
COLORS = [(0.1, 0.25, 0.6), (0.1, 0.4, 0.2), (0.08, 0.08, 0.08), (0.9, 0.9, 0.9), (0.45, 0.45, 0.5), (0.35, 0.22, 0.12), (0.4, 0.2, 0.55)]


class Spoiled(Exception):
    """Cảnh này không ra được bài dạy đúng: bỏ, lấy cảnh kế tiếp."""


def kind_of(number):
    return ORDER[(number - FIRST) % len(ORDER)]


# Cảnh

def add_scene(spec):
    """Góc bàn hai khối, thêm vài vật lạ chỉ để nhìn. Tay không đi qua chỗ chúng nên khỏi tính va chạm."""
    add_blocks_bench(spec)
    for i in range(THINGS):
        body = spec.worldbody.add_body(name=f"thing{i}", mocap=True, pos=[0, 0, -1])
        body.add_geom(name=f"thing{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3, contype=0, conaffinity=0, group=2)


class Scene:
    """Đổi camera, vật lạ và cỡ khối cho từng bài, bài sau trả lại như cũ rồi mới đổi tiếp."""

    KNOBS = "cam_pos", "cam_quat", "cam_fovy", "geom_size", "geom_pos", "geom_type", "geom_rgba", "geom_rbound", "geom_aabb", "bvh_aabb", "body_mass", "body_inertia"

    def __init__(self, robot):
        self.robot, model = robot, robot.model
        self._usual = {knob: getattr(model, knob).copy() for knob in self.KNOBS}

    def dress(self, number):
        """Trả về những gì đã đổi, để lưu cùng bài."""
        model, rng = self.robot.model, np.random.default_rng([number, 20])
        for knob, usual in self._usual.items():
            getattr(model, knob)[:] = usual
        moved, sized, littered = rng.random(3) < 0.4
        if moved:
            for name in ("overview", "wrist_cam"):
                self._nudge(model.camera(name).id, rng, *((8, 1.0) if name == "overview" else (1.5, 1.0)))
        for name in BLOCKS:
            self._resize(name, rng.uniform(28.5, 31.5) if sized else CUBE_SIZE, rng.uniform(0.7, 1.4) if sized else 1)
        mujoco.mj_setConst(model, self.robot.data)
        self._things = rng if littered else None
        return [name for name, on in (("camera", moved), ("cỡ khối", sized), ("vật lạ", littered)) if on]

    def _nudge(self, camera, rng, shift, turn):
        model, twist, both = self.robot.model, np.zeros(4), np.zeros(4)
        model.cam_pos[camera] += rng.uniform(-shift, shift, 3) / 1000
        axis = rng.normal(size=3)
        mujoco.mju_axisAngle2Quat(twist, axis / np.linalg.norm(axis), np.radians(rng.uniform(-turn, turn)))
        mujoco.mju_mulQuat(both, model.cam_quat[camera], twist)
        model.cam_quat[camera] = both
        model.cam_fovy[camera] *= rng.uniform(0.985, 1.015)

    def _resize(self, name, size, heavier):
        model, body, half = self.robot.model, self.robot.model.body(name).id, size / 2000
        geom, start, count = model.body_geomadr[body], model.body_bvhadr[body], model.body_bvhnum[body]
        model.geom_size[geom], model.geom_pos[geom], model.geom_rbound[geom] = half, (0, 0, half), half * np.sqrt(3)
        model.geom_aabb[geom, 3:] = model.bvh_aabb[start:start + count, 3:] = half
        model.body_mass[body] *= heavier
        model.body_inertia[body] *= heavier * (size / CUBE_SIZE) ** 2

    def litter(self):
        """Đặt vật lạ sau khi đã bày hai khối. Đồ cao thì để ngoài tầm tay, đồ mỏng như tờ giấy thì chỗ nào cũng được, miễn không trùm lên khối."""
        model, data, rng = self.robot.model, self.robot.data, self._things
        data.mocap_pos[:, 2] = -1
        if rng is None:
            return
        spots = [lying(data, name)[0][:2] for name in BLOCKS]
        for i in range(rng.integers(1, THINGS + 1)):
            geom = model.geom(f"thing{i}").id
            flat = rng.random() < 0.5
            wide, deep = rng.uniform(12, 45, 2)
            high = 0.4 if flat else rng.uniform(5, 25)
            round_one = rng.random() < 0.4
            for _ in range(100):
                x, y = rng.uniform(60, 420), rng.uniform(-300, 300)
                far, way = np.hypot(x - 39, y), abs(np.degrees(np.arctan2(y, x - 39)))
                clear = min(np.hypot(x - a, y - b) for a, b in spots) > np.hypot(wide, deep) + 25
                if clear and (flat or far > AREA[0][1] + 75 or way > AREA[1][1] + 25):
                    break
            else:
                continue
            model.geom_type[geom] = mujoco.mjtGeom.mjGEOM_CYLINDER if round_one else mujoco.mjtGeom.mjGEOM_BOX
            model.geom_size[geom] = np.array([wide, high, 0] if round_one else [wide, deep, high]) / 1000
            model.geom_rbound[geom] = np.linalg.norm([wide, deep, high]) / 1000 + 0.01
            model.geom_rgba[geom] = *np.clip(np.array(COLORS[rng.integers(len(COLORS))]) * rng.uniform(0.7, 1.3), 0, 1), 1
            data.mocap_pos[i] = x / 1000, y / 1000, (high + 0.3) / 1000
            turn = rng.uniform(0, np.pi)
            data.mocap_quat[i] = np.cos(turn / 2), 0, 0, np.sin(turn / 2)


def _spread(index, base):
    """Dãy Halton: các số trong [0, 1) lấp đều khoảng trống, số sau rơi vào chỗ còn thưa. Bốc ngẫu nhiên thì chỗ dày chỗ thưa."""
    value, share = 0.0, 1.0
    while index:
        share /= base
        index, digit = divmod(index, base)
        value += share * digit
    return value


def lay_out_evenly(arm, number, tries=0):
    """Bày cảnh `number` sao cho tổ hợp (chỗ và góc của cả hai khối) rải đều. Một nửa dành cho hai vùng model còn yếu."""
    robot, rng = arm.robot, np.random.default_rng([number, tries, 21])
    rest = arm.fk(REST)[0][:2]
    (near, far), (right, left) = AREA
    even = np.array([_spread(number - FIRST + 1, base) for base in (2, 3, 5, 7, 11, 13)])
    for again in range(400):
        u = even if not tries and not again else (even + rng.normal(0, 0.05 + 0.01 * again, 6)) % 1
        inner, side = (near, 190) if number % 4 == 0 else (near, far), (17, left) if number % 4 == 1 else (right, left)
        reach = np.sqrt([inner[0]**2 + u[0] * (inner[1]**2 - inner[0]**2), near**2 + u[3] * (far**2 - near**2)])
        way = np.radians([side[0] + u[1] * (side[1] - side[0]), right + u[4] * (left - right)])
        spots = np.column_stack([39 + reach * np.cos(way), reach * np.sin(way)])
        if np.linalg.norm(spots[0] - spots[1]) > APART and np.linalg.norm(spots - rest, axis=1).min() > CLEAR:
            _put_down(robot, {name: (*spot.tolist(), 90 * turn - 45) for name, spot, turn in zip(BLOCKS, spots, u[[2, 5]])})
            if _in_sight(robot):
                return
    raise Spoiled("không bày được")


# Thầy

def seen(data):
    """Chỗ hai khối cho thầy: x, y, góc xoay. Khối nằm nghiêng dở dang thì không gắp cho đúng được."""
    blocks = {}
    for name in BLOCKS:
        (x, y, _), turn, tilt = lying(data, name)
        if tilt > 3:
            raise Spoiled(f"khối {name} nằm nghiêng")
        blocks[name] = x, y, turn
    return blocks


def holding(data):
    """Khối vàng đang nằm giữa hai hàm và đã rời khỏi mọi thứ khác."""
    model, touched = data.model, set()
    for contact in data.contact:
        bodies = [model.body(model.geom_bodyid[geom]).name for geom in contact.geom]
        if "yellow" in bodies:
            touched |= set(bodies) - {"yellow"}
    return touched == {"gripper", "moving_jaw_so101_v1"}


def rise(arm, height=HOVER):
    point, _, _ = arm.fk(arm.goal)
    if point[2] < height - 1:
        arm.move_l((*point[:2], height))


def recover(arm):
    """Từ chỗ đang đứng, làm tiếp cho tới khi khối vàng nằm ngay ngắn trên khối đỏ và tay đã về."""
    data = arm.robot.data
    if holding(data):
        return put_down(arm)
    rise(arm)
    arm.grip(OPEN)  # mở kẹp trên cao, mở sát bàn thì hàm gạt khối đi
    blocks = seen(data)
    if lying(data, "yellow")[0][2] > CUBE_SIZE:
        regrasp_from_top(arm, **blocks)
    else:
        stack(arm, **blocks)


def put_down(arm):
    """Đang kẹp khối vàng: đo xem nó nằm lệch trong kẹp ra sao rồi bù, để khối (không phải kẹp) vào đúng giữa khối đỏ."""
    data, tilt = arm.robot.data, arm.fk(arm.goal)[2]
    center, _, _ = lying(data, "yellow")
    red, turn, _ = lying(data, "red")
    pose = arm.angles
    held = arm.axes(pose).T @ (center - [0, 0, _half(data, "yellow")] - arm.fk(pose)[0])  # từ đầu kẹp tới giữa mặt đáy khối
    place(arm.world, "yellow", -1000, 0)
    place(arm.world, "red", *red[:2], turn)
    top = red[2] + _half(data, "red")
    for skew in sorted(range(-SKEW, SKEW + 1, 5), key=abs):
        if ways := _aim_faces(arm, (*red[:2], turn + skew), (PUT, HOVER), held, (tilt,), MAX_TWIST).get(tilt):
            break
    else:
        raise Spoiled("không đưa sang khối đỏ được")
    x, y, yaw, _, _ = min(ways, key=lambda way: abs(way[3] - arm.goal[4]))
    z = top + 2 - (arm.axes(arm.ik((x, y, PUT), yaw, tilt)) @ held)[2]
    over = arm.ik((x, y, HOVER), yaw, tilt)
    for angles in _route(arm, arm.goal, over, lowest=min(CUBE_SIZE + GRASP + 10, arm.fk(arm.goal)[0][2] - 1)):
        arm.move_j(angles)
    _let_go(arm, (x, y, z))


def regrasp_from_top(arm, yellow, red):
    """Khối vàng đã nằm trên khối đỏ nhưng lệch: nhấc lên rồi đặt lại cho ngay."""
    world, low = arm.world, CUBE_SIZE + GRASP
    place(world, "red", *red)
    place(world, "yellow", -1000, 0)
    best = _match(arm, _reach_faces(arm, yellow, (low, HOVER), [ASIDE, 0, 0], "khối vàng", MAX_TWIST), red, CUBE_SIZE, MAX_TWIST, True, low=low)
    if best is None:
        raise Spoiled("không gắp lại được")
    tilt, (x, y, yaw), _, _ = best
    for angles in _route(arm, arm.goal, arm.ik((x, y, HOVER), yaw, tilt)):
        arm.move_j(angles)
    arm.move_l((x, y, low))
    arm.grip(0)
    arm.move_l((x, y, HOVER))
    if not holding(arm.robot.data):
        raise Spoiled("thầy gắp lại cũng hụt")
    put_down(arm)


def _let_go(arm, put):
    arm.move_l(put, speed=60)
    arm.grip(OPEN)
    arm.move_l((*put[:2], HOVER))
    for angles in _route(arm, arm.goal, REST):
        arm.move_j(angles)
    arm.grip(0)


def _half(data, name):
    return data.model.geom_size[data.model.body(name).geomadr[0]][0] * 1000


# Các sự cố. Mỗi hàm đưa cảnh tới lúc vừa hỏng rồi trả về, từ đó thầy sửa và bài mới được ghi.

def _aside(rng, least, most):
    """Lệch về hướng nào cũng được, xa từ `least` tới `most` mm."""
    way = rng.uniform(0, 2 * np.pi)
    return rng.uniform(least, most) * np.array([np.cos(way), np.sin(way)])


def _over(arm, go, pick, draw, low):
    """Tới trên chỗ gắp nhưng lệch đi: `draw()` cho độ lệch (mm) và góc xoay lệch. Bốc trúng chỗ tay không với tới thì bốc lại.

    Trả về (x, y) đang đứng. Từ đó hạ thẳng xuống độ cao `low` được.
    """
    _, yaw, tilt = arm.fk(go[-1])
    for _ in range(40):
        shift, turn = draw()
        spot = np.add(pick, shift)
        try:
            above, _ = (arm.ik((*spot, height), yaw + turn, tilt) for height in (HOVER, low))
        except ValueError:
            continue
        for angles in (*go, above):
            arm.move_j(angles)
        return spot
    raise Spoiled("quanh khối không có chỗ nào với tới")


def missed(arm, blocks, rng):
    """Khép kẹp lệch chỗ: khối còn nguyên, bị gạt đi hoặc đổ. Bài bắt đầu ngay đó, hoặc sau khi tay đã nhấc lên, hoặc đã đi được một đoạn."""
    go, pick, carry, _, _ = plan(arm, **blocks)
    low = GRASP + rng.uniform(0, 8)
    arm.move_l((*_over(arm, go, pick, lambda: (_aside(rng, 10, 35), rng.uniform(-25, 25)), low), low))
    arm.grip(0)
    when = rng.choice(3, p=(0.25, 0.25, 0.5))
    if when:
        rise(arm)
    if when == 2:
        _wander(arm, carry, rng)
    if holding(arm.robot.data):
        raise Spoiled("lệch mà vẫn gắp trúng")


def _wander(arm, carry, rng):
    """Đi một đoạn trên đường sang khối đỏ, rồi lạc thêm một chút. Model gắp hụt thì hay lơ lửng ở những chỗ này."""
    share = rng.uniform(0.2, 1.1)
    target = arm.goal + (np.array(carry[-1]) - arm.goal) * share
    for _ in range(20):
        angles = target + rng.uniform(-1, 1, 5) * (6, 4, 4, 4, 10)
        if not arm.blocked(angles) and 60 < arm.fk(angles)[0][2] < 125:
            return arm.move_j(angles)
    raise Spoiled("không có chỗ lơ lửng")


def beside(arm, blocks, rng):
    """Kẹp đang mở, đứng lệch ngay cạnh hay trên khối. Từ SAFE trở lên thì chỉnh thẳng tới chỗ gắp, thấp hơn thì nhấc lên đã."""
    go, pick, *_ = plan(arm, **blocks)
    low = rng.uniform(GRASP + 3, HOVER - 5)
    arm.move_l((*_over(arm, go, pick, lambda: (_aside(rng, 5, 28), rng.uniform(-20, 20)), low), low))


def straighten(arm):
    """Cách sửa của beside()."""
    data = arm.robot.data
    rise(arm, SAFE)
    here = arm.goal
    go, pick, carry, put, _ = plan(arm, **seen(data))
    _, yaw, tilt = arm.fk(go[-1])
    if abs(arm.goal - here).max() > 0.01 or abs((yaw - arm.fk(here)[1] + 180) % 360 - 180) > 45:
        raise Spoiled("phải đổi hẳn cách gắp")
    place(arm.world, "yellow", -1000, 0)
    arm.move_l((*pick, SAFE), yaw, tilt)
    arm.move_l((*pick, GRASP))
    arm.grip(0)
    arm.move_l((*pick, HOVER))
    for angles in carry:
        arm.move_j(angles)
    _let_go(arm, put)


def dropped(arm, blocks, rng):
    """Gắp được rồi làm rơi giữa đường, kẹp khép lại rỗng."""
    _wander(arm, _pick_up(arm, blocks, rng, 0), rng)
    arm.grip(OPEN)
    arm.grip(0)
    arm.robot.wait(0.5)
    if stacked(arm.robot.data) or holding(arm.robot.data):
        raise Spoiled("chưa rơi")


def held_askew(arm, blocks, rng):
    """Khối nằm lệch trong kẹp, và tay đang lạc khỏi đường sang khối đỏ."""
    _wander(arm, _pick_up(arm, blocks, rng, 8), rng)
    if not holding(arm.robot.data):
        raise Spoiled("tuột mất")


def _pick_up(arm, blocks, rng, off):
    """Gắp khối, kẹp lệch tâm tới `off` mm. Trả về đường mang sang khối đỏ."""
    go, pick, carry, _, _ = plan(arm, **blocks)
    along = arm.axes(go[-1])[:2, 1]  # dọc theo mặt hàm kẹp: lệch chiều này thì vẫn kẹp chắc
    spot = _over(arm, go, pick, lambda: (along * rng.uniform(-off, off), 0), GRASP)
    arm.move_l((*spot, GRASP))
    arm.grip(0)
    arm.move_l((*spot, HOVER))
    if not holding(arm.robot.data):
        raise Spoiled("không gắp được")
    return carry


def put_askew(arm, blocks, rng):
    """Đặt khối vàng lệch trên khối đỏ. Bài bắt đầu lúc vừa nhả xong, hoặc khi tay đã về nghỉ."""
    go, pick, carry, put, _ = plan(arm, **blocks)
    for angles in go:
        arm.move_j(angles)
    arm.move_l((*pick, GRASP))
    arm.grip(0)
    arm.move_l((*pick, HOVER))
    for angles in carry:
        arm.move_j(angles)
    for _ in range(40):
        try:
            aim = np.array(put) + (*_aside(rng, 9, 14), 0)
            arm.move_l((*aim[:2], HOVER))
            break
        except ValueError:
            continue
    else:
        raise Spoiled("quanh khối đỏ không có chỗ nào với tới")
    put = aim
    arm.move_l(put, speed=60)
    arm.grip(OPEN)
    arm.move_l((*put[:2], HOVER))
    if rng.random() < 0.5:
        for angles in _route(arm, arm.goal, REST):
            arm.move_j(angles)
        arm.grip(0)
    if stacked(arm.robot.data) and measure(arm.robot.data)[0] < 7:
        raise Spoiled("chưa lệch bao nhiêu")


CAUSES = {"hụt": missed, "sát khối": beside, "rơi": dropped, "kẹp lệch": held_askew, "đặt lệch": put_askew}


def cause(arm, number, kind):
    """Bày cảnh rồi gây ra sự cố `kind`. Kiểu "thường" thì chỉ bày cảnh, tay ở tư thế nghỉ."""
    robot, rng = arm.robot, np.random.default_rng([number, 22])
    for tries in range(30):
        lay_out_evenly(arm, number, tries)
        robot.wait(0.5)
        try:
            plan(arm, **seen(robot.data))
        except Refused:
            continue
        break
    else:
        raise Spoiled("tay không với tới")
    if kind == "thường":
        arm.move_j(np.add(REST, rng.uniform(-1, 1, 5) * (4, 0, 0, 0, 5)))
        return arm.grip(0)
    CAUSES[kind](arm, seen(robot.data), rng)
    robot.wait(0.5)


def fix(arm, kind):
    straighten(arm) if kind == "sát khối" else recover(arm)


@functools.cache
def _stage():
    robot = SO101Sim(light=False, add=add_scene)
    robot.connect()
    return robot, Eyes(robot), Scene(robot)


def _record_one(folder, push, number):
    """Trả về số hình đã ghi, 0 là cảnh này bỏ."""
    (robot, eyes, scene), kind = _stage(), kind_of(number)
    changes = scene.dress(number)
    eyes.dress(number)
    robot.reset()
    recorder = Recorder(robot, eyes, 0 if kind == "đặt lệch" else push, number)  # gắp trên cao thì đẩy lệch là quệt đổ chồng khối
    arm = Arm(recorder, add=add_blocks)
    recorder.height = lambda angles: arm.fk(angles)[0][2]
    try:
        recorder_push, recorder.push = recorder.push, 0
        cause(arm, number, kind)
        recorder.push = recorder_push
        layout = np.array([(*lying(robot.data, name)[0][:2], lying(robot.data, name)[1]) for name in BLOCKS])
        scene.litter()
        mujoco.mj_forward(robot.model, robot.data)
        begin, order = robot.data.qpos.copy(), arm._goal.copy()
        recorder.start()
        fix(arm, kind)
        recorder.wait(1)
    except (Spoiled, ValueError):  # ValueError gồm cả Refused và chỗ tay không với tới
        return 0
    state, action, pictures = recorder.stop()
    if not stacked(robot.data) or measure(robot.data)[0] > 5:
        return 0
    save(Path(folder) / f"{number:05}.npz", state, action, pictures, layout, kind=kind, changes=changes, begin=begin, order=order)
    return len(state)


def replay(path):
    """Dựng lại đúng lúc vừa hỏng, gửi lại các lệnh đã ghi, xem có chồng được không."""
    robot, _, scene = _stage()
    demo = load(path)
    with np.load(path) as file:
        begin, last = file["begin"], file["order"]
    scene.dress(int(Path(path).stem))
    robot.reset()
    robot.send_action(dict(zip(KEYS, last.tolist())))
    robot.data.qpos[:] = begin
    mujoco.mj_forward(robot.model, robot.data)
    for order in demo.action:
        follow(robot, last, order)
        last = order
    return stacked(robot.data)


def count_kinds(folder):
    kinds = Counter()
    for path in demo_files(folder):
        with np.load(path) as file:
            kinds[str(file["kind"])] += 1
    return kinds


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Ghi bài sự cố trong mô phỏng để dạy ACT cách tự sửa")
    options.add_argument("--many", type=int, metavar="N", help="ghi cho đủ N bài")
    options.add_argument("--check", type=int, metavar="N", help="phát lại N bài rải đều trong thư mục")
    options.add_argument("--folder", type=Path, default=FOLDER)
    options.add_argument("--workers", type=int, default=WORKERS, help=f"số bài ghi cùng lúc (mặc định {WORKERS})")
    chosen = options.parse_args()
    if chosen.many:
        record_many(chosen.many, chosen.folder, chosen.workers, PUSH, first=FIRST, one=_record_one, trouble=SHARES)
        print("Mỗi kiểu:", ", ".join(f"{kind} {count}" for kind, count in count_kinds(chosen.folder).items()))
    if chosen.check:
        files = demo_files(chosen.folder)
        picked = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, chosen.check).astype(int))] if files else []
        failed = [f"{path.stem} ({kind_of(int(path.stem))})" for path in picked if not replay(path)]
        print(f"Phát lại chồng được {len(picked) - len(failed)}/{len(picked)} bài.", *(["Hỏng:", *failed] if failed else []))
    if not chosen.many and not chosen.check:
        options.print_help()
