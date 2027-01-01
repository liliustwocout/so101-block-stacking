"""Tay xanh gắp khối vàng đặt lên khối đỏ, trên góc bàn dựng theo ảnh.

Mở cửa sổ 3D:        .venv\\Scripts\\python stack.py
Chạy 500 cảnh:       .venv\\Scripts\\python stack.py --many 500      (không hình, kết quả ghi vào chong_khoi_500_canh.csv)
Xem riêng cảnh 37:   .venv\\Scripts\\python stack.py --scene 37 --times 1
Robot tự nhìn:       .venv\\Scripts\\python stack.py --eyes          (không cho biết hai khối ở đâu, ghép được với các lệnh trên)
Ghi video:           .venv\\Scripts\\python stack.py --video chong_khoi.mp4      (cần ffmpeg)
"""
import csv
import functools
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from arm import REST, Arm
from bench import CUBE_SIZE, RED_BLOCK, VIEW, YELLOW_BLOCK, add_blocks, add_blocks_bench, look, place
from bowl_to_box import ASIDE, JAW_GAP, OPEN, SKEW, TWIST
from eyes import COLORS, SimCamera, Unseen, find_blocks
from sim import SO101Sim
from view import options, video, window

BLOCKS = "yellow", "red"
GRASP = CUBE_SIZE / 2  # độ cao đầu kẹp khi gắp: ngang giữa khối
NAMES = "vàng", "đỏ"  # màu khối gắp lên, màu khối nằm dưới
HOVER = 75  # độ cao đầu kẹp khi đi ngang: đáy khối vàng cao hơn đỉnh khối đỏ 3 cm
PUT = CUBE_SIZE + GRASP + 2  # thả khi khối vàng còn cách khối đỏ 2 mm, tay xệ một chút cũng không đè mạnh
TILTS = range(0, 50, 5)  # các độ ngả kẹp cần thử
MAX_TWIST = 60  # độ xoay cổ tay tối đa so với hướng cánh tay khi bật xoay thẳng hàng (phủ đủ 4 mặt khối vuông ±45°)
AWAY = -1000, 0  # chỗ cất khối trong bản đồ của tay khi không cần né nó nữa
AREA = (140, 290), (-50, 50)  # bày khối cách trục xoay đế bao xa (mm), về hướng nào (độ)
APART = 50  # tâm hai khối cách nhau ít nhất chừng này, mm
ROOM = 65  # đặt khối gỡ ra cách khối kia ít nhất chừng này, mm, để lát nữa kẹp còn chỗ thò xuống
CLEAR = 60  # khối cách đầu kẹp lúc tay thu gọn ít nhất chừng này, mm
WORKERS = max(1, min(6, os.cpu_count() // 2))  # số cảnh chạy cùng lúc, chừa máy cho việc khác


class Refused(ValueError):
    """Tính trước đã thấy không làm được, tay chưa đi đâu cả."""


def stack(arm, yellow, red, align=True, colors=NAMES):
    """Gắp khối ở `yellow` đặt lên khối ở `red`. Mỗi chỗ gồm x, y (mm) và góc xoay (độ).

    Tay bắt đầu ở tư thế thu gọn REST, xong việc thì thu về lại đó. Không làm được thì báo Refused trước khi tay đi.
    `align=True`: xoay cổ tay để hai mặt khối vàng thẳng hàng với khối đỏ (tối đa ±MAX_TWIST độ).
    Hai khối to bằng nhau nên đưa chỗ ngược lại là đặt đỏ lên vàng được; `colors` là màu khối gắp, màu khối nằm dưới, để báo lỗi cho đúng.
    """
    _carry_out(arm, *plan(arm, yellow, red, align=align, colors=colors))


def unstack(arm, red, eye=None, color=NAMES[1]):
    """Khối đỏ đang nằm trên khối vàng, ở `red` (x, y, góc xoay): nhấc nó đặt xuống chỗ trống trên bàn rồi thu tay về.

    Tự chọn chỗ đặt sao cho sau đó chồng vàng lên đỏ được. Có `eye` (chỗ đứng của camera, mm) thì chọn chỗ camera nhìn thấy.
    Không có chỗ nào thì báo Refused trước khi tay đi. Khối vàng nằm trên thì cũng gỡ y như vậy, chỉ cần nói `color`.
    """
    _carry_out(arm, *plan_unstack(arm, red, eye, color), low=CUBE_SIZE + GRASP)


def _carry_out(arm, go, pick, carry, put, home, low=GRASP):
    """Đi hết một đường đã tính: tới, hạ đầu kẹp xuống độ cao `low`, gắp, mang đi, thả, về."""
    for angles in go:
        arm.move_j(angles)
    arm.move_l((*pick, low))
    arm.grip(0)
    arm.move_l((*pick, HOVER))
    for angles in carry:
        arm.move_j(angles)
    arm.move_l(put, speed=60)
    arm.grip(OPEN)
    arm.move_l((*put[:2], HOVER))
    for angles in home:
        arm.move_j(angles)
    arm.grip(0)


def plan(arm, yellow, red, align=True, colors=NAMES):
    """Tính cả đường đi cho stack(): tay mới mở kẹp chứ chưa đi đâu. Không làm được thì báo Refused.

    Trả về đường tới khối vàng, chỗ gắp (x, y), đường mang sang khối đỏ, chỗ thả (x, y, z), đường về.
    """
    held, under = (f"khối {color}" for color in colors)
    max_twist = MAX_TWIST if align else TWIST
    arm.grip(OPEN)
    world = arm.world
    place(world, "red", *red)
    place(world, "yellow", *AWAY)
    picks = _reach_faces(arm, yellow, (GRASP, HOVER), [ASIDE, 0, 0], held, max_twist)
    best = _match(arm, picks, red, CUBE_SIZE, max_twist, align)
    if best is None:
        rx, ry, rface = red
        puts_any = any(_aim_faces(arm, (rx, ry, rface + skew), (PUT, HOVER), [-JAW_GAP, 0, 0], TILTS, max_twist)
                       for skew in sorted(range(-SKEW, SKEW + 1, 5), key=abs))
        if not puts_any:
            raise Refused(f"Không đưa kẹp tới {under} được: đặt nó gần robot hơn, đừng sát khối kia")
        raise Refused(f"Không có độ ngả nào vừa gắp được {held} vừa đặt được lên {under}: đặt hai khối gần nhau hơn")
    tilt, (x, y, yaw), (put_x, put_y, put_yaw), put_z = best
    over_yellow = arm.ik((x, y, HOVER), yaw, tilt)
    over_red = arm.ik((put_x, put_y, HOVER), put_yaw, tilt)
    carry = _route(arm, over_yellow, over_red, lowest=CUBE_SIZE + GRASP + 10)
    place(world, "yellow", *yellow)
    go = _route(arm, arm.goal, over_yellow)
    place(world, "yellow", *red)
    world.joint("yellow").qpos[2] = CUBE_SIZE / 1000
    home = _route(arm, over_red, REST)
    place(world, "yellow", *AWAY)
    return go, (x, y), carry, (put_x, put_y, put_z), home


def plan_unstack(arm, red, eye=None, color=NAMES[1]):
    """Tính cả đường đi cho unstack(), trả về như plan(). Khối vàng coi như nằm ngay dưới khối đỏ."""
    arm.grip(OPEN)
    world = arm.world
    place(world, "yellow", *red)
    place(world, "red", *AWAY)
    picks = _reach_faces(arm, red, (CUBE_SIZE + GRASP, HOVER), [ASIDE, 0, 0], f"khối {color}")
    for spot in _free_spots(arm, red, eye):
        try:
            plan(arm, red, spot)  # đặt đỏ xuống đó rồi thì có gắp được vàng đặt lên không
            place(world, "yellow", *red)
            place(world, "red", *AWAY)
            if not (best := _match(arm, picks, spot, 0, MAX_TWIST, True, low=CUBE_SIZE + GRASP)):
                continue
            tilt, (x, y, yaw), (put_x, put_y, put_yaw), put_z = best
            over_stack = arm.ik((x, y, HOVER), yaw, tilt)
            over_spot = arm.ik((put_x, put_y, HOVER), put_yaw, tilt)
            carry = _route(arm, over_stack, over_spot, lowest=CUBE_SIZE + GRASP + 10)
            place(world, "red", *red)
            world.joint("red").qpos[2] = CUBE_SIZE / 1000
            go = _route(arm, arm.goal, over_stack)
            place(world, "red", *spot)
            home = _route(arm, over_spot, REST)
        except ValueError:  # gồm cả Refused
            continue
        place(world, "red", *AWAY)
        return go, (x, y), carry, (put_x, put_y, put_z), home
    raise Refused(f"Không có chỗ trống nào để đặt khối {color} xuống: dời hai khối ra giữa bàn")


def _free_spots(arm, stack_at, eye):
    """Các chỗ (x, y, góc xoay) trên bàn đặt được một khối, gần chồng khối nhất trước. Góc xoay thuận theo hướng cánh tay."""
    rest, world, spots = arm.fk(REST)[0][:2], arm.world, []
    for reach in range(AREA[0][0] + 20, AREA[0][1] - 10, 20):
        for way in range(AREA[1][0] + 5, AREA[1][1], 10):
            x, y = 39 + reach * np.cos(np.radians(way)), reach * np.sin(np.radians(way))
            if np.hypot(x - rest[0], y - rest[1]) > CLEAR and np.hypot(x - stack_at[0], y - stack_at[1]) > ROOM:
                spots.append((float(x), float(y), float(way)))
    for spot in sorted(spots, key=lambda spot: np.hypot(spot[0] - stack_at[0], spot[1] - stack_at[1])):
        if eye is not None:
            place(world, "yellow", *stack_at)
            place(world, "red", *spot)
            arm.fk(REST)  # bẻ bản đồ về tư thế nghỉ, là lúc camera sẽ chụp
            if not _all_seen(arm._model, world, np.array(eye) / 1000, "red"):
                continue
        yield spot


def _match(arm, picks, target, base, max_twist, align, low=GRASP):
    """Chọn cách gắp trong `picks` và cách đặt khối xuống `target`, mặt đỡ cao `base` mm, sao cho hai cách cùng độ ngả.

    `low` là độ cao đầu kẹp lúc gắp. Trả về (độ ngả, chỗ gắp, chỗ thả, độ cao thả), không có cách nào thì None.
    """
    rx, ry, rface = target
    lay = base + GRASP + 2  # thả khi khối còn cách mặt đỡ 2 mm
    for skew in sorted(range(-SKEW, SKEW + 1, 5), key=abs):
        for tilt in sorted(picks):
            candidates = []
            for px, py, pyaw, proll, ptwist in picks[tilt]:
                if align and tilt > 0:
                    r_pick = arm.axes(arm.ik((px, py, low), pyaw, tilt))
                    held = r_pick.T @ [0, 0, -GRASP] - [JAW_GAP, 0, 0]
                else:
                    held = [-JAW_GAP, 0, 0]
                puts = _aim_faces(arm, (rx, ry, rface + skew), (lay, HOVER), held, (tilt,), max_twist)
                for qx, qy, qyaw, qroll, qtwist in puts.get(tilt, ()):
                    if align and tilt > 0:
                        r_put = arm.axes(arm.ik((qx, qy, lay), qyaw, tilt))
                        put_z = float(np.clip(base + 2 - (r_put @ held)[2], lay - 2, lay + 6))
                        try:
                            arm.ik((qx, qy, put_z), qyaw, tilt)
                        except ValueError:
                            continue
                    else:
                        put_z = lay
                    score = (0.0 if tilt == 0 else abs(qroll - proll), ptwist + qtwist)
                    candidates.append((score, (px, py, pyaw), (qx, qy, qyaw), put_z))
            if candidates:
                candidates.sort(key=lambda item: item[0])
                return tilt, *candidates[0][1:]
    return None


def _aim_faces(arm, spot, heights, held=(0, 0, 0), tilts=TILTS, max_twist=MAX_TWIST):
    """Như aim(), nhưng thử cả 4 mặt khối trong giới hạn `max_twist` và chiếu ngang chính xác khi kẹp ngả."""
    x, y, face = spot
    straight = np.degrees(np.arctan2(y, x - 39))
    if face is None:
        twists = [0.0]
    else:
        base = ((face - straight + 45) % 90) - 45
        twists = sorted([t for t in (base, base + 90, base - 90) if abs(t) <= max_twist + 1e-6], key=abs)
    ways = {}
    for tilt in tilts:
        options = []
        for twist in twists:
            opening = straight - 90 + twist
            point, plane = (x, y), straight
            try:
                for _ in range(5):
                    rel = np.radians(opening - plane + 90)
                    yaw = plane - 90 + np.degrees(np.arctan2(np.sin(rel), np.cos(rel) * np.cos(np.radians(tilt))))
                    angles = arm.ik((*point, heights[0]), yaw, tilt)
                    plane, point = -angles[0], (x, y) - (arm.axes(angles) @ held)[:2]
                for height in heights:
                    arm.ik((*point, height), yaw, tilt)
            except ValueError:
                continue
            options.append((*point, yaw, float(angles[4]), abs(twist)))
        if options:
            ways[tilt] = options
    return ways


def _reach_faces(arm, block, heights, held, name, max_twist=MAX_TWIST):
    """Thử đặt kẹp song song với mặt khối; nếu không tới thì cho lệch dần theo SKEW."""
    x, y, face = block
    for skew in sorted(range(-SKEW, SKEW + 1, 5), key=abs):
        if ways := _aim_faces(arm, (x, y, face + skew), heights, held, TILTS, max_twist):
            return ways
    raise Refused(f"Không đưa kẹp tới {name} được: đặt nó gần robot hơn, đừng sát khối kia")


def _route(arm, start, end, lowest=0):
    """Các tư thế lần lượt đi qua để quay khớp từ `start` tới `end` mà không quệt gì, đầu kẹp không thấp hơn `lowest` mm.

    Quay thẳng một mạch mà vướng thì quay đế sau cùng, hoặc quay đế trước.
    """
    for stops in ([end], [(start[0], *end[1:]), end], [(end[0], *start[1:]), end]):
        path = np.vstack([np.linspace(a, b, int(abs(np.subtract(b, a)).max()) + 2) for a, b in itertools.pairwise([start, *stops])])
        if not any(arm.clash(angles) or arm.fk(angles)[0][2] < lowest for angles in path):
            return stops
    raise Refused("Đường đi bị vướng: đặt hai khối xa đầu kẹp hơn")


def measure(data):
    """Khối vàng so với chỗ ngay ngắn trên khối đỏ: lệch ngang (mm), cao hơn (mm), nghiêng (độ).

    Khối nằm bằng mặt nào cũng như nhau: sáu mặt giống hệt, nhìn không phân biệt được.
    """
    (yellow, _, tilt), (red, _, _) = lying(data, "yellow"), lying(data, "red")
    away = yellow - red
    return np.hypot(*away[:2]), away[2] - sum(data.model.geom_size[data.model.body(name).geomadr[0]][2] for name in BLOCKS) * 1000, tilt


def lying(data, name):
    """Khối `name` đang nằm ra sao: tâm khối (mm), góc xoay trong [-45, 45), và nghiêng bao nhiêu độ so với nằm phẳng bằng mặt gần nhất."""
    body = data.body(name)
    turn, geom = body.xmat.reshape(3, 3), data.model.body(name).geomadr[0]
    center = (body.xpos + turn @ data.model.geom_pos[geom]) * 1000
    up = np.argmax(abs(turn[2]))
    side = turn[:, (up + 1) % 3]
    return center, float((np.degrees(np.arctan2(side[1], side[0])) + 45) % 90 - 45), float(np.degrees(np.arccos(min(1, abs(turn[2, up])))))


def yaw_error(data):
    """Góc xoay lệch (độ, trong [-45, 45)) giữa khối vàng và khối đỏ quanh trục đứng của khối đỏ."""
    return (lying(data, "yellow")[1] - lying(data, "red")[1] + 45) % 90 - 45


def stacked(data):
    """Khối vàng đã nằm phẳng trên khối đỏ chưa. Lệch quá 10 mm thì chưa đổ cũng coi là hỏng."""
    aside, above, tilt = measure(data)
    return bool(aside < 10 and abs(above) < 1 and tilt < 2)


def lay_out(arm, number, tries=0):
    """Bày cảnh số `number`: cảnh 1 y như trong ảnh, các cảnh sau mỗi cảnh một kiểu. Cùng một số thì lần nào bày cũng y hệt.

    Tay không với tới thì tăng `tries` để bày cảnh đó kiểu khác.
    """
    robot, rng = arm.robot, np.random.default_rng([number, tries])
    rest = arm.fk(REST)[0][:2]
    layout = dict(zip(BLOCKS, (YELLOW_BLOCK, RED_BLOCK)))
    ready = number == 1 and tries == 0
    while not ready:
        (near, far), sector = AREA
        reach, way = np.sqrt(rng.uniform(near**2, far**2, 2)), np.radians(rng.uniform(*sector, 2))
        spots = np.column_stack([39 + reach * np.cos(way), reach * np.sin(way)])
        layout = {name: (*spot.tolist(), rng.uniform(-45, 45)) for name, spot in zip(BLOCKS, spots)}
        ready = np.linalg.norm(spots[0] - spots[1]) > APART and np.linalg.norm(spots - rest, axis=1).min() > CLEAR
        if ready:
            _put_down(robot, layout)
            ready = _in_sight(robot)
    _put_down(robot, layout)
    return layout


def _put_down(robot, layout):
    for name, where in layout.items():
        place(robot.data, name, *where)
    mujoco.mj_forward(robot.model, robot.data)


def _in_sight(robot):
    """Camera toàn cảnh thấy trọn mặt trên của cả hai khối, không bị tay che. Robot thật tìm khối bằng camera này."""
    return all(_all_seen(robot.model, robot.data, robot.data.camera("overview").xpos, name) for name in BLOCKS)


def _all_seen(model, data, eye, name):
    """Từ `eye` (mét) nhìn thấy đủ bốn góc mặt trên của khối `name`."""
    block, hit = data.body(name), np.zeros(1, np.int32)
    for corner in itertools.product((-0.4, 0.4), (-0.4, 0.4), (1,)):
        point = block.xpos + block.xmat.reshape(3, 3) @ corner * CUBE_SIZE / 1000
        mujoco.mj_ray(model, data, eye, point - eye, None, 1, -1, hit)
        if model.geom_bodyid[hit[0]] != block.id:
            return False
    return True


def perform(arm, number, eyes=None):
    """Bày cảnh số `number` rồi chồng khối. Có camera `eyes` thì robot phải tự nhìn xem hai khối ở đâu, không thì được cho biết sẵn.

    Trả về cách bày, số lần phải bày lại vì tay không với tới, và chỗ hai khối theo robot nghĩ.
    Robot tự nhìn mà không thấy khối thì báo Unseen, nhìn sai tới mức tưởng không với tới thì báo Refused.
    """
    for tries in itertools.count():
        layout = lay_out(arm, number, tries)
        arm.robot.wait(0.5)
        blocks = look(arm.robot.data, BLOCKS)
        picture = eyes and eyes.read(np.random.default_rng([number, 1]))  # mỗi cảnh một kiểu đèn, một kiểu nhiễu
        try:
            plan(arm, **blocks)
        except Refused:
            continue
        if eyes:
            blocks = find_blocks(picture, eyes.view)
        stack(arm, **blocks)
        arm.robot.wait(1)
        return layout, tries, blocks


def play(arm, first=1, times=None, eyes=None):
    """Lần lượt các cảnh từ số `first`. `times` là None thì chạy mãi. Có `eyes` thì robot tự nhìn."""
    for number in itertools.islice(itertools.count(first), times):
        try:
            _, _, blocks = perform(arm, number, eyes)
        except (Unseen, Refused) as reason:
            print(f"Cảnh {number}: robot đứng yên. {reason}")
            continue
        if eyes:
            print(f"Cảnh {number}: robot thấy", ", ".join(f"{COLORS[name][0]} ở ({x:.0f}, {y:.0f})" for name, (x, y, _) in blocks.items()))
        aside, _, _ = measure(arm.robot.data)
        print(f"Cảnh {number}: khối vàng", f"đã nằm trên khối đỏ, lệch {aside:.1f} mm, xoay lệch {abs(yaw_error(arm.robot.data)):.1f}°" if stacked(arm.robot.data) else "KHÔNG nằm trên khối đỏ")


def run_many(count, path, volts=12, delay=0, workers=WORKERS, eyes=False):
    """Chạy các cảnh từ 1 tới `count`, nhiều cảnh cùng lúc, không hình. Kết quả từng cảnh ghi vào `path`, mở bằng Excel được.

    `eyes` là robot tự tìm hai khối bằng camera toàn cảnh.
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # không thì mỗi tiến trình con giành bộ nhớ cho đủ 16 luồng, máy hết bộ nhớ
    rows = []
    with ProcessPoolExecutor(workers) as pool, open(path, "w", newline="", encoding="utf-8-sig") as file:
        for row in pool.map(functools.partial(_run_one, volts, delay, eyes), range(1, count + 1)):
            if not rows:
                writer = csv.DictWriter(file, row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 50 == 0:
                print(f"Xong {len(rows)}/{count} cảnh", flush=True)
    good = [row for row in rows if row["kết quả"] == "đạt"]
    print(f"Khối vàng nằm trên khối đỏ ở {len(good)}/{count} cảnh. Kết quả từng cảnh: {path}")
    if good:
        aside = [row["lệch ngang (mm)"] for row in good]
        print(f"Lệch khỏi giữa khối đỏ: thường {np.median(aside):.1f} mm, nhiều nhất {max(aside):.1f} mm")
    if missed := [row[key] for row in rows for key in row if key.startswith("nhìn lệch") and row[key] != ""]:
        print(f"Robot nhìn lệch: thường {np.median(missed):.1f} mm, nhiều nhất {max(missed):.1f} mm")
    if len(good) < count:
        print("Cảnh hỏng:", ", ".join(f"{row['cảnh']} ({row['kết quả']})" for row in rows if row not in good))


@functools.cache
def _robot(volts, delay, eyes):
    """Mỗi tiến trình chỉ dựng robot một lần. Robot tự nhìn thì có thêm camera, và cảnh có bóng đổ như thật."""
    robot = SO101Sim(volts=volts, delay_ms=delay, add=add_blocks_bench, light=not eyes)
    robot.connect()
    return robot, SimCamera(robot) if eyes else None


def _run_one(volts, delay, eyes, number):
    """Một cảnh, robot như vừa bật lên nên không dính gì tới cảnh chạy trước đó."""
    (robot, camera), row = _robot(volts, delay, eyes), {"cảnh": number}
    robot.reset()
    try:
        layout, tries, blocks = perform(Arm(robot, add=add_blocks), number, camera)
        row["kết quả"] = "đạt" if stacked(robot.data) else "hỏng"
    except (Unseen, Refused) as reason:  # robot đứng yên nên hai khối vẫn ở chỗ cũ
        layout, tries, blocks, row["kết quả"] = look(robot.data, BLOCKS), "", {}, str(reason)
    aside, _, tilt = measure(robot.data)
    red = look(robot.data, BLOCKS)["red"]
    row["lệch ngang (mm)"], row["nghiêng (độ)"] = round(aside, 2), round(tilt, 2)
    row["khối đỏ xê dịch (mm)"] = round(np.hypot(*np.subtract(red, layout["red"])[:2]), 2)
    for key, name in zip(BLOCKS, ("vàng", "đỏ")):
        if eyes:
            row[f"nhìn lệch khối {name} (mm)"] = round(np.hypot(*np.subtract(blocks[key], layout[key])[:2]), 2) if blocks else ""
        row.update({f"{name} {what}": round(value, 1) for what, value in zip(("x (mm)", "y (mm)", "xoay (độ)"), layout[key])})
    row["số lần bày lại"], row["thời gian (giây)"] = tries, round(robot.data.time, 1)
    return row


if __name__ == "__main__":
    chosen = options("SO-101 gắp khối vàng đặt lên khối đỏ, trong MuJoCo.",
                     many=dict(type=int, metavar="N", help="chạy N cảnh không hình, thật nhanh, ghi kết quả ra file CSV"),
                     scene=dict(type=int, default=1, metavar="SỐ", help="bắt đầu từ cảnh số mấy (mặc định 1, là cảnh trong ảnh)"),
                     eyes=dict(action="store_true", help="không cho robot biết hai khối ở đâu, nó phải tự tìm bằng camera toàn cảnh"))
    if chosen.many:
        path = f"chong_khoi_{chosen.many}_canh{'_tu_nhin' if chosen.eyes else ''}.csv"
        run_many(chosen.many, path, chosen.volts, chosen.delay, eyes=chosen.eyes)
    else:
        robot = SO101Sim(volts=chosen.volts, delay_ms=chosen.delay, add=add_blocks_bench, light=not chosen.video)
        robot.connect()
        with video(robot, chosen.video, "overview", inset="wrist_cam") if chosen.video else window(robot, VIEW):
            play(Arm(robot, add=add_blocks), chosen.scene, chosen.times or (3 if chosen.video else None), SimCamera(robot) if chosen.eyes else None)
