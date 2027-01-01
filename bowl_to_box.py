"""Tay xanh lấy khối đỏ trong thau bỏ vào hộp cam, trên góc bàn dựng theo ảnh.

Mở cửa sổ 3D:        .venv\\Scripts\\python bowl_to_box.py
Robot bản 5 V:       .venv\\Scripts\\python bowl_to_box.py --volts 5
Máy tính trễ 200 ms: .venv\\Scripts\\python bowl_to_box.py --delay 200
Ghi video:           .venv\\Scripts\\python bowl_to_box.py --video thau_sang_hop.mp4      (cần ffmpeg)
"""
import numpy as np

from arm import REST, Arm
from bench import (BOWL, BOWL_FLOOR, BOWL_RIM, BOX, BOX_FLOOR, BOX_SIZE, CUBE_SIZE, VIEW, add_bench, add_obstacles,
                   look, place)
from sim import SO101Sim
from view import options, video, window

GRASP = 24  # đầu kẹp cao hơn đáy khối chừng này: chỉ kẹp phần trên, chừa phần dưới để thò vào hộp
JAW_GAP = 19.4 - CUBE_SIZE / 2  # kẹp lại thì khối bị đẩy sát vào hàm cố định, lệch khỏi đầu kẹp chừng này
TIP = -22.4, 0, -6.6  # mũi hàm cố định, tính từ đầu kẹp theo ba trục của kẹp
OPEN = 30  # độ mở kẹp khi thò vào thau và khi thả, %
SKEW = 25  # khối nằm xoay lệch so với kẹp trong khoảng này thì hai hàm khép lại sẽ nắn nó thẳng
ASIDE = 2.5  # nhắm khối lệch về phía hàm di động chừng này để góc khối nằm xoay không vướng dưới mũi hàm cố định
TWIST = 25  # chỉ xoay kẹp lệch hướng cánh tay tối đa chừng này độ: camera vẫn ở phía trên và khối không nghiêng quá
CARRY = BOWL_RIM + GRASP + 7  # độ cao đầu kẹp để đáy khối qua khỏi miệng thau
OVER_BOX = BOX_SIZE + GRASP + 10
INTO_BOX = BOX_SIZE + 15  # mũi kẹp thấp hơn đầu kẹp 8 mm và tay có thể xệ 3 mm, vẫn chưa chạm miệng hộp
PRESS = BOX_FLOOR + CUBE_SIZE + 6 - 3  # mũi hàm cố định vừa chạm đỉnh khối đã nằm dưới đáy, rồi ấn thêm 3 mm


def aim(arm, spot, heights, held=(0, 0, 0), tilts=range(50)):
    """Các cách đưa kẹp tới `spot` (x, y, góc xoay của mặt khối hoặc hộp) ở mọi độ cao `heights` mà không quệt gì.

    Trả về {độ ngả: (x, y, yaw)}: camera ở phía trên, hai hàm song song với mặt khối. Góc xoay để None thì khỏi cần
    song song. `held` là điểm cần nằm đúng `spot`, tính từ đầu kẹp theo ba trục của kẹp. `tilts` là các độ ngả cần thử.
    """
    x, y, face = spot
    straight = np.degrees(np.arctan2(y, x - 39))  # hướng từ đế tới đó
    # Khối vuông có bốn mặt: chọn mặt nào ít phải xoay kẹp nhất.
    twist = 0 if face is None else (face - straight + 45) % 90 - 45
    opening = straight - 90 + twist
    ways = {}
    if abs(twist) > TWIST:
        return ways
    for tilt in tilts:
        point, plane = (x, y), straight
        try:
            for _ in range(5):  # hướng cánh tay và chỗ đặt đầu kẹp phụ thuộc lẫn nhau, lặp vài vòng thì khớp
                yaw = plane - 90 + (opening - plane + 90) / np.cos(np.radians(tilt))
                angles = arm.ik((*point, heights[0]), yaw, tilt)
                plane, point = -angles[0], (x, y) - (arm.axes(angles) @ held)[:2]
            for height in heights:
                arm.ik((*point, height), yaw, tilt)
        except ValueError:
            continue
        ways[tilt] = (*point, yaw)
    return ways


def take_out(arm, cube, bowl, box, align=None):
    """Gắp khối ở `cube` trong thau `bowl`, bỏ vào hộp `box` rồi ấn xuống hết đáy. Mỗi chỗ gồm x, y (mm) và góc xoay (độ).

    Tay bắt đầu ở tư thế thu gọn REST, xong việc thì thu về lại đó.
    `align(arm)` được gọi khi khối đã ở ngay trên miệng hộp, để dịch tay cho thẳng trước khi hạ. Robot thật hay lệch vài mm.
    """
    place(arm.world, "bowl", *bowl)
    place(arm.world, "box", *box)
    arm.grip(OPEN)

    # Tính xong cả đường đi rồi mới cho tay chạy.
    grasp = BOWL_FLOOR + GRASP
    x, y, face = cube
    for skew in sorted(range(-SKEW, SKEW + 1, 5), key=abs):
        ways = aim(arm, (x, y, face + skew), np.linspace(grasp, CARRY, 10), [ASIDE, 0, 0])
        if ways:
            break
    else:
        raise ValueError("Không thò kẹp vào lấy khối được: đặt khối gần giữa thau hơn, xoay một mặt về phía robot")
    tilt = list(ways)[len(ways) // 2]  # ở giữa thì cả camera lẫn thân kẹp đều cách miệng thau xa nhất
    x, y, yaw = ways[tilt]
    # Phần dưới của khối phải vào đúng giữa miệng hộp, kể cả khi tới đó kẹp ngả khác đi.
    held = arm.axes(arm.ik((x, y, grasp), yaw, tilt)).T @ [0, 0, 5 - GRASP] - [JAW_GAP, 0, 0]
    ways = aim(arm, box, (INTO_BOX, OVER_BOX), held)
    presses = aim(arm, (*box[:2], None), (PRESS, OVER_BOX), TIP)
    if not ways or not presses:
        raise ValueError("Không bỏ vào hộp cam được: đặt hộp gần robot hơn, xoay một mặt về phía robot")
    box_tilt = min(ways, key=lambda other: abs(other - tilt))  # ngả gần giống lúc gắp thì khối ít nghiêng nhất
    box_x, box_y, box_yaw = ways[box_tilt]
    press_tilt = min(presses, key=lambda other: abs(other - box_tilt))
    press_x, press_y, press_yaw = presses[press_tilt]
    lifted = arm.ik((x, y, CARRY), yaw, tilt)
    over_box = arm.ik((box_x, box_y, OVER_BOX), box_yaw, box_tilt)
    arm.ik((press_x, press_y, OVER_BOX), press_yaw, press_tilt)

    arm.move_j((arm.angles[0], *lifted[1:]))  # tay đang thu gọn, thấp hơn miệng thau: dựng lên trước rồi mới quay đế
    arm.move_j(lifted)
    arm.move_l((x, y, grasp))
    arm.grip(0)
    arm.move_l((x, y, CARRY))
    arm.move_j((over_box[0], *lifted[1:]))  # quay đế trước, lúc khối còn cao hơn miệng thau
    arm.move_j(over_box)
    if align:
        align(arm)
        # Dịch bao nhiêu thì các chỗ còn lại quanh hộp cũng dịch theo bấy nhiêu.
        x, y, _ = arm.fk(arm.goal)[0]
        press_x, press_y, box_x, box_y = press_x + x - box_x, press_y + y - box_y, x, y
    arm.move_l((box_x, box_y, INTO_BOX), speed=60)
    arm.grip(OPEN)
    arm.move_l((box_x, box_y, OVER_BOX))
    # Hốc vừa khít nên khối có thể mắc ở miệng: khép kẹp rồi lấy mũi hàm cố định ấn nhẹ lên giữa đỉnh khối.
    arm.grip(0)
    arm.move_j(arm.ik((press_x, press_y, OVER_BOX), press_yaw, press_tilt))
    for _ in range(2):  # ấn một lần có khi khối còn nghiêng
        arm.move_l((press_x, press_y, PRESS), speed=60)
        arm.move_l((press_x, press_y, OVER_BOX))
    arm.move_j(REST)


def in_box(data):
    """Khối đỏ đã nằm phẳng dưới đáy hốc của hộp cam chưa."""
    cube, box = data.body("cube"), data.body("box")
    away = box.xmat.reshape(3, 3).T @ (cube.xpos - box.xpos) * 1000 - [0, 0, BOX_FLOOR + CUBE_SIZE / 2]
    return abs(away).max() < 1


def lay_out(data, rng):
    """Bày lại thau và hộp như trong ảnh, còn khối thì bỏ vào thau ở chỗ ngẫu nhiên, xoay kiểu nào cũng được."""
    place(data, "bowl", *BOWL)
    place(data, "box", *BOX)
    around, away = rng.uniform(0, 2 * np.pi), 14 * np.sqrt(rng.random())
    place(data, "cube", BOWL[0] + away * np.cos(around), BOWL[1] + away * np.sin(around), rng.uniform(-45, 45))


def play(arm, times, seed=None):
    """Lần đầu mọi thứ nằm đúng như trong ảnh, các lần sau khối nằm chỗ khác. `times` là None thì chạy mãi."""
    robot, rng, turn = arm.robot, np.random.default_rng(seed), 1
    while times is None or turn <= times:
        robot.wait(1)
        try:
            take_out(arm, **look(robot.data))
            print(f"Lần {turn}: khối đỏ", "đã nằm gọn trong hộp cam" if in_box(robot.data) else "KHÔNG lọt vào hộp cam")
            turn += 1
            robot.wait(1)
        except ValueError as problem:
            print(f"Bày lại. {problem}")
        lay_out(robot.data, rng)


if __name__ == "__main__":
    chosen = options("SO-101 lấy khối đỏ trong thau bỏ vào hộp cam, trong MuJoCo.")
    robot = SO101Sim(volts=chosen.volts, delay_ms=chosen.delay, add=add_bench, light=not chosen.video)
    robot.connect()
    with video(robot, chosen.video, "overview", inset="wrist_cam") if chosen.video else window(robot, VIEW):
        play(Arm(robot, add=add_obstacles), chosen.times or (3 if chosen.video else None))
