"""Điều khiển SO-101 theo vị trí đầu kẹp.

Dùng chung cho robot mô phỏng (sim.SO101Sim) và robot thật nối qua LeRobot (SO101Follower):
file này chỉ gọi get_observation() và send_action().

Vị trí tính bằng mm: x ra trước, y sang trái, z là độ cao so với mặt bàn. Trục xoay đế nằm ở x = 39, y = 0.
Góc tính bằng độ. Đầu kẹp là điểm giữa hai hàm, cao hơn mũi của hàm cố định 6,6 mm.
Hướng của kẹp gồm `yaw` (hai hàm mở về hướng nào) và `tilt` (0 là chúc thẳng xuống, dương là ngả ra xa đế).
"""
import time

import mujoco
import numpy as np

from sim import JOINTS, REST, load_scene  # REST: để chương trình khác chỉ cần from arm import REST, Arm

KEYS = [f"{joint}.pos" for joint in JOINTS]
JOINT_SPEED = 120  # độ/giây, không khớp nào được nhanh hơn khi đi đường thẳng
PEAK = 1.875  # đường đi mượt nhanh nhất ở giữa, gấp 1,875 lần tốc độ trung bình
CLEARANCE = 3  # mm, các phần của tay phải cách nhau và cách mặt bàn ít nhất chừng này
PARTS = {"world": "mặt bàn", "shoulder": "vai", "upper_arm": "cánh tay", "lower_arm": "cẳng tay", "wrist": "cổ tay",
         "gripper": "kẹp", "camera_mount": "giá camera", "moving_jaw_so101_v1": "hàm di động", "bowl": "thau", "box": "hộp cam"}


def smooth(steps):
    """Quãng đường từ 0 tới 1, khởi hành và dừng lại êm."""
    t = np.arange(1, steps + 1) / steps
    return t**3 * (10 - 15 * t + 6 * t**2)


def real_time():
    """Hàm chờ theo đồng hồ thật, tự bù thời gian đã mất cho việc đọc và gửi lệnh."""
    last = -np.inf

    def wait(seconds):
        nonlocal last
        last = max(last, time.perf_counter() - seconds) + seconds
        time.sleep(max(0, last - time.perf_counter()))

    return wait


class Arm:
    def __init__(self, robot, hz=50, add=None, pace=1):
        """`robot` phải connect() rồi. `hz` là số lệnh gửi mỗi giây. `pace` nhân vào mọi tốc độ: 0.5 là chậm đi một nửa.

        `add` đặt thêm các vật cần né, viết giống ở SO101Sim. Chúng nằm trong `self.world`, bản đồ riêng của tay:
        ngoài kia vật xê dịch thì phải sửa chỗ của nó trong đó.
        """
        self.robot, self.hz, self.pace = robot, hz, pace
        self._wait = getattr(robot, "wait", None) or real_time()
        self._goal = self._read()
        self._opening = self._goal[5]
        self._measure_links(add)

    # Trạng thái

    @property
    def angles(self):
        """Góc năm khớp mà robot báo về."""
        return self._read()[:5]

    @property
    def goal(self):
        """Góc năm khớp đã ra lệnh lần cuối."""
        return self._goal[:5].copy()

    @property
    def opening(self):
        """Độ mở kẹp, 0–100 %."""
        return self._read()[5]

    def _read(self):
        observation = self.robot.get_observation()
        return np.array([observation[key] for key in KEYS])

    def resync(self, goal):
        """Robot vừa bị dừng hay bẻ tay đi chỗ khác: lấy `goal` (năm góc và độ mở kẹp) làm chỗ đang đứng."""
        self._goal = np.array(goal, float)
        self._opening = self._goal[5]

    def blocked(self, angles):
        """Vì sao không được quay tới `angles`: quá giới hạn khớp hoặc sẽ va. Được thì trả về None.

        Tay đang vướng sẵn thì vẫn cho đi, để còn gỡ ra.
        """
        here = self._goal[:5]
        low, high = self._limits
        if ((angles < np.minimum(low, here)) | (angles > np.maximum(high, here))).any():
            return "quá giới hạn của khớp"
        if (parts := self.clash(angles)) and not self.clash(here):
            return f"{parts[0]} sẽ va vào {parts[1]}"

    # Hình học: đổi qua lại giữa góc khớp và vị trí đầu kẹp

    def _measure_links(self, add):
        """Đo chiều dài các đoạn tay ngay trên mô hình 3D, ở tư thế mọi khớp bằng 0."""
        spec = load_scene()
        robot_and_table = {body.name for body in spec.bodies}
        if add:
            add(spec)
        for geom in spec.geoms:
            if geom.parent.name not in robot_and_table:
                geom.size = np.add(geom.size, CLEARANCE / 1000)  # vật cần né thì cho phồng ra
        self._model = spec.compile()
        self.world = mujoco.MjData(self._model)
        self._limits = np.degrees([self._model.joint(joint).range for joint in JOINTS[:5]]).T
        mujoco.mj_kinematics(self._model, self.world)
        pan, shoulder, elbow, wrist = (self.world.joint(joint).xanchor * 1000 for joint in JOINTS[:4])
        gripper = self.world.body("gripper")
        axes = gripper.xmat.reshape(3, 3)
        self._tip = axes.T @ (self.world.site("gripperframe").xpos - gripper.xpos) * 1000
        axis_end = gripper.xpos * 1000 + axes[:, 2] * self._tip[2]  # điểm ngang đầu kẹp trên trục xoay cổ tay
        side_view = [0, 2]  # nhìn từ bên hông tay chỉ còn hai chiều x và z
        self._base = pan[:2]
        self._shoulder = (shoulder - pan)[side_view] + [0, pan[2]]
        self._upper, self._fore = (elbow - shoulder)[side_view], (wrist - elbow)[side_view]
        self._hand = (axis_end - wrist)[side_view]
        self._sideways = axis_end[1] - pan[1]
        self._yaw_at_zero = np.degrees(np.arctan2(axes[1, 0], axes[2, 0]))

    def _pose(self, angles):
        """Bẻ mô hình 3D theo `angles`, kẹp mở như robot báo về lần cuối: đang giữ vật thì nó không khép hết."""
        closed, opened = self._model.joint("gripper").range
        self.world.qpos[:6] = *np.radians(angles), closed + (opened - closed) * self._opening / 100
        mujoco.mj_kinematics(self._model, self.world)

    def clash(self, angles):
        """Hai phần sẽ va nhau nếu tay ở tư thế `angles`, ví dụ ("giá camera", "vai"). Không va thì trả về None."""
        self._pose(angles)
        body_of, root_of = self._model.geom_bodyid, self._model.body_rootid
        robot = self._model.body("base").id
        # Giữa các phần của tay và mặt bàn thì đòi hở CLEARANCE. Vật cần né đã phồng sẵn nên chỉ xét chạm hay không:
        # MuJoCo tính khoảng hở giữa hai khối hộp hay sai, còn chạm hay không thì đúng.
        for margin, near_things in ((CLEARANCE / 1000, False), (0, True)):
            self._model.geom_margin[:] = margin
            mujoco.mj_collision(self._model, self.world)
            # Xét mọi điểm chạm một lượt: hàm này chạy cả chục nghìn lần mỗi khi tìm đường, lặp từng điểm thì chậm gấp mấy lần.
            bodies = np.sort(body_of[self.world.contact.geom], axis=1)[:, ::-1]
            on_robot = root_of[bodies] == robot
            with_thing = ~on_robot.all(axis=1) & (bodies[:, 1] > 0)
            hits = np.flatnonzero((self.world.contact.dist < margin) & on_robot.any(axis=1) & (with_thing == near_things))
            if len(hits):
                first = hits[0]
                names = [self._model.body(body).name for body in bodies[first][np.argsort(~on_robot[first], kind="stable")]]
                return tuple(PARTS.get(name, name) for name in names)

    def axes(self, angles):
        """Ba trục của kẹp khi tay ở tư thế `angles`, mỗi cột một trục: hướng mở hàm, hướng camera, ngược hướng chỉ."""
        self._pose(angles)
        return self.world.body("gripper").xmat.reshape(3, 3).copy()

    def fk(self, angles):
        """Vị trí đầu kẹp (mm), `yaw` và `tilt` khi tay ở tư thế `angles`."""
        self._pose(angles)
        yaw = angles[4] - angles[0] + self._yaw_at_zero
        return self.world.site("gripperframe").xpos * 1000, (yaw + 180) % 360 - 180, 90 - sum(angles[1:4])

    def ik(self, point, yaw=0, tilt=0):
        """Góc năm khớp để đầu kẹp ở `point`, hai hàm mở theo hướng `yaw`, kẹp ngả ra trước `tilt` độ."""
        lean, (x, y) = np.radians(tilt), np.array(point[:2]) - self._base
        # Từ đầu kẹp lần ngược về trục xoay cổ tay. Đế quay thì trục này cũng xê dịch, nên lặp vài vòng cho khớp.
        turn = np.arctan2(y, x)
        for _ in range(12):
            twist = np.radians(yaw) - turn
            ahead = self._tip[0] * np.cos(twist) - self._tip[1] * np.sin(twist)
            sideways = self._tip[0] * np.sin(twist) + self._tip[1] * np.cos(twist) + self._sideways
            reach = np.sqrt(max(0, x**2 + y**2 - sideways**2))
            turn = np.arctan2(y, x) - np.arctan2(sideways, reach)
        # Rồi về khớp cổ tay.
        hand = self._hand @ np.array([[np.sin(lean), -np.cos(lean)], [np.cos(lean), np.sin(lean)]])
        axis = np.array([reach - ahead * np.cos(lean), point[2] - ahead * np.sin(lean)])
        wrist = axis - hand - self._shoulder
        # Vai, khuỷu và cổ tay tạo thành tam giác đã biết ba cạnh.
        upper, fore, far = np.linalg.norm(self._upper), np.linalg.norm(self._fore), np.linalg.norm(wrist)
        bend = np.arccos(np.clip((far**2 - upper**2 - fore**2) / (2 * upper * fore), -1, 1))
        upper_angle = np.arctan2(*wrist[::-1]) + np.arctan2(fore * np.sin(bend), upper + fore * np.cos(bend))
        lift = np.degrees(np.arctan2(*self._upper[::-1]) - upper_angle)
        elbow = np.degrees(np.arctan2(*self._fore[::-1]) - upper_angle + bend) - lift
        turn = np.degrees(turn)
        roll = (yaw - turn - self._yaw_at_zero + 180) % 360 - 180
        angles = np.array([-turn, lift, elbow, 90 - tilt - lift - elbow, roll])
        too_far = not abs(upper - fore) <= far <= upper + fore
        if too_far or (angles < self._limits[0]).any() or (angles > self._limits[1]).any():
            raise ValueError(f"SO-101 không với tới {np.round(point)} mm với kẹp ngả {tilt:.0f}°, hướng {yaw:.0f}°")
        if parts := self.clash(angles):
            raise ValueError(f"Ở {np.round(point)} mm, kẹp ngả {tilt:.0f}°, hướng {yaw:.0f}°, {parts[0]} sẽ va vào {parts[1]}")
        return angles

    # Chuyển động

    def move_j(self, angles, speed=60):
        """Quay các khớp tới `angles` cùng lúc. `speed` là tốc độ của khớp nhanh nhất, độ/giây."""
        change = np.append(angles, self._goal[5]) - self._goal
        steps = max(1, int(np.ceil(abs(change).max() * PEAK / (speed * self.pace) * self.hz)))
        self._follow(self._goal + np.outer(smooth(steps), change))

    def move_l(self, point, yaw=None, tilt=None, speed=100):
        """Đưa đầu kẹp đi thẳng tới `point`, vừa đi vừa xoay dần tới `yaw`, `tilt` nếu có. `speed` tính bằng mm/giây."""
        start = np.array([*(pose := self.fk(self._goal[:5]))[0], *pose[1:]])
        change = np.array([*point, start[3] if yaw is None else yaw, start[4] if tilt is None else tilt]) - start
        change[3] = (change[3] + 180) % 360 - 180
        if abs(self.ik(start[:3], *start[3:]) - self._goal[:5]).max() > 1:
            raise ValueError("Khuỷu đang gập ngược: gọi move_j(ik(...)) trước rồi mới đi thẳng")
        steps = max(1, int(np.ceil(np.linalg.norm(change[:3]) * PEAK / (speed * self.pace) * self.hz)))
        while True:
            path = np.array([self.ik(place[:3], *place[3:]) for place in start + np.outer(smooth(steps), change)])
            fastest = abs(np.diff(np.vstack([self._goal[:5], path]), axis=0)).max() * self.hz
            if fastest <= JOINT_SPEED * self.pace:
                break
            steps = int(np.ceil(steps * fastest / (JOINT_SPEED * self.pace) * 1.02))
        self._follow(np.column_stack([path, np.full(len(path), self._goal[5])]))

    def grip(self, opening, speed=100):
        """Mở kẹp tới `opening` % (0 đóng, 100 mở). Vướng vật thì dừng ở vật và giữ lực."""
        goal = np.append(self._goal[:5], opening)
        steps = max(1, int(np.ceil(abs(opening - self._goal[5]) * PEAK / (speed * self.pace) * self.hz)))
        self._follow(self._goal + np.outer(smooth(steps), goal - self._goal))

    def _follow(self, goals):
        for goal in goals:
            self.robot.send_action(dict(zip(KEYS, goal.tolist())))
            self._goal = goal
            self._wait(1 / self.hz)
        self._settle()

    def _settle(self, longest=3):
        """Đợi robot đứng yên, vì servo luôn đi sau lệnh một chút.

        Đứng yên mà chưa tới đích thì đợi lâu hơn: có thể kẹp đang vướng vật, cũng có thể lệnh chưa tới nơi.
        """
        still, last = 0, self._read()
        for _ in range(int(longest * self.hz)):
            self._wait(1 / self.hz)
            now = self._read()
            still = still + 1 if abs(now - last).max() < 0.1 else 0
            last, self._opening = now, now[5]
            arrived = abs(now - self._goal).max() < 1
            if still >= (0.2 if arrived else 0.6) * self.hz:
                return
