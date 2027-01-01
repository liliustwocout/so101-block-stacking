"""SO-101 trong MuJoCo: nhận lệnh và trả góc giống hệt robot thật nối qua LeRobot.

Năm khớp tính bằng độ, kẹp tính bằng % (0 đóng, 100 mở). Góc 0 là tư thế hiệu chuẩn của LeRobot.
"""
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).parent / "models" / "so101" / "scene.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
REST = (2, -94, 87, 72, -92)  # tay thu gọn như robot thật lúc nghỉ, kẹp cách bàn 1 cm nên ngắt lực ở đây thì chỉ rơi chừng đó
ENCODER_STEP = 2 * np.pi / 4096  # cảm biến góc trong servo: 4096 nấc mỗi vòng
FPS = 50  # số hình mỗi giây khi mở cửa sổ hay ghi video

# Đo trên một con SO-101 12 V thật, servo đặt đúng như LeRobot đặt (P=16, I=0, D=32), theo thứ tự JOINTS.
# Nguồn: MuJoCo Playground, mujoco_playground/robots/so101/sim/constant.py (Google, Apache 2.0).
STIFFNESS = (251.5896, 265.0958, 243.9844, 223.2804, 218.4066, 223.3508)  # N·m/rad
DAMPING = (17.5096, 28.0620, 25.6669, 25.4543, 23.1058, 34.1633)  # N·m·s/rad
INERTIA = (0.1088, 0.1472, 0.1224, 0.1133, 0.1146, 0.1985)  # kg·m², rô-to và hộp số
FRICTION = (0.0001, 0.0, 0.0, 0.0, 0.0, 0.2517)  # N·m

# Hãng công bố cho servo STS3215: điện áp -> (lực tối đa kg·cm, tốc độ không tải vòng/phút).
SERVOS = {12: (30, 45), 7.4: (19.5, 52)}
GRIPPER_TORQUE = 0.5  # LeRobot chỉ cho kẹp dùng nửa lực để khỏi cháy servo


def servo(volts):
    """Lực tối đa (N·m) và tốc độ không tải (rad/s) của servo khi chạy nguồn `volts`."""
    if 4 <= volts <= 7.4:
        rated = 7.4
    elif 9 <= volts <= 12.6:
        rated = 12
    else:
        raise ValueError(f"SO-101 chạy nguồn 4–7,4 V hoặc 9–12,6 V, không có loại {volts} V")
    torque, rpm = SERVOS[rated]
    return torque * 0.0980665 * volts / rated, rpm * np.pi / 30 * volts / rated


def load_scene():
    """Mô hình robot và mặt bàn. Mô hình gốc để đế lún xuống bàn 2,4 mm, ở đây nâng lên cho đúng như thật."""
    spec = mujoco.MjSpec.from_file(str(MODEL))
    spec.body("base").pos[2] = 0.0024
    return spec


class SO101Sim:
    """Robot SO-101 mô phỏng.

    volts     nguồn điện của robot: 12, hoặc 7.4 / 6 / 5 với bản servo 7,4 V
    delay_ms  máy tính mất bao lâu từ lúc đọc góc tới lúc lệnh ra động cơ
    light     đồ hoạ nhẹ: tắt bóng đổ, phản chiếu và khử răng cưa
    add       hàm nhận mjSpec để đặt thêm đồ vật vào cảnh
    on_frame  gán hàm vào đây để vẽ hình: được gọi 50 lần mỗi giây mô phỏng (view.py dùng chỗ này)
    """

    name = "so101_sim"
    observation_features = action_features = {f"{joint}.pos": float for joint in JOINTS}

    def __init__(self, volts=12, delay_ms=0, light=True, add=None):
        spec = load_scene()
        self._set_motors(spec, volts)
        if light:
            spec.visual.quality.shadowsize = spec.visual.quality.offsamples = 0
            for material in spec.materials:
                material.reflectance = 0
        if add:
            add(spec)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.is_connected = False
        self.on_frame = lambda: None
        self._delay = delay_ms / 1000
        self._steps_per_frame = round(1 / FPS / self.model.opt.timestep)
        self._qpos = [self.model.joint(joint).qposadr[0] for joint in JOINTS]
        self._motors = [self.model.actuator(joint).id for joint in JOINTS]
        # Đổi đơn vị của LeRobot sang radian: radian = zero + scale * giá trị.
        closed, opened = self.model.joint("gripper").range
        self._zero = np.array([0, 0, 0, 0, 0, closed])
        self._scale = np.array([np.pi / 180] * 5 + [(opened - closed) / 100])
        self.reset()

    @staticmethod
    def _set_motors(spec, volts):
        torque, speed = servo(volts)
        # Cùng hệ số P thì servo yếu hơn cũng mềm hơn theo đúng tỉ lệ lực; phần này suy ra, chưa đo.
        weaker = torque / servo(12)[0]
        actuators = {actuator.name: actuator for actuator in spec.actuators}
        for i, name in enumerate(JOINTS):
            joint, actuator = spec.joint(name), actuators[name]
            stiffness, damping = STIFFNESS[i] * weaker, DAMPING[i] * weaker
            limit = torque * (GRIPPER_TORQUE if name == "gripper" else 1)
            actuator.gainprm[0] = stiffness
            actuator.biasprm[1:3] = -stiffness, -damping
            actuator.forcerange = -limit, limit
            joint.armature, joint.frictionloss = INERTIA[i], FRICTION[i]
            joint.damping[0] = torque / speed  # càng quay nhanh lực càng giảm, tới tốc độ không tải thì hết

    def reset(self, angles=(*REST, 0)):
        """Đặt robot đứng yên ngay ở `angles`: năm khớp theo độ, kẹp theo %. Không ghi thì tay thu gọn, như lúc vừa bật."""
        mujoco.mj_resetData(self.model, self.data)
        self._clock, self._steps = 0.0, 0
        self._pending = deque()  # lệnh đã gửi nhưng chưa tới động cơ
        self.data.qpos[self._qpos] = self.data.ctrl[self._motors] = self._zero + self._scale * angles
        mujoco.mj_forward(self.model, self.data)

    # Bốn hàm dưới đây trùng tên và đơn vị với SO101Follower của LeRobot.

    def connect(self, calibrate=True):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        self._check_connected()
        radians = np.round(self.data.qpos[self._qpos] / ENCODER_STEP) * ENCODER_STEP
        values = (radians - self._zero) / self._scale
        values[5] = np.clip(values[5], 0, 100)
        return dict(zip(self.observation_features, values.tolist()))

    def send_action(self, action):
        """Ra lệnh cho các khớp có trong `action` rồi trả về ngay, không đợi robot tới nơi."""
        self._check_connected()
        targets = []
        for key, value in action.items():
            if key not in self.action_features:
                raise KeyError(f"SO-101 không có khớp {key}")
            if not np.isfinite(value):
                raise ValueError(f"Lệnh cho {key} không phải là số: {value}")
            i = JOINTS.index(key.removesuffix(".pos"))
            targets.append((self._motors[i], self._zero[i] + self._scale[i] * value))
        self._pending.append((self._clock + self._delay, targets))
        return dict(action)

    def wait(self, seconds):
        """Cho thời gian trong mô phỏng trôi đi. Với robot thật thì thời gian tự trôi."""
        self._clock += seconds
        half_step = self.model.opt.timestep / 2
        while self.data.time < self._clock - half_step:
            while self._pending and self._pending[0][0] < self.data.time + half_step:
                for motor, radians in self._pending.popleft()[1]:
                    self.data.ctrl[motor] = radians
            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            if self._steps % self._steps_per_frame == 0:
                self.on_frame()

    def _check_connected(self):
        if not self.is_connected:
            raise ConnectionError("Chưa bật robot: gọi connect() trước.")


if __name__ == "__main__":
    # Mở robot trong cửa sổ MuJoCo để nghịch: kéo thanh trượt ở mục Control bên phải để quay từng khớp.
    import mujoco.viewer

    robot = SO101Sim()
    mujoco.viewer.launch(robot.model, robot.data)
