"""Điều khiển theo vị trí đầu kẹp: đúng chỗ, đúng tốc độ, chạy được với mọi robot nói tiếng LeRobot."""
import itertools
import time
import unittest
from unittest import mock

import mujoco
import numpy as np

from arm import REST, Arm
from sim import SO101Sim

DOWN = np.array([0, 0, -1])


def ready(**options):
    robot = SO101Sim(**options)
    robot.connect()
    return Arm(robot)


def tool(arm):
    """Vị trí đầu kẹp (mm), hướng chỉ và hướng mở hàm, đọc thẳng từ mô phỏng."""
    data = arm.robot.data
    axes = data.body("gripper").xmat.reshape(3, 3)
    return data.site("gripperframe").xpos * 1000, -axes[:, 2], axes[:, 0]


class LeRobotGia:
    """Robot chỉ có đúng những hàm LeRobot có, tới đích ngay lập tức."""

    def __init__(self):
        self.pose = dict.fromkeys(SO101Sim.action_features, 0.0)
        self.sent = []

    def get_observation(self):
        return dict(self.pose, camera=np.zeros((4, 4, 3)))

    def send_action(self, action):
        self.sent.append((time.perf_counter(), dict(action)))
        self.pose.update(action)
        return action


class DongHoc(unittest.TestCase):
    POINTS = [(200, 0, 30), (150, -100, 60), (100, 180, 40), (250, 60, 75), (230, -120, 10)]

    def test_ik_dung_cho_dung_huong(self):
        arm = ready()
        for point in self.POINTS:
            for yaw in (-60, 0, 45):
                with self.subTest(point=point, yaw=yaw):
                    arm.robot.reset((*arm.ik(point, yaw), 0))
                    position, pointing, opening = tool(arm)
                    np.testing.assert_allclose(position, point, atol=0.01)
                    np.testing.assert_allclose(pointing, DOWN, atol=1e-4)
                    np.testing.assert_allclose(opening, [np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0], atol=1e-4)

    def test_fk_nguoc_lai_voi_ik(self):
        arm = ready()
        for point in self.POINTS:
            position, yaw, tilt = arm.fk(arm.ik(point, 30))
            np.testing.assert_allclose(position, point, atol=0.01)
            self.assertAlmostEqual(yaw, 30, places=2)
            self.assertAlmostEqual(tilt, 0, places=2)

    def test_ik_nghieng_kep_ra_phia_truoc(self):
        """`tilt` độ: đầu kẹp vẫn đúng chỗ, hướng chỉ ngả ra xa đế đúng chừng đó."""
        arm = ready()
        base = np.array([38.8, 0])
        for point, tilt in (((250, 0, 40), 25), ((240, 110, 120), 30), ((320, -150, 60), 35), ((300, 60, 150), 60)):
            for yaw in (-60, 30):
                with self.subTest(point=point, yaw=yaw, tilt=tilt):
                    angles = arm.ik(point, yaw, tilt)
                    arm.robot.reset((*angles, 0))
                    position, pointing, _ = tool(arm)
                    np.testing.assert_allclose(position, point, atol=0.01)
                    self.assertAlmostEqual(np.degrees(np.arccos(pointing @ DOWN)), tilt, places=2)
                    self.assertGreater(pointing[:2] @ (np.array(point[:2]) - base), 0)
                    again, same_yaw, same_tilt = arm.fk(angles)
                    np.testing.assert_allclose((*again, same_yaw, same_tilt), (*point, yaw, tilt), atol=0.01)

    def test_nghieng_kep_thi_voi_cao_va_xa_hon(self):
        arm = ready()
        for point in ((240, 0, 125), (365, 0, 60)):
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    arm.ik(point)
                arm.ik(point, tilt=30)

    def test_ngoai_tam_voi_hay_duoi_mat_ban_thi_bao_loi(self):
        arm = ready()
        for point in ((400, 0, 30), (60, 0, 20), (200, 0, 95), (200, 0, 2)):
            with self.subTest(point=point), self.assertRaises(ValueError):
                arm.ik(point)

    def test_khong_tra_ve_tu_the_tay_tu_va_vao_minh(self):
        """Gắp sát đế mà xoay kẹp sang bên thì giá camera trên kẹp đụng vào vai."""
        arm = ready()
        with self.assertRaisesRegex(ValueError, "va"):
            arm.ik((136, 49, 15), 89)
        arm.robot.reset((*arm.ik((136, 49, 15), -1), 0))
        self.assertEqual(arm.robot.data.ncon, 0)


class NeDoVat(unittest.TestCase):
    """Arm(robot, add=...) biết đồ vật quanh robot và từ chối các tư thế đụng vào chúng."""

    @staticmethod
    def add_post(spec):
        """Cột vuông 4 cm, cao 10 cm, và một khối nhỏ đặt trên đỉnh cột."""
        post = spec.worldbody.add_body(name="post", pos=[0.2, 0, 0.05])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.05])
        top = spec.worldbody.add_body(name="top", pos=[0.2, 0, 0.105])
        top.add_freejoint()
        top.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005] * 3)

    def test_bao_ten_vat_se_bi_dung(self):
        robot = SO101Sim()
        robot.connect()
        arm = Arm(robot, add=self.add_post)
        with self.assertRaisesRegex(ValueError, "va vào post"):
            arm.ik((200, 0, 60))
        arm.ik((200, 120, 60))  # chỗ trống thì vẫn chạy, dù khối nhỏ đang chạm cột
        Arm(robot).ik((200, 0, 60))

    def test_dang_giu_vat_thi_xet_theo_do_mo_that_cua_kep(self):
        """Ra lệnh khép kẹp mà vướng khối thì hàm di động vẫn mở, vẫn quệt được vào thứ khác."""

        class DangGiuKhoi(LeRobotGia):
            def send_action(self, action):
                super().send_action(action)
                self.pose["gripper.pos"] = max(40, action["gripper.pos"])

        def add_step(spec):
            step = spec.worldbody.add_body(name="step", pos=[0.2, 0, 0.02])
            step.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3)

        beside_step = (170, 0, 42)
        for robot in (LeRobotGia(), DangGiuKhoi()):
            arm = Arm(robot, add=add_step)
            arm.grip(0)
            if arm.opening == 0:
                arm.ik(beside_step)
            else:
                with self.assertRaisesRegex(ValueError, "hàm di động sẽ va vào step"):
                    arm.ik(beside_step)


class DiChuyen(unittest.TestCase):
    def test_move_j_toi_noi_va_khong_vuot_toc_do(self):
        arm, sent = ready(), []
        send = arm.robot.send_action
        arm.robot.send_action = lambda action: sent.append(list(action.values())) or send(action)
        arm.move_j((40, -30, 20, 10, -80), speed=60)
        np.testing.assert_allclose(arm.angles, (40, -30, 20, 10, -80), atol=0.5)
        fastest = abs(np.diff(sent, axis=0)).max() * arm.hz
        self.assertLessEqual(fastest, 60.1)
        self.assertGreater(fastest, 55)

    def test_move_l_di_thang(self):
        robot, points = SO101Sim(), []
        robot.connect()
        wait = robot.wait
        robot.wait = lambda seconds: (wait(seconds), points.append(tool(arm)[0]))
        arm = Arm(robot)
        start, end = np.array([200.0, -80, 70]), np.array([240.0, 90, 40])
        arm.move_j(arm.ik(start))
        points.clear()
        arm.move_l(end, speed=100)
        along = (end - start) / np.linalg.norm(end - start)
        offsets = np.array(points) - start
        self.assertLess(np.linalg.norm(offsets - np.outer(offsets @ along, along), axis=1).max(), 3)
        self.assertLess(np.linalg.norm(points[-1] - end), 1)

    def test_move_l_ngoai_tam_thi_khong_nhuc_nhich(self):
        arm = ready()
        arm.move_j(arm.ik((200, 0, 60)))
        before = arm.robot.data.time
        with self.assertRaises(ValueError):
            arm.move_l((400, 0, 60))
        self.assertEqual(arm.robot.data.time, before)

    def test_move_l_giu_nguyen_do_nghieng_hoac_doi_dan(self):
        arm = ready()
        arm.move_j(arm.ik((230, 40, 120), 20, 30))
        arm.move_l((230, 40, 60))
        np.testing.assert_allclose(arm.fk(arm.angles)[2], 30, atol=0.7)
        arm.move_l((230, 40, 60), tilt=10)
        point, yaw, tilt = arm.fk(arm.angles)
        np.testing.assert_allclose((*point, yaw, tilt), (230, 40, 60, 20, 10), atol=1)

    def test_move_l_khong_chay_tu_tu_the_gap_khuyu_nguoc(self):
        """Khuỷu gập ngược thì không có đường thẳng nào nối êm tới tư thế gập thường."""
        arm = ready()
        arm.robot.reset((0, 60, -92, 90, 0, 0))
        arm = Arm(arm.robot)
        before = arm.robot.data.time
        with self.assertRaisesRegex(ValueError, "move_j"):
            arm.move_l((250, 0, 120))
        self.assertEqual(arm.robot.data.time, before)

    def test_may_tinh_rat_cham_van_doi_robot_toi_noi(self):
        """Lệnh còn đang trên đường thì robot đứng yên, đừng tưởng nhầm là đã tới."""
        arm = ready(delay_ms=500)
        arm.move_j((5, 0, 0, 0, 0))
        self.assertAlmostEqual(arm.angles[0], 5, delta=0.5)

    def test_dong_mo_kep(self):
        arm = ready()
        arm.grip(60)
        self.assertAlmostEqual(arm.opening, 60, delta=1)
        arm.grip(10)
        self.assertAlmostEqual(arm.opening, 10, delta=1)

    def test_tu_the_nghi_nam_tren_ban_khong_dung_dong_co(self):
        """Tắt robot thật là tay rơi, nên phải tắt ở tư thế đã thu gọn, kẹp gần sát bàn."""
        arm = ready()
        arm.move_j(REST)
        arm.robot.model.actuator_gainprm[:] = arm.robot.model.actuator_biasprm[:] = 0
        before = tool(arm)[0]
        arm.robot.wait(2)
        self.assertLess(np.linalg.norm(tool(arm)[0] - before), 15)

    @mock.patch("arm.CLEARANCE", 0)
    def test_tu_the_nghi_khong_ti_xuong_ban_du_can_goc_hoi_lech(self):
        """Căn góc bằng tay dễ lệch cỡ 1° mỗi khớp. Servo rất cứng, kẹp mà tì xuống bàn là servo gồng hết lực."""
        arm = ready()
        for off in itertools.product((-1, 0, 1), repeat=3):
            with self.subTest(off=off):
                self.assertIsNone(arm.clash(REST + np.array([0, *off, 0])))


class RobotThat(unittest.TestCase):
    def test_giu_nhip_theo_dong_ho_that(self):
        robot = LeRobotGia()
        arm = Arm(robot, hz=50)
        arm.move_j((10, 0, 0, 0, 0), speed=60)
        times, goals = zip(*robot.sent)
        self.assertAlmostEqual(times[-1] - times[0], (len(times) - 1) / 50, delta=0.04)
        self.assertEqual(set(goals[0]), set(SO101Sim.action_features))
        self.assertAlmostEqual(goals[-1]["shoulder_pan.pos"], 10)

    def test_lenh_dau_tien_khong_giat_robot(self):
        """Robot đang ở đâu thì đi tiếp từ đó, dù chương trình vừa mới chạy."""
        robot = LeRobotGia()
        robot.pose["shoulder_lift.pos"] = -90.0
        robot.pose["gripper.pos"] = 40.0
        Arm(robot).move_j((0, -80, 0, 0, 0))
        first = robot.sent[0][1]
        self.assertAlmostEqual(first["shoulder_lift.pos"], -90, delta=1)
        self.assertAlmostEqual(first["gripper.pos"], 40)


if __name__ == "__main__":
    unittest.main()
