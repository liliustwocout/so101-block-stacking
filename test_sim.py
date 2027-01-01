"""Robot mô phỏng phải cư xử như SO-101 thật nối qua LeRobot."""
import unittest

import mujoco
import numpy as np

from sim import JOINTS, REST, SO101Sim

KEYS = [f"{joint}.pos" for joint in JOINTS]


def ready(angles=(0, 0, 0, 0, 0, 0), **options):
    """Robot đã bật, đứng yên ở `angles` (năm khớp theo độ, kẹp theo %)."""
    robot = SO101Sim(**options)
    robot.connect()
    robot.reset(angles)
    return robot


def read(robot):
    return np.array([robot.get_observation()[key] for key in KEYS])


def send(robot, *angles):
    return robot.send_action(dict(zip(KEYS, angles)))


class GiongLeRobot(unittest.TestCase):
    def test_ten_khop_giong_lerobot(self):
        robot = ready()
        names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                 "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
        self.assertEqual(list(robot.get_observation()), names)
        self.assertEqual(robot.observation_features, dict.fromkeys(names, float))
        self.assertEqual(robot.action_features, dict.fromkeys(names, float))

    def test_goc_0_la_tu_the_hieu_chuan(self):
        """Hình trong LeRobot: cánh tay dựng đứng, cẳng tay và kẹp nằm ngang, hàm di động ở trên."""
        data = ready().data
        shoulder, elbow, wrist = (data.joint(name).xanchor for name in JOINTS[1:4])
        tip = data.site("gripperframe").xpos
        fixed, moving = (data.geom(f"{name}_jaw_sph_tip1").xpos for name in ("fixed", "moving"))
        self.assertGreater((elbow - shoulder)[2], 0.11)
        self.assertGreater((wrist - elbow)[0], 0.13)
        self.assertGreater((tip - wrist)[0], 0.15)
        self.assertLess(abs((tip - wrist)[2]), 0.02)
        self.assertGreater(moving[2], fixed[2])

    def test_day_de_nam_tren_mat_ban(self):
        """Mô hình gốc để đế lún xuống bàn 2,4 mm; robot thật thì đứng trên bàn, nên đầu kẹp cao hơn."""
        model, data = ready().model, ready().data
        bottom = []
        for geom in range(model.ngeom):
            mesh = model.geom_dataid[geom]
            if model.geom_bodyid[geom] == model.body("base").id and mesh >= 0:
                start = model.mesh_vertadr[mesh]
                points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                bottom.append((points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])[:, 2].min())
        self.assertAlmostEqual(1000 * min(bottom), 0, delta=0.05)

    def test_ve_50_hinh_moi_giay_du_ra_lenh_nhanh_hay_cham(self):
        robot, frames = ready(), []
        robot.on_frame = lambda: frames.append(robot.data.time)
        robot.wait(1)
        for _ in range(100):
            robot.wait(0.01)
        self.assertEqual(len(frames), 100)
        np.testing.assert_allclose(np.diff(frames), 0.02, atol=1e-9)

    def test_vua_bat_len_thi_tay_thu_gon(self):
        """Như robot thật lúc nghỉ, chứ không vươn thẳng ra trước."""
        robot = SO101Sim()
        robot.connect()
        np.testing.assert_allclose(read(robot), (*REST, 0), atol=0.1)

    def test_kep_0_la_dong_100_la_mo(self):
        def gap(percent):
            data = ready((0, 0, 0, 0, 0, percent)).data
            return 1000 * np.linalg.norm(data.geom("fixed_jaw_sph_tip1").xpos - data.geom("moving_jaw_sph_tip1").xpos)

        self.assertLess(gap(0), 5)
        self.assertGreater(gap(100), 100)

    def test_di_toi_goc_duoc_ra_lenh(self):
        robot, goal = ready(), (30, -40, 50, 20, -60, 70)
        send(robot, *goal)
        robot.wait(1.5)
        np.testing.assert_allclose(read(robot), goal, atol=0.5)

    def test_chi_ra_lenh_mot_khop(self):
        robot = ready((10, 0, 0, 0, 0, 50))
        self.assertEqual(robot.send_action({"wrist_roll.pos": 25.0}), {"wrist_roll.pos": 25.0})
        robot.wait(1.5)
        np.testing.assert_allclose(read(robot), (10, 0, 0, 0, 25, 50), atol=0.5)

    def test_lenh_qua_tam_thi_dung_o_gioi_han(self):
        robot = ready()
        send(robot, 200, 0, 0, 0, 0, 150)
        robot.wait(2)
        self.assertAlmostEqual(read(robot)[0], 110, delta=0.5)
        self.assertAlmostEqual(read(robot)[5], 100, delta=0.5)

    def test_cam_bien_4096_nac_moi_vong(self):
        robot = ready((12.34, 0, 0, 0, 0, 0))
        ticks = read(robot)[:5] * 4096 / 360
        np.testing.assert_allclose(ticks, np.round(ticks), atol=1e-6)
        self.assertAlmostEqual(read(robot)[0], 12.34, delta=0.09)

    def test_chua_bat_thi_bao_loi(self):
        robot = SO101Sim()
        self.assertFalse(robot.is_connected)
        with self.assertRaises(ConnectionError):
            robot.get_observation()
        with self.assertRaises(ConnectionError):
            robot.send_action({"gripper.pos": 0})

    def test_lenh_hong_thi_bao_loi(self):
        robot = ready()
        with self.assertRaises(ValueError):
            robot.send_action({"gripper.pos": float("nan")})
        with self.assertRaises(KeyError):
            robot.send_action({"co_tay.pos": 0})

    def test_thoi_gian_khong_troi(self):
        robot = ready()
        for _ in range(30):
            robot.wait(1 / 30)
        self.assertAlmostEqual(robot.data.time, 1, delta=0.003)


class DongCo(unittest.TestCase):
    def test_dap_ung_nhu_robot_that(self):
        """Robot thật: đi được 63 % quãng sau khoảng 0,1 giây và không vọt quá đích."""
        robot = ready()
        send(robot, 5, 0, 0, 0, 0, 0)
        path = []
        for _ in range(200):
            robot.wait(0.005)
            path.append(np.degrees(robot.data.joint("shoulder_pan").qpos[0]))
        self.assertAlmostEqual(np.argmax(np.array(path) > 0.63 * 5) * 0.005, 0.09, delta=0.03)
        self.assertLess(max(path), 5.05)

    def test_toc_do_toi_da_theo_nguon_dien(self):
        """Hãng công bố 45 vòng/phút ở 12 V, 52 vòng/phút ở 7,4 V; nguồn 5 V thì giảm theo tỉ lệ."""
        for volts, rpm in ((12, 45), (7.4, 52), (5, 52 * 5 / 7.4)):
            with self.subTest(volts=volts):
                robot, speed = ready((-105, 0, 0, 0, 0, 0), volts=volts), 0
                send(robot, 105, 0, 0, 0, 0, 0)
                for _ in range(300):
                    robot.wait(0.005)
                    speed = max(speed, np.degrees(robot.data.joint("shoulder_pan").qvel[0]))
                self.assertLess(speed, rpm * 6)
                self.assertGreater(speed, 0.85 * rpm * 6)

    def test_ban_5V_khong_giu_noi_vat_nang(self):
        """Tay duỗi ngang cầm 300 g cần khoảng 2 N·m ở vai: bản 12 V có 2,9 còn bản 5 V chỉ có 1,3."""
        def sag(volts):
            robot = ready((0, 90, -90, 0, 0, 0), volts=volts)
            robot.data.body("gripper").xfrc_applied[2] = -0.3 * 9.81
            robot.wait(1)
            return read(robot)[1] - 90

        self.assertLess(abs(sag(12)), 1)
        self.assertGreater(sag(5), 5)

    def test_lerobot_chi_cho_kep_dung_nua_luc(self):
        robot, force = ready((0, 0, 0, 0, 0, 100)), np.zeros(6)
        send(robot, 90, 0, 0, 0, 0, 0)
        for _ in range(100):
            robot.wait(0.005)
            force = np.maximum(force, abs(robot.data.actuator_force))
        self.assertAlmostEqual(force[0], 2.94, delta=0.01)
        self.assertAlmostEqual(force[5], 1.47, delta=0.01)

    def test_nguon_dien_la_thi_bao_loi(self):
        for volts in (0, 8.5, 24):
            with self.subTest(volts=volts), self.assertRaises(ValueError):
                SO101Sim(volts=volts)


class MayTinh(unittest.TestCase):
    def test_do_tre_dich_chuyen_dong_di_dung_bay_nhieu(self):
        """Cùng một loạt lệnh, máy trễ 100 ms cho ra đúng chuyển động đó nhưng muộn 100 ms."""
        def path(delay_ms):
            robot, angles = ready(delay_ms=delay_ms), []
            robot.wait(1)
            start = robot.data.qpos[:6].copy()
            for i in range(100):
                if i < 20:
                    robot.send_action({"shoulder_pan.pos": 2.0 * i} if i % 2 else {"elbow_flex.pos": -1.5 * i})
                robot.wait(0.02)
                angles.append(robot.data.qpos[:6] - start)
            return np.array(angles)

        now, late = path(0), path(100)
        np.testing.assert_allclose(late[:5], 0 * late[:5], atol=1e-4)
        np.testing.assert_allclose(late[5:], now[:-5], atol=1e-4)
        self.assertGreater(abs(now).max(), 0.5)


class DoHoa(unittest.TestCase):
    def test_mac_dinh_la_nhe(self):
        model = SO101Sim().model
        self.assertEqual((model.vis.quality.shadowsize, model.vis.quality.offsamples), (0, 0))
        self.assertFalse(model.mat_reflectance.any())

    def test_tat_che_do_nhe_thi_giu_hinh_dep(self):
        model = SO101Sim(light=False).model
        self.assertGreater(model.vis.quality.shadowsize, 0)
        self.assertGreater(model.vis.quality.offsamples, 0)
        self.assertTrue(model.mat_reflectance.any())


if __name__ == "__main__":
    unittest.main()
