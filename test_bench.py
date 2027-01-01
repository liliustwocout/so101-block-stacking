"""Góc bàn dựng theo ảnh: đồ vật nằm đúng chỗ, đứng yên, và khối đỏ lọt khít vào hốc của hộp cam."""
import unittest

import mujoco
import numpy as np

from arm import Arm
from bench import (BOWL, BOWL_FLOOR, BOX, BOX_FLOOR, BOX_SIZE, CUBE, CUBE_SIZE, HOLE, TABLE, WHITE_ARM, add_bench,
                   add_obstacles, look, place)
from sim import SO101Sim


def pose(robot, name):
    """Vị trí (mm) và độ nghiêng (độ) của một đồ vật."""
    body = robot.data.body(name)
    return body.xpos * 1000, np.degrees(np.arccos(np.clip(body.xmat[8], -1, 1)))


class GocBan(unittest.TestCase):
    def setUp(self):
        self.robot = SO101Sim(add=add_bench)
        self.robot.connect()

    def test_do_vat_dung_yen_dung_cho_trong_anh(self):
        self.robot.wait(1)
        expected = {"cube": (*CUBE[:2], BOWL_FLOOR + CUBE_SIZE / 2), "bowl": (*BOWL, 0), "box": (*BOX[:2], 0)}
        for name, where in expected.items():
            with self.subTest(name):
                position, tilt = pose(self.robot, name)
                np.testing.assert_allclose(position, where, atol=0.5)
                self.assertLess(tilt, 0.5)

    def test_doi_cho_do_vat(self):
        """Khối đang văng ở đâu cũng đặt lại được xuống đáy thau, và nằm yên ở đó."""
        self.robot.data.joint("cube").qpos[2], self.robot.data.joint("cube").qvel[:] = 0.3, 1
        moved = {"cube": (240, 125, 40), "bowl": (245, 120, 0), "box": (310, -170, -30)}
        for name, where in moved.items():
            place(self.robot.data, name, *where)
        self.robot.wait(1)
        for name, where in look(self.robot.data).items():
            np.testing.assert_allclose(where, moved[name], atol=0.5, err_msg=name)
        self.assertAlmostEqual(pose(self.robot, "cube")[0][2], BOWL_FLOOR + CUBE_SIZE / 2, delta=0.5)

    def test_tay_bat_dau_o_tu_the_thu_gon_nhu_trong_anh(self):
        """Nhãn trắng dán trên giá camera hiện ra đúng chỗ của nó trong ảnh chụp từ camera toàn cảnh."""
        mount = self.robot.data.body("camera_mount")
        label = mount.xpos * 1000 + mount.xmat.reshape(3, 3) @ [-1, 76.6, -46.3]
        np.testing.assert_allclose(self.in_photo(label), (1064, 658), atol=15)

    def test_robot_dung_yen_o_tu_the_ban_dau_khong_dung_gi(self):
        self.robot.wait(1)
        robot_bodies = range(1, self.robot.model.body("moving_jaw_so101_v1").id + 1)
        for contact in self.robot.data.contact:
            self.assertFalse(set(self.robot.model.geom_bodyid[contact.geom]) & set(robot_bodies))

    def test_camera_toan_canh_nhin_trung_voi_anh_chup(self):
        """Bốn mốc rải khắp ảnh chụp từ chỗ camera toàn cảnh phải hiện ra đúng chỗ đó trong mô phỏng."""
        screw = np.array([56.2, 27.8, 17.5])  # lỗ vít phía trước, bên trái của đế tay máy
        marks = {"góc bàn": ((TABLE[1], TABLE[3], 0), (249, 56)), "lỗ luồn dây": ((*HOLE, 0), (531, 261)),
                 "đế tay xanh": (screw * [1, -1, 1], (1133, 1171)), "đế tay trắng": (screw + [*WHITE_ARM[0][:2], 0], (2286, 1153))}
        for name, (point, pixel) in marks.items():
            with self.subTest(name):
                np.testing.assert_allclose(self.in_photo(point), pixel, atol=10)

    def in_photo(self, point):
        """Một điểm (mm) hiện ra ở chỗ nào trên ảnh 2576 × 1448 của camera toàn cảnh."""
        eye = self.robot.data.camera("overview")
        focal = 1448 / 2 / np.tan(np.radians(self.robot.model.camera("overview").fovy[0]) / 2)
        right, up, back = (np.array(point) / 1000 - eye.xpos) @ eye.xmat.reshape(3, 3)
        return 2576 / 2 - focal * right / back, 1448 / 2 + focal * up / back

    def test_camera_toan_canh_thay_khoi_trong_thau_va_hoc_hop(self):
        """Robot đứng ở tư thế ban đầu thì cả tay lẫn thành thau không che mất khối đỏ, đáy hốc cũng nhìn thấy được."""
        eye = self.robot.data.camera("overview").xpos
        for name, height in (("cube", CUBE_SIZE / 2), ("box", BOX_FLOOR)):
            with self.subTest(name):
                hit = np.zeros(1, np.int32)
                mujoco.mj_ray(self.robot.model, self.robot.data, eye, self.robot.data.body(name).xpos + [0, 0, height / 1000] - eye,
                              None, 1, -1, hit)
                self.assertEqual(self.robot.model.body(self.robot.model.geom_bodyid[hit[0]]).name, name)

    def put_over_box(self, height, *aside):
        """Đặt khối lên trên hộp, thẳng góc với hộp: đáy khối ở độ cao `height`, lệch khỏi tâm `aside` (dọc, ngang), mm."""
        turn = np.radians(BOX[2])
        x, y = BOX[:2] + np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ aside
        z = height + CUBE_SIZE / 2
        self.robot.data.joint("cube").qpos[:] = x / 1000, y / 1000, z / 1000, np.cos(turn / 2), 0, 0, np.sin(turn / 2)
        mujoco.mj_forward(self.robot.model, self.robot.data)

    def test_tha_khoi_vao_hop_thi_lot_xuong_day_va_nho_len_khoi_mieng(self):
        for aside in ((0, 0), (1.2, 0), (-0.8, 0.8)):  # hốc loe ở miệng nên thả lệch một chút vẫn tự trượt vào giữa
            with self.subTest(aside=aside):
                self.put_over_box(BOX_SIZE + 5, *aside)
                self.robot.wait(1)
                position, tilt = pose(self.robot, "cube")
                np.testing.assert_allclose(position, (*pose(self.robot, "box")[0][:2], BOX_FLOOR + CUBE_SIZE / 2), atol=0.6)
                self.assertLess(tilt, 1)
                self.assertGreater(position[2] + CUBE_SIZE / 2, BOX_SIZE + 10)

    def test_khoi_vua_khit_day_hoc(self):
        """Xuống tới đáy thì mỗi bên chỉ còn hở chưa tới nửa milimét."""
        for way in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for gap, touching in ((0.2, False), (0.5, True)):
                with self.subTest(way=way, gap=gap):
                    self.put_over_box(BOX_FLOOR + 0.1, *np.multiply(way, gap))
                    self.assertEqual(self.cube_touches_box(), touching)

    def cube_touches_box(self):
        model, pair = self.robot.model, {"cube", "box"}
        return any({model.body(model.geom_bodyid[geom]).name for geom in contact.geom} == pair for contact in self.robot.data.contact)

    def test_khoi_o_ngoai_khong_xuyen_qua_thanh_thau(self):
        """Đẩy khối trong thau thật mạnh thì nó đụng thành và ở lại trong thau."""
        self.robot.data.joint("cube").qvel[:2] = 0.6, 0.6
        self.robot.wait(2)
        cube, bowl = pose(self.robot, "cube")[0], pose(self.robot, "bowl")[0]
        self.assertLess(np.linalg.norm(cube[:2] - bowl[:2]), 60)
        self.assertGreater(cube[2], BOWL_FLOOR)

    def test_kep_chi_lot_vao_thau_khi_nga_vua_phai(self):
        """Ngả ít thì camera quệt miệng thau phía xa, ngả nhiều thì thân kẹp quệt miệng thau phía robot."""
        arm = Arm(self.robot, add=add_obstacles)
        arm.grip(30)
        grasp = (*CUBE[:2], BOWL_FLOOR + 21), -61
        for tilt in (15, 16, 17):  # đo kỹ từng điểm thì chỗ hẹp nhất còn 3,7 / 4,5 / 3,6 mm
            arm.ik(*grasp, tilt)
        with self.assertRaisesRegex(ValueError, "giá camera sẽ va vào thau"):
            arm.ik(*grasp, 13)
        with self.assertRaisesRegex(ValueError, "kẹp sẽ va vào thau"):
            arm.ik(*grasp, 23)


if __name__ == "__main__":
    unittest.main()
