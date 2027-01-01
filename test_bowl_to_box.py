"""Lấy khối đỏ trong thau bỏ vào hộp cam: xuống tới đáy hốc, không quệt gì, camera luôn ở phía trên kẹp."""
import contextlib
import io
import unittest
from unittest import mock

import numpy as np

import bench
from arm import REST, Arm
from bench import add_bench, add_obstacles, look, place
from bowl_to_box import in_box, play, take_out
from sim import SO101Sim


class ThauSangHop(unittest.TestCase):
    def test_dung_nhu_trong_anh_robot_12V(self):
        self.check()

    def test_dung_nhu_trong_anh_robot_5V_may_tre_100ms(self):
        self.check(volts=5, delay_ms=100)

    def test_do_vat_xe_dich_vai_cm(self):
        for moved in (dict(cube=(250, 130, 25)), dict(bowl=(230, 140), cube=(232, 142, 25)), dict(box=(300, -120, -10)),
                      dict(box=(310, -190, -50)), dict(box=(345, -139, -23)),
                      dict(bowl=(262, 100), cube=(266, 92, 12), box=(320, -100, -8))):
            with self.subTest(**moved):
                self.check(moved, volts=5, delay_ms=100)

    def test_dung_tay_len_roi_moi_quay_sang_thau(self):
        """Tay bắt đầu ở tư thế thu gọn, kẹp thấp hơn miệng thau: đi thẳng một mạch sang thau là xô thau."""
        self.check(dict(bowl=(241, 108), cube=(255, 108, -12)))

    def test_khoi_nam_xoay_kieu_nao_cung_gap_duoc(self):
        """Khối vuông nên chỉ cần thử trong 90°. Kẹp không xoay theo được hết vì vướng thau, hai hàm khép lại sẽ nắn khối thẳng."""
        for yaw in range(-20, 70, 15):
            with self.subTest(yaw=yaw):
                self.check(dict(cube=(248, 115, yaw)))

    def test_hoc_khit_hon_thi_khoi_mac_o_mieng_phai_an_moi_xuong(self):
        """Hốc thật có thể khít hơn số đo từ ảnh. Khối tới hộp hơi nghiêng nên thả ra là mắc lại."""
        with mock.patch.object(bench, "POCKET", (31, 30.4)):
            for layout in (dict(bowl=(243, 127), cube=(251, 135, -11), box=(324, -147, -28)),
                           dict(bowl=(249, 133), cube=(253, 120, 15), box=(341, -136, -47)),
                           dict(bowl=(241, 108), cube=(255, 108, -12), box=(309, -148, -46))):
                with self.subTest(**layout):
                    self.check(layout)

    def test_khong_gap_duoc_thi_bao_loi_truoc_khi_di(self):
        """Khối nép sát thành thau phía robot thì thân kẹp vướng miệng thau."""
        robot, arm = self.ready(dict(cube=(219, 100, 30)))
        with self.assertRaisesRegex(ValueError, "khối"):
            take_out(arm, **look(robot.data))
        np.testing.assert_allclose(arm.angles, REST, atol=0.5)

    def test_khong_bo_vao_hop_duoc_thi_khong_gap_khoi_len(self):
        """Hộp ở quá xa, hoặc xoay chéo so với cánh tay nên khối sẽ nghiêng quá, không lọt."""
        for box in ((420, -250, -30), (345, -136, 27)):
            with self.subTest(box=box):
                robot, arm = self.ready(dict(box=box))
                with self.assertRaisesRegex(ValueError, "hộp"):
                    take_out(arm, **look(robot.data))
                np.testing.assert_allclose(arm.angles, REST, atol=0.5)

    def test_cho_nao_khong_gap_duoc_thi_bay_lai_va_khong_tinh_la_mot_lan(self):
        _, arm = self.ready(dict(cube=(219, 100, 30)))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            play(arm, times=1, seed=0)
        refused, *_, last = printed.getvalue().splitlines()
        self.assertIn("Không thò kẹp vào lấy khối được", refused)
        self.assertEqual(last, "Lần 1: khối đỏ đã nằm gọn trong hộp cam")

    @staticmethod
    def ready(moved, **options):
        robot = SO101Sim(add=add_bench, **options)
        robot.connect()
        for name, pose in moved.items():
            place(robot.data, name, *pose)
        return robot, Arm(robot, add=add_obstacles)

    def check(self, moved={}, **options):
        robot, arm = self.ready(moved, **options)
        bodies = {robot.model.body(i).name for i in range(robot.model.nbody)}
        things = {"world", "bowl", "box", "cube"}
        before = look(robot.data)
        touched, rolls = set(), []

        def watch():
            rolls.append(arm.angles[4])
            for contact in robot.data.contact:
                names = {robot.model.body(robot.model.geom_bodyid[geom]).name for geom in contact.geom}
                if names & (bodies - things):
                    touched.update(names & things)

        robot.on_frame = watch
        take_out(arm, **before)
        self.assertEqual(touched, {"cube"}, "chỉ được chạm vào khối đỏ")
        self.assertTrue(in_box(robot.data))
        np.testing.assert_allclose(look(robot.data)["bowl"], before["bowl"], atol=1, err_msg="thau bị xô")
        self.assertLess(abs(np.array(rolls) + 90).max(), 30, "camera phải ở phía trên kẹp")
        np.testing.assert_allclose((*arm.angles, arm.opening), (*REST, 0), atol=1, err_msg="xong việc thì tay phải thu gọn lại")


if __name__ == "__main__":
    unittest.main()
