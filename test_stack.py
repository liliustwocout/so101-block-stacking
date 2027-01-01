"""Đặt khối vàng lên khối đỏ: chồng ngay ngắn, không quệt gì, camera luôn ở phía trên kẹp."""
import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from arm import REST, Arm
from bench import CUBE_SIZE, RED_BLOCK, YELLOW_BLOCK, add_blocks, add_blocks_bench, look, place
from eyes import SimCamera, Unseen
from sim import SO101Sim
from stack import BLOCKS, Refused, lay_out, measure, perform, play, run_many, stack, stacked, unstack, yaw_error


class ChongKhoi(unittest.TestCase):
    def test_hai_khoi_vuong_3_cm_nam_yen_dung_cho_trong_anh(self):
        robot, _ = self.ready()
        robot.wait(1)
        for name, where in (("yellow", YELLOW_BLOCK), ("red", RED_BLOCK)):
            with self.subTest(name):
                block = robot.model.geom(robot.model.body(name).geomadr[0])
                np.testing.assert_allclose(block.size * 2000, 30)
                np.testing.assert_allclose(look(robot.data, [name])[name], where, atol=0.5)
                self.assertAlmostEqual(robot.data.geom(block.id).xpos[2] * 1000, CUBE_SIZE / 2, delta=0.3)

    def test_dung_nhu_trong_anh_robot_12V(self):
        self.check()

    def test_dung_nhu_trong_anh_robot_5V_may_tre_100ms(self):
        self.check(volts=5, delay_ms=100)

    def test_do_dat_kho(self):
        for layout in (dict(yellow=(200, 110, 45), red=(300, 40, 0)),  # khối vàng xoay chéo hẳn
                       dict(yellow=(300, 60, 10), red=(230, -120, 45)),  # khối đỏ xoay chéo hẳn
                       dict(yellow=(260, 60, 10), red=(270, 5, 20)),  # hai khối nằm gần nhau
                       dict(yellow=(170, -140, -30), red=(180, 140, 30))):  # hai khối ở hai bên robot
            with self.subTest(**layout):
                self.check(layout)

    def test_xoay_co_tay_thang_hang_voi_khoi_duoi(self):
        for layout in (
            dict(yellow=(200, 0, 0), red=(260, 0, 45)),
            dict(yellow=(289, -52, 0), red=(154, -113, 0)),
            dict(yellow=(320, 40, 45), red=(320, -40, -45)),
        ):
            with self.subTest(**layout):
                robot, arm = self.ready(layout)
                stack(arm, **look(robot.data, BLOCKS))
                robot.wait(1)
                self.assertTrue(stacked(robot.data))
                self.assertLess(measure(robot.data)[0], 3.0)
                self.assertLess(abs(yaw_error(robot.data)), 2.0)

    def test_go_khoi_do_nam_tren_khoi_vang_xuong_ban_roi_chong_lai(self):
        for x, y, turn in ((250, 0, 10), (190, 110, -30), (290, -90, 40)):
            with self.subTest(x=x, y=y):
                robot, arm = self.ready(dict(yellow=(x, y, turn), red=(-1000, 0, 0)))
                place(robot.data, "red", x + 1, y, turn + 2)
                robot.data.joint("red").qpos[2] = CUBE_SIZE / 1000
                robot.wait(0.5)
                eye = robot.data.camera("overview").xpos * 1000
                unstack(arm, look(robot.data, ["red"])["red"], eye)
                robot.wait(1)
                after = look(robot.data, BLOCKS)
                self.assertLess(abs(robot.data.body("red").xpos[2] * 1000), 1)
                self.assertLess(np.hypot(after["yellow"][0] - x, after["yellow"][1] - y), 4)
                np.testing.assert_allclose(arm.angles, REST, atol=3)
                stack(arm, **after)
                robot.wait(1)
                self.assertTrue(stacked(robot.data))

    def test_tu_nhin_thi_noi_ra_thay_hai_khoi_o_dau(self):
        robot = SO101Sim(light=False, add=add_blocks_bench)
        robot.connect()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            play(Arm(robot, add=add_blocks), first=1, times=1, eyes=SimCamera(robot))
        self.assertIn("khối vàng ở", said.getvalue())
        self.assertIn("đã nằm trên khối đỏ", said.getvalue())

    def test_khong_voi_toi_thi_bao_loi_truoc_khi_di(self):
        for name, layout in (("vàng", dict(yellow=(480, 0, 0))), ("đỏ", dict(red=(480, -100, 0)))):
            with self.subTest(name):
                robot, arm = self.ready(layout)
                with self.assertRaisesRegex(ValueError, name):
                    stack(arm, **look(robot.data, BLOCKS))
                np.testing.assert_allclose(arm.angles, REST, atol=0.5)

    def test_chua_chong_thi_khong_duoc_tinh_la_xong(self):
        robot, _ = self.ready()
        self.assertFalse(stacked(robot.data))
        place(robot.data, "yellow", *RED_BLOCK)
        height = robot.data.joint("yellow").qpos
        height[2] = CUBE_SIZE / 1000
        robot.wait(0.5)
        self.assertTrue(stacked(robot.data))
        height[2] += 0.02  # đang lơ lửng trên khối đỏ
        robot.wait(0.02)
        self.assertFalse(stacked(robot.data))

    def test_canh_nao_cung_bay_lai_duoc_y_het(self):
        layouts = []
        for _ in range(2):
            _, arm = self.ready()
            layouts.append([lay_out(arm, number) for number in (1, 2, 3)])
        self.assertEqual(*layouts)
        first, second, third = layouts[0]
        self.assertEqual(first, dict(yellow=YELLOW_BLOCK, red=RED_BLOCK))
        self.assertNotEqual(second, third)

    def test_chay_nhieu_canh_ghi_du_ket_qua(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "thu.csv"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                run_many(4, path, workers=2)
            with open(path, encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["cảnh"] for row in rows], ["1", "2", "3", "4"])
        self.assertEqual({row["kết quả"] for row in rows}, {"đạt"})
        self.assertIn("4/4", printed.getvalue())

    def test_khong_cho_biet_cho_thi_tu_nhin_roi_chong(self):
        robot, arm = self.ready()
        _, _, seen = perform(arm, 1, SimCamera(robot))
        self.assertTrue(stacked(robot.data))
        for name, where in (("yellow", YELLOW_BLOCK), ("red", RED_BLOCK)):
            self.assertNotEqual(seen[name], where, "phải là chỗ nhìn thấy, không phải chép đáp án")
            np.testing.assert_allclose(seen[name][:2], where[:2], atol=3)

    def test_camera_bi_che_thi_bao_khong_thay_va_dung_yen(self):
        robot, arm = self.ready()
        eyes = SimCamera(robot)
        eyes.read = lambda rng: np.zeros((720, 1280, 3), np.uint8)
        with self.assertRaises(Unseen):
            perform(arm, 1, eyes)
        np.testing.assert_allclose(arm.angles, REST, atol=0.5)

    def test_nhin_sai_ma_tuong_khong_voi_toi_thi_khong_duoc_bay_canh_khac(self):
        robot, arm = self.ready()
        eyes = SimCamera(robot)
        eyes.view = eyes.view.turned((130, 0, 0), (0, 0, 0), 0, 0)  # camera căn lệch 13 cm: tưởng khối vàng ở quá tầm tay
        with self.assertRaises(Refused):
            perform(arm, 1, eyes)
        np.testing.assert_allclose(arm.angles, REST, atol=0.5)

    def test_tu_nhin_nhieu_canh_thi_ghi_nhin_lech_bao_nhieu(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "thu.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                run_many(4, path, workers=2, eyes=True)
            with open(path, encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["kết quả"] for row in rows], ["đạt"] * 4)
        for row in rows:
            for name in ("vàng", "đỏ"):
                self.assertTrue(0 < float(row[f"nhìn lệch khối {name} (mm)"]) < 5)

    @staticmethod
    def ready(layout={}, **options):
        robot = SO101Sim(add=add_blocks_bench, **options)
        robot.connect()
        for name, pose in layout.items():
            place(robot.data, name, *pose)
        return robot, Arm(robot, add=add_blocks)

    def check(self, layout={}, **options):
        robot, arm = self.ready(layout, **options)
        model, before = robot.model, look(robot.data, BLOCKS)
        things = {"world", *BLOCKS}
        touched, rolls = {}, []

        def watch():
            rolls.append(arm.angles[4])
            for contact in robot.data.contact:
                names = {model.body(model.geom_bodyid[geom]).name for geom in contact.geom}
                for thing in names & things if names - things else ():
                    touched[thing] = names

        robot.on_frame = watch
        stack(arm, **before)
        robot.wait(1)
        self.assertEqual(set(touched), {"yellow"}, f"tay chỉ được chạm vào khối vàng: {touched}")
        self.assertTrue(stacked(robot.data))
        self.assertLess(measure(robot.data)[0], 4, "khối vàng phải nằm gần giữa khối đỏ")
        np.testing.assert_allclose(look(robot.data, BLOCKS)["red"], before["red"], atol=2, err_msg="khối đỏ bị xô")
        self.assertLess(abs(np.array(rolls) + 90).max(), 30, "camera phải ở phía trên kẹp")
        np.testing.assert_allclose((*arm.angles, arm.opening), (*REST, 0), atol=1, err_msg="xong việc thì tay phải thu gọn lại")


if __name__ == "__main__":
    unittest.main()
