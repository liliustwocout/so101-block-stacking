"""Robot tự tìm hai khối trong ảnh: đúng chỗ trên ảnh thật lẫn ảnh mô phỏng, không có khối thì nói là không thấy."""
import csv
import json
import unittest
from pathlib import Path

import cv2
import mujoco
import numpy as np

from bench import CUBE_SIZE, RED_BLOCK, YELLOW_BLOCK, add_blocks_bench, look, place
from camera import Camera
from eyes import SimCamera, Unseen, find_block, find_blocks, find_stack
from sim import SO101Sim

PICTURES = Path(__file__).parent / "bo_anh_thu"
BLOCKS = "yellow", "red"
WARM, DIM, PINK = (1.12, 1, 0.82), (0.5, 0.44, 0.34), (1.12, 0.92, 0.95)  # đèn ấm, đèn ấm mà yếu, đèn hồng: nhân vào ba màu của ảnh


class TimKhoi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = SO101Sim(light=False, add=add_blocks_bench)

    def setUp(self):
        self.robot.reset()

    def test_ba_anh_that_chup_goc_ban(self):
        for view in ("overview", "left_view", "right_view"):
            with self.subTest(view):
                found = find_blocks(photo(PICTURES / "goc_ban" / f"{view}.jpg"), SimCamera(self.robot, view).view)
                self.near(found, dict(yellow=YELLOW_BLOCK, red=RED_BLOCK), 2.5, 8)

    def test_den_am_lam_mat_ban_go_nga_vang_nga_do(self):
        for view in ("overview", "left_view", "right_view"):
            picture, camera = photo(PICTURES / "goc_ban" / f"{view}.jpg"), SimCamera(self.robot, view).view
            for light in (WARM, DIM, PINK):
                with self.subTest(view, light=light):
                    self.near(find_blocks(under(picture, light), camera), dict(yellow=YELLOW_BLOCK, red=RED_BLOCK), 3, 9)

    def test_mat_ban_nga_mau_ma_khong_co_khoi_thi_khong_duoc_bao_nham(self):
        camera = SimCamera(self.robot)
        for name, light in (("yellow", WARM), ("yellow", DIM), ("red", PINK)):
            with self.subTest(name, light=light):
                self.put(dict(yellow=YELLOW_BLOCK, red=RED_BLOCK) | {name: (-3000, 0, 0)})
                with self.assertRaises(Unseen):
                    find_block(under(camera.read(), light), camera.view, name)

    def test_anh_mo_phong(self):
        for shape in ((720, 1280), (360, 640)):
            camera = SimCamera(self.robot, shape=shape)
            for layout in (dict(yellow=YELLOW_BLOCK, red=RED_BLOCK), dict(yellow=(170, 120, 20), red=(300, 90, -40)),
                           dict(yellow=(300, -60, 10), red=(300, -94, 10))):  # hai khối gần sát nhau
                with self.subTest(shape=shape, **layout):
                    self.put(layout)
                    self.near(find_blocks(camera.read(), camera.view), layout, 1.5, 4)

    def test_biet_khoi_vang_dang_nam_tren_khoi_do_hay_chua(self):
        camera, rng = SimCamera(self.robot), np.random.default_rng(5)
        for x, y, turn in ((280, -110, -36), (200, 90, 10), (300, 60, 40), (170, -120, 0)):
            with self.subTest(x=x, y=y):
                self.put(dict(yellow=(-3000, 0, 0), red=(x, y, turn)))
                place(self.robot.data, "yellow", x + 2, y - 1, turn + 3)
                self.robot.data.joint("yellow").qpos[2] = CUBE_SIZE / 1000
                mujoco.mj_forward(self.robot.model, self.robot.data)
                found = find_stack(camera.read(rng), camera.view)
                self.assertIsNotNone(found)
                self.assertLess(np.hypot(found[0] - x - 2, found[1] - y + 1), 4)
                self.put(dict(yellow=(x, y, turn), red=(x - 60, y, turn)))
                self.assertIsNone(find_stack(camera.read(rng), camera.view))

    def test_biet_khoi_do_dang_nam_tren_khoi_vang(self):
        camera, rng = SimCamera(self.robot), np.random.default_rng(6)
        for x, y, turn in ((302, -42, 11), (200, 90, 10), (170, -120, 0)):
            with self.subTest(x=x, y=y):
                self.put(dict(red=(-3000, 0, 0), yellow=(x, y, turn)))
                place(self.robot.data, "red", x + 2, y - 1, turn + 3)
                self.robot.data.joint("red").qpos[2] = CUBE_SIZE / 1000
                mujoco.mj_forward(self.robot.model, self.robot.data)
                picture = camera.read(rng)
                found = find_stack(picture, camera.view, top="red")
                self.assertIsNotNone(found)
                self.assertLess(np.hypot(found[0] - x - 2, found[1] - y + 1), 4)
                self.assertIsNone(find_stack(picture, camera.view))  # không được nhầm là vàng nằm trên đỏ

    def test_khoi_vang_bi_loa_trang_mat_tren(self):
        for number in (60, 72, 78):
            self.check_web("mang_so100", number, BLOCKS)

    def test_bat_do_khong_phai_khoi_do(self):
        for number in (12, 40, 90):
            self.check_web("mang_so101", number, ["red"])

    def test_anh_rat_toi(self):
        camera, layout = SimCamera(self.robot), dict(yellow=YELLOW_BLOCK, red=RED_BLOCK)
        self.put(layout)
        self.near(find_blocks((camera.read() * 0.25).astype(np.uint8), camera.view), layout, 2, 6)

    def test_mat_tren_sang_con_mat_ben_toi(self):
        """Chỉ nhận ra mặt trên rồi coi đó là cả khối thì sẽ đoán lệch 7 mm, đủ để chồng hụt."""
        robot, layout = SO101Sim(light=False, add=add_blocks_bench), dict(yellow=(200, 60, 0), red=(180, -100, 0))
        head, model, camera = robot.model.vis.headlight, robot.model, SimCamera(robot)
        head.ambient[:], head.diffuse[:], model.light_diffuse[:], model.light_dir[:] = 0.15, 0, 0.4, (0, 0, -1)  # đèn rọi thẳng từ trên xuống
        for name, where in layout.items():
            place(robot.data, name, *where)
        robot.wait(0.1)
        self.near(find_blocks(camera.read(), camera.view), layout, 2, 6)

    def test_khong_co_khoi_thi_bao_khong_thay(self):
        camera = SimCamera(self.robot)
        self.put(dict(yellow=(-3000, 0, 0)))
        with self.assertRaisesRegex(Unseen, "khối vàng"):
            find_blocks(camera.read(), camera.view)
        self.put(dict(yellow=YELLOW_BLOCK, red=(-3000, 0, 0)))
        with self.assertRaisesRegex(Unseen, "khối đỏ"):
            find_blocks(camera.read(), camera.view)

    def test_do_vat_khac_cung_mau_vang_khong_phai_la_khoi(self):
        camera = SimCamera(self.robot)
        self.put(dict(yellow=(-3000, 0, 0)))
        for left, top, width, height in ((500, 0, 400, 60), (640, 200, 90, 90), (600, 250, 120, 12)):  # thò vào từ mép ảnh, to gấp rưỡi, dẹt
            with self.subTest(width=width, height=height):
                picture = camera.read()
                picture[top:top + height, left:left + width] = 235, 215, 35
                with self.assertRaises(Unseen):
                    find_block(picture, camera.view, "yellow")

    def test_camera_mo_phong_chup_moi_lan_mot_kieu_ma_robot_van_nhu_cu(self):
        camera, model = SimCamera(self.robot), self.robot.model
        clean, lights = camera.read(), model.light_diffuse.copy()
        messy = [camera.read(np.random.default_rng(seed)) for seed in (1, 1, 2)]
        np.testing.assert_allclose(messy[0].astype(int), messy[1], atol=10, err_msg="cùng một số thì phải ra như nhau")
        self.assertGreater(abs(messy[0].astype(int) - messy[2]).mean(), 2)
        self.assertGreater(abs(messy[0].astype(int) - clean).mean(), 2)
        np.testing.assert_array_equal(model.light_diffuse, lights, "chụp xong phải trả đèn về như cũ")
        np.testing.assert_allclose(camera.read().astype(int), clean, atol=10)

    def put(self, layout):
        for name, where in layout.items():
            place(self.robot.data, name, *where)
        self.robot.wait(0.1)

    def near(self, found, layout, distance, turn):
        for name, (x, y, yaw) in layout.items():
            self.assertLess(np.hypot(found[name][0] - x, found[name][1] - y), distance, f"{name}: thấy ở {found[name]}")
            self.assertLess(abs((found[name][2] - yaw + 45) % 90 - 45), turn, f"{name}: thấy ở {found[name]}")

    def check_web(self, folder, number, names):
        """Đáp án của ảnh trên mạng là chỗ kẹp ôm khối, người điều khiển kẹp lệch tâm vài mm nên chỉ so tới 12 mm."""
        if not (PICTURES / folder).exists():
            self.skipTest("bộ ảnh thử không nằm trong repo")
        details = json.loads((PICTURES / folder / "camera.json").read_text())
        size = details.pop("size")
        with open(PICTURES / folder / "dap_an.csv", encoding="utf-8-sig", newline="") as file:
            answer = list(csv.reader(file))[1 + number]
        for name in names:
            with self.subTest(f"{folder} {number} {name}"):
                x, y = map(float, answer[1:3] if name == "yellow" else answer[4:6])
                (found_x, found_y, _), _ = find_block(photo(PICTURES / folder / answer[0]), Camera(**details), name, size)
                self.assertLess(np.hypot(found_x - x, found_y - y), 12)


def under(picture, light):
    """Tấm ảnh đó nhưng chụp dưới đèn màu khác."""
    return np.clip(picture * np.array(light), 0, 255).astype(np.uint8)


def photo(path):
    if not path.exists():
        raise unittest.SkipTest("bộ ảnh thử không nằm trong repo")
    return cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    unittest.main()
