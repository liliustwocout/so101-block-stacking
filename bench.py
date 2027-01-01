"""Góc bàn thật dựng theo ảnh: tay SO-101 xanh, camera toàn cảnh, và một trong hai bộ đồ vật:
- hai khối vuông vàng, đỏ nằm trên bàn (add_blocks_bench, dùng trong stack.py);
- thau inox đựng khối đỏ, hộp cam có hốc để đặt khối vào (add_bench, dùng trong bowl_to_box.py).

Các con số ngay dưới đây đo từ ảnh: đồ vật sai khoảng 2 mm, chỗ đứng của camera khoảng 3 cm. Đo lại bằng thước thì sửa ở đây.
Toạ độ giống arm.py: mm, x ra trước, y sang trái, z là độ cao so với mặt bàn, góc tính bằng độ.
"""
from pathlib import Path

import mujoco
import numpy as np

from sim import load_scene

TABLE = (-23, 577, -795, 385)  # bốn mép bàn: x gần robot, x xa, y bên phải, y bên trái
BOWL = (250, 119)  # tâm thau
BOWL_FLOOR, BOWL_RIM = 11, 94  # độ cao đáy trong và miệng thau
CUBE = (243, 113, 22)  # tâm khối đỏ và góc xoay
CUBE_SIZE = 30
CUBE_HEIGHT = BOWL_FLOOR + CUBE_SIZE / 2  # tâm khối khi nằm dưới đáy thau
BOX = (327, -154, -16.5)  # tâm hộp cam và góc xoay
BOX_SIZE = 38  # hộp cao bằng rộng
BOX_FLOOR = 22  # độ cao đáy hốc trong hộp: hốc sâu 16 nên khối đỏ nằm trong đó vẫn nhô lên khỏi miệng 14
POCKET = 33.6, 30.7  # hốc rộng ở miệng và ở đáy: loe ra cho dễ thả, xuống tới đáy thì vừa khít khối đỏ
YELLOW_BLOCK, RED_BLOCK = (308, -6, -5), (280, -110, -36)  # hai khối trong ảnh chụp từ camera toàn cảnh, cũng cạnh CUBE_SIZE
MASS = {"bowl": 0.3, "cube": 0.02, "box": 0.016}  # kg, đoán theo vật liệu
# Camera toàn cảnh: đứng ở đâu, giữa hình là điểm nào trên bàn (x, y), nghiêng qua bên bao nhiêu, góc nhìn theo chiều dọc hình.
OVERVIEW = (-88, -103, 635), (222, -81), -5.8, 41
# Hai ảnh chụp cùng góc bàn từ bên trái và bên phải robot, viết như OVERVIEW. Robot không có hai camera này, chỉ để người xem.
SIDES = {"left_view": ((-48, 407, 535), (232, -47), -2.1, 41.1), "right_view": ((-69, -538, 497), (358, -103), -6.6, 44.1)}

# Đường sinh (bán kính, độ cao) của thau: từ tâm đáy ngoài lên miệng rồi vòng vào tâm đáy trong.
BOWL_PROFILE = [(0, 1), (36, 1), (40, 0), (49, 1.7), (57, 7), (62.5, 15), (64.2, 25), (65.9, 81), (67.3, 83), (67.8, 90),
                (72.9, 91.5), (72.9, 93.5), (72, 94), (67.2, 94), (66.6, 83), (65.2, 81), (63.6, 25), (62.3, 19),
                (58.5, 13.5), (52, 11), (32, 11), (30, 10), (27, 10), (25, 11), (0, 11)]

# Phần nền, chỉ để nhìn.
VIEW = 0, -64, 0.65, (0.22, -0.09, 0)  # cửa sổ mở ra là đứng ở chỗ camera toàn cảnh, viết như VIEW trong view.py
WHITE_ARM = (-4, -421, 1), (3, -105, 89, 82, -127, 0)  # tay SO-101 trắng: chỗ đứng và tư thế
HOLE = (456, 232)  # lỗ luồn dây trên bàn
BLUE, JAW_BLUE, WHITE = (0.2, 0.68, 0.92, 1), (0.22, 0.56, 0.9, 1), (0.88, 0.9, 0.9, 1)
RED, ORANGE, YELLOW = (0.62, 0.09, 0.12, 1), (1, 0.55, 0.16, 1), (0.93, 0.86, 0.12, 1)
DARK, LAMINATE = (0.05, 0.05, 0.07, 1), (0.7, 0.62, 0.55, 1)
PICTURES = Path(__file__).parent / "models" / "bench"  # vân gỗ, rèm và ánh thép cắt từ ảnh chụp góc bàn

VISUAL = dict(contype=0, conaffinity=0, group=2)  # chỉ để nhìn
SOLID = dict(group=3, mass=0)  # chỉ để va chạm, cửa sổ giấu đi
MESH, PLANE, CYLINDER, SOLID_BOX, CAPSULE = (getattr(mujoco.mjtGeom, f"mjGEOM_{name}")
                                             for name in ("MESH", "PLANE", "CYLINDER", "BOX", "CAPSULE"))


def add_bench(spec):
    """Dựng góc bàn có thau và hộp quanh robot: SO101Sim(add=add_bench)."""
    _desk(spec)
    _cube(spec)
    add_obstacles(spec)


def add_blocks_bench(spec):
    """Dựng góc bàn chỉ có hai khối vuông quanh robot: SO101Sim(add=add_blocks_bench)."""
    _desk(spec)
    add_blocks(spec)
    for name, view in SIDES.items():
        _camera(spec, name, *view)


def add_obstacles(spec):
    """Riêng thau và hộp, để tay biết mà né: Arm(robot, add=add_obstacles)."""
    _bowl(spec)
    _box(spec)


def add_blocks(spec):
    """Riêng khối vàng và khối đỏ, để tay biết mà né: Arm(robot, add=add_blocks). Gốc của mỗi khối nằm giữa mặt đáy."""
    half = CUBE_SIZE / 2000
    for name, where, color in (("yellow", YELLOW_BLOCK, YELLOW), ("red", RED_BLOCK, RED)):
        block = _free_body(spec, name, (*where[:2], 0), where[2])
        block.add_geom(type=SOLID_BOX, pos=[0, 0, half], size=[half] * 3, mass=MASS["cube"], rgba=color)


def place(data, name, x, y, yaw=0):
    """Dời thau, hộp, khối vàng, khối đỏ tới chỗ khác trên bàn, hoặc khối `cube` tới chỗ khác dưới đáy thau."""
    joint, height = data.joint(name), CUBE_HEIGHT if name == "cube" else 0
    joint.qpos[:] = x / 1000, y / 1000, height / 1000, *_turn(yaw)
    joint.qvel[:] = 0


def look(data, names=("cube", "bowl", "box")):
    """Các đồ vật đang ở đâu: x, y (mm) và góc xoay (độ). Với robot thật thì phải nhờ camera hoặc thước."""
    poses = {name: data.joint(name).qpos for name in names}
    return {name: (pose[0] * 1000, pose[1] * 1000, np.degrees(2 * np.arctan2(pose[6], pose[3]))) for name, pose in poses.items()}


def _desk(spec):
    """Tay xanh, mặt bàn, phần nền và camera toàn cảnh: thứ gì đặt trên bàn thì thêm sau."""
    for material in spec.materials:
        if "sts3215" not in material.name:
            material.rgba = JAW_BLUE if "moving_jaw" in material.name else BLUE
    _table(spec)
    _background(spec)
    _camera(spec, "overview", *OVERVIEW)  # camera trên đầu tay thì mô hình robot có sẵn, tên là wrist_cam


def _table(spec):
    """Mặt phẳng có sẵn trong scene.xml, thu lại bằng đúng mặt bàn 60 × 118 cm."""
    x0, x1, y0, y1 = np.array(TABLE) / 1000
    middle, half = [(x0 + x1) / 2, (y0 + y1) / 2], [(x1 - x0) / 2, (y1 - y0) / 2]
    _picture(spec, "wood", texrepeat=[2 * half[0] / 0.25, 2 * half[1] / 0.416])  # một ô vân gỗ rộng 25 × 41,6 cm
    top = spec.geom("floor")
    top.pos, top.size, top.material = [*middle, 0], [*half, 0.05], "wood"
    spec.worldbody.add_geom(type=SOLID_BOX, pos=[*middle, -0.0115], size=[*half, 0.011], rgba=LAMINATE, **VISUAL)


def _bowl(spec):
    bowl = _free_body(spec, "bowl", (*BOWL, 0))
    _picture(spec, "bowl", specular=0.6, shininess=0.8)
    _vessel(spec, "bowl", BOWL_PROFILE)
    bowl.add_geom(type=MESH, meshname="bowl", material="bowl", mass=MASS["bowl"], **VISUAL)
    # MuJoCo coi vật nào va chạm cũng đặc và lồi, nên lòng thau phải ghép từ nhiều tấm phẳng.
    for radius, bottom in ((40, 0), (52, 5)):
        bowl.add_geom(type=CYLINDER, size=[radius / 1000, (BOWL_FLOOR - bottom) / 2000, 0],
                      pos=[0, 0, (BOWL_FLOOR + bottom) / 2000], **SOLID)
    for low, high in (((52, BOWL_FLOOR), (63, 23)), ((63, 23), (65.5, 91)), ((66, BOWL_RIM), (73, BOWL_RIM - 0.1))):
        _wall_ring(bowl, np.array(low), np.array(high))


def _wall_ring(body, low, high, pieces=24, thick=3):
    """Một vòng tấm phẳng, mặt trong của mỗi tấm chạy từ `low` tới `high` (bán kính, độ cao)."""
    length = np.linalg.norm(high - low)
    up = (high - low) / length
    out = np.array([up[1], -up[0]])
    middle = (low + high) / 2 + out * thick / 2
    size = np.array([thick, 2 * max(low[0], high[0]) * np.tan(np.pi / pieces), length]) / 2000
    for turn in np.arange(pieces) * 2 * np.pi / pieces:
        spin = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
        axes = spin @ np.array([[out[0], 0, up[0]], [0, 1, 0], [out[1], 0, up[1]]])
        body.add_geom(type=SOLID_BOX, size=size, pos=spin @ [middle[0], 0, middle[1]] / 1000, quat=_quat(axes), **SOLID)


def _cube(spec):
    cube = _free_body(spec, "cube", (*CUBE[:2], CUBE_HEIGHT), CUBE[2])
    cube.add_geom(type=SOLID_BOX, size=[CUBE_SIZE / 2000] * 3, mass=MASS["cube"], rgba=RED)


def _box(spec):
    box = _free_body(spec, "box", (*BOX[:2], 0), BOX[2])
    out, (mouth, bottom) = BOX_SIZE / 2, np.array(POCKET) / 2
    edge = 0.4  # vát nhỏ ở các mép để ánh sáng gãy góc như thật
    _vessel(spec, "box", [(0, 0), (out - edge, 0), (out, edge), (out, BOX_SIZE - edge), (out - edge, BOX_SIZE), (mouth + edge, BOX_SIZE),
                          (mouth, BOX_SIZE - edge), (bottom, BOX_FLOOR + 1), (bottom - 1, BOX_FLOOR), (0, BOX_FLOOR)], core=out - 4.5)
    box.add_geom(type=MESH, meshname="box", rgba=ORANGE, mass=MASS["box"], **VISUAL)
    for side in (-13, 13):  # hai lỗ nhỏ dưới đáy hốc
        box.add_geom(type=CYLINDER, size=[0.0011, 0.0001, 0], pos=[0.0124, side / 1000, BOX_FLOOR / 1000], rgba=[0.3, 0.05, 0, 1], **VISUAL)
    box.add_geom(type=SOLID_BOX, size=np.array([out, out, BOX_FLOOR / 2]) / 1000, pos=[0, 0, BOX_FLOOR / 2000], **SOLID)
    _wall_ring(box, np.array([bottom, BOX_FLOOR]), np.array([mouth, BOX_SIZE]), pieces=4, thick=out - mouth)


def _camera(spec, name, place, target, lean, fovy):
    """Camera đứng yên. Bốn số cuối viết như OVERVIEW."""
    back = np.subtract(place, (*target, 0))  # camera của MuJoCo nhìn ngược chiều trục z của nó
    right = np.cross([0, 0, 1], back)
    axes = np.column_stack([right, np.cross(back, right), back])
    quaternion = np.zeros(4)
    mujoco.mju_mulQuat(quaternion, _quat(axes / np.linalg.norm(axes, axis=0)), _turn(lean))
    spec.worldbody.add_camera(name=name, pos=np.array(place) / 1000, quat=quaternion, fovy=fovy)


def _background(spec):
    """Ánh sáng, rèm xanh, tay trắng, kẹp bàn và vài món lặt vặt: chỉ để nhìn."""
    spec.stat.center, spec.stat.extent = [0.25, 0, 0.1], 0.6
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.42] * 3, [0.28] * 3
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for light, way in zip(spec.lights, ([0.3, 0.05, -1], [-0.05, -0.2, -1])):
        # MuJoCo chỉ tính bóng quanh trục của đèn, nên phải đặt đèn sao cho trục đi qua giữa bàn.
        light.pos, light.dir, light.diffuse = spec.stat.center - 3 * np.array(way), way, [0.2] * 3

    def item(shape, place, size, color, on=spec.worldbody, **more):
        on.add_geom(type=shape, pos=np.array(place) / 1000, size=np.array(size) / 1000, rgba=color, **VISUAL, **more)

    far, right, left = TABLE[1] + 10, TABLE[2] - 10, TABLE[3] + 10
    _picture(spec, "curtain", emission=0.3)
    _surface(spec, "curtain", np.array([[(-300, right, z), (far, right, z), (far, left, z), (25, left, z)] for z in (560, -20)]))
    spec.worldbody.add_geom(type=MESH, meshname="curtain", material="curtain", **VISUAL)
    item(PLANE, (0, 0, -720), (2000, 2000, 50), DARK)

    _vessel(spec, "hole", [(34.3, 0), (33.5, 2), (29, 2.5), (25.7, 0.5)])
    spec.worldbody.add_geom(type=MESH, meshname="hole", pos=[HOLE[0] / 1000, HOLE[1] / 1000, 0], rgba=[0.35, 0.55, 0.53, 1], **VISUAL)
    item(CYLINDER, (*HOLE, 0), (26, 0.4, 0), DARK)

    for start, end in (((-2, 42, 27), (-25, 42, 31)), ((-25, 42, 31), (-40, 42, -40)), ((-40, 42, -40), (-38, 42, -130))):
        spec.worldbody.add_geom(type=CAPSULE, fromto=np.array([*start, *end]) / 1000, size=[0.008, 0, 0], rgba=DARK, **VISUAL)
    item(SOLID_BOX, (-33, 0, 50), (1, 21, 17), (0.05, 0.09, 0.14, 1))  # mạch điều khiển sau lưng đế, hai đầu cắm
    item(SOLID_BOX, (-39, 8, 40), (6, 8, 7), WHITE)
    item(SOLID_BOX, (-38, -5, 58), (5, 4, 3), (0.85, 0.8, 0.3, 1))
    item(SOLID_BOX, (-1, 76.6, -46.3), (13, 4.5, 0.6), WHITE, on=spec.body("camera_mount"), mass=0, quat=[0.95828, -0.285792, -0.001556, 0.004547])
    _white_arm(spec)


def _white_arm(spec):
    """Chép hình tay SO-101 thứ hai, đứng im ở một tư thế."""
    (x, y, turn), pose = WHITE_ARM
    other = load_scene()
    other.body("base").pos[:2], other.body("base").quat = [x / 1000, y / 1000], _turn(turn)
    model = other.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = np.radians(pose)
    mujoco.mj_kinematics(model, data)
    for part in other.geoms:
        if part.classname.name == "visual":
            body = data.body(part.parent.name)
            place, quaternion = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(place, part.pos, body.xquat)
            mujoco.mju_mulQuat(quaternion, body.xquat, part.quat)
            spec.worldbody.add_geom(type=MESH, meshname=part.meshname, pos=body.xpos + place, quat=quaternion,
                                    rgba=(0.1, 0.1, 0.1, 1) if "sts3215" in part.meshname else WHITE, **VISUAL)


def _free_body(spec, name, place, turn=0):
    body = spec.worldbody.add_body(name=name, pos=np.array(place) / 1000, quat=_turn(turn))
    body.add_freejoint(name=name)
    return body


def _picture(spec, name, **look):
    """Vật liệu cùng tên với ảnh PNG trong models/bench."""
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(PICTURES / f"{name}.png"))
    spec.add_material(name=name, **look).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name


def _vessel(spec, name, profile, core=0, steps=96):
    """Vỏ rỗng: quét đường sinh quanh trục đứng. Có `core` thì thành hộp vuông bo góc thay vì tròn."""
    turn = (np.arange(steps + 1) + 0.5) * 2 * np.pi / steps
    way = np.column_stack([np.cos(turn), np.sin(turn)])
    _surface(spec, name, np.array([np.column_stack([min(core, r) * np.sign(way) + max(r - core, 0) * way, np.full(steps + 1, z)])
                                   for r, z in profile]))


def _surface(spec, name, points):
    """Lưới điểm (hàng, cột, xyz) thành một mặt cong; ảnh dán lên trải đều theo chiều dài."""
    rows, columns = points.shape[:2]
    corner = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()[:, None]
    along = [np.linalg.norm(np.diff(points, axis=axis), axis=2).mean(axis=1 - axis).cumsum() for axis in (0, 1)]
    v, u = (np.concatenate([[0], lengths]) / lengths[-1] for lengths in along)
    mesh = spec.add_mesh(name=name, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    mesh.uservert = (points / 1000).ravel()
    mesh.userface = np.concatenate([corner + [0, 1, columns + 1], corner + [0, columns + 1, columns]]).ravel()
    mesh.usertexcoord = np.stack(np.meshgrid(u, v), axis=-1).ravel()


def _turn(degrees):
    half = np.radians(degrees) / 2
    return [np.cos(half), 0, 0, np.sin(half)]


def _quat(axes):
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, axes.ravel())
    return quaternion
