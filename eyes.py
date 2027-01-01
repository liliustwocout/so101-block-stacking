"""Mắt của robot: tìm khối vàng và khối đỏ trong ảnh của camera toàn cảnh.

Lấy các mảng đúng màu trong ảnh, rồi ướm khối mẫu 3 cm lên bàn, dời và xoay nó tới khi bóng của nó trùng khít với mảng màu.
Chỗ cháy sáng thì không biết màu gì, nên được nằm trong bóng của khối, miễn là khối vẫn còn đủ chỗ đúng màu.
Đèn ấm làm mặt bàn gỗ cũng ngả vàng, ngả đỏ, nên khối phải khác màu với vành bàn quanh nó mới tính.
Toạ độ giống arm.py: mm, góc tính bằng độ.
"""
import weakref
from contextlib import contextmanager

import cv2
import mujoco
import numpy as np

from bench import CUBE_SIZE
from camera import BASE, Camera, block

COLORS = {"yellow": ("khối vàng", 17, 42), "red": ("khối đỏ", 168, 8)}  # tên gọi, sắc từ đâu tới đâu trên vòng màu 0–180 của OpenCV
REACH = 100, 420  # mm, chỉ tìm trong khoảng này tính từ trục xoay đế
GOOD, ENOUGH = 0.88, 0.75  # bóng trùng khít tới GOOD thì khỏi thử cách ướm dễ dãi hơn, chưa tới ENOUGH thì coi như không thấy
# Thế nào là đúng màu: độ đậm và độ rực (0–255) ít nhất. Thử mọi mức rồi lấy mức khớp nhất: mức thấp thì thấy cả mặt khối nằm trong
# bóng tối (chỉ thấy mặt trên thì tưởng khối nằm lệch ra xa), mức cao thì tách được khối khỏi mặt bàn ngả màu.
LEVELS = (70, 18), (130, 40), (170, 40)
MANY = 12  # có quá nhiều mảng như vậy thì vân gỗ cũng đang bị tính là đúng màu: bỏ mức đó
SAME = 0.4  # vành quanh khối cùng màu quá chừng này thì đó là một mảng mặt bàn. Đo thử: quanh khối thật dưới 0,3, mảng gỗ trên 0,6
PAINTED = 0.4  # cả khối, hoặc riêng các mặt bên, phải đúng màu ít nhất chừng này: để không nhầm giấy trắng với khối bị loá


class Unseen(ValueError):
    """Không thấy khối cần tìm trong ảnh."""


def find_blocks(picture, camera, names=tuple(COLORS)):
    """Từng khối đang ở đâu trong ảnh RGB: x, y (mm) và góc xoay (độ), như look() trong bench.py. Thiếu khối nào thì báo Unseen."""
    return {name: find_block(picture, camera, name)[0] for name in names}


def find_block(picture, camera, name, size=CUBE_SIZE):
    """Chỗ của khối màu `name`: (x, y, góc xoay -45 tới 45), và bóng của nó trùng khít với ảnh tới đâu (0–1)."""
    tone, fits = cv2.split(cv2.cvtColor(picture, cv2.COLOR_RGB2HSV)), [(0, None)]
    for least in LEVELS:
        painted, burnt, tinted = _masks(tone, name, *least)
        whole = cv2.morphologyEx(painted | burnt, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        found = _fit(whole, whole, tinted, camera, size)
        if max(found, default=(0,))[0] < GOOD:  # khối dính vào thứ khác cũng cháy sáng: chỉ đòi phần đúng màu nằm trong bóng
            found += _fit(painted, painted | burnt, tinted, camera, size)
        fits += found
    score, place = max(fits, key=lambda fit: fit[0])
    if score < ENOUGH:
        raise Unseen(f"Không thấy {COLORS[name][0]} trong ảnh")
    return place, score


def find_stack(picture, camera, top="yellow", size=CUBE_SIZE):
    """Khối `top` đang nằm trên khối kia thì trả về chỗ của nó (x, y, góc xoay), không thì None.

    Ướm khối `top` ở độ cao một khối, rồi xem ngay dưới nó có màu của khối kia không. Đèn ấm làm mặt bên của khối vàng cũng ngả đỏ, nên
    còn phải xem khối kia: nó hiện trọn vẹn ở chỗ khác thì chưa chồng. Hai khối nằm dưới bàn mà dính sát nhau thì vẫn có thể nhầm, nên
    chồng xong phải so thêm với chỗ của khối dưới đã biết.
    """
    bottom = "red" if top == "yellow" else "yellow"
    above = Camera(camera.place - [0, 0, size], camera.axes, camera.focal, camera.bend)  # hạ camera xuống cũng như nâng mặt bàn lên
    try:
        place, _ = find_block(picture, above, top, size)
    except Unseen:
        return None

    def shadow(low):
        mask = np.zeros(picture.shape[:2], np.uint8)
        corners = camera.project(block(*place, size, low, low + size), picture.shape)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(corners).astype(np.int32)), 1)
        return mask

    under = shadow(0) & (1 - cv2.dilate(shadow(size), np.ones((3, 3), np.uint8)))
    colored = _masks(cv2.split(cv2.cvtColor(picture, cv2.COLOR_RGB2HSV)), bottom, *LEVELS[0])[2]
    if cv2.countNonZero(under & colored) < 0.25 * cv2.countNonZero(under):
        return None
    try:
        (x, y, _), whole = find_block(picture, camera, bottom, size)
    except Unseen:  # bị khối trên che gần hết
        return place
    return None if whole > GOOD and np.hypot(x - place[0], y - place[1]) > 1.2 * size else place


def _masks(tone, name, deep, vivid):
    """Ba mặt nạ 0/1: chỗ đúng màu, chỗ cháy sáng, và chỗ đúng màu kể cả khi nhạt đi vì sáng quá."""
    _, low, high = COLORS[name]
    hue, depth, light = tone
    right = (hue >= low) & (hue <= high) if low < high else (hue >= low) | (hue <= high)  # màu đỏ nằm vắt qua hai đầu vòng màu
    burnt = (light >= 245) & (depth < 110)
    painted = right & (depth >= deep) & (light * (depth / 255) >= vivid) & ~burnt
    return [mask.astype(np.uint8) for mask in (painted, burnt, painted | right & (depth >= max(70, 0.75 * deep)) & (light >= 200))]


def _fit(blobs, allowed, tinted, camera, size):
    """Ướm khối mẫu vào từng mảng của `blobs`: bóng của khối phải phủ hết mảng, mà chỉ phủ lên chỗ `allowed`.

    Trả về danh sách (độ trùng khít, (x, y, góc xoay)).
    """
    shape, found = blobs.shape, []
    away = np.linalg.norm(camera.place - (BASE[0] + np.mean(REACH), BASE[1], 0))
    side = size * camera.focal * shape[1] / away  # trên ảnh, cạnh khối dài khoảng chừng này pixel
    brim = np.ones([2 * round(0.2 * side) + 1] * 2, np.uint8)
    count, labels, boxes, middles = cv2.connectedComponentsWithStats(blobs)
    longest, colored = boxes[:, 2:4].max(axis=1), np.bincount(labels[tinted > 0], minlength=count)
    worth = np.flatnonzero((longest > 0.5 * side) & (longest < 3 * side) & (np.minimum(boxes[:, 4], colored) >= 0.05 * side**2))
    if len(worth) > MANY:
        return []
    for label in worth[worth > 0]:  # mảng số 0 là nền
        left, top, width, height, area = boxes[label]
        margin = int(1.8 * side)  # chỉ xét một khung nhỏ quanh mảng cho nhanh
        corner = np.maximum([left - margin, top - margin], 0)
        window = np.s_[corner[1]:top + height + margin, corner[0]:left + width + margin]
        blob, free, color = (labels[window] == label).astype(np.uint8), allowed[window], tinted[window]

        def shadow(points):
            mask = np.zeros_like(blob)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round((points - corner - 0.5) * 16).astype(np.int32)), 1, shift=4)
            return mask

        def corners(pose):
            *place, shrink = pose  # khối thật bo góc nên bóng nhỏ hơn khối mẫu vài phần trăm
            points = camera.project(block(*place, size, 0, size), shape)
            return points + (points.mean(axis=0) - points) * shrink / 100

        def lost(mask):
            """Vành quanh bóng cũng cùng màu với khối."""
            rim = cv2.dilate(mask, brim) - mask
            return cv2.countNonZero(rim & color) > SAME * cv2.countNonZero(rim)

        def overlap(pose):
            if not -6 <= pose[3] <= 14:
                return 0
            mask = shadow(corners(pose))
            return cv2.countNonZero(mask & free) / (cv2.countNonZero(mask) + area - cv2.countNonZero(mask & blob))

        around = [(0, 0), *(size * 0.6 * np.column_stack([np.cos(way := np.arange(8) * np.pi / 4), np.sin(way)]))]
        starts = [(*(camera.locate(middles[label], size / 2, shape) + step), turn, 3) for step in around for turn in (0, 30, 60)]
        starts = sorted(starts, key=overlap, reverse=True)[:3]
        if lost(shadow(corners(starts[0]))):
            continue
        near = max((_climb(overlap, start, (6, 6, 12, 4), 2) for start in starts), key=lambda fit: fit[0])[1]
        score, pose = max((_climb(overlap, near + [0, 0, turn, 0], (1, 1, 4, 1.5), 0.3) for turn in (0, 15, -15)), key=lambda fit: fit[0])

        points, (x, y, turn, _) = corners(pose), pose
        if not REACH[0] < np.hypot(x - BASE[0], y - BASE[1]) < REACH[1] or points.min() < 1 or (points > np.subtract(shape[::-1], 1)).any():
            continue
        mask = shadow(points)
        if lost(mask):
            continue
        sides = mask & (1 - shadow(points[4:]))
        seen = max(cv2.countNonZero(part & color) / max(cv2.countNonZero(part), 0.06 * cv2.countNonZero(mask)) for part in (mask, sides))
        found.append((score * min(1, seen / PAINTED), (float(x), float(y), float((turn + 45) % 90 - 45))))
    return found


def _climb(score, start, step, finest):
    """Dò từng chiều một để score(...) lớn nhất, bước nhỏ dần tới khi mọi bước đều dưới `finest`. Trả về (điểm, chỗ tốt nhất)."""
    best, step = np.array(start, float), np.array(step, float)
    top = score(best)
    while step.max() >= finest:
        moved = False
        for way in np.vstack([np.diag(step), -np.diag(step)]):
            if (value := score(best + way)) > top:
                best, top, moved = best + way, value, True
        if not moved:
            step /= 2
    return top, best


class SimCamera:
    """Camera trong mô phỏng, dùng như camera thật: read() chụp một ảnh RGB.

    `view` là camera đã căn, để đổi điểm trên ảnh ra chỗ trên bàn. Với robot thật thì phải căn mới có.
    """

    def __init__(self, robot, name="overview", shape=(720, 1280)):
        self.robot, self.name, model = robot, name, robot.model
        size = model.vis.global_
        size.offheight, size.offwidth = max(size.offheight, shape[0]), max(size.offwidth, shape[1])
        self._renderer = mujoco.Renderer(model, *shape)
        weakref.finalize(self, _retire, self._renderer).atexit = False
        eye = robot.data.camera(name)
        right, up, back = eye.xmat.reshape(3, 3).T
        self.view = Camera(eye.xpos * 1000, np.column_stack([right, -up, -back]),
                           shape[0] / shape[1] / 2 / np.tan(np.radians(model.camera(name).fovy[0]) / 2))

    def read(self, rng=None):
        """Chụp một ảnh. Có `rng` thì mỗi lần một kiểu như ngoài đời: đèn khác, ấm hay lạnh, sáng hay tối, nhoè, nhiễu, nén JPEG."""
        if rng is None:
            return self._shoot()
        with self._other_lights(rng):
            picture = self._shoot()
        warm = rng.uniform(0.85, 1.2)
        picture = picture * rng.uniform(0.7, 1.3) * rng.uniform(0.94, 1.06, 3) * (warm, 1, 1 / warm)
        picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.2, 1.5)) + rng.normal(0, rng.uniform(1, 8), picture.shape)
        _, packed = cv2.imencode(".jpg", np.clip(picture, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 95))])
        return cv2.imdecode(packed, cv2.IMREAD_COLOR)

    def _shoot(self):
        self._renderer.update_scene(self.robot.data, self.name)
        return self._renderer.render()

    @contextmanager
    def _other_lights(self, rng):
        """Đổi đèn trong lúc chụp, chụp xong trả lại như cũ."""
        model, data = self.robot.model, self.robot.data
        head = model.vis.headlight
        knobs = head.ambient, head.diffuse, model.light_dir, model.light_pos, model.light_diffuse, model.light_specular
        before = [knob.copy() for knob in knobs]
        ways = np.column_stack([rng.uniform(-0.8, 0.8, (model.nlight, 2)), -np.ones(model.nlight)])
        ways /= np.linalg.norm(ways, axis=1, keepdims=True)
        # Tổng lượng sáng chia ngẫu nhiên cho ánh sáng nền, đèn cạnh camera và từng đèn trần. Tổng quá 1,4 là mặt bàn bắt đầu cháy trắng.
        around, beside, *lamps = rng.dirichlet([3, 1, *[2] * model.nlight]) * rng.uniform(0.6, 1.6)
        changed = around, beside, ways, model.stat.center - 3 * ways, np.reshape(lamps, (-1, 1)), rng.uniform(0, 1, (model.nlight, 1))
        try:
            for knob, value in zip(knobs, changed):
                knob[:] = value
            mujoco.mj_camlight(model, data)
            yield
        finally:
            for knob, value in zip(knobs, before):
                knob[:] = value
            mujoco.mj_camlight(model, data)


def _retire(renderer):
    """Bộ vẽ hình của MuJoCo lúc đóng sẽ xoá hình của bộ nào đang được dùng. Cho nó vẽ một lần đã thì nó xoá đúng của nó."""
    renderer.render()
    renderer.close()
