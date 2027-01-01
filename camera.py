"""Camera toàn cảnh: đổi qua lại giữa điểm trên ảnh và chỗ trên bàn.

Vị trí tính bằng mm, cùng gốc với arm.py. Điểm trên ảnh tính bằng pixel, gốc ở góc trên bên trái.
"""
import cv2
import numpy as np


class Camera:
    def __init__(self, place, axes, focal, bend=0.0):
        """place  chỗ đặt camera, mm
        axes   ba cột: hướng sang phải ảnh, hướng xuống dưới ảnh, hướng nhìn
        focal  tiêu cự chia cho bề rộng ảnh, nên đổi độ phân giải vẫn đúng
        bend   độ méo của ống kính (âm là phình kiểu góc rộng)
        """
        self.place, self.axes = np.array(place, float), np.array(axes, float)
        self.focal, self.bend = float(focal), float(bend)

    def rays(self, points):
        """Điểm trên bàn hiện ra lệch khỏi giữa ảnh bao nhiêu (đơn vị: bề rộng ảnh), và cách camera bao xa."""
        seen = (np.atleast_2d(points) - self.place) @ self.axes
        flat = seen[:, :2] / seen[:, 2:]
        return self.focal * flat * (1 + self.bend * (flat**2).sum(axis=1, keepdims=True)), seen[:, 2]

    def project(self, points, shape):
        """Các điểm (mm) hiện ra ở pixel nào trên ảnh có kích thước `shape` (cao, rộng, ...)."""
        height, width = shape[:2]
        return self.rays(points)[0] * width + [width / 2, height / 2]

    def locate(self, pixel, height, shape):
        """Điểm ở độ cao `height` (mm) hiện ra đúng ở `pixel`: trả về x, y."""
        seen = (np.array(pixel, float) - [shape[1] / 2, shape[0] / 2]) / shape[1] / self.focal
        flat = seen
        for _ in range(10):  # gỡ độ méo
            flat = seen / (1 + self.bend * (flat @ flat))
        way = self.axes @ [*flat, 1]
        return (self.place + way * (height - self.place[2]) / way[2])[:2]

    def turned(self, moved, twist, zoom, bend):
        """Camera khác một chút: dời `moved` mm, xoay `twist` radian, tiêu cự nhân e^zoom, méo thêm `bend`."""
        return Camera(self.place + moved, cv2.Rodrigues(np.array(twist, float))[0] @ self.axes,
                      self.focal * np.exp(zoom), self.bend + bend)

    @classmethod
    def looking(cls, place, target, lean=0, focal=0.75):
        """Camera đặt ở `place` nhìn vào `target`, ảnh nghiêng `lean` độ."""
        ahead = np.subtract(target, place) / np.linalg.norm(np.subtract(target, place))
        right = np.cross(ahead, [0, 0, 1])
        right /= np.linalg.norm(right)
        down = np.cross(ahead, right)
        turn = np.radians(lean)
        return cls(place, np.column_stack([np.cos(turn) * right + np.sin(turn) * down,
                                           np.cos(turn) * down - np.sin(turn) * right, ahead]), focal)

    def save(self):
        return dict(place=self.place.tolist(), axes=self.axes.tolist(), focal=self.focal, bend=self.bend)


# Tìm đồ vật: thử đặt mô hình của nó khắp nơi trên bàn, chỗ nào hình chiếu trùng với ảnh nhất thì đồ vật ở đó.

RED, ORANGE = "khối đỏ", "hộp cam"
COLORS = {RED: ((168, 120, 50), (8, 255, 255)), ORANGE: ((6, 140, 80), (22, 255, 255))}  # sắc, độ đậm, độ sáng theo kiểu HSV của OpenCV
ENOUGH = 0.6  # hình chiếu và vùng màu phải trùng nhau ít nhất chừng này (0–1)
REACH = 110, 400  # mm, tay chỉ làm việc được trong khoảng này tính từ trục xoay đế
BASE = 39, 0


def colored(picture, name):
    """Chỗ nào trong ảnh có màu của vật `name`."""
    (low_hue, *low), (high_hue, *high) = COLORS[name]
    tone = cv2.cvtColor(picture, cv2.COLOR_RGB2HSV)
    if low_hue > high_hue:  # màu đỏ nằm vắt qua hai đầu vòng màu
        mask = cv2.inRange(tone, (low_hue, *low), (180, *high)) | cv2.inRange(tone, (0, *low), (high_hue, *high))
    else:
        mask = cv2.inRange(tone, (low_hue, *low), (high_hue, *high))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def block(x, y, turn, size, low, high):
    """Tám góc của khối hộp vuông cạnh `size`, từ độ cao `low` tới `high`."""
    corners = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]) * size / 2
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    around = corners @ [[cos, sin], [-sin, cos]] + [x, y]
    return np.array([(*corner, height) for height in (low, high) for corner in around])


def ring(x, y, radius, height, steps=72):
    angles = np.arange(steps) * 2 * np.pi / steps
    return np.column_stack([x + radius * np.cos(angles), y + radius * np.sin(angles), np.full(steps, height)])


def find_block(picture, camera, name, size, low, high, seen_through=None):
    """x, y, góc xoay của khối vuông màu `name`, và nó trùng với ảnh tới đâu (0–1).

    `seen_through` là đường viền (pixel) mà mình nhìn xuyên qua mới thấy khối, ví dụ miệng thau.
    """
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(colored(picture, name))
    smallest = 0.25 * (size * camera.focal * picture.shape[1] / np.linalg.norm(camera.place)) ** 2
    best = (0, 0, 0), 0
    for label in range(1, count):
        left, top, width, height, area = boxes[label]
        x, y = camera.locate((left + width / 2, top + height / 2), (low + high) / 2, picture.shape)
        if area < smallest or not REACH[0] < np.hypot(x - BASE[0], y - BASE[1]) < REACH[1]:
            continue
        margin = max(width, height)  # chỉ xét một khung nhỏ quanh vùng màu cho nhanh
        corner = np.maximum([left - margin, top - margin], 0)
        window = (labels[corner[1]:top + height + margin, corner[0]:left + width + margin] == label).astype(np.uint8)
        opening = np.ones_like(window)
        if seen_through is not None:
            opening[:] = 0
            _fill(opening, seen_through - corner)

        def overlap(pose, dark):
            """Hình chiếu của khối đặt ở `pose` trùng với vùng màu tới đâu. Các mặt bên `dark` tối quá nên coi như không có màu."""
            *place, shrink = pose  # khối thật bo góc nên nhỏ hơn mô hình góc nhọn vài phần trăm
            if not -4 <= shrink <= 14:
                return 0
            points = camera.project(block(*place, size, low, high), picture.shape) - corner
            middle, shape = points.mean(axis=0), np.zeros_like(window)
            points = middle + (points - middle) * (1 - shrink / 100)
            _fill(shape, points[4:])
            for side in range(4):
                face = points[[side, (side + 1) % 4, (side + 1) % 4 + 4, side + 4]]
                if side not in dark and _faces_us(face):
                    _fill(shape, face)
            shape &= opening
            return np.count_nonzero(shape & window) / max(1, np.count_nonzero(shape | window))

        for turn in (0, 30, 60):
            for dark in ((), (0,), (1,), (2,), (3,), (0, 1, 2, 3)):
                found = _climb(lambda pose: overlap(pose, dark), (x, y, turn, 4), (12, 12, 12, 4), 3)
                if found[1] > best[1]:
                    best = _climb(lambda pose: overlap(pose, dark), found[0], (2, 2, 4, 2), 0.2)
    (x, y, turn, _), score = (*best[0], 0)[:4], best[1]
    if score < ENOUGH:
        raise ValueError(f"Không thấy {name} trong ảnh")
    return (x, y, (turn + 45) % 90 - 45), score


def _faces_us(face):
    """Mặt bên này quay về phía camera hay quay đi: nhìn chiều vòng của bốn góc trên ảnh."""
    (x1, y1), (x2, y2) = face[1] - face[0], face[2] - face[0]
    return x1 * y2 - y1 * x2 > 0


def find_bowl(picture, camera, near, rims):
    """x, y của thau: các vòng ở miệng thau `rims` (bán kính, độ cao) phải nằm đúng trên nét trong ảnh.

    `near` là một điểm trong lòng thau.
    """
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def edge(blur):
        """Hàm chấm điểm 0–1: nét ảnh chạy dọc theo các vòng rõ tới đâu. `blur` lớn thì dò từ xa cũng thấy, nhỏ thì chuẩn."""
        soft = cv2.GaussianBlur(gray, (0, 0), blur)
        slope = cv2.Sobel(soft, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(soft, cv2.CV_32F, 0, 1) / 8

        def score(pose):
            total = 0
            for radius, height in rims:
                points = camera.project(ring(*pose, radius, height), picture.shape).astype(np.float32)
                along = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
                across = np.column_stack([-along[:, 1], along[:, 0]]) / np.linalg.norm(along, axis=1, keepdims=True)
                steep = [cv2.remap(way, points[:, 0:1], points[:, 1:2], cv2.INTER_LINEAR)[:, 0] for way in slope]
                total += np.minimum(abs(steep[0] * across[:, 0] + steep[1] * across[:, 1]) / 8, 1).mean()
            return total / len(rims)

        return score

    around = np.arange(-60, 61, 4)
    spots = [(near[0] + dx, near[1] + dy) for dx in around for dy in around if np.hypot(dx, dy) < 60]
    starts = sorted(spots, key=edge(2.5), reverse=True)[:8]
    return max((_climb(edge(1.2), start, (4, 4), 0.2) for start in starts), key=lambda found: found[1])


def _fill(mask, outline):
    cv2.fillConvexPoly(mask, np.round(np.asarray(outline) * 16).astype(np.int32), 1, shift=4)


def _climb(score, start, step, finest):
    """Dò từng chiều một để score(...) lớn nhất, bước nhỏ dần tới `finest`. Trả về (chỗ tốt nhất, điểm)."""
    best, step = np.array(start, float), np.array(step, float)
    top = score(best)
    while step.max() >= finest:
        moved = False
        for way in np.vstack([np.diag(step), -np.diag(step)]):
            if (value := score(best + way)) > top:
                best, top, moved = best + way, value, True
        if not moved:
            step /= 2
    return tuple(best.tolist()), float(top)
