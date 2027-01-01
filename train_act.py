"""Luyện ACT từ các bài record.py đã ghi. Mặc định cho card 4 GB; máy thuê thì tăng --batch và --lr, thêm --backup.

Đo thử trước:   .venv\\Scripts\\python train_act.py --measure      (vài chục bước, không lưu gì, cho biết luyện hết bao lâu)
Luyện:          .venv\\Scripts\\python train_act.py                (Ctrl+C là lưu rồi dừng, chạy lại là học tiếp)
"""
import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).parent / ".torch"))  # phần mắt học sẵn (45 MB) tải về đây, không về ổ C

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

from record import CAMERAS, FOLDER, FPS, SIZE, demo_files, load, write_settings

OUT = Path(__file__).parent / "model_act"
CHUNK = 2 * FPS  # mỗi lần đoán 2 giây động tác
STEPS, BATCH, EVERY = 60_000, 8, 1000
HELD_OUT = 20  # số bài cuối để dành, không cho học, để biết model hiểu bài hay chỉ học thuộc
MEASURE = 30
LEARNING, EYES_SHARE = 3e-5, 1 / 3  # tốc độ học; phần mắt học sẵn rồi nên chỉ học bằng một phần ba
WARM_UP, FADED = 1000, 0.05  # tăng dần tốc độ học trong bấy nhiêu bước đầu, rồi giảm dần còn chừng này lúc cuối
MARKS = 40_000, 60_000, 80_000, 100_000, 125_000, 150_000  # các bước giữ riêng một bản model để chấm điểm
COPY_EVERY = 5000  # bao nhiêu bước thì chép sang chỗ cất một lần
IMAGE = {"mean": np.reshape([0.485, 0.456, 0.406], (3, 1, 1)), "std": np.reshape([0.229, 0.224, 0.225], (3, 1, 1))}  # của ImageNet
STATE, ACTION = "observation.state", "action"
EYES = {name: f"observation.images.{name}" for name in CAMERAS}
PRE, POST = "policy_preprocessor.json", "policy_postprocessor.json"  # tên file theo LeRobot


class Demos:
    """Mọi bài trong thư mục, nằm sẵn trong bộ nhớ (hình vẫn nén JPEG). Mỗi mẫu là (bài số mấy, hình số mấy)."""

    def __init__(self, folder, more=()):
        """`more` là các thư mục học thêm. Chúng xếp trước, để các bài để dành vẫn là những bài cuối của `folder`, so được với lần luyện trước."""
        self.files = []
        for place in (*more, folder):
            if not (files := demo_files(place)):
                raise SystemExit(f"Chưa có bài mẫu nào trong {place}. Chạy record.py --many 500 trước.")
            write_settings(place)  # bài ghi kiểu khác với code hiện tại thì dừng ngay
            self.files += files
        self.demos = [load(path) for path in self.files]
        self._pool = ThreadPoolExecutor(max(4, os.cpu_count() or 4))

    def samples(self, held_out, train):
        """Các mẫu của phần để học, hoặc của phần để dành."""
        cut = len(self.demos) - held_out
        if cut < 1:
            raise SystemExit(f"Mới có {len(self.demos)} bài mà đã để dành {held_out}. Ghi thêm bài mẫu.")
        return [(i, t) for i in (range(cut) if train else range(cut, len(self.demos))) for t in range(len(self.demos[i].state))]

    def stats(self, held_out):
        used = self.demos[:len(self.demos) - held_out]
        stats = {key: {"mean": (every := np.concatenate([getattr(demo, name) for demo in used])).mean(0), "std": every.std(0) + 1e-3}
                 for key, name in ((STATE, "state"), (ACTION, "action"))}
        return {**stats, **dict.fromkeys(EYES.values(), IMAGE)}

    def batch(self, samples, device="cpu"):
        def one(sample):
            demo, t = self.demos[sample[0]], sample[1]
            ahead = np.arange(t, t + CHUNK)
            return (demo.state[t], demo.action[np.minimum(ahead, len(demo.action) - 1)], ahead >= len(demo.action),
                    *(demo.picture(name, t) for name in CAMERAS))

        state, action, padding, *pictures = (np.stack(part) for part in zip(*self._pool.map(one, samples)))
        return {STATE: torch.from_numpy(state), ACTION: torch.from_numpy(action), "action_is_pad": torch.from_numpy(padding),
                **{EYES[name]: _picture(frames, device) for name, frames in zip(CAMERAS, pictures)}}


def _picture(frames, device="cpu"):
    """Đưa sang card rồi mới đổi ra số lẻ: gửi đi ít hơn bốn lần, CPU khỏi phải tính."""
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255


def make_policy(device, **changes):
    config = ACTConfig(chunk_size=CHUNK, n_action_steps=CHUNK // 2, device=device,
                       input_features={STATE: PolicyFeature(FeatureType.STATE, (6,)),
                                       **{key: PolicyFeature(FeatureType.VISUAL, (3, *SIZE)) for key in EYES.values()}},
                       output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))}, **changes)
    return ACTPolicy(config).to(device)


def _loss(policy, batch):
    with torch.autocast(policy.config.device, torch.bfloat16, enabled=policy.config.device == "cuda"):  # số gọn, đỡ nửa bộ nhớ
        return policy(batch)[0]


def _tint(batch, rng):
    """Đổi độ sáng và ngả màu một chút. Không xê dịch hình: chỗ của khối trong hình chính là điều phải học."""
    for key in EYES.values():
        shift = torch.from_numpy(rng.uniform(0.85, 1.15, (len(batch[key]), 3, 1, 1)).astype(np.float32)).to(batch[key].device)
        batch[key] = (batch[key] * shift).clamp(0, 1)
    return batch


def pace(step, steps):
    """Bước này học nhanh bằng mấy phần tốc độ đã đặt."""
    if step < (warm := min(WARM_UP, steps // 10)):
        return (step + 1) / (warm + 1)
    return FADED + (1 - FADED) * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm))) / 2


class Lesson:
    """Model đang học và mọi thứ cần để mai học tiếp."""

    def __init__(self, demos, held_out, device, model, steps=STEPS, learning=LEARNING):
        self.steps, self.speeds = steps, (learning, learning * EYES_SHARE)
        self.policy = make_policy(device, **model)
        self.pre, self.post = make_act_pre_post_processors(self.policy.config, demos.stats(held_out))
        eyes, rest = [], []
        for name, part in self.policy.named_parameters():
            (eyes if name.startswith("model.backbone") else rest).append(part)
        self.teacher = torch.optim.AdamW([dict(params=rest), dict(params=eyes)], lr=learning, weight_decay=1e-4)
        self.step, self.shares, self.best = 0, 1, float("inf")

    def learn(self, batch):
        """Một bước học. Thiếu bộ nhớ card thì chia mẻ ra tính làm nhiều phần rồi cộng lại, kết quả vẫn như một mẻ."""
        self.policy.train()
        for group, speed in zip(self.teacher.param_groups, self.speeds):
            group["lr"] = float(speed * pace(self.step, self.steps))
        while True:
            try:
                self.teacher.zero_grad(set_to_none=True)
                total, count = 0.0, len(batch[ACTION])
                for part in torch.arange(count).chunk(self.shares):
                    loss = _loss(self.policy, self.pre({key: value[part] for key, value in batch.items()})) * len(part) / count
                    loss.backward()
                    total += loss.item()
                break
            except torch.cuda.OutOfMemoryError:
                if self.shares >= len(batch[ACTION]):
                    raise SystemExit("Card hết bộ nhớ dù đã chia tới từng mẫu. Tắt bớt chương trình đang dùng card rồi chạy lại.") from None
            loss = None  # buông phần tính dở ra thì bộ nhớ card mới trống
            self.teacher.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.shares *= 2
            print(f"Card không đủ bộ nhớ, chia nhỏ mỗi mẻ thành {self.shares} phần.", flush=True)
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10)
        self.teacher.step()
        self.step += 1
        return total

    @torch.no_grad()
    def miss(self, demos, samples, batch):
        """Trên các bài để dành, lệnh đoán lệch bao nhiêu độ, tính trung bình cả sáu khớp."""
        self.policy.eval()
        wrong, count = 0.0, 0
        for start in range(0, len(samples), batch):
            asked = demos.batch(samples[start:start + batch], self.policy.config.device)
            seen = self.pre({key: value for key, value in asked.items() if key.startswith("observation")})
            guess = self.post(self.policy.predict_action_chunk(seen)).float().cpu()
            valid = ~asked["action_is_pad"]
            wrong += (guess - asked[ACTION]).abs()[valid].sum().item()
            count += int(valid.sum()) * 6
        return wrong / count

    def save(self, out, name):
        draft, place = out / f"{name}.dang_ghi", out / name
        shutil.rmtree(draft, ignore_errors=True)
        draft.mkdir(parents=True)
        self.policy.save_pretrained(draft)
        self.pre.save_pretrained(draft)
        self.post.save_pretrained(draft)
        if name == "last":
            torch.save(dict(teacher=self.teacher.state_dict(), step=self.step, best=self.best), draft / "hoc_tiep.pt")
        (draft / "buoc.json").write_text(json.dumps(self.step))
        old = out / f"{name}.cu"
        shutil.rmtree(old, ignore_errors=True)
        if place.exists():
            place.rename(old)
        draft.rename(place)
        shutil.rmtree(old, ignore_errors=True)

    def resume(self, out):
        for name in ("last", "last.cu"):  # mất điện đúng lúc đổi tên thì bản cũ vẫn còn
            if (out / name / "buoc.json").exists():
                break
        else:
            return
        device = self.policy.config.device
        self.policy.load_state_dict(ACTPolicy.from_pretrained(out / name).state_dict())
        kept = torch.load(out / name / "hoc_tiep.pt", map_location=device, weights_only=True)
        self.teacher.load_state_dict(kept["teacher"])
        self.step, self.best = kept["step"], kept["best"]


def steps_done(out):
    path = Path(out) / "last" / "buoc.json"
    return json.loads(path.read_text()) if path.exists() else 0


def _copy(source, place):
    """Chép đè một bản model vào `place`. Số bước ghi sau cùng: đang chép mà rớt mạng thì bản đó mang số 0, không ai dùng nhầm.

    Không xóa rồi tạo lại, vì trên Google Drive mỗi lần xóa là thêm 600 MB vào thùng rác.
    """
    place.mkdir(parents=True, exist_ok=True)
    (place / "buoc.json").write_text("0")
    for path in source.iterdir():
        if path.name != "buoc.json":
            shutil.copyfile(path, place / path.name)
    (place / "buoc.json").write_text((source / "buoc.json").read_text())


def _saved_at(place):
    path = place / "buoc.json"
    return json.loads(path.read_text() or "0") if path.exists() else 0


def keep_safe(out, backup):
    """Chép model đang học, model tốt nhất và nhật ký sang chỗ cất, luân phiên hai chỗ nên lúc nào cũng còn một bản lành."""
    slots = sorted((backup / "luu_0", backup / "luu_1"), key=_saved_at)
    if _saved_at(slots[1]) != _saved_at(out / "last"):
        _copy(out / "last", slots[0])
    for path in [out / "best", *out.glob("moc_[0-9]*[0-9]")]:
        if path.exists() and _saved_at(backup / path.name) != _saved_at(path):
            _copy(path, backup / path.name)
    if (out / "nhat_ky.csv").exists():
        shutil.copyfile(out / "nhat_ky.csv", backup / "nhat_ky.csv")


def bring_back(out, backup):
    """Máy mới tinh thì lấy bản cất gần nhất về để học tiếp."""
    slot = max((backup / "luu_0", backup / "luu_1"), key=_saved_at)
    if _saved_at(out / "last") or not _saved_at(slot):
        return
    _copy(slot, out / "last")
    for path in backup.iterdir():
        if path.name.startswith(("best", "moc_")) and _saved_at(path):
            _copy(path, out / path.name)
    if (backup / "nhat_ky.csv").exists():
        shutil.copyfile(backup / "nhat_ky.csv", out / "nhat_ky.csv")


def _pick(samples, step, batch, seed=0):
    """Mẻ thứ `step`: đi hết mọi mẫu theo thứ tự xáo trộn rồi mới lặp lại. Chỉ phụ thuộc `step` nên học tiếp vẫn đúng chỗ."""
    batch = min(batch, len(samples))
    each = len(samples) // batch
    lap, place = divmod(step, each)
    if getattr(_pick, "lap", None) != (seed, lap, len(samples)):
        _pick.lap, _pick.order = (seed, lap, len(samples)), np.random.default_rng([seed, lap]).permutation(len(samples))
    return [samples[i] for i in _pick.order[place * batch:(place + 1) * batch]]


def train(folder=FOLDER, out=OUT, steps=STEPS, batch=BATCH, device="cuda", every=EVERY, held_out=HELD_OUT, measure=0, more=(), model=None,
          learning=LEARNING, backup=None, copy_every=COPY_EVERY):
    """Luyện tới bước thứ `steps`. `measure` khác 0: chỉ chạy chừng đó bước để đo, không lưu gì.

    `backup` là chỗ cất thứ hai (Google Drive): cứ `copy_every` bước chép sang đó, máy mất thì chạy lại lệnh cũ là học tiếp.
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch đang cài chưa dùng được card đồ họa (cần bản CUDA).")
    out, backup = Path(out), backup and Path(backup)
    demos = Demos(folder, more)
    learn, check = demos.samples(held_out, True), demos.samples(held_out, False)
    check = [check[i] for i in np.random.default_rng(0).permutation(len(check))[:400]]
    torch.manual_seed(0)
    lesson = Lesson(demos, held_out, device, {} if model is None else model, steps, learning)
    if not measure:
        if backup:
            bring_back(out, backup)
        lesson.resume(out)
        if lesson.step >= steps:
            return print(f"Model đã học đủ {lesson.step} bước. Muốn học thêm thì tăng --steps.")
        print(f"{len(demos.demos) - held_out} bài để học, {held_out} bài để dành."
              + (f" Nay học tiếp từ bước {lesson.step}." if lesson.step else ""), flush=True)
        out.mkdir(parents=True, exist_ok=True)

    def draw(step):
        return _tint(demos.batch(_pick(learn, step, batch), device), np.random.default_rng([1, step]))

    begun, first, warm, losses = time.perf_counter(), lesson.step, None, []
    target = lesson.step + measure if measure else steps
    with ThreadPoolExecutor(1) as ahead:  # mở hình cho mẻ sau trong lúc card tính mẻ này
        waiting = ahead.submit(draw, lesson.step)
        try:
            while lesson.step < target:
                now, waiting = waiting.result(), ahead.submit(draw, lesson.step + 1)
                losses.append(lesson.learn(now))
                if lesson.step - first == min(5, target - first - 1) or warm is None:
                    warm = time.perf_counter(), lesson.step  # mấy bước đầu chậm vì còn khởi động, không tính vào tốc độ
                if not measure and (lesson.step % every == 0 or lesson.step == steps):
                    _report(lesson, demos, check, batch, out, losses, steps, warm)
                    losses = []
                if not measure and lesson.step in MARKS:
                    lesson.save(out, f"moc_{lesson.step:06}")
                if not measure and backup and (lesson.step % copy_every == 0 or lesson.step == steps):
                    if steps_done(out) != lesson.step:
                        lesson.save(out, "last")
                    keep_safe(out, backup)
        except KeyboardInterrupt:
            if not measure:
                lesson.save(out, "last")
                if backup:
                    keep_safe(out, backup)
            return print(f"\nDừng ở bước {lesson.step}." + ("" if measure else " Đã lưu, chạy lại lệnh cũ là học tiếp."))
    if measure:
        each = (time.perf_counter() - warm[0]) / max(1, lesson.step - warm[1])
        used = f"Bộ nhớ card dùng nhiều nhất {torch.cuda.max_memory_reserved() / 1e9:.1f} GB. " if device == "cuda" else ""
        print(f"{used}Mỗi bước {each:.3f} giây, {steps} bước hết khoảng {each * steps / 3600:.1f} giờ. Chưa lưu gì cả.")


def _report(lesson, demos, check, batch, out, losses, steps, warm):
    miss = lesson.miss(demos, check, batch)
    better, lesson.best = miss < lesson.best, min(miss, lesson.best)
    lesson.save(out, "last")
    if better:
        lesson.save(out, "best")
    row = {"bước": lesson.step, "sai số khi học": round(float(np.mean(losses)), 4), "lệch trên bài để dành (độ)": round(miss, 3)}
    log = out / "nhat_ky.csv"
    fresh = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as file:
        writer = csv.DictWriter(file, row)
        if fresh:
            writer.writeheader()
        writer.writerow(row)
    left = (time.perf_counter() - warm[0]) / max(1, lesson.step - warm[1]) * (steps - lesson.step) / 3600
    print(f"Bước {lesson.step}/{steps}: lệch {miss:.2f}° trên bài để dành{' (tốt nhất)' if better else ''}, còn khoảng {left:.1f} giờ", flush=True)


class Pilot:
    """Model đã luyện: đưa góc sáu khớp và hình hai camera, trả về CHUNK lệnh kế tiếp, mỗi lệnh cách nhau 1/FPS giây."""

    def __init__(self, path, device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        config = ACTConfig.from_pretrained(path)
        config.device = device
        self.policy = ACTPolicy.from_pretrained(path, config=config).to(device).eval()
        there = {"device_processor": {"device": device}}
        self.pre = PolicyProcessorPipeline.from_pretrained(path, config_filename=PRE, overrides=there)
        self.post = PolicyProcessorPipeline.from_pretrained(path, config_filename=POST, to_transition=policy_action_to_transition,
                                                            to_output=transition_to_policy_action)

    @torch.no_grad()
    def __call__(self, state, pictures):
        seen = {STATE: torch.from_numpy(np.asarray(state, np.float32))[None], **{EYES[name]: _picture(pictures[name][None]) for name in CAMERAS}}
        return self.post(self.policy.predict_action_chunk(self.pre(seen))).float().cpu().numpy()[0]


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Luyện ACT từ bài mẫu, vừa card 4 GB")
    options.add_argument("--measure", action="store_true", help="chỉ đo bộ nhớ card và thời gian, không luyện thật")
    options.add_argument("--steps", type=int, default=STEPS, help=f"học tới bước thứ mấy (mặc định {STEPS})")
    options.add_argument("--batch", type=int, default=BATCH, help=f"số mẫu mỗi bước (mặc định {BATCH})")
    options.add_argument("--lr", type=float, default=LEARNING, help=f"tốc độ học (mặc định {LEARNING})")
    options.add_argument("--backup", type=Path, help="chỗ cất thứ hai, ví dụ một thư mục trên Google Drive")
    options.add_argument("--folder", type=Path, default=FOLDER, help="thư mục bài mẫu")
    options.add_argument("--more", type=Path, nargs="*", default=(), help="các thư mục học thêm, ví dụ bai_mau_su_co")
    options.add_argument("--out", type=Path, default=OUT, help="nơi lưu model")
    options.add_argument("--held-out", type=int, default=HELD_OUT, help="số bài để dành, không cho học")
    options.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="cpu chỉ để thử code, luyện thật thì quá chậm")
    chosen = options.parse_args()
    train(chosen.folder, chosen.out, chosen.steps, chosen.batch, chosen.device, more=chosen.more, held_out=chosen.held_out, measure=MEASURE if chosen.measure else 0,
          learning=chosen.lr, backup=chosen.backup)
