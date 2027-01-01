"""Phần chung khi luyện LiteVA (train_liteva.py) và SmolVLA (train_smolvla.py): đọc bài, học từng mẻ, lưu, học tiếp.

Bài mẫu, cách chia bài để dành, thứ tự mẻ và cách đổi màu hình lấy nguyên từ train_act.py, để ba model học cùng một thứ.
"""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # khỏi in bảng dài mỗi lần mở phần nhìn học sẵn
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # mọi thứ đã tải về hoc_san/, không tự lên mạng

import numpy as np
import torch

from record import CAMERAS
from train_act import (ACTION, COPY_EVERY, EYES, HELD_OUT, MEASURE, STATE, Demos, _picture, _pick, _report, _tint, bring_back, keep_safe,
                       steps_done)

HERE = Path(__file__).parent
LEARNED = HERE / "hoc_san"  # các phần đã học sẵn tải về từ Hugging Face
EVERY = 1000
KIND = "loai.json"  # ghi model thuộc loại nào, để score_model.py biết mở bằng gì
WEIGHTS, KEPT = "model.pt", "hoc_tiep.pt"
ROOM = 3.1  # GB: card 4 GB trên Windows mà dùng quá chừng này thì tràn sang RAM, chậm hẳn mà không báo
BROKEN = 50  # số bước hỏng số liên tiếp thì dừng, không luyện tiếp vô ích


def precision(device, asked="auto"):
    """Kiểu số 16 bit hợp với card. T4 không tính bf16 bằng phần cứng nên dùng fp16; CPU thì để 32 bit."""
    if asked == "auto":
        asked = "fp32" if device == "cpu" else "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[asked]


class Lesson:
    """Model đang học và mọi thứ cần để mai học tiếp. Mỗi loại model là một lớp con."""

    kind = ""  # tên loại model
    clip = 10.0  # chặn độ lớn của mỗi bước chỉnh

    def __init__(self, stats, device="cuda", dtype=None, steps=1, **options):
        self.stats, self.device, self.dtype, self.steps, self.options = stats, device, dtype, steps, options
        self.policy = self.build(**options)
        self.teacher = self.optimizer()
        self.scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
        self.step, self.shares, self.best, self.broken = 0, 1, float("inf"), 0

    # Mỗi loại model tự viết các hàm này
    def build(self, **options):
        raise NotImplementedError

    def optimizer(self):
        raise NotImplementedError

    def pace(self):
        """Đặt tốc độ học cho bước sắp tới."""
        raise NotImplementedError

    def loss(self, batch):
        raise NotImplementedError

    def guess(self, batch, noise=None):
        """Đoán CHUNK lệnh kế tiếp, tính bằng độ (kẹp tính bằng %)."""
        raise NotImplementedError

    def learned(self):
        """Tên và số của những phần thật sự được học: chỉ lưu chừng đó."""
        return {name: part for name, part in self.policy.state_dict().items()}

    # Phần chung
    def number(self, key):
        """Hai mốc dùng để thu số về cỡ quanh 0, đặt sẵn trên card."""
        return [torch.as_tensor(value, dtype=torch.float32, device=self.device) for value in self.stats[key]]

    def autocast(self):
        return torch.autocast(self.device, self.dtype or torch.bfloat16, enabled=self.dtype is not None)

    def learn(self, batch):
        """Một bước học. Thiếu bộ nhớ card thì chia mẻ ra tính làm nhiều phần rồi cộng lại, như train_act.py."""
        self.policy.train()
        self.pace()
        batch = {key: value.to(self.device) for key, value in batch.items()}
        while True:
            try:
                torch.manual_seed(self.step)  # nhiễu chỉ phụ thuộc số bước, nên dừng rồi học tiếp vẫn y như học một mạch
                self.teacher.zero_grad(set_to_none=True)
                total, count = 0.0, len(batch[ACTION])
                for part in torch.arange(count).chunk(self.shares):
                    with self.autocast():
                        loss = self.loss({key: value[part.to(self.device)] for key, value in batch.items()}) * len(part) / count
                    self.scaler.scale(loss).backward()
                    total += loss.item()
                break
            except torch.cuda.OutOfMemoryError:
                if self.shares >= len(batch[ACTION]):
                    raise SystemExit("Card hết bộ nhớ dù đã chia tới từng mẫu. Tắt bớt chương trình đang dùng card rồi chạy lại.") from None
            loss = None
            self.teacher.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.shares *= 2
            print(f"Card không đủ bộ nhớ, chia nhỏ mỗi mẻ thành {self.shares} phần.", flush=True)
        self.scaler.unscale_(self.teacher)
        size = torch.nn.utils.clip_grad_norm_([part for group in self.teacher.param_groups for part in group["params"]], self.clip)
        if self.scaler.is_enabled():
            self.scaler.step(self.teacher)  # số bị tràn thì tự bỏ qua bước này và hạ hệ số xuống
        elif torch.isfinite(size):
            self.teacher.step()
        self.scaler.update()
        self.broken = 0 if torch.isfinite(size) else self.broken + 1
        if self.broken >= BROKEN:
            raise SystemExit(f"{BROKEN} bước liền ra số hỏng (bước {self.step}). Thử lại với --so fp32 hoặc giảm tốc độ học.")
        self.step += 1
        return total

    @torch.no_grad()
    def miss(self, demos, samples, batch):
        """Trên các bài để dành, lệnh đoán lệch bao nhiêu độ: cùng cách tính với train_act.py. Nhiễu cố định để các lần so được."""
        self.policy.eval()
        while True:
            try:
                return self._miss(demos, samples, batch)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise SystemExit("Card hết bộ nhớ dù chỉ đoán từng mẫu. Tắt bớt chương trình đang dùng card rồi chạy lại.") from None
            batch = (batch + 1) // 2
            torch.cuda.empty_cache()

    def _miss(self, demos, samples, batch):
        wrong, count, noise = 0.0, 0, torch.Generator().manual_seed(0)
        for start in range(0, len(samples), batch):
            asked = demos.batch(samples[start:start + batch], self.device)
            guess = self.guess({key: asked[key].to(self.device) for key in (STATE, *EYES.values())}, noise).float().cpu()
            valid = ~asked["action_is_pad"]
            wrong += (guess - asked[ACTION]).abs()[valid].sum().item()
            count += int(valid.sum()) * 6
        return wrong / count

    def save(self, out, name):
        draft, place, old = out / f"{name}.dang_ghi", out / name, out / f"{name}.cu"
        shutil.rmtree(draft, ignore_errors=True)
        draft.mkdir(parents=True)
        torch.save({key: value.detach().cpu() for key, value in self.learned().items()}, draft / WEIGHTS)
        (draft / KIND).write_text(json.dumps({"model": self.kind, "options": self.options,
                                              "stats": {key: [np.asarray(value).tolist() for value in pair] for key, pair in self.stats.items()}}))
        if name == "last":
            torch.save(dict(teacher=self.teacher.state_dict(), scaler=self.scaler.state_dict(), step=self.step, best=self.best), draft / KEPT)
        (draft / "buoc.json").write_text(json.dumps(self.step))
        shutil.rmtree(old, ignore_errors=True)
        if place.exists():
            place.rename(old)
        draft.rename(place)
        shutil.rmtree(old, ignore_errors=True)

    def load(self, place):
        missing = set(self.learned()) ^ set(kept := torch.load(Path(place) / WEIGHTS, map_location="cpu", weights_only=True))
        if missing:
            raise ValueError(f"Model ở {place} không khớp với code: {sorted(missing)[:3]}")
        self.policy.load_state_dict(kept, strict=False)

    def resume(self, out):
        for name in ("last", "last.cu"):  # mất điện đúng lúc đổi tên thì bản cũ vẫn còn
            if (out / name / "buoc.json").exists():
                break
        else:
            return
        self.load(out / name)
        kept = torch.load(out / name / KEPT, map_location=self.device, weights_only=True)
        self.teacher.load_state_dict(kept["teacher"])
        if self.scaler.is_enabled() and kept["scaler"]:
            self.scaler.load_state_dict(kept["scaler"])
        self.step, self.best = kept["step"], kept["best"]


def train(make, folder, more, out, steps, batch, marks, device="cuda", dtype=None, every=EVERY, held_out=HELD_OUT, measure=0, hours=None,
          backup=None, copy_every=COPY_EVERY):
    """Luyện tới bước thứ `steps`. `make(demos)` tạo ra Lesson. Quá `hours` giờ thì lưu rồi dừng, chạy lại lệnh cũ là học tiếp.

    `measure` khác 0: chỉ chạy chừng đó bước để đo, không lưu gì.
    `backup` là chỗ cất thứ hai (Google Drive): cứ `copy_every` bước chép sang đó, máy mất thì chạy lại lệnh cũ là học tiếp.
    """
    begun, out, backup = time.perf_counter(), Path(out), backup and Path(backup)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch chưa dùng được card đồ họa.")
    if device == "cuda" and (whole := torch.cuda.get_device_properties(0).total_memory / 1e9) < 6:
        torch.cuda.set_per_process_memory_fraction(ROOM / whole)
    demos = Demos(folder, more)
    learn, check = demos.samples(held_out, True), demos.samples(held_out, False)
    check = [check[i] for i in np.random.default_rng(0).permutation(len(check))[:400]]  # đúng 400 mẫu mà train_act.py dùng
    torch.manual_seed(0)
    lesson = make(demos)
    if measure:
        lesson.step = steps // 2  # giữa chừng mới là lúc nặng nhất: LiteVA lúc đầu còn đóng băng phần nhìn
    else:
        if backup:
            bring_back(out, backup)
        lesson.resume(out)
        if lesson.step >= steps:
            return print(f"Model đã học đủ {lesson.step} bước.")
        print(f"{len(demos.demos) - held_out} bài để học ({len(learn)} thời điểm), {held_out} bài để dành, số {lesson.dtype or '32 bit'}."
              + (f" Nay học tiếp từ bước {lesson.step}." if lesson.step else ""), flush=True)
        out.mkdir(parents=True, exist_ok=True)

    def draw(step):
        return _tint(demos.batch(_pick(learn, step, batch), device), np.random.default_rng([1, step]))

    first, warm, losses = lesson.step, None, []
    target = lesson.step + measure if measure else steps
    with ThreadPoolExecutor(1) as ahead:  # mở hình cho mẻ sau trong lúc card tính mẻ này
        waiting = ahead.submit(draw, lesson.step)
        try:
            while lesson.step < target:
                now, waiting = waiting.result(), ahead.submit(draw, lesson.step + 1)
                losses.append(lesson.learn(now))
                if lesson.step - first == min(5, target - first - 1) or warm is None:
                    warm = time.perf_counter(), lesson.step
                if measure:
                    continue
                if lesson.step % every == 0 or lesson.step == steps:
                    _report(lesson, demos, check, batch, out, losses, steps, warm)
                    losses = []
                if lesson.step in marks:
                    lesson.save(out, f"moc_{lesson.step:06}")
                if backup and (lesson.step % copy_every == 0 or lesson.step == steps):
                    if steps_done(out) != lesson.step:
                        lesson.save(out, "last")
                    keep_safe(out, backup)
                if hours and time.perf_counter() - begun > hours * 3600 and lesson.step < steps:
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            if not measure and steps_done(out) != lesson.step:
                lesson.save(out, "last")
            if not measure and backup:
                keep_safe(out, backup)
            return print(f"\nDừng ở bước {lesson.step}." + ("" if measure else " Đã lưu, chạy lại lệnh cũ là học tiếp."), flush=True)
    if measure:
        each = (time.perf_counter() - warm[0]) / max(1, lesson.step - warm[1])
        start = time.perf_counter()
        lesson.miss(demos, check, batch)
        once = time.perf_counter() - start
        used = f"Bộ nhớ card dùng nhiều nhất {torch.cuda.max_memory_reserved() / 1e9:.1f} GB. " if device == "cuda" else ""
        print(f"{used}Mỗi bước {each:.3f} giây, mỗi lần kiểm tra {once:.0f} giây, "
              f"{steps} bước hết khoảng {(each * steps + once * (steps // every)) / 3600:.1f} giờ. "
              f"Sai số {np.mean(losses[:5]):.3f} rồi {np.mean(losses[-5:]):.3f}. Chưa lưu gì cả.")


class Pilot:
    """Model đã luyện: đưa góc sáu khớp và hình hai camera, trả về các lệnh kế tiếp. Dùng như Pilot trong train_act.py."""

    def __init__(self, lesson):
        self.lesson, self.policy = lesson, lesson.policy.eval()
        self.begin(0)

    def begin(self, number):
        """Vào cảnh số `number`: nhiễu chỉ phụ thuộc số cảnh, nên chấm lại vẫn bốc đúng nhiễu cũ."""
        self._noise = torch.Generator().manual_seed(number)

    @torch.no_grad()
    def __call__(self, state, pictures):
        device = self.lesson.device
        seen = {STATE: torch.from_numpy(np.asarray(state, np.float32))[None].to(device),
                **{EYES[name]: _picture(pictures[name][None], device) for name in CAMERAS}}
        return self.lesson.guess(seen, self._noise).float().cpu().numpy()[0]


def open_lesson(cls, path, device=None, **changes):
    """Mở một bản đã lưu để chạy, không để học tiếp."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kept = json.loads((Path(path) / KIND).read_text())
    lesson = cls(kept["stats"], device, precision(device), **{**kept["options"], **changes})
    lesson.load(path)
    lesson.teacher = None
    lesson.policy.requires_grad_(False)
    return lesson


def options(about, steps, batch, out):
    """Các lựa chọn giống nhau của hai file luyện."""
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("--measure", action="store_true", help="chỉ đo bộ nhớ card và thời gian, không luyện thật")
    parser.add_argument("--folder", type=Path, default=HERE / "bai_mau_500_moi", help="thư mục bài mẫu, 20 bài cuối để dành")
    parser.add_argument("--more", type=Path, nargs="*", default=[HERE / "bai_mau_su_co"], help="các thư mục học thêm")
    parser.add_argument("--out", type=Path, default=HERE / out, help="nơi lưu model")
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--batch", type=int, default=batch)
    parser.add_argument("--held-out", type=int, default=HELD_OUT)
    parser.add_argument("--hours", type=float, help="quá chừng này giờ thì lưu rồi dừng")
    parser.add_argument("--backup", type=Path, help="chỗ cất thứ hai, ví dụ thư mục Google Drive; máy mất thì lấy lại từ đó")
    parser.add_argument("--so", default="auto", choices=("auto", "bf16", "fp16", "fp32"), help="kiểu số lúc tính (mặc định tự chọn theo card)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    return parser


def run(make, chosen, marks, every=EVERY):
    train(make, chosen.folder, chosen.more, chosen.out, chosen.steps, chosen.batch, marks, chosen.device, every=every,
          held_out=chosen.held_out, measure=MEASURE if chosen.measure else 0, hours=chosen.hours, backup=chosen.backup)
