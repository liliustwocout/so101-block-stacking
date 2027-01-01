"""Luyện tiếp SmolVLA (450 triệu tham số, chỉ học khoảng 100 triệu) bằng đường tính gọn, từ các bài record.py và trouble.py đã ghi.

Đo thử trước:   .venv\\Scripts\\python train_smolvla.py --measure
Luyện:          .venv\\Scripts\\python train_smolvla.py --hours 11      (hết giờ thì lưu, chạy lại là học tiếp)

Gọn ở chỗ: phần nhìn và đọc đóng băng tính riêng, không giữ gì cho lượt tính ngược; dùng attention có sẵn của PyTorch; bỏ lớp
đoán chữ; không độn câu lệnh. Kết quả vẫn như đường gốc của LeRobot, test_smolvla.py so hai đường trên model thật.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from safetensors.torch import load_file

from lesson import LEARNED, Lesson, Pilot, open_lesson, options, precision, run
from record import CAMERAS, SIZE
from train_act import ACTION, CHUNK, EYES, STATE

STEPS, BATCH = 20_000, 64
MARKS = 5000, 8000, 11_000, 14_000, 17_000, 20_000
FAST, SLOW, WARM_UP = 1e-4, 2.5e-6, 1000  # tốc độ học lúc đầu, lúc cuối và số bước tăng dần, theo LeRobot
WORDS = "Put the yellow block on the red block.\n"
BASE, READER = LEARNED / "smolvla_base", LEARNED / "smolvlm2_500m"
WIDE = 32  # model gốc nhận 32 số, SO-101 chỉ dùng 6 số đầu


def settings():
    seen = {STATE: PolicyFeature(FeatureType.STATE, (6,)),
            **{f"observation.images.camera{i + 1}": PolicyFeature(FeatureType.VISUAL, (3, *SIZE)) for i in range(len(CAMERAS))}}
    return SmolVLAConfig(chunk_size=CHUNK, n_action_steps=CHUNK // 2, input_features=seen, output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
                         vlm_model_name=str(READER), load_vlm_weights=False, num_vlm_layers=16, num_expert_layers=0, self_attn_every_n_layers=2,
                         expert_width_multiplier=0.75, attention_mode="cross_attn", prefix_length=0, device="cpu")


def original(base=BASE):
    """Model gốc của LeRobot với trọng số đã học sẵn, kiểu số như trong file: phần lớn 16 bit."""
    model = VLAFlowMatching(settings())
    kept = {name.removeprefix("model."): value for name, value in load_file(base / "model.safetensors").items()}
    model.load_state_dict(kept, strict=True, assign=True)
    model.set_requires_grad()
    model.vlm_with_expert.set_requires_grad()
    return model


def _heads(value):
    return value.view(*value.shape[:2], -1, 64)


def _attend(q, k, v, mask):
    """Mỗi đầu khóa dùng chung cho nhiều đầu hỏi. Không có `mask` nghĩa là nhìn được hết."""
    share = q.shape[2] // k.shape[2]
    q, k, v = q.transpose(1, 2), k.repeat_interleave(share, 2).transpose(1, 2), v.repeat_interleave(share, 2).transpose(1, 2)
    return F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask).transpose(1, 2).flatten(2)


def _finish(layer, x, seen):
    x = layer.self_attn.o_proj(seen.to(layer.self_attn.o_proj.weight.dtype)) + x
    return layer.mlp(layer.post_attention_layernorm(x)) + x


class Lean:
    """Ba chặng của SmolVLA: nhìn và đọc (đóng băng), góc khớp, rồi động tác. Chặng sau nhìn chặng trước, không có chiều ngược lại."""

    def __init__(self, model):
        self.model, self.body = model, model.vlm_with_expert
        self.reader, self.mover = self.body.get_vlm_model().text_model.layers, self.body.lm_expert.layers

    def _read(self, x, start, before):
        """Cho `x` đi qua các lớp đọc, đặt từ vị trí `start`. Trả về khóa và giá trị của từng lớp, đã nối sau phần `before`."""
        where = torch.arange(start, start + x.shape[1], device=x.device)[None].expand(len(x), -1)
        kept = []
        for i, layer in enumerate(self.reader):
            near, part = layer.input_layernorm(x), layer.self_attn
            q, k, v = apply_rope(_heads(part.q_proj(near)), where), apply_rope(_heads(part.k_proj(near)), where), _heads(part.v_proj(near))
            if before:
                k, v = torch.cat([before[i][0].to(k.dtype), k], 1), torch.cat([before[i][1].to(v.dtype), v], 1)
            kept.append((k, v))
            x = _finish(layer, x, _attend(q, k, v, None))
        return kept

    @torch.no_grad()
    def look(self, pictures, words):
        """Hình (0 tới 1) và câu lệnh. Phần này đóng băng nên không giữ gì cho lượt tính ngược."""
        side = self.model.config.resize_imgs_with_padding
        eyes = [self.body.embed_image(resize_with_pad(picture, side[1], side[0], pad_value=0) * 2 - 1) for picture in pictures]
        words = self.body.embed_language_tokens(words)
        x = torch.cat([*eyes, words.expand(len(eyes[0]), -1, -1).to(eyes[0].dtype)], 1) * math.sqrt(words.shape[-1])
        return self._read(x, 0, None)

    def feel(self, seen, state):
        """Thêm góc khớp vào sau hình và câu lệnh."""
        state = self.model.state_proj(F.pad(state, (0, WIDE - state.shape[-1])))[:, None]
        return self._read(state.to(seen[0][0].dtype), seen[0][0].shape[1], seen)

    def move(self, seen, orders, time):
        """Hướng phải sửa của các lệnh còn nhiễu `orders`, lúc còn `time` phần nhiễu."""
        x, _, _ = self.model.embed_suffix(orders, time)
        count, start = x.shape[1], seen[0][0].shape[1]
        here = torch.arange(count, device=x.device)[None].expand(len(x), -1)
        past = torch.ones(count, start + count, dtype=torch.bool, device=x.device).tril(start)  # lệnh sau nhìn lệnh trước
        for i, layer in enumerate(self.mover):
            near, part, (k, v) = layer.input_layernorm(x), layer.self_attn, seen[i]
            if i % self.body.self_attn_every_n_layers == 0:
                q, mine = (apply_rope(_heads(way(near)), here + start) for way in (part.q_proj, part.k_proj))
                k, v = torch.cat([k.to(mine.dtype), mine], 1), torch.cat([v.to(mine.dtype), _heads(part.v_proj(near))], 1)
                x = _finish(layer, x, _attend(q, k, v, past))
            else:
                q, kind = apply_rope(_heads(part.q_proj(near)), here), part.k_proj.weight.dtype
                x = _finish(layer, x, _attend(q, _heads(part.k_proj(k.flatten(2).to(kind))), _heads(part.v_proj(v.flatten(2).to(kind))), None))
        return self.model.action_out_proj(self.body.lm_expert.norm(x).float())


class SmolVLA(Lesson):
    kind, clip = "smolvla", 10.0

    def build(self, flow=10):
        self.flow, model = flow, original()
        model.vlm_with_expert.vlm.lm_head = None  # lớp đoán chữ, robot không dùng tới
        self.words = model.vlm_with_expert.processor.tokenizer(WORDS, return_tensors="pt")["input_ids"].to(self.device)
        for part in model.parameters():  # phần học để 32 bit, vì bước chỉnh nhỏ sẽ mất khi làm tròn 16 bit; phần đóng băng để gọn
            part.data = part.data.to(self.device, torch.float32 if part.requires_grad or self.dtype is None else self.dtype)
        for box in model.buffers():
            box.data = box.data.to(self.device)
        self.lean = Lean(model)
        return model

    def learned(self):
        return {name: part for name, part in self.policy.named_parameters() if name.split(".")[0] != "vlm_with_expert" or ".lm_expert." in name}

    def optimizer(self):
        return torch.optim.AdamW(self.learned().values(), lr=FAST, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

    def pace(self):
        warm = min(WARM_UP, self.steps // 10)
        share = (self.step + 1) / (warm + 1) if self.step < warm else (1 + math.cos(math.pi * min(1, self.step / self.steps))) / 2
        self.teacher.param_groups[0]["lr"] = FAST * share if self.step < warm else SLOW + (FAST - SLOW) * share

    def _seen(self, batch):
        mean, std = self.number(STATE)
        return self.lean.feel(self.lean.look([batch[EYES[name]] for name in CAMERAS], self.words), (batch[STATE] - mean) / std)

    def loss(self, batch, noise=None, time=None):
        mean, std = self.number(ACTION)
        orders, valid = F.pad((batch[ACTION] - mean) / std, (0, WIDE - 6)), ~batch["action_is_pad"]
        noise = torch.randn_like(orders) if noise is None else noise
        time = self.policy.sample_time(len(orders), orders.device) if time is None else time
        mixed = time[:, None, None] * noise + (1 - time[:, None, None]) * orders
        wrong = (self.lean.move(self._seen(batch), mixed, time) - (noise - orders)) ** 2
        return wrong[..., :6][valid].mean()

    def guess(self, batch, noise=None):
        x = torch.randn((len(batch[STATE]), CHUNK, WIDE), generator=noise).to(self.device)
        with self.autocast():
            seen = self._seen(batch)
            for i in range(self.flow):
                x = x - self.lean.move(seen, x, torch.full((len(x),), 1 - i / self.flow, device=self.device)).float() / self.flow
        mean, std = self.number(ACTION)
        return x[..., :6] * std + mean


def spread(demos, held_out):
    """Trung bình và độ rộng của góc khớp, lệnh trên các bài được học, như ACT."""
    stats = demos.stats(held_out)
    return {key: (stats[key]["mean"], stats[key]["std"]) for key in (STATE, ACTION)}


def pilot(path, device=None, **changes):
    return Pilot(open_lesson(SmolVLA, path, device, **changes))


if __name__ == "__main__":
    chosen = options("Luyện tiếp SmolVLA từ bài mẫu", STEPS, BATCH, "model_smolvla").parse_args()
    run(lambda demos: SmolVLA(spread(demos, chosen.held_out), chosen.device, precision(chosen.device, chosen.so), chosen.steps), chosen, MARKS)
