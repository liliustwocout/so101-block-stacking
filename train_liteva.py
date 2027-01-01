"""Luyện LiteVA (model nhỏ khoảng 9,5 triệu tham số) từ các bài record.py và trouble.py đã ghi.

Đo thử trước:   .venv\\Scripts\\python train_liteva.py --measure
Luyện:          .venv\\Scripts\\python train_liteva.py --hours 11      (hết giờ thì lưu, chạy lại là học tiếp)

Phần lõi trong va_model/ chép nguyên từ github.com/aitu-tech/LiteVA (Apache 2.0, bản 6b9b803). Khác bản trong bài báo: 2 camera,
6 khớp, một việc, đoán 20 lệnh, chỉ nhìn góc khớp hiện tại, hình 320 x 256 thay vì 224 x 224 để không méo và không mờ khối.
"""
import numpy as np
import torch
import torch.nn.functional as F

from lesson import LEARNED, Lesson, Pilot, open_lesson, options, precision, run
from record import CAMERAS
from train_act import ACTION, CHUNK, EYES, IMAGE, STATE
from va_model import PolicyBatch, PolicyConfig, VisionActionPolicy

STEPS, BATCH = 150_000, 32
MARKS = 40_000, 60_000, 80_000, 100_000, 125_000, 150_000  # giống ACT
SHAPE, GRID = (256, 320), (8, 10)  # cạnh hình phải chia hết cho 32
HEAD, EYES_PACE = 5e-5, 1e-5  # tốc độ học theo bài báo
WARM_UP, EYES_WAIT = 1000, 5000  # tăng dần tốc độ; phần nhìn học sẵn đứng yên lúc đầu


def settings(**changes):
    """Cấu hình theo configs/liteva.yaml, đổi phần thuộc về robot này."""
    views = len(CAMERAS)
    plan = dict(d_model=192, num_tasks=1, task_tokens=1, state_dim=6, state_tokens=2, n_history=1, state_history_routing="prior_only",
                action_dim=6, action_horizon=CHUNK, action_prefix=0,
                vision=dict(backbone="convnext_v2_atto", num_views=views, tokens_per_view=GRID[0] * GRID[1], grid_size=GRID,
                            pretrained=True, weights_path=str(LEARNED / "convnext-v2-atto"), freeze_backbone=False, dropout=0.1),
                mot=dict(num_layers=5, num_heads=6, dim_feedforward=768, dropout=0.1, state_mode="action_shared", time_conditioning="adaln_zero"),
                flow=dict(num_inference_steps=10, time_beta_alpha=1.5, time_beta_beta=1.0, time_min=0.001, loss="l1"),
                source_prior=dict(mode="mean", hidden_dim=256, align_loss_weight=0.1))
    for key, value in changes.items():
        plan[key] = {**plan[key], **value} if isinstance(value, dict) else value
    return PolicyConfig.from_mapping(plan)


def bounds(demos, held_out):
    """Mốc 1% và 99% của góc khớp và lệnh trên các bài được học, như bài báo."""
    used = demos.demos[:len(demos.demos) - held_out]
    return {key: np.percentile(np.concatenate([getattr(demo, name) for demo in used]), (1, 99), axis=0) for key, name in ((STATE, "state"), (ACTION, "action"))}


class LiteVA(Lesson):
    kind, clip = "liteva", 1.5

    def build(self, flow=10, **changes):
        self.flow = flow
        return VisionActionPolicy(settings(**changes)).to(self.device)

    def optimizer(self):
        eyes, rest = [], []
        for name, part in self.policy.named_parameters():
            (eyes if name.startswith("vision_expert.backbone.") else rest).append(part)
        return torch.optim.AdamW([dict(params=rest), dict(params=eyes)], lr=HEAD, weight_decay=1e-4)

    def pace(self):
        warm, wait = min(WARM_UP, self.steps // 10), min(EYES_WAIT, self.steps // 30)
        self.policy.vision_expert.backbone.requires_grad_(self.step >= wait)
        for group, speed in zip(self.teacher.param_groups, (HEAD, EYES_PACE)):
            group["lr"] = speed * min(1, (self.step + 1) / max(1, warm))

    def shrink(self, key, value):
        low, high = self.number(key)
        return (value - low) / (high - low + 1e-6) * 2 - 1

    def _batch(self, batch, **more):
        mean, std = (torch.as_tensor(IMAGE[key], dtype=torch.float32, device=self.device) for key in ("mean", "std"))
        eyes = [(F.interpolate(batch[EYES[name]], SHAPE, mode="bilinear", align_corners=False) - mean) / std for name in CAMERAS]
        return PolicyBatch(images=torch.stack(eyes, 1), state=self.shrink(STATE, batch[STATE]),
                           task_id=torch.zeros(len(batch[STATE]), dtype=torch.long, device=self.device), **more)

    def loss(self, batch):
        return self.policy(self._batch(batch, actions=self.shrink(ACTION, batch[ACTION]), action_pad_mask=batch["action_is_pad"])).loss

    def guess(self, batch, noise=None):
        start = torch.randn((len(batch[STATE]), CHUNK, 6), generator=noise).to(self.device)
        with self.autocast():
            orders = self.policy.sample_actions(self._batch(batch), noise=start, num_steps=self.flow).float()
        low, high = self.number(ACTION)
        return (orders + 1) / 2 * (high - low + 1e-6) + low


def pilot(path, device=None, **changes):
    return Pilot(open_lesson(LiteVA, path, device, vision={"pretrained": False}, **changes))


if __name__ == "__main__":
    chosen = options("Luyện LiteVA từ bài mẫu", STEPS, BATCH, "model_liteva").parse_args()
    run(lambda demos: LiteVA(bounds(demos, chosen.held_out), chosen.device, precision(chosen.device, chosen.so), chosen.steps), chosen, MARKS)
