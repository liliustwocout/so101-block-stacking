"""LiteVA ra cả đoạn lệnh trong một lần tính và học bằng sai số L1 như ACT, thay vì khử nhiễu 10 lần.

Đo thử trước:   .venv\\Scripts\\python train_liteva_once.py --measure
Luyện:          .venv\\Scripts\\python train_liteva_once.py --hours 11      (hết giờ thì lưu, chạy lại là học tiếp)

Chỉ đổi cách ra lệnh, để biết phần đó của ACT có ích tới đâu. Khung, phần nhìn, số liệu, số bước và tốc độ học giữ nguyên của train_liteva.py.
Không mang theo phần VAE của ACT: lúc lái ACT cũng đặt nó bằng 0.
"""
import torch

from lesson import Pilot, open_lesson, options, precision, run
from train_act import ACTION, CHUNK
from train_liteva import BATCH, MARKS, STEPS, LiteVA, bounds, settings
from va_model import VisionActionPolicy


class LiteVAOnce(LiteVA):
    kind = "liteva_once"

    def build(self, **changes):
        return VisionActionPolicy(settings(source_prior={"mode": "gaussian"}, **changes)).to(self.device)  # bỏ phần đoán điểm xuất phát của nhiễu

    def _orders(self, batch):
        """Chỗ của lệnh nhiễu để trống, thời gian khử nhiễu đứng yên: mỗi lệnh chỉ còn vị trí của nó trong đoạn để hỏi hình và góc khớp."""
        seen, policy = self._batch(batch), self.policy
        context = policy.encode_context(seen.images, seen.task_id)
        state = policy.fusion.encode_state(policy._state_token_paths(seen)[0], context)
        empty = torch.zeros(len(seen.state), CHUNK, 6, device=self.device)
        return policy.action_expert.predict_velocity(empty, empty.new_ones(len(empty)), None, context, state_cache=state).float()

    def loss(self, batch):
        return (self._orders(batch) - self.shrink(ACTION, batch[ACTION])).abs()[~batch["action_is_pad"]].mean()

    def guess(self, batch, noise=None):
        with self.autocast():
            orders = self._orders(batch)
        low, high = self.number(ACTION)
        return (orders + 1) / 2 * (high - low + 1e-6) + low


def pilot(path, device=None, **changes):
    return Pilot(open_lesson(LiteVAOnce, path, device, vision={"pretrained": False}, **changes))


if __name__ == "__main__":
    chosen = options("Luyện LiteVA ra lệnh một lần từ bài mẫu", STEPS, BATCH, "model_liteva_once").parse_args()
    run(lambda demos: LiteVAOnce(bounds(demos, chosen.held_out), chosen.device, precision(chosen.device, chosen.so), chosen.steps), chosen, MARKS)
