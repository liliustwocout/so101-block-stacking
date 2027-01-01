"""Chấm ACT, LiteVA và SmolVLA theo cùng một cách. Cảnh, cách lái và cách tính đạt lấy từ score_act.py.

    .venv\\Scripts\\python score_model.py model_liteva\\moc_100000 --first 200001 --many 25     (chọn bản)
    .venv\\Scripts\\python score_model.py model_liteva\\moc_100000 --first 100101 --many 200    (điểm chính)
    .venv\\Scripts\\python score_model.py model_liteva\\moc_100000 --speed                      (tốc độ, bộ nhớ, độ giật)
    thêm --flow 4 để LiteVA, SmolVLA khử nhiễu 4 lần thay vì 10
"""
import argparse
import functools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from record import CAMERAS, load
from score_act import AGAIN, _tally, fly

HERE = Path(__file__).parent


def kind(path):
    """Model trong thư mục này thuộc loại nào."""
    path = Path(path)
    if (path / "loai.json").exists():
        return json.loads((path / "loai.json").read_text())["model"]
    if (path / "config.json").exists():
        return json.loads((path / "config.json").read_text())["type"]
    raise SystemExit(f"Không thấy model nào trong {path}.")


def open_pilot(path, device=None, flow=None):
    """Mở model thuộc loại nào cũng được, trả về cùng một kiểu người lái."""
    more = {"flow": flow} if flow else {}
    match kind(path):
        case "act" | "liteva_once" as name if more:
            raise SystemExit(f"{name} không khử nhiễu nên không có --flow.")
        case "act":
            from train_act import Pilot
            return Pilot(path, device)
        case "liteva":
            from train_liteva import pilot
        case "liteva_once":
            from train_liteva_once import pilot
        case "smolvla":
            from train_smolvla import pilot
    return pilot(path, device, **more)


@functools.cache
def _opened(path, device, flow):
    return open_pilot(path, device, flow)


def fly_scene(path, device, flow, number):
    """Một cảnh. Nhiễu đặt lại theo số cảnh, nên chấm bằng mấy tiến trình cũng ra như nhau."""
    pilot = _opened(path, device, flow)
    if hasattr(pilot, "begin"):
        pilot.begin(number)
    return fly(pilot, number)


def score(path, count, first, result, workers=1, device=None, flow=None):
    job, scenes = functools.partial(fly_scene, str(path), device, flow), range(first, first + count)
    if workers == 1:
        return _tally(map(job, scenes), count, result)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(workers) as pool:
        _tally(pool.map(job, scenes), count, result)


def speed(pilot, folder, rounds=30):
    """Mỗi lần đoán mất mấy mili giây, dùng bao nhiêu bộ nhớ card, và hai đoạn lệnh liền nhau lệch nhau bao nhiêu ở chỗ nối."""
    import torch

    from train_act import HELD_OUT

    demos = [load(path) for path in sorted(Path(folder).glob("*.npz"))[-HELD_OUT:]]
    demo, policy = demos[0], pilot.policy
    card = next(policy.parameters()).device.type == "cuda"
    state, pictures = demo.state[0], {name: demo.picture(name, 0) for name in CAMERAS}
    if card:
        torch.cuda.reset_peak_memory_stats()
    spent = []
    for _ in range(rounds + 5):
        begun = time.perf_counter()
        pilot(state, pictures)  # trả về mảng trên CPU nên đã chờ card tính xong
        spent.append((time.perf_counter() - begun) * 1000)
    seams = []
    for demo in demos[:8]:
        last = None
        for t in range(0, len(demo.state), AGAIN):
            orders = pilot(demo.state[t], {name: demo.picture(name, t) for name in CAMERAS})
            if last is not None:
                seams.append(np.abs(orders[0] - last[AGAIN])[:5].max())  # cùng một thời điểm, đoạn cũ và đoạn mới nói khác nhau mấy độ
            last = orders
    return {"tham số (triệu)": round(sum(part.numel() for part in policy.parameters()) / 1e6, 2),
            "ms mỗi lần đoán (giữa)": round(float(np.median(spent[5:])), 1), "ms (95%)": round(float(np.percentile(spent[5:], 95)), 1),
            "bộ nhớ card (MB)": round(torch.cuda.max_memory_allocated() / 2**20) if card else None,
            "lệch ở chỗ nối (độ, giữa)": round(float(np.median(seams)), 2), "lệch ở chỗ nối (độ, 95%)": round(float(np.percentile(seams, 95)), 2)}


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Chấm ACT, LiteVA, SmolVLA theo cùng một cách")
    options.add_argument("model", type=Path)
    options.add_argument("--many", type=int, default=200, metavar="N", help="số cảnh (mặc định 200)")
    options.add_argument("--first", type=int, default=100_101, metavar="SỐ", help="cảnh đầu tiên (mặc định 100101)")
    options.add_argument("--workers", type=int, default=1, help="số cảnh chấm cùng lúc; SmolVLA nên để 1 trên card 4 GB")
    options.add_argument("--flow", type=int, help="số lần khử nhiễu của LiteVA, SmolVLA (mặc định 10)")
    options.add_argument("--device", choices=("cuda", "cpu"))
    options.add_argument("--speed", action="store_true", help="chỉ đo tốc độ, bộ nhớ và độ giật, không chấm")
    options.add_argument("--folder", type=Path, default=HERE / "bai_mau_500_moi", help="bài mẫu dùng khi đo --speed")
    options.add_argument("--out", type=Path, help="file kết quả")
    chosen = options.parse_args()
    if chosen.speed:
        for name, value in {"model": f"{kind(chosen.model)} ({chosen.model})", **speed(open_pilot(chosen.model, chosen.device, chosen.flow), chosen.folder)}.items():
            print(f"{name}: {value}")
    else:
        flow = f"_flow{chosen.flow}" if chosen.flow else ""
        result = chosen.out or chosen.model.parent / f"cham_{chosen.model.name}_{chosen.first}_{chosen.many}{flow}.csv"
        score(chosen.model, chosen.many, chosen.first, result, chosen.workers, chosen.device, chosen.flow)
