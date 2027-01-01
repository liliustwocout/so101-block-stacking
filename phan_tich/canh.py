"""Chụp hai hình camera mà model nhận, trong một cảnh LiteVA ra lệnh một lần tự lái (cảnh 200001)."""
import sys; from pathlib import Path
SIM = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SIM))
import cv2, numpy as np
import score_act
from score_model import _opened
pilot = _opened(str(SIM / "model_liteva_once/best"), None, None); pilot.begin(200001) if hasattr(pilot, "begin") else None
seen = []
def think(state, pictures):
    seen.append(pictures if isinstance(pictures, dict) else dict(enumerate(pictures))); return pilot(state, pictures)
print(score_act.fly(think, 200001), len(seen), {k: v.shape for k, v in seen[0].items()})
np.savez_compressed(Path(__file__).parent / "so_lieu/canh_200001.npz", **{str(k): np.array([s[k] for s in seen]) for k in seen[0]})
