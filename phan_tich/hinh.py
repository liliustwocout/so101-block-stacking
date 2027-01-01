"""Vẽ các hình kết quả, đọc thẳng file chấm. Trang đen trắng nên phân biệt bằng nét, dấu và độ xám. Chạy: python hinh.py"""
import csv
from pathlib import Path
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from so import CHOSEN, NAMES, SIM, STAGES, cut, ok, rows, wilson
here = Path(__file__).parent
SHOW = {"ACT": "ACT", "LiteVA": "LiteVA", "SmolVLA": "SmolVLA", "Một lần": "LiteVA một lần"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ddd", "grid.linewidth": .6, "axes.axisbelow": True})
def save(fig, name): fig.tight_layout(pad=.4, w_pad=1.6); fig.savefig(here / f"img/{name}.png", dpi=250); plt.close(fig)
def moved(name, again):
    path = here / f"so_lieu/xe_{NAMES[name]}_{again}.csv"
    return list(csv.DictReader(open(path, encoding="utf-8-sig"))) if path.exists() else None
SHADES = {5: "#fff", 10: "#aaa", 20: "#333"}

# Cảnh đạt theo nhịp: khối đứng yên và khối bị xê
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), sharey=True)
for x, names, read, title in ((axes[0], list(NAMES), cut, "Khối đứng yên, 60 cảnh"), (axes[1], list(NAMES), moved, "Khối vàng bị xê 30 mm, 40 cảnh")):
    for i, name in enumerate(names):
        for j, again in enumerate((5, 10, 20)):
            data = read(name, again)
            k, n = (sum(ok(data)), len(data)) if data else (0, 0)
            if not n: print("thiếu", name, again); continue
            low, high = wilson(k, n); p = 100 * k / n
            x.bar(i + (j - 1) * .27, p, .25, color=SHADES[again], edgecolor="#000", lw=.7, label=f"nhìn lại sau {again} lệnh" if not i else None)
            x.errorbar(i + (j - 1) * .27, p, yerr=[[p - low], [high - p]], color="#777" if again == 20 else "#000", lw=.8, capsize=2)
            x.text(i + (j - 1) * .27, high + 2, k, ha="center", fontsize=8.5)
    x.set_xticks(range(len(names)), [SHOW[n].replace(" một", "\nmột") for n in names]); x.set(ylim=(0, 108), yticks=(0, 25, 50, 75, 100)); x.set_title(title, fontsize=9.5)
axes[0].set_ylabel("cảnh đạt (%)"); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", fontsize=8.5, bbox_to_anchor=(.5, -.09))
fig.tight_layout(pad=.4, w_pad=1.6); fig.savefig(here / "img/nhip.png", dpi=250, bbox_inches="tight", pad_inches=.03); plt.close(fig)

# Cảnh hỏng dừng ở khâu nào
kinds = {"tới gắp": "#fff", "mang tới": "#ccc", "hạ và thả": "#777", "thả mà chưa ngay": "#111"}
fig, x = plt.subplots(figsize=(6.9, 2.15)); ticks, labels = [], []
for i, name in enumerate(NAMES):
    for j, again in enumerate((5, 10, 20)):
        bad = [r["khâu cuối"] for r in cut(name, again) if r["đạt"] != "True"]; base = 0; at = i * 3.7 + j; ticks.append(at); labels.append(again)
        for kind, shade in kinds.items():
            n = bad.count(kind); x.bar(at, n, .8, bottom=base, color=shade, edgecolor="#000", lw=.7, label=kind.capitalize() if not ticks[1:] else None)
            if n > 2: x.text(at, base + n / 2, n, ha="center", va="center", fontsize=8, color="#fff" if shade in ("#777", "#111") else "#000")
            base += n
        assert base == len(bad), set(bad)
        x.text(at, base + .8, base, ha="center", fontsize=8.5, fontweight="bold")
    x.text(i * 3.7 + 1, -9.3, SHOW[name].replace("\n", " "), ha="center", fontsize=9)
x.set_xticks(ticks, labels); x.set(ylabel="cảnh hỏng trên 60", ylim=(0, 48)); x.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=2); x.text(-1.1, -5.6, "nhịp", ha="right", fontsize=8.5); save(fig, "khau")

# Lúc luyện
LOOKS = {"ACT": ("--", "s"), "LiteVA": (":", "^"), "SmolVLA": ("-.", "D"), "Một lần": ("-", "o")}
STEPS = {"ACT": 150, "LiteVA": 150, "SmolVLA": 20, "Một lần": 150}
BEST = {"ACT": 146, "LiteVA": 114, "Một lần": 143}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35))
for name, (line, mark) in LOOKS.items():
    d = rows(f"{NAMES[name]}/nhat_ky.csv"); a = [100 * int(r["bước"]) / 1000 / STEPS[name] for r in d]; v = [float(r["lệch trên bài để dành (độ)"]) for r in d]
    axes[0].plot(a, v, line, color="#000" if name == "Một lần" else "#555", lw=1.5 if name == "Một lần" else 1.1, label=SHOW[name].replace("\n", " "))
    pts = sorted((100 * (BEST[name] if "best" in p.stem else int(p.stem[-6:]) / 1000) / STEPS[name], sum(ok(rows(p)))) for p in (SIM / NAMES[name]).glob("cham_nhanh_*.csv"))
    axes[1].plot(*zip(*pts), line, marker=mark, ms=4, color="#000" if name == "Một lần" else "#555", mfc="#000" if name == "Một lần" else "#fff", lw=1.5 if name == "Một lần" else 1.1, label=SHOW[name].replace("\n", " "))
    print(name, [(round(p * STEPS[name] / 100), k) for p, k in pts])
axes[0].set(xlabel="phần trăm số bước luyện", ylabel="độ", ylim=(1, 5), xlim=(0, 100)); axes[0].set_title("Lệnh lệch trên 20 bài để dành", fontsize=9.5)
axes[1].set(xlabel="phần trăm số bước luyện", ylabel="cảnh đạt", ylim=(0, 25), xlim=(0, 103), yticks=(0, 5, 10, 15, 20, 25)); axes[1].set_title("Điểm trên 25 cảnh chọn bản", fontsize=9.5)
fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center", fontsize=8.5, handlelength=3, bbox_to_anchor=(.5, -.09)); fig.tight_layout(pad=.4, w_pad=1.6); fig.savefig(here / "img/luyen.png", dpi=250, bbox_inches="tight", pad_inches=.03)

# Hai camera trong một cảnh, chụp trước bằng canh.py
if (shot := here / "so_lieu/canh_200001.npz").exists():
    z = np.load(shot); gap = 6; take = (0, 4, 8, 14, 18)
    def line(pics): return np.hstack([p for q in pics for p in (q, np.full((240, gap, 3), 255, np.uint8))][:-1])
    top, low = line([z["overview"][i] for i in take]), line([z["wrist"][i] for i in take])
    cv2.imwrite(str(here / "img/canh.jpg"), np.vstack([top, np.full((gap, top.shape[1], 3), 255, np.uint8), low])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
