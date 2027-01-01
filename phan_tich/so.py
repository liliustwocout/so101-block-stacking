"""Tính lại mọi số trong báo cáo, thẳng từ các file chấm. Chạy: python so.py"""
import collections, csv, itertools, math, statistics as st
from pathlib import Path
SIM = Path(__file__).resolve().parents[1]
NAMES = {"ACT": "model_act_1500", "LiteVA": "model_liteva", "SmolVLA": "model_smolvla", "Một lần": "model_liteva_once"}
CHOSEN = {"ACT": "best", "LiteVA": "moc_100000", "SmolVLA": "moc_020000", "Một lần": "best"}
STAGES = "tới gắp", "mang tới", "hạ và thả", "thả mà chưa ngay", "rút tay về"
def rows(path): return list(csv.DictReader(open(SIM / path, encoding="utf-8-sig")))
def ok(data): return [r["đạt"] == "True" for r in data]
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n; c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return 100 * (c - h), 100 * (c + h)
def pair(a, b):
    """Chỉ a đạt, chỉ b đạt, p của McNemar chính xác."""
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b)); n = x + y
    return x, y, min(1, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1
def main200(name, again=10):
    return rows(f"{NAMES[name]}/" + ("cham_diem_chinh" if again == 10 else f"cham_nhip_{again}") + "_100101_100300.csv")
def cut(name, again): return rows(f"{NAMES[name]}/ngap_ngung_{CHOSEN[name]}_{again}.csv")[:60]
def mean(values): return st.mean([float(v) for v in values if v != ""])

if __name__ == "__main__":
    runs = {(n, 10): ok(main200(n)) for n in NAMES} | {(n, 20): ok(main200(n, 20)) for n in ("ACT", "LiteVA")}
    print("== 200 cảnh"); [print(k, sum(v), len(v), "%.1f–%.1f" % wilson(sum(v), len(v))) for k, v in runs.items()]
    for a, b in itertools.combinations(runs, 2): print(a, b, "%d/%d p=%.2g" % pair(runs[a], runs[b]))
    a, b = runs["Một lần", 10], runs["ACT", 20]; print("cùng hỏng (Một lần 10, ACT 20):", sum(not p and not q for p, q in zip(a, b)))
    for (n, g) in runs:
        d = main200(n, g); key = "thời gian (giây)"
        t = [float(r[key]) if key in r else sum(float(r[f"{s} (giây)"]) for s in STAGES) for r in d if r["đạt"] == "True"]; print(n, g, "giây, cảnh đạt, trung vị", round(st.median(t), 1))
    print("== 100 cảnh x3"); [print(n, [sum(ok(rows(f"{NAMES[n]}/cham_100_lan_{i}.csv"))) for i in (1, 2, 3)]) for n in NAMES]
    print("== nhịp 25 cảnh"); [print(n, [sum(ok(rows(f"{NAMES[n]}/nhip_{g}_200001.csv"))) for g in (5, 10, 15, 20)]) for n in NAMES]
    print("== chọn bản")
    for n in NAMES: print(n, {p.stem.removeprefix("cham_nhanh_"): sum(ok(rows(p))) for p in sorted((SIM / NAMES[n]).glob("cham_nhanh_*.csv"))})
    print("== mổ xẻ 60 cảnh"); teach = rows("ngap_ngung_thay.csv")
    print("thầy", len(teach), sum(ok(teach)), {s: round(mean(r[f"{s} (giây)"] for r in teach), 1) for s in STAGES})
    for n in NAMES:
        for g in (5, 10, 20):
            d = cut(n, g); bad = [r for r in d if r["đạt"] != "True"]; assert d[0]["cảnh"] == "300001" and len(d) == 60
            print(n, g, sum(ok(d)), dict(collections.Counter(r["khâu cuối"] for r in bad)), "| hạ và thả", round(mean(r["hạ và thả (giây)"] for r in d), 1), "s, đổi ý", 
                  *(round(mean(r[f"{s}: đổi ý (độ)"] for r in d), 2) if g < 20 else "-" for s in STAGES[:3]), "| thả ngay ngắn rồi hỏng", sum(int(r["thả ra ngay ngắn (lần)"]) > 0 for r in bad))
    for g in (5, 10, 20):
        for o in ("ACT", "LiteVA", "SmolVLA"): print(g, "Một lần vs", o, "%d/%d p=%.2g" % pair(ok(cut("Một lần", g)), ok(cut(o, g))))
    print("== chạy đúng thời gian nghĩ")
    for n, p in [(n, f"{NAMES[n]}/giat_{CHOSEN[n]}.csv") for n in NAMES] + [("thầy", "model_act_1500/giat_thay_25_canh.csv")]:
        d = rows(p)
        for way in dict.fromkeys(r["cách lái"] for r in d):
            w = [r for r in d if r["cách lái"] == way]; f = lambda k: [float(r[k]) for r in w]
            print(n, way, len(w), "đạt", sum(ok(w)), "nghĩ", st.median(f("nghĩ (ms)")), "khựng/m %.1f" % (sum(f("khựng (lần)")) / sum(f("đường đi (m)"))), "TB từng cảnh %.1f" % st.mean(a / b for a, b in zip(f("khựng (lần)"), f("đường đi (m)"))),
                  "giật %.1f" % st.mean(f("độ giật (m/s³)")), "nhảy95 %.1f" % st.mean(f("lệnh nhảy (độ, 95%)")), "đợi %.0f%%" % (100 * sum(f("đứng đợi (giây)")) / sum(f("thời gian (giây)"))), "giây %.1f" % st.mean(f("thời gian (giây)")))
    print("== luyện")
    for n in NAMES: d = [(float(r["lệch trên bài để dành (độ)"]), int(r["bước"])) for r in rows(f"{NAMES[n]}/nhat_ky.csv")]; print(n, len(d), "thấp nhất", min(d), "cuối", d[-1])
    print("== xê khối 30 mm, cảnh 300141–300180")
    def moved(n, g):
        path = Path(__file__).parent / f"so_lieu/xe_{NAMES[n]}_{g}.csv"; return list(csv.DictReader(open(path, encoding="utf-8-sig"))) if path.exists() else None
    for g in (5, 10, 20):
        for n in NAMES:
            d = moved(n, g)
            if d: print(g, n, sum(ok(d)), len(d), "%.0f–%.0f" % wilson(sum(ok(d)), len(d)), "xê được", sum(r["xê lúc (giây)"] != "" for r in d), dict(collections.Counter(r["khâu cuối"] for r in d if r["đạt"] != "True")), "gắp > 1:", sum(int(r["số lần gắp"]) > 1 for r in d),
                        "" if n == "Một lần" else "so với Một lần %d/%d p=%.2g" % pair(ok(moved("Một lần", g)), ok(d)))
    print("Một lần 5 vs ACT 20 %d/%d p=%.2g" % pair(ok(moved("Một lần", 5)), ok(moved("ACT", 20))) if moved("ACT", 20) else "")
