"""v8 vs v7 paired-bootstrap CIs for results_vlm.md section 10 (same style as 9.4).
A) AUC diff per condition  B) real FP pooled  C) same-FPR (v8 0.881) detection diffs  D) F1 at operating thresholds
E) photoreal subsets (flag from v6 predictions) for external tables (v6/v7/v8 own thresholds)"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path("E:/Cv_project")

def _exact_same():
    import numpy as _np, pandas as _pd
    p7 = _pd.read_csv(R / "outputs/eval/v7/predictions.csv", low_memory=False)
    p8 = _pd.read_csv(R / "outputs/eval/v8/predictions.csv", low_memory=False)
    r7 = p7[(p7.cond == "jpeg90") & (p7.label == "real")]
    r8 = p8[(p8.cond == "jpeg90") & (p8.label == "real")]
    g = lambda d, t: d.groupby("group").p_vlm.apply(lambda s: (s >= t).mean()).mean()
    target = g(r7, 0.818)
    c = _np.unique(r8.p_vlm.values); c = c[c >= 0.5]
    return float([t for t in c if g(r8, t) <= target + 1e-12][0])
SAME_FPR_V8 = SAME = _exact_same()
print("exact same-FPR threshold:", SAME)
T7 = json.loads((R / "configs/operating_point_v7b.json").read_text(encoding="utf-8"))["ai_from"]
T8 = json.loads((R / "configs/operating_point_v8b.json").read_text(encoding="utf-8"))["ai_from"]
T6 = json.loads((R / "configs/operating_point_v6b.json").read_text(encoding="utf-8"))["ai_from"]
B = 2000
rng = np.random.default_rng(0)
COND = {"jpeg90": "JPEG 90", "insta": "인스타", "kakao": "메신저", "screenshot": "화면 캡처", "multihop": "캡처 후 재전송",
        "phoneedit": "보정앱 편집"}


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"({lo:+.3f}~{hi:+.3f})"


def ci_pp(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"({100 * lo:+.1f}~{100 * hi:+.1f})"


P = {v: pd.read_csv(R / f"outputs/eval/{v}/predictions.csv", low_memory=False) for v in ("v7", "v8")}
print("conds:", sorted(P["v7"].cond.unique()))
key = ["id", "cond"]
M = P["v7"][key + ["label", "group", "p_vlm"]].merge(P["v8"][key + ["p_vlm"]], on=key, suffixes=("7", "8"))
print("paired rows:", len(M))

print("\n[A] AUC v8-v7 by condition (paired bootstrap)")
for c in COND:
    d = M[M.cond == c]
    if d.empty:
        print(" ", c, "없음")
        continue
    y = (d.label == "fake").to_numpy()
    a7, a8 = d.p_vlm7.to_numpy(), d.p_vlm8.to_numpy()
    base = roc_auc_score(y, a8) - roc_auc_score(y, a7)
    bs = []
    n = len(d)
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].all() or (~y[i]).all():
            continue
        bs.append(roc_auc_score(y[i], a8[i]) - roc_auc_score(y[i], a7[i]))
    print(f"  {COND[c]}: {roc_auc_score(y, a7):.3f} -> {roc_auc_score(y, a8):.3f}  diff {base:+.3f} {ci(bs)}")

d = M[M.cond == "jpeg90"]
real = d[d.label == "real"]
fake = d[d.label == "fake"]
print(f"\n[B] real FP pooled JPEG90 (n={len(real)}):")
for name, f7, f8 in [("own", real.p_vlm7 >= T7, real.p_vlm8 >= T8), ("same", real.p_vlm7 >= T7, real.p_vlm8 >= SAME)]:
    f7, f8 = f7.to_numpy(), f8.to_numpy()
    bs = [f8[i].mean() - f7[i].mean() for i in (rng.integers(0, len(f7), len(f7)) for _ in range(B))]
    print(f"  {name}: v7 {100 * f7.mean():.1f}% -> v8 {100 * f8.mean():.1f}%  diff {100 * (f8.mean() - f7.mean()):+.1f}%p {ci_pp(bs)}")
print("  real groups:", real.group.value_counts().to_dict())


def det_diff(name, p7, p8, t7, t8):
    f7, f8 = (np.asarray(p7) >= t7), (np.asarray(p8) >= t8)
    bs = [f8[i].mean() - f7[i].mean() for i in (rng.integers(0, len(f7), len(f7)) for _ in range(B))]
    print(f"  {name} (n={len(f7)}): v7 {100 * f7.mean():.1f}% -> v8 {100 * f8.mean():.1f}%  "
          f"diff {100 * (f8.mean() - f7.mean()):+.1f}%p {ci_pp(bs)}")


print(f"\n[C] detection v8 vs v7, own thresholds ({T8}/{T7}) and same-FPR ({SAME}/{T7})")
h2 = fake[fake.group == "h2"]
for lab, t8 in [("own", T8), ("same", SAME)]:
    print(f" -- {lab}")
    det_diff("test H2 부분 편집", h2.p_vlm7, h2.p_vlm8, T7, t8)
    det_diff("test AI 전체 (pooled)", fake.p_vlm7, fake.p_vlm8, T7, t8)
    for s in ("kontext", "qwen"):
        a = pd.read_csv(R / f"outputs/eval_h2_extra/v7_{s}/predictions.csv", encoding="utf-8-sig").set_index("uid")
        b = pd.read_csv(R / f"outputs/eval_h2_extra/v8_{s}/predictions.csv", encoding="utf-8-sig").set_index("uid")
        b = b.loc[a.index]
        det_diff(f"{s} 부분 편집", a.p, b.p, T7, t8)

# external
E = {}
for v in ("v6", "v7", "v8"):
    E[v] = pd.concat([pd.read_csv(R / f"outputs/eval_external/{v}_{s}/predictions.csv", low_memory=False, encoding="utf-8-sig")
                      .assign(set=s) for s in ("openfake", "latest")])
photo = E["v6"].set_index("id").photoreal
print("\nphotoreal flags from v6:", photo.notna().sum(), "true:", (photo == True).sum())
ext = E["v7"][["id", "set", "config", "model", "view", "p"]].merge(E["v8"][["id", "p"]], on="id", suffixes=("7", "8"))
ext = ext.merge(E["v6"][["id", "p", "photoreal"]].rename(columns={"p": "p6"}), on="id", how="left")
print("ext paired:", len(ext))
subsets = {
    "OpenFake core · full": (ext.config == "core") & (ext.view == "full"),
    "  · 사진 같음": (ext.config == "core") & (ext.view == "full") & (ext.photoreal == True),
    "OpenFake core · crop": (ext.config == "core") & (ext.view == "crop"),
    "reddit · full": (ext.config == "reddit") & (ext.view == "full"),
    "reddit · crop": (ext.config == "reddit") & (ext.view == "crop"),
}
print("configs:", ext.groupby(["set", "config", "view"]).size().to_dict())
print("models (latest t2i):", ext[ext.set == "latest"].model.value_counts().head(12).to_dict())
for mdl in ext.model.unique():
    if "klein" in str(mdl).lower() or "ideogram" in str(mdl).lower() or "krea" in str(mdl).lower():
        subsets[f"{mdl} · full"] = (ext.model == mdl) & (ext.view == "full")
for cfg in ext[ext.set == "latest"].config.unique():
    for view in ("full", "crop"):
        m = (ext.set == "latest") & (ext.config == cfg) & (ext.view == view)
        if m.any():
            subsets[f"latest {cfg} · {view}"] = m
            subsets[f"latest {cfg} · {view} · 사진 같음"] = m & (ext.photoreal == True)
print(f"\n[E] external own thresholds v6 {T6} / v7 {T7} / v8 {T8} (AI% / 보류%) + same-FPR diff")
for name, m in subsets.items():
    d = ext[m]
    if d.empty:
        continue
    cells = []
    for p, t in ((d.p6, T6), (d.p7, T7), (d.p8, T8)):
        cells.append(f"{100 * (p >= t).mean():.1f} / {100 * ((p >= 0.5) & (p < t)).mean():.1f}")
    print(f"  {name} n={len(d)}: v6 {cells[0]} | v7 {cells[1]} | v8 {cells[2]}")
    det_diff(f"    same-FPR {name}", d.p7, d.p8, T7, SAME)

print("\n[D] F1 at operating thresholds, test JPEG90 (AI vs not-AI)")
y = (d := M[M.cond == "jpeg90"]).label.eq("fake").to_numpy()
for v, p, t in (("v7", d.p_vlm7.to_numpy(), T7), ("v8", d.p_vlm8.to_numpy(), T8), ("v8@same", d.p_vlm8.to_numpy(), SAME)):
    pr = p >= t
    tp, fp, fn, tn = (pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum(), (~pr & ~y).sum()
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    f1a = 2 * prec * rec / (prec + rec)
    precr, recr = tn / (tn + fn), tn / (tn + fp)
    f1r = 2 * precr * recr / (precr + recr)
    print(f"  {v}: AI F1 {f1a:.3f} (P {prec:.3f} R {rec:.3f}) | real F1 {f1r:.3f} | macro {0.5 * (f1a + f1r):.3f} | "
          f"bal.acc {0.5 * (rec + recr):.3f}")
for v, p in (("v7", d.p_vlm7.to_numpy()), ("v8", d.p_vlm8.to_numpy())):
    pr = p >= 0.5
    tp, fp, fn, tn = (pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum(), (~pr & ~y).sum()
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    precr, recr = tn / (tn + fn), tn / (tn + fp)
    print(f"  {v}@0.5 macro-F1 {0.5 * (2 * prec * rec / (prec + rec) + 2 * precr * recr / (precr + recr)):.3f}")
