"""v8 vs v7 (vs v6) on partial-edit sets: Kontext (h2k_test) and Qwen-Image-Edit (h2q_test).
Own thresholds + v8 same-FPR threshold 0.881 (analysis only), AUC with paired bootstrap CI,
McNemar exact tests on paired per-image outcomes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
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
sets = [s for s in ("kontext", "qwen") if (R / f"outputs/eval_h2_extra/v8_{s}/predictions.csv").exists()]
vers = ["v8", "v7", "v6"]


def load(v, s):
    f = R / f"outputs/eval_h2_extra/{v}_{s}/predictions.csv"
    return pd.read_csv(f, encoding="utf-8-sig").set_index("uid") if f.exists() else None


def real(v):
    p = pd.read_csv(R / f"outputs/eval/{v}/predictions.csv", low_memory=False)
    return p[(p.cond == "jpeg90") & (p.group == "archive") & (p.view == "crop")].set_index("id").p_vlm


ops = {v: json.loads((R / f"configs/operating_point_{v}b.json").read_text(encoding="utf-8")) for v in vers}
reals = {v: real(v) for v in vers}


def mcnemar(a, b):
    b01, b10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(b10, b10 + b01).pvalue if b10 + b01 else 1.0
    return b10, b01, p


rng = np.random.default_rng(0)
for s in sets:
    print(f"\n===== {s} =====")
    d = {v: load(v, s) for v in vers}
    for v in vers:
        x = d[v]
        if x is None:
            print(v, "없음")
            continue
        thr = ops[v]["ai_from"]
        ai = x.p >= thr
        hold = (x.p >= ops[v]["real_below"]) & ~ai
        auc = roc_auc_score([1] * len(x) + [0] * len(reals[v]), list(x.p) + list(reals[v]))
        iou5 = (x.iou >= 0.5).mean()
        extra = f" | AI@{SAME_FPR_V8}: {100 * (x.p >= SAME_FPR_V8).mean():.1f}%" if v == "v8" else ""
        print(f"{v} thr {thr:.3f} n={len(x)}: AI {100 * ai.mean():.1f}% 보류 {100 * hold.mean():.1f}% "
              f"AUC {auc:.3f} | 부분편집 유형 {100 * (x.mtype == '부분 편집').mean():.1f}% "
              f"부위일치 {100 * x.region_ok.mean():.1f}% IoU>=.5 {100 * iou5:.1f}% 평균IoU {x.iou.mean():.3f}{extra}")
        print("   부위별 AI%:", {r: f"{100 * (g.p >= thr).mean():.0f}({len(g)})" for r, g in x.groupby("region")})
    a, b = d["v8"], d["v7"]
    if a is None or b is None:
        continue
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    for name, fa, fb in [("AI 판정 (각자 문턱)", a.p >= ops["v8"]["ai_from"], b.p >= ops["v7"]["ai_from"]),
                         (f"AI 판정 (v8 {SAME_FPR_V8} = v7 와 같은 오탐률)", a.p >= SAME_FPR_V8, b.p >= ops["v7"]["ai_from"]),
                         ("IoU>=0.5 (전체)", a.iou >= 0.5, b.iou >= 0.5)]:
        b10, b01, p = mcnemar(fa.to_numpy(), fb.to_numpy())
        print(f"  {name}: v8만 {b10} / v7만 {b01} -> McNemar p={p:.4f}")
    # paired bootstrap of AUC difference (resample fakes by uid, reals by id)
    ra, rb = reals["v8"], reals["v7"]
    rid = ra.index.intersection(rb.index)
    ra, rb = ra.loc[rid].to_numpy(), rb.loc[rid].to_numpy()
    fa, fb = a.p.to_numpy(), b.p.to_numpy()
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(fa), len(fa))
        j = rng.integers(0, len(ra), len(ra))
        y = [1] * len(i) + [0] * len(j)
        diffs.append(roc_auc_score(y, np.r_[fa[i], ra[j]]) - roc_auc_score(y, np.r_[fb[i], rb[j]]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  AUC 차이 v8-v7: 95% CI [{lo:+.3f}, {hi:+.3f}] (n_fake={len(fa)}, n_real={len(ra)})")
