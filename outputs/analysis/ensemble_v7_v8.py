"""v7 · v8 점수 평균(앙상블)이 테스트에서 얼마나 나은가 (호스트, GPU 불필요). 2026-12-07 재학습 여부 판단용.

    python outputs/analysis/ensemble_v7_v8.py

- 점수: outputs/eval/{v7,v8}/predictions.csv 의 p_vlm (같은 id·조건 19,924행), 평균 = (v7 + v8) / 2
- 문턱: val 실제 점수(val_real_scores.csv)도 평균 내 operating_point.py 와 같은 규칙 (묶음×조건 같은 가중 98% 분위수)
- 여기 % 는 뷰 단위 단순 비율이라 문서의 '출처 평균' 수치(10.2절)와 다르다. 세 모델을 같은 방식으로 비교하는 용도.
결과 (12/7): 문턱 v7 0.818 / v8 0.679 / 평균 0.700. JPEG 90 AUC 0.947 / 0.942 / 0.950,
  실제 오판 % 2.2 / 3.5 / 2.1, AI 탐지 % 76.5 / 79.5 / 78.3, H2 부분 편집 % 34.5 / 57.9 / 43.4,
  실제 오판 2.6% 로 맞춘 문턱에서 AI 탐지 79.3 / 77.1 / 80.2, H2 37.2 / 53.1 / 46.2.
  조건별 AUC 는 평균이 보정앱 편집(0.875, v7 0.878)을 빼고 모두 가장 높음 (+0.004~0.009).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wq(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def thr(vs: pd.DataFrame) -> float:
    w = (1.0 / vs.groupby(["group", "cond"]).p.transform("size")).to_numpy()
    return round(wq(vs.p.to_numpy(), w, 0.98), 3)


v8 = pd.read_csv("outputs/eval/v8/predictions.csv")
v7 = pd.read_csv("outputs/eval/v7/predictions.csv")
k = ["id", "cond"]
m = v8.merge(v7[k + ["p_vlm"]], on=k, suffixes=("_8", "_7"))
assert len(m) == len(v8) == len(v7)
m["p_e"] = (m.p_vlm_8 + m.p_vlm_7) / 2
s8 = pd.read_csv("outputs/eval/v8/val_real_scores.csv")
s7 = pd.read_csv("outputs/eval/v7/val_real_scores.csv")
se = s8.merge(s7[["id", "cond", "p"]], on=["id", "cond"], suffixes=("_8", "_7"))
se["p"] = (se.p_8 + se.p_7) / 2
T = {"v7": thr(s7), "v8": thr(s8), "평균": thr(se[["group", "cond", "p"]])}
cols = {"v7": "p_vlm_7", "v8": "p_vlm_8", "평균": "p_e"}
print("문턱:", T)

j = m[m.cond == "jpeg90"]
rows = []
for name, c in cols.items():
    t = T[name]
    r, f = j[j.label == "real"][c], j[j.label == "fake"][c]
    h2 = j[(j.label == "fake") & (j.group == "h2")][c]
    t26 = float(np.quantile(r, 0.974))            # 테스트 실제 오판 2.6% 로 맞춘 문턱 (분석용)
    rows.append([name, t, round(roc_auc_score(j.label == "fake", j[c]), 4), f"{(r >= t).mean() * 100:.1f}",
                 f"{(f >= t).mean() * 100:.1f}", f"{(h2 >= t).mean() * 100:.1f}",
                 f"{(f >= t26).mean() * 100:.1f}", f"{(h2 >= t26).mean() * 100:.1f}"])
print(pd.DataFrame(rows, columns=["모델", "문턱", "AUC jpeg90", "실제오판%", "AI탐지%", "H2%",
                                  "오판2.6%:AI탐지", "오판2.6%:H2"]).to_string(index=False))
for cond in ["raw", "jpeg90", "insta", "kakao", "screenshot", "multihop", "phoneedit"]:
    d = m[m.cond == cond]
    print(cond, *[f"{n} {roc_auc_score(d.label == 'fake', d[c]):.4f}" for n, c in cols.items()])
