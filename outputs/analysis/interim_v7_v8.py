"""(사본: memory 의 cv-final-project-status 참고) v8 중간 비교 — evaluate 가 쓴 predictions.csv 만으로 (v8 판정 문턱 v8b 가 나오기 전, GPU 불필요).
v7 과 같은 테스트 표본·같은 조건. 칸 = AI 판정 % / 보류 % (보류 = 0.5 이상 ~ 문턱 미만).
 1) AUC: 문턱 무관
 2) 같은 오판율: v8 문턱을 '테스트 실제 JPEG90 AI 판정률(출처 3곳 평균)'이 v7(>=0.818)보다 높지 않은 가장 낮은 값으로 맞춤
 3) metrics.json 이 있으면 설명 품질도
    python -I interim_v7_v8.py ROOT OUT.md [B태그=v8]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
B = sys.argv[3] if len(sys.argv) > 3 else "v8"
sys.path.insert(0, str(ROOT))
from src.vlm.compare_ops import COND_KR, FAKE_GROUPS, TEST_REAL_CONDS  # noqa: E402  (pandas 만 씀)

E = ROOT / "outputs/eval"
T7, LO = 0.818, 0.5
P = {"v7": pd.read_csv(E / "v7/predictions.csv", low_memory=False),
     B: pd.read_csv(E / B / "predictions.csv", low_memory=False)}
same = sorted(zip(P["v7"].id, P["v7"].cond)) == sorted(zip(P[B].id, P[B].cond))


def sel(t, cond, label, group=None):
    d = P[t]
    d = d[(d.cond == cond) & (d.label == label)]
    return d if group is None else d[d.group == group]


def grate(d, t):                     # 그룹 평균 AI 판정률 (출처마다 같은 무게)
    return d.groupby("group").p_vlm.apply(lambda s: (s >= t).mean()).mean()


def cell(p, t):
    p = pd.Series(p, dtype=float)
    return f"{(p >= t).mean() * 100:.1f} / {((p >= LO) & (p < t)).mean() * 100:.1f}"


def gcell(d, t):
    ai = d.groupby("group").p_vlm.apply(lambda s: (s >= t).mean()).mean() * 100
    hold = d.groupby("group").p_vlm.apply(lambda s: ((s >= LO) & (s < t)).mean()).mean() * 100
    return f"{ai:.1f} / {hold:.1f}"


def auc(d):
    return roc_auc_score(d.label == "fake", d.p_vlm)


# 같은 오판율 문턱
r7, r8 = sel("v7", "jpeg90", "real"), sel(B, "jpeg90", "real")
target = grate(r7, T7)
cands = np.unique(r8.p_vlm.values)
cands = cands[cands >= LO]
ok = [t for t in cands if grate(r8, t) <= target + 1e-12]
T8 = ok[0] if ok else float(cands.max())

L = [f"# v7 vs {B} 중간 비교 (evaluate predictions.csv 만, {B} 판정 문턱 나오기 전)", "",
     f"- 테스트 표본 (id·조건) v7 과 동일: **{same}** (행 수 v7 {len(P['v7'])} / {B} {len(P[B])})",
     f"- 같은 오판율 문턱: v7 >= {T7} → 테스트 실제 JPEG90 AI 판정 {target * 100:.1f}% (출처 3곳 평균). "
     f"{B} 는 이 비율을 넘지 않는 가장 낮은 문턱 **{T8:.3f}** ({grate(r8, T8) * 100:.1f}%)",
     "- 칸 = AI 판정 % / 보류 % (보류 = 0.5 이상 ~ 문턱 미만). 진짜 운영 문턱(v8b)은 val 실제 규칙으로 따로 계산됨", ""]

rows = []
for c in TEST_REAL_CONDS:
    a7, a8 = auc(P["v7"][P["v7"].cond == c]), auc(P[B][P[B].cond == c])
    rows.append(f"| {COND_KR[c]} | {a7:.3f} | {a8:.3f} | {a8 - a7:+.3f} |")
for view in ("crop", "full"):
    a = [auc(P[t][(P[t].cond == "jpeg90") & (P[t].view == view)]) for t in ("v7", B)]
    rows.append(f"| JPEG90 · {view} 뷰 전체 | {a[0]:.3f} | {a[1]:.3f} | {a[1] - a[0]:+.3f} |")
h =[auc(pd.concat([sel(t, "jpeg90", "fake", "h2"), sel(t, "jpeg90", "real")[lambda d: d.view == "crop"]]))
     for t in ("v7", B)]
rows.append(f"| H2 부분 편집 vs 실제 crop (JPEG90) | {h[0]:.3f} | {h[1]:.3f} | {h[1] - h[0]:+.3f} |")
L += ["### AUC (문턱 무관)", "", f"| 조건 | v7 | {B} | 차이 |", "|---|---:|---:|---:|"] + rows + [""]

rows = [f"| {COND_KR[c]} | {gcell(sel('v7', c, 'real'), T7)} | {gcell(sel(B, c, 'real'), T8)} |" for c in TEST_REAL_CONDS]
L += ["### 실제 사진 오판 (출처 3곳 평균, 같은 오판율 문턱)", "",
      f"| 조건 | v7 (>={T7}) | {B} (>={T8:.3f}) |", "|---|---|---|"] + rows + [""]

rows = [f"| {name} | {cell(sel('v7', 'jpeg90', 'fake', g).p_vlm, T7)} | {cell(sel(B, 'jpeg90', 'fake', g).p_vlm, T8)} |"
        for g, name in FAKE_GROUPS.items()]
rows.append(f"| AI 전체 (그룹 평균) | {gcell(sel('v7', 'jpeg90', 'fake'), T7)} | {gcell(sel(B, 'jpeg90', 'fake'), T8)} |")
L += ["### AI 이미지 탐지 (JPEG90, 같은 오판율 문턱)", "",
      f"| 세트 | v7 (>={T7}) | {B} (>={T8:.3f}) |", "|---|---|---|"] + rows + [""]

# 조건별 H2 부분 편집 (보정앱·캡처 등에서도 유지되는지)
rows = []
for c in TEST_REAL_CONDS:
    rows.append(f"| {COND_KR[c]} | {cell(sel('v7', c, 'fake', 'h2').p_vlm, T7)} | {cell(sel(B, c, 'fake', 'h2').p_vlm, T8)} |")
L += ["### H2 부분 편집 탐지 — 조건별 (같은 오판율 문턱)", "",
      f"| 조건 | v7 (>={T7}) | {B} (>={T8:.3f}) |", "|---|---|---|"] + rows + [""]

# 각자 운영 문턱 (B 의 문턱 파일이 생긴 뒤): 4번째 인자 = B 의 operating_point json
OPB = Path(sys.argv[4]) if len(sys.argv) > 4 else None
if OPB and OPB.exists():
    o = json.loads(OPB.read_text(encoding="utf-8"))
    lo_b, hi_b = o["real_below"], o["ai_from"]

    def cell2(p, lo, hi):
        p = pd.Series(p, dtype=float)
        return f"{(p >= hi).mean() * 100:.1f} / {((p >= lo) & (p < hi)).mean() * 100:.1f}"

    def gcell2(d, lo, hi):
        g = d.groupby("group").p_vlm
        return (f"{g.apply(lambda s: (s >= hi).mean()).mean() * 100:.1f} / "
                f"{g.apply(lambda s: ((s >= lo) & (s < hi)).mean()).mean() * 100:.1f}")

    hb = f"{B} (>={hi_b})"
    rows = [f"| {COND_KR[c]} | {gcell2(sel('v7', c, 'real'), LO, T7)} | {gcell2(sel(B, c, 'real'), lo_b, hi_b)} |"
            for c in TEST_REAL_CONDS]
    L += [f"## 각자 운영 문턱: v7 {LO}~{T7} 보류 / {B} {lo_b}~{hi_b} 보류 (`{OPB.name}`)", "",
          "### 실제 사진 오판 (출처 3곳 평균)", "", f"| 조건 | v7 (>={T7}) | {hb} |", "|---|---|---|"] + rows + [""]
    rows = [f"| {name} | {cell2(sel('v7', 'jpeg90', 'fake', g).p_vlm, LO, T7)} | {cell2(sel(B, 'jpeg90', 'fake', g).p_vlm, lo_b, hi_b)} |"
            for g, name in FAKE_GROUPS.items()]
    rows.append(f"| AI 전체 (그룹 평균) | {gcell2(sel('v7', 'jpeg90', 'fake'), LO, T7)} | {gcell2(sel(B, 'jpeg90', 'fake'), lo_b, hi_b)} |")
    L += ["### AI 이미지 탐지 (JPEG90)", "", f"| 세트 | v7 (>={T7}) | {hb} |", "|---|---|---|"] + rows + [""]

m7, m8 = E / "v7/metrics.json", E / B / "metrics.json"
if m8.exists():
    a, b = (json.loads(m.read_text(encoding="utf-8"))["explain"] for m in (m7, m8))
    kr = {"json_ok": "JSON 형식 지킴", "real_evidence_hallucination": "실제 사진에 결함 근거를 지어냄",
          "real_false_accusation_with_evidence": "실제 사진을 AI 로 + 근거까지", "h2_partial_type": "부분 편집을 '부분 편집'으로",
          "h2_region_ok": "부분 편집 부위 맞힘", "h2_iou_mean": "부분 편집 박스 IoU 평균", "h2_iou@0.5": "박스 IoU>=0.5",
          "full_synth_type": "전체 생성을 '전체 생성'으로"}
    rows = [f"| {kr.get(k, k)} | {a.get(k, float('nan')):.3f} | {b.get(k, float('nan')):.3f} |" for k in kr]
    L += ["### 설명 품질 (evaluate 끝의 설명 생성)", "", f"| 지표 | v7 | {B} |", "|---|---:|---:|"] + rows + [""]
else:
    L += [f"(설명 품질은 {B} metrics.json 이 아직 없음 — evaluate 끝에 생김)", ""]

OUT.write_text("\n".join(L), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(L))
