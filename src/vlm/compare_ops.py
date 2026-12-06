"""두 모델을 각자의 판정 규칙(운영 문턱 파일)으로 나란히 비교 — 저장된 점수만 다시 집계 (GPU 불필요).

#68 이후 v6·v7 을 같은 방식으로 정한 문턱(operating_point_v6b.json 0.755 / v7b 0.818)으로 비교할 때 쓴다.
P(AI) 점수는 문턱과 무관하므로 predictions.csv · clips.csv 만 다시 읽는다. 표의 칸은 'AI 판정 % / 보류 %'.

    python -m src.vlm.compare_ops --a v6=configs/operating_point_v6b.json --b v7=configs/operating_point_v7b.json \
        --out outputs/eval/compare_v6b_v7b.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TEST_REAL_CONDS = ["jpeg90", "insta", "kakao", "screenshot", "multihop", "phoneedit"]
COND_KR = {"jpeg90": "그대로 (JPEG 90)", "insta": "인스타 세탁", "kakao": "메신저 세탁", "screenshot": "화면 캡처",
           "multihop": "캡처 후 재전송", "phoneedit": "보정앱 편집"}
FAKE_GROUPS = {"treasure_commercial": "처음 보는 상용 6종", "treasure_open": "최신 오픈 4종", "julien": "julien 혼합",
               "h1": "H1 Z-Image", "h1c": "캡션 fake", "h2": "H2 부분 편집"}
EXT_MODELS = {"ideogram-ai/ideogram-4-nf4-diffusers": "Ideogram 4", "krea/Krea-2-Turbo": "Krea 2 Turbo",
              "flux.2-klein-9b": "FLUX.2-klein-9B", "Z Image Base": "Z Image Base"}


class Rule:
    def __init__(self, spec: str):
        self.tag, path = spec.split("=", 1)
        op = json.loads(Path(path).read_text(encoding="utf-8"))
        self.lo, self.hi, self.path = op["real_below"], op["ai_from"], path

    def cell(self, p) -> str:
        p = pd.Series(p, dtype=float).dropna()
        return f"{(p >= self.hi).mean() * 100:.1f} / {((p >= self.lo) & (p < self.hi)).mean() * 100:.1f}" if len(p) else "-"

    def gcell(self, p, g) -> str:            # 그룹 평균 (실제 사진 출처 3곳이 같은 무게)
        d = pd.DataFrame({"p": list(p), "g": list(g)})
        ai = d.groupby("g").p.apply(lambda s: (s >= self.hi).mean()).mean() * 100
        hold = d.groupby("g").p.apply(lambda s: ((s >= self.lo) & (s < self.hi)).mean()).mean() * 100
        return f"{ai:.1f} / {hold:.1f}"


def table(title: str, rows: list[list], rules: list[Rule], first: str, extra: list[str] = ()) -> list[str]:
    head = [first, *extra, *[f"{r.tag} (≥{r.hi})" for r in rules]]
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="태그=운영 문턱 파일 (예: v6=configs/operating_point_v6b.json)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    R = [Rule(args.a), Rule(args.b)]
    O = Path("outputs")
    lines = ["# 운영 문턱별 비교 (자동 생성: src/vlm/compare_ops.py)", "",
             "칸 = AI 판정 % / 판단 보류 %. " + " · ".join(f"{r.tag}: {r.lo} 미만 실제 / {r.lo}~{r.hi} 보류 / {r.hi} 이상 AI "
                                                     f"(`{r.path}`)" for r in R), ""]

    P = {r.tag: pd.read_csv(O / f"eval/{r.tag}/predictions.csv", low_memory=False) for r in R}
    from sklearn.metrics import roc_auc_score
    rows = [[COND_KR.get(c, c)] + [f"{roc_auc_score(q.label == 'fake', q.p_vlm):.3f}" for q in
                                  (P[r.tag][P[r.tag].cond == c] for r in R)] for c in TEST_REAL_CONDS]
    lines += ["### 기존 테스트 — AUC (AI vs 실제, 문턱 무관)", "", "| 조건 | " + " | ".join(r.tag for r in R) + " |",
              "|---|---:|---:|"] + ["| " + " | ".join(row) + " |" for row in rows] + [""]
    rows = []
    for c in TEST_REAL_CONDS:
        rows.append([COND_KR[c]] + [r.gcell(*(lambda q: (q.p_vlm, q.group))(P[r.tag][(P[r.tag].cond == c) & (P[r.tag].label == "real")]))
                                    for r in R])
    lines += table("기존 테스트 — 실제 사진 (출처 3곳 평균)", rows, R, "조건")
    rows = []
    for g, name in FAKE_GROUPS.items():
        rows.append([name] + [r.cell(P[r.tag][(P[r.tag].cond == "jpeg90") & (P[r.tag].label == "fake") & (P[r.tag].group == g)].p_vlm)
                              for r in R])
    rows.append(["AI 전체 (그룹 평균)"] + [r.gcell(*(lambda q: (q.p_vlm, q.group))(P[r.tag][(P[r.tag].cond == "jpeg90") & (P[r.tag].label == "fake")]))
                                       for r in R])
    lines += table("기존 테스트 — AI 이미지 (JPEG 90)", rows, R, "세트")

    rows = []
    for name, label in [("latest", "2026 최신"), ("openfake", "OpenFake")]:
        E = {r.tag: pd.read_csv(O / f"eval_external/{r.tag}_{name}/predictions.csv", low_memory=False) for r in R}
        base = E[R[0].tag]
        assert all((E[r.tag].file.values == base.file.values).all() for r in R)   # 같은 meta·같은 뷰 -> 행 순서 같음
        subsets = []
        for cfg in base.config.unique():
            for view in ["full", "crop"]:
                m = (base.config == cfg) & (base.view == view)
                subsets += [(f"{label} {cfg} · {view}", m), (f"{label} {cfg} · {view} · 사진 같음", m & (base.photoreal == True))]
        for mdl, kr in EXT_MODELS.items():
            if (base.model == mdl).any():
                subsets.append((f"{label} {kr} · full", (base.model == mdl) & (base.view == "full")))
        rows += [[k, int(m.sum())] + [r.cell(E[r.tag].p[m.values]) for r in R] for k, m in subsets]
    lines += table("외부 AI 이미지 (사진 같음 = 학습 전 모델이 실사 사진이라고 답한 것)", rows, R, "묶음", ["n"])

    rows = []
    for r in R:
        f = pd.read_csv(O / f"eval_filters/{r.tag}/predictions.csv")
        b = pd.read_csv(O / f"eval_beauty/{r.tag}/predictions.csv")
        fr = f[f.label == "real"]
        worst = fr.groupby("preset").p.apply(lambda s: (s >= r.hi).mean() * 100).max()
        rows.append([r.tag, f"{worst:.1f}", r.cell(b[b.label == "real"].p_beauty), r.cell(b[b.label == "real"].phoneedit),
                     r.cell(b[b.label == "fake"].p_beauty), r.cell(b[b.label == "fake"].jpeg90)])
    lines += ["### 필터·보정 조건", "", "| 모델 | 필터 7종 실제 (최대 AI %) | 뷰티 보정 실제 | 보정앱 편집 실제 | 뷰티 보정 AI | 그대로 AI |",
              "|---|---:|---:|---:|---:|---:|"] + ["| " + " | ".join(row) + " |" for row in rows] + [""]

    rows = []
    for suffix, label in [("", "Ivy·ShareVeo"), ("_df26", "DF26")]:
        C = {r.tag: pd.read_csv(O / f"eval_video/{r.tag}{suffix}/clips.csv") for r in R}
        for src in C[R[0].tag].source.unique():
            rows.append([f"{label} {src}", int((C[R[0].tag].source == src).sum())] +
                        [r.cell(C[r.tag][C[r.tag].source == src].p_mean) for r in R])
    lines += table("동영상 (클립 = 프레임 8장 P(AI) 평균, 이미지용 문턱)", rows, R, "출처", ["클립"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
