"""기존 테스트에 없는 부분 편집 세트로 평가 — 다른 편집 모델로 만든 부분 편집도 잡나? (v8)

테스트 분할 원본(stable_split == test)만 편집해 만든 세트를 운영 문턱 파일(어댑터 + 문턱)로 판정한다.
기존 테스트 표본(3,652장)은 그대로 두려고 풀에 넣지 않고 여기서 따로 잰다.
  - AI 판정 / 보류 / 실제 비율 (부위별)
  - AUC: 이 세트 vs 기존 테스트의 아카이브 실제 얼굴 crop (같은 원본 출처, JPEG 90, --pred 의 점수)
  - 위치 (기본 켬, --no-explain 으로 끔): 설명 JSON 을 생성해 부분 편집 유형·부위·정답 상자와의 IoU 를 잰다
    (evaluate.py 의 설명 평가와 같은 방식. 'AI 로 판정한 것 중' 과 '전체 중' 둘 다)

    python -m src.vlm.eval_h2_extra --meta data/generated/h2k_test/meta.jsonl --op configs/operating_point_v7b.json \
        --pred outputs/eval/v7/predictions.csv --out outputs/eval_h2_extra/v7_kontext
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.vlm.evaluate import condition_image, iou, norm_evidence, parse_json, score_pfake, valid_box
from src.vlm.qwen import MODEL_8B, generate, load
from src.vlm.sft_data import PROMPT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--op", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True, help="같은 모델의 기존 테스트 predictions.csv (실제 사진 점수)")
    ap.add_argument("--model", default=MODEL_8B)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--no-explain", action="store_true", help="위치(설명) 평가 생략")
    ap.add_argument("--gen-bs", type=int, default=4, help="설명 생성 배치 (새 평가라 세 버전이 같은 값이면 됨)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from sklearn.metrics import roc_auc_score

    op = json.loads(args.op.read_text(encoding="utf-8"))
    lo, hi = op["real_below"], op["ai_from"]
    rows = [json.loads(l) for l in args.meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    assert (df.split == "test").all(), "학습 분할 원본으로 만든 행이 섞여 있음"
    model, proc = load(args.model, quant4=True, adapter=op["adapter"])
    ps = []
    for s in range(0, len(df), 32):
        c = df.iloc[s:s + 32]
        ps += score_pfake(model, proc, [condition_image(f, "jpeg90", "crop", f"{Path(args.meta).parent.name}_{u}")
                                        for f, u in zip(c.crop_file, c.uid)], bs=args.bs)
    df["p"] = ps
    df["verdict"] = np.where(df.p >= hi, "AI", np.where(df.p < lo, "실제", "보류"))
    if not args.no_explain:
        recs = []
        for s in range(0, len(df), args.gen_bs):
            c = df.iloc[s:s + args.gen_bs]
            ims = [condition_image(f, "jpeg90", "crop", f"{Path(args.meta).parent.name}_{u}") for f, u in zip(c.crop_file, c.uid)]
            for (_, r), o in zip(c.iterrows(), generate(model, proc, ims, PROMPT, max_new_tokens=320)):
                j = parse_json(o) or {}
                ev = [e for e in norm_evidence(j.get("근거")) if isinstance(e, dict)]
                boxes = [e.get("위치") for e in ev if valid_box(e.get("위치"))]
                recs.append({"say_ai": str(j.get("판정")) == "AI 생성", "mtype": str(j.get("조작 유형")),
                             "region_ok": r["region_kr"] in [str(e.get("부위")) for e in ev],
                             "iou": max([iou(b, r["bbox"]) for b in boxes], default=0.0) if r["bbox"] else 0.0, "raw": o})
        df = pd.concat([df.reset_index(drop=True), pd.DataFrame(recs)], axis=1)

    pred = pd.read_csv(args.pred, low_memory=False)
    real = pred[(pred.cond == "jpeg90") & (pred.group == "archive") & (pred.view == "crop")].p_vlm.to_numpy()
    auc = roc_auc_score([1] * len(df) + [0] * len(real), list(df.p) + list(real))

    def rate(d):
        return f"{(d.p >= hi).mean() * 100:.1f} | {((d.p >= lo) & (d.p < hi)).mean() * 100:.1f} | {(d.p < lo).mean() * 100:.1f}"

    editor = df.editor.iloc[0] if "editor" in df else "?"
    tag = Path(op["adapter"]).parent.name
    lines = [f"# 부분 편집 추가 테스트 ({editor}, {tag}, 판정 문턱 {lo}/{hi})", "",
             f"- 원본: 테스트 분할 아카이브 얼굴 {len(df)}장 (학습에 쓴 원본과 겹치지 않음), 조건 JPEG 90",
             f"- AUC (이 세트 vs 기존 테스트 아카이브 실제 crop {len(real)}장): {auc:.3f}", "",
             "| 부위 | n | AI 판정 % | 보류 % | 실제 % |", "|---|---:|---:|---:|---:|",
             f"| 전체 | {len(df)} | {rate(df)} |"]
    for (r, rk), d in df.groupby(["region", "region_kr"]):
        lines.append(f"| {rk} | {len(d)} | {rate(d)} |")
    if "iou" in df:
        said = df[df.say_ai]
        def loc(d):
            return (f"{(d.mtype == '부분 편집').mean() * 100:.1f} | {d.region_ok.mean() * 100:.1f} | "
                    f"{(d.iou >= 0.5).mean() * 100:.1f} | {d.iou.mean():.2f}") if len(d) else "- | - | - | -"
        lines += ["", "### 위치: 어디가 바뀌었나 (설명 JSON, 정답 = 편집 마스크 상자)", "",
                  "| 대상 | n | '부분 편집' 유형 % | 부위 일치 % | IoU ≥ 0.5 % | 평균 IoU |", "|---|---:|---:|---:|---:|---:|",
                  f"| 설명에서 'AI 생성' 이라고 한 것 | {len(said)} | {loc(said)} |",
                  f"| 전체 | {len(df)} | {loc(df)} |"]
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
