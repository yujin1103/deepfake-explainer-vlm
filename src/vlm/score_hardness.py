"""어려운 예제 고르기용 점수: 학습 전(zero-shot) Qwen3-VL 의 P(AI) — v7 학습 표본 선별에 쓴다.

  - AI 사진 중 학습 전 모델이 '실제 사진'이라고 본 것(P < 0.5) = 겉보기엔 진짜 같은 어려운 AI 사진
  - 실제 사진 중 학습 전 모델이 'AI'라고 본 것(P >= 0.5)   = 깔끔하게 보정된, AI 같아 보이는 어려운 실제 사진
train_qlora.py --hardness 로 넘기면 sft_data.sample_train 이 지정한 비율만큼 어려운 예제를 먼저 뽑는다.
입력은 평가와 같은 JPEG 90 뷰.

    python -m src.vlm.score_hardness --pool data/manifests/pool_v7.csv --prefix oftrain_ --out outputs/hardness/oftrain_zs.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--prefix", nargs="+", default=["oftrain_"], help="점수를 낼 source 접두어")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from src.vlm.evaluate import condition_image, score_pfake
    from src.vlm.qwen import load
    pool = pd.read_csv(args.pool, low_memory=False)
    rows = pool[(pool.split == "train") & pool.source.str.startswith(tuple(args.prefix))].reset_index(drop=True)
    print(f"{len(rows)} views ({rows.groupby('label').size().to_dict()})", flush=True)
    model, proc = load(args.model, quant4=True, adapter=None)
    ps = []
    for s in range(0, len(rows), 32):
        c = rows.iloc[s:s + 32]
        ps += score_pfake(model, proc, [condition_image(f, "jpeg90", v, i) for f, v, i in zip(c.file, c.view, c.id)],
                          bs=args.bs)
        if s % 640 == 0:
            print(f"scored {len(ps)}/{len(rows)}", flush=True)
    rows["p_zs"] = ps
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows[["id", "source", "label", "view", "p_zs"]].to_csv(args.out, index=False, encoding="utf-8-sig")
    hard = ((rows.label == "fake") & (rows.p_zs < 0.5)) | ((rows.label == "real") & (rows.p_zs >= 0.5))
    print(rows.assign(hard=hard).groupby(["label", "view"]).hard.agg(["mean", "sum", "size"]).to_string())


if __name__ == "__main__":
    main()
