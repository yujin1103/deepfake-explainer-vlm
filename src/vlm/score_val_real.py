"""운영 문턱용 검증 실제 사진 점수 — 출처별로 고르게, 실제 사용 조건(그대로·보정앱·뷰티 보정)까지. test 는 쓰지 않는다.

왜 (#68): 예전 operating_point 는 val 실제 200장(무작위)의 98% 분위수를 썼는데, val 후보 실제 사진의 75% 가
  아카이브 얼굴이라 문턱이 사실상 아카이브에 맞춰졌다. v7 은 아카이브를 더 확실히 '실제'로 보게 되면서
  분위수가 0.44 로 내려가 0.5 로 고정, 보류 구간이 사라졌다 (테스트의 웹 사진에서는 오히려 AI 쪽으로 더 기움).
방법: 학습 때와 같은 분할(sft_data.split_train_val)로 학습에 안 쓴 val 실제 사진을 출처 묶음마다 최대 N 장(seed 고정) 뽑아
  세 조건으로 P(AI) 를 잰다. operating_point.py --val-real 이 이 점수로 문턱을 정한다 (출처 묶음 × 조건마다 같은 가중).
  pool_v7 을 쓰면 v6 와 v7 이 같은 이미지로 재진다 (기존 행의 val 분할은 v6 와 같고, OpenFake 실제는 두 모델 모두 처음 봄).

    python -m src.vlm.score_val_real --adapter outputs/train/v7/adapter --out outputs/eval/v7/val_real_scores.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.vlm.eval_beauty import beauty_view
from src.vlm.evaluate import condition_image, score_pfake
from src.vlm.qwen import MODEL_8B, load
from src.vlm.sft_data import split_train_val

GROUPS = {"archive": "아카이브", "cc12m_real": "웹 사진", "julien_train_real": "julien"}   # 나머지 oftrain_real_* -> OpenFake 실제
CONDS = ["jpeg90", "phoneedit", "beauty"]


def group_of(source: str) -> str:
    return GROUPS.get(source, "OpenFake 실제" if source.startswith("oftrain_real_") else "기타")


def view_image(row, cond: str):
    if cond == "beauty":
        return beauty_view(row.file, row.id)
    return condition_image(row.file, cond, row.view, row.id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--pool", default="data/manifests/pool_v7.csv")
    ap.add_argument("--per-group", type=int, default=150, help="출처 묶음마다 최대 장수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--model", default=MODEL_8B)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pool = pd.read_csv(args.pool, low_memory=False)
    _, val = split_train_val(pool)
    vr = val[val.label == "real"].copy()
    vr["group"] = vr.source.map(group_of)
    vr = vr[vr.group != "기타"]
    pick = pd.concat([g.sample(n=min(len(g), args.per_group), random_state=args.seed) for _, g in vr.groupby("group", sort=True)])
    print(pick.groupby(["group", "view"]).size().to_string(), flush=True)

    model, proc = load(args.model, quant4=True, adapter=args.adapter)
    recs = []
    for cond in CONDS:
        for s in range(0, len(pick), 32):                     # 32 장씩만 메모리에 올림
            c = pick.iloc[s:s + 32]
            ps = score_pfake(model, proc, [view_image(r, cond) for r in c.itertuples()], bs=args.bs)
            recs += [{"id": r.id, "source": r.source, "group": r.group, "view": r.view, "cond": cond, "p": p}
                     for r, p in zip(c.itertuples(), ps)]
        print(f"{cond} done ({len(pick)})", flush=True)
    out = pd.DataFrame(recs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(out.groupby(["group", "cond"]).p.agg(["size", "median", lambda s: (s >= 0.5).mean()]).round(3).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
