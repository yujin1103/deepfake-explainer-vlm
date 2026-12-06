"""운영 문턱(최종 판정 규칙) 정하기 — val·보정셋 점수만 쓰고 test 는 보지 않는다.

규칙
    P(AI) <  real_below            -> 실제 사진
    real_below <= P(AI) < ai_from  -> 판단 보류
    P(AI) >= ai_from               -> AI 생성

    ai_from    = val real 점수의 q 분위수 (기본 0.98 -> 분포 안 real 오판 약 2%)
    real_below = 0.5 (판정 토큰의 자연 경계). 0.5 ~ ai_from 은 '모델은 AI 쪽이지만 real 오판 위험이 큰 구간'이라 보류.

왜 필요한가 (#53): v6 는 순위 능력(AUC)은 가장 좋지만 real 점수가 전반적으로 올라,
기준 0.5 를 그대로 쓰면 보정앱으로 편집한 실제 사진의 13~16% 를 AI 로 판정한다.
평가(evaluate.py)의 '보류 구간'은 보정셋이 너무 쉬워져 [0.5, 0.5] 가 됐다 -> 데모·최종 판정은 이 파일의 규칙을 쓴다.

--val-real (#68): val 실제 200장(무작위)은 75% 가 아카이브 얼굴이라 문턱이 아카이브에 맞춰진다 (v7 은 0.44 -> 0.5 고정, 보류 없음).
score_val_real.py 의 점수(출처 묶음별 val 실제 × 그대로·보정앱·뷰티 보정)를 주면, 출처 묶음 × 조건마다 같은 가중을 준
q 분위수로 ai_from 을 정한다. 실제로 올라오는 사진(웹 사진·보정한 사진)에서도 실제 사진 오판이 약 2% 가 되게 하려는 것.

    python -m src.vlm.operating_point --eval outputs/eval/v6 --adapter outputs/train/v6/adapter --out configs/operating_point.json
    python -m src.vlm.operating_point --eval outputs/eval/v7 --adapter outputs/train/v7/adapter \
        --val-real outputs/eval/v7/val_real_scores.csv --out configs/operating_point_v7b.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True, help="evaluate.py 출력 폴더 (band_scores.csv)")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--q", type=float, default=0.98, help="val real 점수 분위수 -> AI 판정 문턱")
    ap.add_argument("--real-below", type=float, default=0.5)
    ap.add_argument("--val-real", type=Path, help="score_val_real.py 점수 -> 출처 묶음 × 조건 같은 가중 분위수 (#68)")
    ap.add_argument("--out", type=Path, default=Path("configs/operating_point.json"))
    args = ap.parse_args()

    b = pd.read_csv(args.eval / "band_scores.csv")
    val, cal = b[b.split == "val"], b[b.split != "val"]
    vr, vf = val[val.label == "real"].p.to_numpy(), val[val.label == "fake"].p.to_numpy()
    lo = args.real_below
    if args.val_real:
        vs = pd.read_csv(args.val_real)
        w = (1.0 / vs.groupby(["group", "cond"]).p.transform("size")).to_numpy()
        ai_from = round(weighted_quantile(vs.p.to_numpy(), w, args.q), 3)
        basis = (f"ai_from = val 실제 사진 {vs.id.nunique()}장 × 조건 {'·'.join(vs.cond.unique())} 점수의 {args.q:.0%} 분위수 "
                 f"(출처 묶음 {'·'.join(sorted(vs.group.unique()))} × 조건마다 같은 가중, test 미사용)")
    else:
        vs = None
        ai_from = round(float(np.quantile(vr, args.q)), 3)
        basis = f"ai_from = val real P(AI) 의 {args.q:.0%} 분위수 (val {len(val)}장, test 미사용)"
    if ai_from < lo:          # real 점수가 아주 낮게 몰린 모델이면 보류 구간 없이 0.5 하나로
        ai_from = lo

    def rates(p: np.ndarray) -> dict:
        return {"ai": round(float((p >= ai_from).mean()), 4), "abstain": round(float(((p >= lo) & (p < ai_from)).mean()), 4),
                "real": round(float((p < lo).mean()), 4)}

    rule = (f"P(AI) < {lo} 실제 사진 / P(AI) >= {ai_from} AI 생성 (보류 구간 없음)" if ai_from == lo else
            f"P(AI) < {lo} 실제 사진 / {lo} <= P(AI) < {ai_from} 판단 보류 / P(AI) >= {ai_from} AI 생성")
    res = {
        "adapter": args.adapter,
        "real_below": lo,
        "ai_from": ai_from,
        "rule": rule,
        "basis": basis,
        "val_real": rates(vr), "val_fake": rates(vf),
        "calib_fake": rates(cal.p.to_numpy()) if len(cal) else None,
        "calib_sources": sorted(cal.source.unique().tolist()) if len(cal) else [],
    }
    if vs is not None:
        res["val_real_balanced"] = {f"{g}|{c}": rates(d.p.to_numpy()) for (g, c), d in vs.groupby(["group", "cond"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
