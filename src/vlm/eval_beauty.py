"""뷰티앱 보정(sns.op_beauty: 턱 깎기·눈 키우기·피부 보정·화이트닝) 조건 평가 — 재학습 없이 추가 조건만.

기존 평가의 '보정앱 편집'(phoneedit: 스무딩+샤픈) 표본과 같은 이미지(세트당 100장)에 op_beauty 를 걸어
  - 보정한 실제 사진을 AI 로 오판하는 비율 / 보류 비율
  - 보정한 AI 사진의 탐지율
을 같은 운영 문턱으로 잰다. jpeg90·phoneedit 점수(predictions.csv)와 같은 id 로 나란히 비교.

    python -m src.vlm.eval_beauty --pred outputs/eval/v6/predictions.csv --pool data/manifests/pool_v6.csv --out outputs/eval_beauty/v6
    python -m src.vlm.eval_beauty ... --zero-shot --real-only --out outputs/eval_beauty/zeroshot8b
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import sns


def beauty_view(path: str, key: str) -> Image.Image:
    return sns.snap32(sns.op_beauty(Image.open(path).convert("RGB"), random.Random(f"beauty:{key}")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("outputs/eval/v6/predictions.csv"))
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool_v6.csv"))
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--examples", type=int, default=6, help="전후 비교 그림용 (가상 인물 H1 만)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from src.vlm.evaluate import score_pfake
    from src.vlm.qwen import load
    op = json.loads(args.op.read_text(encoding="utf-8"))
    pred = pd.read_csv(args.pred, low_memory=False)
    wide = pred.pivot_table(index="id", columns="cond", values="p_vlm")
    base = pred[pred.cond == "phoneedit"].drop_duplicates("id")[["id", "set", "label", "view", "generator", "source", "group"]]
    if args.real_only:
        base = base[base.label == "real"]
    pool = pd.read_csv(args.pool, low_memory=False).set_index("id")
    base["file"] = base.id.map(pool.file)
    args.out.mkdir(parents=True, exist_ok=True)

    # 전후 비교 그림 (가상 인물 H1 — 실존 인물 아님)
    ex = base[base.generator == "Z-Image (H1)"].head(args.examples)
    if len(ex):
        tiles = []
        for f, i in zip(ex.file, ex.id):
            a = sns.snap32(sns.jpeg(Image.open(f).convert("RGB"), 90))
            b = beauty_view(f, i)
            t = Image.new("RGB", (a.size[0] + b.size[0], max(a.size[1], b.size[1])))
            t.paste(a, (0, 0)); t.paste(b, (a.size[0], 0))
            tiles.append(t.resize((t.size[0] * 300 // t.size[1], 300)))
        sheet = Image.new("RGB", (max(t.size[0] for t in tiles), 300 * len(tiles)))
        for k, t in enumerate(tiles):
            sheet.paste(t, (0, 300 * k))
        sheet.save(args.out / "beauty_before_after_virtual.jpg", quality=90)

    model, proc = load(args.model, quant4=True, adapter=None if args.zero_shot else op["adapter"])
    ps = []
    for s in range(0, len(base), 32):
        c = base.iloc[s:s + 32]
        ps += score_pfake(model, proc, [beauty_view(f, i) for f, i in zip(c.file, c.id)], bs=args.bs)
        if s % 320 == 0:
            print(f"scored {len(ps)}/{len(base)}", flush=True)
    base["p_beauty"] = ps
    if not args.zero_shot:
        base = base.join(wide[["jpeg90", "phoneedit"]], on="id")
    base.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")

    lo, hi = (op["real_below"], op["ai_from"]) if not args.zero_shot else (0.5, 0.5)
    def r(p):
        p = np.asarray(p)
        return f"AI {100 * (p >= hi).mean():5.1f}% / 보류 {100 * ((p >= lo) & (p < hi)).mean():4.1f}% / 실제 {100 * (p < lo).mean():5.1f}%"
    tag = Path(op["adapter"]).parent.name            # outputs/train/v7/adapter -> v7
    lines = [f"# 뷰티앱 보정 조건 ({'zero-shot, 기준 0.5' if args.zero_shot else f'{tag}, 운영 문턱 {lo}/{hi}'})", ""]
    cols = ["p_beauty"] + ([] if args.zero_shot else ["jpeg90", "phoneedit"])
    for lab in ["real", "fake"]:
        g = base[base.label == lab]
        if len(g) == 0:
            continue
        lines.append(f"## {'실제 사진' if lab == 'real' else 'AI 사진'} (n={len(g)})")
        for c in cols:
            lines.append(f"- {c:10s}: {r(g[c])}")
        if lab == "real":
            for s, h in g.groupby("set"):
                lines.append(f"  - {s} (n={len(h)}): 뷰티 보정 {r(h.p_beauty)}")
        lines.append("")
    if not args.zero_shot and base.label.nunique() == 2:
        from sklearn.metrics import roc_auc_score
        rl, fk = base[base.label == "real"], base[base.label == "fake"]
        y = [0] * len(rl) + [1] * len(fk)
        lines.append(f"- AUC 뷰티 보정한 실제 vs AI(그대로 JPEG 90): {roc_auc_score(y, list(rl.p_beauty) + list(fk.jpeg90)):.3f}")
        lines.append(f"- AUC 뷰티 보정한 실제 vs 뷰티 보정한 AI: {roc_auc_score(y, list(rl.p_beauty) + list(fk.p_beauty)):.3f}")
    txt = "\n".join(lines)
    (args.out / "summary.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
