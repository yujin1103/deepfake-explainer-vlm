"""인스타그램식 색감 필터(sns.op_filter) 조건 평가 — "필터만 씌운 실제 사진을 AI 로 오판하나?"

기존 평가의 보정앱 편집 표본과 같은 실제 사진(382장)에 필터 7종을 하나씩 걸어 v6 판정을 잰다.
(clarendon·juno·gingham·lark·valencia = 색 곡선+비네팅, inkwell = 흑백, grain = 필름 그레인 노이즈)

    python -m src.vlm.eval_filters --out outputs/eval_filters/v6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import sns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("outputs/eval/v6/predictions.csv"))
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool_v6.csv"))
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--presets", nargs="*", default=sns.FILTER_PRESETS)
    ap.add_argument("--with-fake", action="store_true", help="AI 사진에도 같은 필터 (세트당 일부)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from src.vlm.evaluate import score_pfake
    from src.vlm.qwen import load
    op = json.loads(args.op.read_text(encoding="utf-8"))
    pred = pd.read_csv(args.pred, low_memory=False)
    base = pred[pred.cond == "phoneedit"].drop_duplicates("id")[["id", "set", "label", "view", "generator"]]
    if not args.with_fake:
        base = base[base.label == "real"]
    else:
        base = pd.concat([base[base.label == "real"],
                          base[base.label == "fake"].groupby("set", group_keys=False).head(20)])
    pool = pd.read_csv(args.pool, low_memory=False).set_index("id")
    base["file"] = base.id.map(pool.file)
    args.out.mkdir(parents=True, exist_ok=True)

    # 필터 예시 그림 (가상 인물 H1 1장에 7종)
    h1 = pool[(pool.split == "test") & (pool.source == "h1_zimage") & (pool.view == "crop")].file.head(1)
    if len(h1):
        src = Image.open(h1.iloc[0]).convert("RGB")
        tiles = [src] + [sns.op_filter(src, p) for p in args.presets]
        sheet = Image.new("RGB", (src.size[0] * len(tiles), src.size[1]))
        for k, t in enumerate(tiles):
            sheet.paste(t, (k * src.size[0], 0))
        sheet.save(args.out / "filters_virtual.jpg", quality=90)

    model, proc = load(args.model, quant4=True, adapter=op["adapter"])
    rows = []
    for preset in args.presets:
        ps = []
        for s in range(0, len(base), 32):
            c = base.iloc[s:s + 32]
            ims = [sns.snap32(sns.op_filter(Image.open(f).convert("RGB"), preset)) for f in c.file]
            ps += score_pfake(model, proc, ims, bs=args.bs)
        rows.append(base.assign(preset=preset, p=ps))
        print(f"{preset}: done", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")

    lo, hi = op["real_below"], op["ai_from"]
    jp = pred[pred.cond == "jpeg90"].set_index("id").p_vlm
    lines = [f"# 인스타그램식 필터 조건 ({Path(op['adapter']).parent.name}, 판정 문턱 {lo}/{hi})", "",
             "| 필터 | 라벨 | n | AI 판정 | 보류 | 실제 | P 중앙값 |", "|---|---|---:|---:|---:|---:|---:|"]
    ref = base.assign(p=base.id.map(jp))
    for name, g in [("필터 없음 (JPEG 90)", ref)] + [(p, df[df.preset == p]) for p in args.presets]:
        for lab, h in g.groupby("label"):
            p = h.p.to_numpy()
            lines.append(f"| {name} | {lab} | {len(h)} | {100 * (p >= hi).mean():.1f}% | "
                         f"{100 * ((p >= lo) & (p < hi)).mean():.1f}% | {100 * (p < lo).mean():.1f}% | {np.median(p):.3f} |")
    txt = "\n".join(lines)
    (args.out / "summary.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
