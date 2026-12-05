"""H2 부분 편집 확인용 그리드: [원본 크롭 | 편집 크롭 | 편집 크롭 + 정답 bbox] x N.

    python -m src.gen.viz_h2 --tag h2_smoke --n 8 --out outputs/h2_smoke_grid.jpg [--blur]
--blur: 발표용 (실존 인물 얼굴 익명화 — 편집 영역 밖을 흐림)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="h2")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--blur", action="store_true")
    args = ap.parse_args()

    recs = [json.loads(l) for l in (Path("data/generated") / args.tag / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = recs[: args.n]
    S = args.size
    grid = Image.new("RGB", (S * 3, S * len(recs)), "white")
    for i, r in enumerate(recs):
        src = Image.open(r["src"]).convert("RGB").crop(tuple(r["crop_box"])).resize((S, S), Image.LANCZOS)
        ed = Image.open(r["crop_file"]).convert("RGB").resize((S, S), Image.LANCZOS)
        boxed = ed.copy()
        if args.blur:
            src, ed, boxed = (x.filter(ImageFilter.GaussianBlur(6)) for x in (src, ed, boxed))
        if r.get("bbox"):
            x0, y0, x1, y1 = [v * S / 1000 for v in r["bbox"]]
            d = ImageDraw.Draw(boxed)
            d.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=3)
            d.text((x0 + 4, max(0, y0 - 12)), r["region"], fill=(255, 40, 40))
        for j, im in enumerate((src, ed, boxed)):
            grid.paste(im, (S * j, S * i))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.out, quality=88)
    print(f"saved {args.out} ({len(recs)} rows)")


if __name__ == "__main__":
    main()
