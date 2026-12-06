"""데모 렌더를 한 장에 모아 보기 (호스트에서 실행, GPU 불필요) — 공개 전 사람이 눈으로 확인하는 용도.

각 칸 위에: 번호 · 정답(실제 / AI + 생성기) · 모델 판정 · P(AI). 실제 사진은 렌더 단계에서 이미 블러 처리돼 있다.
확인할 것: 선명한(= AI 가상 인물) 얼굴 중 알아보는 유명인을 닮은 것, 아이처럼 보이는 사람, 그림 속 실명 글자.

    python scripts/demo_sheet.py --demo outputs/demo --out outputs/demo/_sheet.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def font(size: int) -> ImageFont.ImageFont:
    for f in ("C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=Path, default=Path("outputs/demo"))
    ap.add_argument("--out", type=Path, default=Path("outputs/demo/_sheet.jpg"))
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--w", type=int, default=420)
    args = ap.parse_args()

    picks = pd.read_csv(args.demo / "picks.csv")
    res = {}
    for line in open(args.demo / "results.jsonl", encoding="utf-8"):
        r = json.loads(line)
        res[r["name"]] = r
    cells = []
    for _, p in picks.iterrows():
        f = args.demo / f"{p['name']}.jpg"
        if not f.exists():
            continue
        r = res.get(p["name"], {})
        truth = "실제 (블러)" if p["label"] == "real" else f"AI · {p['generator']}"
        head = f"#{p['name'].split('_')[1]}  정답 {truth}"
        sub = f"판정 {r.get('verdict', '?')} · P(AI) {r.get('p', float('nan')):.2f} · {p.get('cond', '')}"
        cells.append((Image.open(f).convert("RGB"), head, sub, p["label"] == "real"))

    W, cols = args.w, args.cols
    th = [int(im.height * W / im.width) for im, *_ in cells]
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    rh = [max(th[i * cols:(i + 1) * cols]) + 64 for i in range(len(rows))]
    sheet = Image.new("RGB", (cols * W + (cols + 1) * 8, sum(rh) + 8 * (len(rows) + 1)), (247, 246, 242))
    d = ImageDraw.Draw(sheet)
    fh, fs = font(17), font(15)
    y = 8
    for ri, row in enumerate(rows):
        for ci, (im, head, sub, is_real) in enumerate(row):
            x = 8 + ci * (W + 8)
            d.rectangle([x, y, x + W, y + 60], fill=(43, 108, 176) if is_real else (221, 107, 32))
            d.text((x + 8, y + 6), head[:44], fill=(255, 255, 255), font=fh)
            d.text((x + 8, y + 34), sub[:52], fill=(255, 255, 255), font=fs)
            sheet.paste(im.resize((W, int(im.height * W / im.width))), (x, y + 62))
        y += rh[ri] + 8
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(f"{len(cells)}장 -> {args.out} ({sheet.size[0]}x{sheet.size[1]})")


if __name__ == "__main__":
    main()
