"""부분 편집(H2) 마스크가 어디에 잡히는지 보여 주는 설명용 그림 (docs/PARTIAL_EDIT_GUIDE.md).

실제 인물 대신 AI 로 만든 가상 인물(H1 klein, 템플릿 프롬프트라 실명 없음) 얼굴에 generate_h2.region_mask 를 그대로 적용한다.
    docker compose run --rm -T -e CUDA_VISIBLE_DEVICES= cv python scripts/viz_h2_masks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gen.generate_h2 import REGIONS, norm_bbox, region_mask  # noqa: E402

SRC = sorted(Path("data/views/crop").glob("h1_klein__klein_000*___crop.png"))
COLORS = {"eyes": (221, 107, 32), "mouth": (214, 158, 46), "hair": (43, 108, 176), "background": (56, 161, 105)}


def main() -> None:
    mtcnn = MTCNN(keep_all=True, device="cpu")
    for f in SRC:                                        # 얼굴이 정면이고 크게 잡힌 첫 이미지
        im = Image.open(f).convert("RGB")
        boxes, probs, lms = mtcnn.detect(im, landmarks=True)
        if boxes is not None and probs[0] >= 0.99:
            break
    S = im.size[0]
    box, lm = boxes[0], lms[0]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    for region, (kr, edits) in REGIONS.items():
        m = region_mask(region, box, lm, S)
        over = np.asarray(im, np.float32).copy()
        over[m] = over[m] * 0.45 + np.array(COLORS[region], np.float32) * 0.55
        t = Image.fromarray(over.astype(np.uint8))
        d = ImageDraw.Draw(t)
        b = norm_bbox(m, (0, 0, S, S))
        if b:
            d.rectangle([v * S / 1000 for v in b], outline=(255, 255, 255), width=3)   # 정답 상자 (흰색)
        for p in lm:
            d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=(255, 0, 0))     # 랜드마크 5점 (빨강)
        d.rectangle([0, 0, S, 34], fill=(20, 33, 61))
        d.text((10, 5), f"{kr} ({region}) · 면적 {m.mean() * 100:.0f}%", fill=(255, 255, 255), font=font)
        tiles.append(t)
    sheet = Image.new("RGB", (S * 4 + 30, S + 20), (247, 246, 242))
    for i, t in enumerate(tiles):
        sheet.paste(t, (10 + i * (S + 3), 10))
    out = Path("docs/img/h2_masks.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print(f"{f.name} -> {out}")


if __name__ == "__main__":
    main()
