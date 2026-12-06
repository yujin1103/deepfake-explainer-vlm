"""부분 편집 전·후 설명용 그림 (docs/PARTIAL_EDIT_GUIDE.md) — 편집 모델별로 같은 얼굴·같은 지시문.

실제 인물 대신 AI 로 만든 가상 인물(H1 klein, 템플릿 프롬프트)에 generate_h2 와 같은 마스크·워크플로를 적용한다.
comfyui 가 켜져 있어야 함:  docker compose run --rm -T cv python scripts/viz_h2_edit.py --models klein kontext
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gen.generate_h1 import MODELS, submit, wait  # noqa: E402
from src.gen.generate_h2 import (EDITORS, KONTEXT, QWEN, REGIONS, SUFFIX, region_mask, soft,  # noqa: E402
                                 workflow, workflow_kontext, workflow_qwen)

PICK = {"eyes": 0, "mouth": 0, "hair": 1, "background": 1}          # 부위마다 보여 줄 지시문 번호
CFG = {"klein": (MODELS["klein"], workflow), "kontext": (KONTEXT, workflow_kontext), "qwen": (QWEN, workflow_qwen)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/views/crop/h1_klein__klein_00000_00001___crop.png"))
    ap.add_argument("--models", nargs="+", default=["klein", "kontext"])
    ap.add_argument("--out", type=Path, default=Path("docs/img/h2_edit_example.jpg"))
    args = ap.parse_args()
    im = Image.open(args.src).convert("RGB")
    S = im.size[0]
    boxes, probs, lms = MTCNN(keep_all=True, device="cpu").detect(im, landmarks=True)
    box, lm = boxes[0], lms[0]
    tag = "viz_h2"
    (Path("comfy/input") / tag).mkdir(parents=True, exist_ok=True)
    im.save(Path("comfy/input") / tag / "src.png")
    client = str(uuid.uuid4())
    rows = []
    for model in args.models:
        cfg, build = CFG[model]
        tiles = []
        for region, (kr, edits) in REGIONS.items():
            m = region_mask(region, box, lm, S)
            soft(m, radius=S / 100).save(Path("comfy/input") / tag / f"mask_{region}.png")
            edit = edits[PICK[region]]
            files = wait(submit(build(cfg, f"{tag}/src.png", f"{tag}/mask_{region}.png", edit + SUFFIX, 1234, 768, S,
                                      f"{tag}/{model}_{region}"), client))
            tiles.append((Image.open(Path("data/generated") / files[0]).convert("RGB"), f"{kr}: {edit[:34]}"))
            print(model, region, files[0], flush=True)
        rows.append((EDITORS[model].replace(" 부분편집", ""), tiles))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    W = S
    sheet = Image.new("RGB", (W * 5 + 60, (W + 40) * len(rows) + 10), (247, 246, 242))
    d = ImageDraw.Draw(sheet)
    for ri, (name, tiles) in enumerate(rows):
        y = 10 + ri * (W + 40)
        sheet.paste(im, (10, y + 30))
        d.text((12, y + 4), f"원본 (가상 인물) · {name}", fill=(20, 33, 61), font=font)
        for ci, (t, label) in enumerate(tiles):
            x = 10 + (ci + 1) * (W + 10)
            sheet.paste(t, (x, y + 30))
            d.text((x + 2, y + 4), label, fill=(20, 33, 61), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=90)
    print("->", args.out)


if __name__ == "__main__":
    main()
