"""H2(실존 인물 부분 편집)의 원본 후보에서 '미성년자로 보이는 사진'을 제외.

아동 사진은 무해한 편집이라도 조작 대상으로 쓰지 않는다 (윤리 원칙). 보수적으로:
P(child) 가 낮은 사진만 허용 목록에 넣는다 (애매하면 제외).

    python -m src.vlm.filter_adults --n 1600 --out data/manifests/h2_adult_ok.txt
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from src.data.common import list_images
from src.vlm.qwen import MODEL_4B, load, next_token_probs

PROMPT = ("Look at the main person in this photo. Is this person a child or a teenager "
          "(clearly younger than 18 years old)? Answer with only yes or no.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/src_data/ai_data_cropped/real"))
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--max-p-child", type=float, default=0.15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/manifests/h2_adult_ok.txt"))
    args = ap.parse_args()

    paths = [p for p in list_images(args.src) if "KakaoTalk" not in p.name]
    random.Random(args.seed).shuffle(paths)
    paths = paths[: args.n]
    model, proc = load(MODEL_4B)
    keep, rows = [], []
    for i in tqdm(range(0, len(paths), args.bs), desc="adult filter"):
        chunk = paths[i:i + args.bs]
        imgs = [Image.open(p).convert("RGB").resize((384, 384), Image.LANCZOS) for p in chunk]
        for p, r in zip(chunk, next_token_probs(model, proc, imgs, PROMPT, {"yes": ["yes", "Yes"], "no": ["no", "No"]})):
            rows.append((p.stem, r["yes"], r["_coverage"]))
            if r["yes"] <= args.max_p_child:
                keep.append(p.stem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(keep), encoding="utf-8")
    with (args.out.with_suffix(".scores.tsv")).open("w", encoding="utf-8") as f:
        f.write("stem\tp_child\tyesno_mass\n")
        for s, pc, cov in rows:
            f.write(f"{s}\t{pc:.4f}\t{cov:.3f}\n")
    print(f"adult ok: {len(keep)}/{len(paths)} (excluded {len(paths) - len(keep)}) -> {args.out}")
    print(f"평균 yes/no 확률질량(프롬프트 준수도): {sum(r[2] for r in rows) / len(rows):.3f}")


if __name__ == "__main__":
    main()
