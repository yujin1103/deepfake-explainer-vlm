"""학습에 쓰이지 않은(held-out) real/fake 이미지 확보 — 게이트 없는 공개 데이터셋.

julienlucas/midjourney-dalle-sd-nanobananapro-dataset (MIT)
  - test split 2,000장 (real 1,000 / fake 1,000: Midjourney, DALL-E, SD, Nano Banana Pro 혼합, 생성기 라벨 없음)
  - 기존 ViT 가 한 번도 못 본 real 사진 -> 섭동 실험 [C] 를 '암기' 없이 다시 하기 위해 필요

사용 (컨테이너 안):
    python -m src.data.download_heldout --split test
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from tqdm import tqdm

REPO = "julienlucas/midjourney-dalle-sd-nanobananapro-dataset"
LABELS = {0: "fake", 1: "real"}   # 데이터셋 카드의 class_label 순서


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=Path("data/heldout/julienlucas"))
    args = ap.parse_args()

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if f.startswith(f"data/{args.split}-") and f.endswith(".parquet")]
    counts = {"real": 0, "fake": 0}
    for f in files:
        local = hf_hub_download(REPO, f, repo_type="dataset")
        table = pq.read_table(local)
        for i, row in enumerate(tqdm(table.to_pylist(), desc=f)):
            lab = LABELS[int(row["label"])]
            img = row["image"]
            data = img["bytes"] if isinstance(img, dict) else img
            im = Image.open(io.BytesIO(data))
            ext = (im.format or "PNG").lower().replace("jpeg", "jpg")
            d = args.out / args.split / lab
            d.mkdir(parents=True, exist_ok=True)
            # 원본 바이트 그대로 저장 (재인코딩하면 압축 흔적이 바뀐다)
            (d / f"{Path(f).stem}_{i:05d}.{ext}").write_bytes(data)
            counts[lab] += 1
    print(f"saved: {counts} -> {args.out / args.split}")


if __name__ == "__main__":
    main()
