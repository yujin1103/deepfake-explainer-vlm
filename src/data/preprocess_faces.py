"""real / fake 를 '똑같은 절차'로 얼굴 크롭 -> 축소만 해서 정규화.

기존 데이터의 shortcut(real=512 정렬 얼굴, fake=작은 크롭을 확대)을 없애는 단계.
  1) MTCNN(P-Net -> R-Net -> O-Net, R-CNN 계열과 같은 '후보 생성 -> 정제' 구조)으로 얼굴 검출
  2) 얼굴 크기 x margin 의 정사각형 크롭 (두 클래스 동일한 구도)
  3) 크롭 한 변이 target 보다 작으면 '버린다' (확대 금지: 보간 흔적이 fake 쪽에만 생기는 것을 막음)
  4) target 으로 LANCZOS 축소, PNG(무손실) 저장 -> JPEG 압축은 학습 시 두 클래스에 랜덤으로 동일 적용

사용 (컨테이너 안):
    python -m src.data.preprocess_faces \
        --input /src_data/ai_data_cropped/real:real:archive \
        --input /src_data/ai_data/fake:fake:capstone \
        --out data/processed/v1 --target 384
  --input 형식은  경로:label:source  (label = real|fake)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps
from tqdm import tqdm

from src.data.common import list_images, parse_generator


def square_box(cx: float, cy: float, side: float, W: int, H: int) -> tuple[int, int, int, int] | None:
    """중심/한 변으로 정사각 박스를 만들고 이미지 안으로 밀어 넣는다. 이미지보다 크면 이미지 짧은 변으로 줄인다."""
    side = min(side, W, H)
    x0 = min(max(cx - side / 2, 0), W - side)
    y0 = min(max(cy - side / 2, 0), H - side)
    return int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))


def process_one(mtcnn: MTCNN, src: Path, label: str, source: str, out_dir: Path,
                target: int, margin: float, min_prob: float) -> dict:
    rec = {"src_path": str(src), "label": label, "source": source,
           "generator": parse_generator(src, label) if source == "capstone" else
                        (label if label == "real" else src.parent.name)}
    try:
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    except Exception as e:
        return {**rec, "status": f"read_error:{e!r}"}
    W, H = im.size
    rec.update(orig_w=W, orig_h=H)

    boxes, probs = mtcnn.detect(im)
    if boxes is None:
        return {**rec, "status": "no_face"}
    # 신뢰도 기준을 넘는 얼굴 중 가장 큰 것
    cand = [(b, p) for b, p in zip(boxes, probs) if p is not None and p >= min_prob]
    if not cand:
        return {**rec, "status": "low_conf", "face_prob": float(max(p for p in probs if p is not None))}
    (x1, y1, x2, y2), prob = max(cand, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
    fw, fh = x2 - x1, y2 - y1
    box = square_box((x1 + x2) / 2, (y1 + y2) / 2, max(fw, fh) * margin, W, H)
    side = box[2] - box[0]
    rec.update(face_prob=float(prob), face_px=float(max(fw, fh)), crop_side=side,
               face_ratio=float(max(fw, fh) / side), n_faces=len(cand))
    if side < target:
        return {**rec, "status": "too_small"}        # 확대하지 않고 버림

    crop = im.crop(box).resize((target, target), Image.LANCZOS)
    out_path = out_dir / label / f"{source}__{rec['generator']}__{src.stem}.png".replace(" ", "_")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="PNG")
    return {**rec, "status": "ok", "out_path": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True, help="경로:label:source")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, default=384)
    # 1.8 은 real(512 정렬 얼굴)에서 이미지 밖으로 넘쳐 face_ratio 가 real 0.74 / fake 0.56 으로 갈렸다.
    # 1.3 이면 real 도 이미지 안에 들어가 두 클래스 구도가 맞는다 (fake 보존율 84%, smoke 80장 기준)
    ap.add_argument("--margin", type=float, default=1.3, help="크롭 한 변 = 얼굴 크기 x margin")
    ap.add_argument("--min-prob", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=None, help="입력별 최대 개수 (smoke test / 샘플링)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(keep_all=True, device=device)
    print(f"device={device}")

    rows = []
    for spec in args.input:
        path, label, source = spec.rsplit(":", 2)
        assert label in ("real", "fake"), spec
        # 이전 프로젝트의 fake 폴더(Deepfake_Capstone)에 섞여 있던 카카오톡 이미지(13장)는 라벨이 불확실해서 제외
        paths = [p for p in list_images(Path(path)) if "KakaoTalk" not in p.name]
        if args.limit and len(paths) > args.limit:
            paths = random.Random(args.seed).sample(paths, args.limit)
        for p in tqdm(paths, desc=f"{source}/{label}"):
            rows.append(process_one(mtcnn, p, label, source, args.out, args.target, args.margin, args.min_prob))

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "manifest.csv", index=False, encoding="utf-8-sig")

    print("\n== 처리 결과 (label/source x status)")
    print(df.groupby(["label", "source", "status"]).size().unstack(fill_value=0))
    okdf = df[df.status == "ok"]
    if len(okdf):
        print("\n== 남은 데이터의 face_ratio (얼굴/크롭) — 두 클래스가 비슷해야 구도 shortcut 이 없다")
        print(okdf.groupby("label")["face_ratio"].describe()[["count", "mean", "50%"]])
        print("\n== 생성기별 개수")
        print(okdf.groupby(["label", "generator"]).size())


if __name__ == "__main__":
    main()
