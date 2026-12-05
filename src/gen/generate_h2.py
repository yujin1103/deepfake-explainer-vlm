"""H2: 실제 사진의 '일부만' AI 로 편집 -> 조작 위치 정답(bbox)이 자동으로 생기는 데이터.

절차 (이미지 1장당)
  1) real 아카이브 사진(512 정렬 얼굴)에서 MTCNN 5점 랜드마크 검출
  2) 편집 부위(눈/입/머리카락/배경) 마스크를 랜드마크 기하로 생성 -> 가장자리 블러(soft mask)
  3) ComfyUI: FLUX.2-klein 편집 (ReferenceLatent=원본 참조 + SetLatentNoiseMask=마스크 안만 재생성)
  4) 마스크 밖은 '원본 픽셀 그대로' 합성(ImageCompositeMasked) -> 진짜 픽셀 90%+ 인 가장 어려운 fake
  5) 학습 파이프라인과 같은 얼굴 크롭(margin 1.3) -> 384, 크롭 좌표 기준 정답 bbox(0~1000 정규화) 저장

윤리: 실존 인물 사진 편집이므로 연구용으로만 쓰고, 발표 자료에는 블러 처리하거나 H1(가상 인물) 예시를 쓴다.
      미성년자로 보이는 사진(filter_adults)과 식별 가능한 유명인(kpop_* 연예인 사진)은 편집 대상에서 제외.

사용 (cv 컨테이너, comfyui 서비스 실행 중):
    python -m src.gen.generate_h2 --n 6 --tag h2_smoke
    python -m src.gen.generate_h2 --n 700
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageDraw, ImageFilter

from src.data.common import list_images, stable_split
from src.data.preprocess_faces import square_box
from src.gen.generate_h1 import MODELS, submit, wait

REGIONS = {
    "eyes": ("눈", [
        "Make the person's eyes closed.",
        "Make the person look to the side with their eyes.",
        "Give the person thick black-rimmed glasses.",
        "Change the person's eye color to bright green.",
    ]),
    "mouth": ("입", [
        "Make the person smile widely, showing their teeth.",
        "Make the person's mouth closed with a neutral expression.",
        "Make the person's mouth open as if surprised.",
        "Make the person's lips bright red with lipstick.",
    ]),
    "hair": ("머리카락", [
        "Change the hair to short curly black hair.",
        "Change the hair to long blonde hair.",
        "Make the hair gray.",
        "Add straight bangs covering the forehead.",
    ]),
    "background": ("배경", [
        "Replace the background with a busy city street.",
        "Replace the background with a sunny beach.",
        "Replace the background with a modern office interior.",
        "Replace the background with a green forest.",
    ]),
}
REGION_WEIGHTS = {"eyes": 0.3, "mouth": 0.3, "hair": 0.2, "background": 0.2}
SUFFIX = " Keep the person's identity and everything else unchanged. Photorealistic photo."


def _ellipse(size: int, cx, cy, ax, ay) -> np.ndarray:
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).ellipse([cx - ax, cy - ay, cx + ax, cy + ay], fill=255)
    return np.array(m) > 0


def region_mask(region: str, box, lm, size: int) -> np.ndarray:
    """랜드마크(왼눈, 오른눈, 코, 입왼, 입오) 기하로 부위 마스크(bool) 생성."""
    x1, y1, x2, y2 = box
    fw, fh = x2 - x1, y2 - y1
    fcx = (x1 + x2) / 2
    le, re_, nose, ml, mr = lm
    d = float(np.hypot(*(re_ - le)))
    ecx, ecy = (le + re_) / 2
    if region == "eyes":
        return _ellipse(size, ecx, ecy, 0.95 * d, 0.42 * d)
    if region == "mouth":
        mcx, mcy = (ml + mr) / 2
        mw = float(np.hypot(*(mr - ml))) / 2
        return _ellipse(size, mcx, mcy + 0.05 * d, mw + 0.35 * d, 0.45 * d)
    if region == "hair":
        m = _ellipse(size, fcx, y1 + 0.05 * fh, 0.8 * fw, 0.55 * fh)
        m[int(max(0, ecy - 0.35 * d)):, :] = False          # 눈썹 아래는 제외
        return m
    if region == "background":
        head = _ellipse(size, fcx, (y1 + y2) / 2 - 0.08 * fh, 0.78 * fw, 0.85 * fh)
        neck = np.zeros((size, size), bool)
        neck[int((y1 + y2) / 2):, int(fcx - 0.45 * fw):int(fcx + 0.45 * fw)] = True
        return ~(head | neck)
    raise KeyError(region)


def soft(mask: np.ndarray, radius: float) -> Image.Image:
    return Image.fromarray((mask * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius))


def workflow(c: dict, img_name: str, mask_name: str, prompt: str, seed: int, work: int, out: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": c["unet"], "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": c["clip"], "type": c["clip_type"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": ""}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": c["vae"]}},
        "20": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "21": {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"}},
        "22": {"class_type": "ImageScale", "inputs": {"image": ["20", 0], "upscale_method": "lanczos",
                                                      "width": work, "height": work, "crop": "disabled"}},
        "23": {"class_type": "VAEEncode", "inputs": {"pixels": ["22", 0], "vae": ["8", 0]}},
        "24": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["23", 0]}},
        "25": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["23", 0], "mask": ["21", 0]}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": c["sampler"]}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": c["steps"], "width": work, "height": work}},
        "14": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["24", 0],
                                                     "negative": ["5", 0], "cfg": c["cfg"]}},
        "7": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0], "sigmas": ["13", 0],
            "latent_image": ["25", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["8", 0]}},
        "26": {"class_type": "ImageScale", "inputs": {"image": ["9", 0], "upscale_method": "lanczos",
                                                      "width": out, "height": out, "crop": "disabled"}},
        # 마스크 밖은 원본 픽셀 그대로
        "27": {"class_type": "ImageCompositeMasked", "inputs": {"destination": ["20", 0], "source": ["26", 0],
                                                                "x": 0, "y": 0, "resize_source": False,
                                                                "mask": ["21", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["27", 0], "filename_prefix": prefix}},
    }


def norm_bbox(mask: np.ndarray, crop) -> list[int] | None:
    """크롭 좌표계 0~1000 정규화 bbox (Qwen-VL grounding 관례)."""
    cx0, cy0, cx1, cy1 = crop
    sub = mask[cy0:cy1, cx0:cx1]
    ys, xs = np.where(sub)
    if len(xs) == 0:
        return None
    s = cx1 - cx0
    return [int(round(v / s * 1000)) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/src_data/ai_data_cropped/real"))
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--tag", default="h2")
    ap.add_argument("--work", type=int, default=768, help="모델 작업 해상도 (512 원본을 업샘플해 편집)")
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--margin", type=float, default=1.3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--allow", type=Path, default=Path("data/manifests/h2_adult_ok.txt"),
                    help="성인으로 판정된 원본 stem 목록 (src.vlm.filter_adults). 없으면 중단")
    args = ap.parse_args()

    cfg = MODELS["klein"]
    rng = random.Random(args.seed)
    if not args.allow.exists():
        raise SystemExit(f"허용 목록 없음: {args.allow} -> 먼저 python -m src.vlm.filter_adults 실행 (미성년자 사진 편집 방지)")
    allow = set(args.allow.read_text(encoding="utf-8").split())
    # 식별 가능한 실존 유명인(아카이브의 kpop_* = 연예인 사진)은 조작 대상에서 제외 — 탐지용 real 로만 사용
    srcs = [p for p in list_images(args.src)
            if "KakaoTalk" not in p.name and p.stem in allow and not p.stem.lower().startswith("kpop")]
    print(f"성인 허용 목록 {len(allow)} -> 후보 {len(srcs)}")
    rng.shuffle(srcs)
    out_dir = Path("data/generated") / args.tag
    crop_dir = out_dir / "crops"
    in_dir = Path("comfy/input") / args.tag
    for d in (out_dir, crop_dir, in_dir):
        d.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.jsonl"
    done = set()
    if meta_path.exists():
        done = {json.loads(l)["src_stem"] for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(keep_all=True, device=device)
    client = str(uuid.uuid4())
    made, i = len(done), 0
    t_all = time.time()
    with meta_path.open("a", encoding="utf-8") as mf:
        while made < args.n and i < len(srcs):
            p = srcs[i]
            i += 1
            if p.stem in done:
                continue
            im = Image.open(p).convert("RGB")
            S = im.size[0]
            if im.size != (S, S):
                continue
            boxes, probs, lms = mtcnn.detect(im, landmarks=True)
            if boxes is None:
                continue
            k = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) if pr and pr >= 0.95 else -1
                               for b, pr in zip(boxes, probs)]))
            if probs[k] is None or probs[k] < 0.95:
                continue
            box, lm = boxes[k], lms[k]
            crop = square_box((box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                              max(box[2] - box[0], box[3] - box[1]) * args.margin, S, S)
            if crop[2] - crop[0] < args.crop:
                continue
            # 부위 선택: 크롭 안 마스크 면적이 1.5% 미만이면 다른 부위
            regions = list(REGION_WEIGHTS)
            region = rng.choices(regions, weights=[REGION_WEIGHTS[r] for r in regions])[0]
            m = region_mask(region, box, lm, S)
            cm = np.zeros_like(m)
            cm[crop[1]:crop[3], crop[0]:crop[2]] = True
            m &= cm                                            # 크롭 밖 편집은 안 보이므로 제외
            area = m[crop[1]:crop[3], crop[0]:crop[2]].mean()
            if area < 0.015:
                continue
            region_kr, edits = REGIONS[region]
            edit = rng.choice(edits)
            seed = rng.randrange(2**31)
            uid = f"{made:05d}"
            img_name, mask_name = f"{args.tag}/{uid}_src.png", f"{args.tag}/{uid}_mask.png"
            im.save(Path("comfy/input") / img_name)
            soft(m, radius=S / 100).save(Path("comfy/input") / mask_name)

            t0 = time.time()
            files = wait(submit(workflow(cfg, img_name, mask_name, edit + SUFFIX, seed, args.work, S,
                                         f"{args.tag}/edit_{uid}"), client))
            edited = Image.open(Path("data/generated") / files[0]).convert("RGB")
            edited.crop(crop).resize((args.crop, args.crop), Image.LANCZOS).save(crop_dir / f"{uid}.png")
            diff = np.abs(np.asarray(edited, np.float32) - np.asarray(im, np.float32)).mean(-1)
            delta = float(diff[m].mean()) if m.any() else 0.0       # 마스크 안 평균 픽셀 변화(0~255)
            rec = {"uid": uid, "src": str(p), "src_stem": p.stem, "split": stable_split(p.stem, args.test_frac),
                   "region": region, "region_kr": region_kr, "edit": edit, "seed": seed,
                   "file": files[0], "crop_file": str(crop_dir / f"{uid}.png"), "crop_box": list(crop),
                   "bbox": norm_bbox(m, crop), "mask_area": round(float(area), 4), "delta": round(delta, 2),
                   "sec": round(time.time() - t0, 2)}
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            made += 1
            print(f"[{made}/{args.n}] {rec['sec']:4.1f}s {region:10s} area={area:.3f} {edit[:40]}")
    print(f"done {made} in {(time.time() - t_all) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
