"""VLM 학습/평가용 이미지 풀 구성 + 뷰 이미지 생성.

shortcut 방지 원칙 (기존 ViT 실패에서 얻은 교훈)
  1) 뷰 통일: 모든 이미지는 두 뷰 중 하나로만 모델에 들어간다
       crop : 얼굴 정사각 크롭(margin 1.3) -> 384x384
       full : 전체 장면, 종횡비 버킷 {1:1, 4:5, 3:4} 중 '클래스와 무관하게 랜덤' -> 긴 변 768 (32 배수)
     Qwen-VL 은 M-RoPE 로 이미지 격자 모양을 알 수 있어서, 해상도/종횡비가 클래스별로 다르면 그 자체가 단서가 된다
  2) 확대 금지: 뷰보다 작은 원본은 버린다
  3) 분할 고정: 파일명 해시(stable_split) — 원 학습의 '시드 없는 random_split' 문제 재발 방지
  4) 출처 분리 평가: 테스트 생성기(Z-Image, Treasure 상용/오픈)는 학습에 전혀 넣지 않는다

출력: data/views/{crop,full}/<id>.png , data/views/_meta/<source>.csv , data/manifests/pool.csv
재실행하면 캐시된 소스는 건너뛰고 새로 생긴 소스(예: 나중에 생성한 H1 Z-Image)만 처리한다.

    python -m src.vlm.build_pool
    python -m src.vlm.build_pool --refresh h1_zimage
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps
from tqdm import tqdm

from src.data.common import list_images, parse_generator, stable_split
from src.data.preprocess_faces import square_box

VIEWS = Path("data/views")
CROP = 384
FULL_BUCKETS = [(768, 768), (608, 768), (576, 768)]   # (w, h) — 1:1, 4:5, 3:4 (전부 32 배수)
MIN_FACE_FRAC = 0.12                                  # full 뷰: 얼굴 크기 / 뷰 높이

COMMERCIAL = {"gpt-image-1.5", "Imagen4", "Nano-Banana-Pro", "Nano Banana", "Midjourney V7", "doubao-seedream-4.0"}


def sid(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", s)


# ---------------------------------------------------------------- 뷰 생성
def full_view(im: Image.Image, center, rng: random.Random):
    W, H = im.size
    tw, th = rng.choice(FULL_BUCKETS)
    ar = tw / th
    cw, ch = (H * ar, H) if W / H > ar else (W, W / ar)
    if ch < th:                      # 확대 금지
        return None, None
    cx, cy = center if center else (W / 2, H / 2)
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - ch / 2, 0), H - ch)
    box = (round(x0), round(y0), round(x0 + cw), round(y0 + ch))
    return im.crop(box).resize((tw, th), Image.LANCZOS), ch


def detect(mtcnn, im: Image.Image, det_long: int = 1280):
    """큰 이미지는 축소해서 검출 후 좌표 복원. 신뢰도 0.95 이상 중 가장 큰 얼굴."""
    W, H = im.size
    s = min(1.0, det_long / max(W, H))
    small = im.resize((round(W * s), round(H * s)), Image.BILINEAR) if s < 1 else im
    boxes, probs = mtcnn.detect(small)
    if boxes is None:
        return None
    cand = [(b / s, p) for b, p in zip(boxes, probs) if p is not None and p >= 0.95]
    if not cand:
        return None
    b, p = max(cand, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
    return [float(v) for v in b], float(p)


def process_source(name: str, paths: list[Path], label: str, gen_fn, split_fn, group: str,
                   views: tuple[str, ...], max_n: int, mtcnn, seed: int) -> pd.DataFrame:
    rng = random.Random(f"{seed}:{name}")
    paths = list(paths)
    rng.shuffle(paths)
    paths = paths[:max_n]
    rows = []
    for p in tqdm(paths, desc=name, mininterval=5):
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception:
            continue
        det = detect(mtcnn, im)
        if det is None:
            continue
        (x1, y1, x2, y2), prob = det
        fpx = max(x2 - x1, y2 - y1)
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        base = dict(label=label, source=name, generator=gen_fn(p), group=group, split=split_fn(p),
                    orig=str(p), orig_w=im.size[0], orig_h=im.size[1], face_prob=round(prob, 4))
        if "crop" in views:
            box = square_box(center[0], center[1], fpx * 1.3, *im.size)
            if box[2] - box[0] >= CROP:
                vid = sid(f"{name}__{p.stem}__crop")
                f = VIEWS / "crop" / f"{vid}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                im.crop(box).resize((CROP, CROP), Image.LANCZOS).save(f)
                rows.append({**base, "id": vid, "view": "crop", "file": str(f), "face_frac": round(fpx / (box[2] - box[0]), 3)})
        if "full" in views:
            v, ch = full_view(im, center, random.Random(f"{seed}:{p.stem}"))
            if v is not None and fpx / ch >= MIN_FACE_FRAC:
                vid = sid(f"{name}__{p.stem}__full")
                f = VIEWS / "full" / f"{vid}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                v.save(f)
                rows.append({**base, "id": vid, "view": "full", "file": str(f), "face_frac": round(fpx / ch, 3),
                             "aspect": f"{v.size[0]}x{v.size[1]}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 기존 산출물(이미 크롭된 것) 재사용
def from_processed(manifest: Path, label: str, name: str, group: str, gen_split, max_per_gen: dict | None,
                   default_max: int, seed: int) -> pd.DataFrame:
    m = pd.read_csv(manifest)
    m = m[(m.label == label) & (m.status == "ok")].copy()
    m = m[~m.src_path.str.contains("KakaoTalk")]
    rows = []
    for gen, g in m.groupby("generator"):
        g = g.sample(frac=1.0, random_state=seed)
        cap = (max_per_gen or {}).get(gen, default_max)
        for _, r in g.head(cap).iterrows():
            stem = Path(r.src_path).stem
            rows.append(dict(id=sid(f"{name}__{stem}__crop"), label=label, source=name, generator=gen, group=group,
                             split=gen_split(gen, stem), view="crop", file=r.out_path, orig=r.src_path,
                             face_frac=round(float(r.face_ratio), 3)))
    return pd.DataFrame(rows)


def from_h2(meta: Path, source: str = "h2", force_split: str | None = None) -> pd.DataFrame:
    """H2 부분 편집. v8 보강분(h2b: klein, h2k: Kontext)은 source 만 다르고, 학습 전용이라 split='train' 으로 고정."""
    rows = []
    for l in meta.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        rows.append(dict(id=sid(f"{source}__{r['uid']}__crop"), label="fake", source=source,
                         generator=r.get("editor", "FLUX.2-klein 부분편집"),
                         group="h2", split=force_split or r["split"], view="crop", file=r["crop_file"], orig=r["src"],
                         region=r["region"], region_kr=r["region_kr"], bbox=json.dumps(r["bbox"]),
                         edit=r["edit"], delta=r.get("delta")))
    return pd.DataFrame(rows)


def from_aligned(meta: Path) -> pd.DataFrame:
    """VAE 재구성 fake: 이미 뷰 크기(384 / 768)인 real 뷰를 VAE 로 왕복한 것 -> 다시 크롭·축소하지 않고 그대로 등록."""
    rows = []
    for l in meta.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        rows.append(dict(id=sid(f"aligned_{r['vae']}__{r['real_id']}"), label="fake", source="aligned_vae",
                         generator=f"VAE 재구성({r['vae']})", group="aligned", split="train", view=r["view"],
                         file=r["file"], orig=r["real_file"], pair_id=r["real_id"]))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", nargs="*", default=[])
    ap.add_argument("--refresh-prefix", nargs="*", default=[], help="이 접두어로 시작하는 소스 재생성 (예: treasure_)")
    ap.add_argument("--skip-prefix", nargs="*", default=[], help="이번 실행에서 건너뛸 소스 접두어 (캐시도 안 읽음)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/manifests/pool.csv"))
    # v3 소스(Treasure 학습용 오픈 생성기 / 보류 보정용 생성기 / VAE 재구성 쌍)는 이 옵션을 줄 때만 풀에 넣는다
    # (v2 학습·평가 도중 풀에 섞여 v2 의 val·보류 구간이 바뀌는 일을 막기 위함)
    ap.add_argument("--include-v3", action="store_true")
    # v6 소스(구세대 상용 3종, 학습 전용). 기존 소스 뒤에 붙으므로 기존 행의 순서·테스트 표본은 그대로
    ap.add_argument("--include-v6", action="store_true")
    # v7 소스(OpenFake core/train: 새 생성기 + LAION·Pexels 실제 사진, 학습 전용)
    ap.add_argument("--include-v7", action="store_true")
    # v8 소스(부분 편집 보강: klein h2b + FLUX.1 Kontext h2k, 학습 분할 원본만 써서 만든 학습 전용 행)
    ap.add_argument("--include-v8", action="store_true")
    args = ap.parse_args()
    (VIEWS / "_meta").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(keep_all=True, device=device)

    v1 = Path("data/processed/v1/manifest.csv")
    tr = Path("data/commercial/treasure")
    jl = Path("data/heldout/julienlucas")
    zimage_test = lambda gen, stem: "test" if gen == "Z-Image" else "train"   # noqa: E731
    capstone_gen = lambda p: parse_generator(p, "fake")                       # noqa: E731

    # (이름, 빌더) — 빌더는 DataFrame 을 돌려준다
    jobs = [
        ("archive_crop", lambda: from_processed(v1, "real", "archive", "archive",
                                                lambda g, s: stable_split(s, 0.2), None, 100000, args.seed)),
        ("capstone_crop", lambda: from_processed(v1, "fake", "capstone", "capstone", zimage_test,
                                                 {"Forge-v4(SDXL계열)": 700, "Forge-v5(SDXL계열)": 300},
                                                 400, args.seed)),
        # 이전 프로젝트에서 만든 원본(768x1024, 재사용) 전체 장면: 학습용(Z-Image 제외, 표본 1500) / 테스트용 Z-Image 전량을 분리
        ("capstone_full", lambda: process_source(
            "capstone", [p for p in list_images(Path("/src_data/ai_data/fake"))
                         if "KakaoTalk" not in p.name and capstone_gen(p) not in ("Z-Image", "unknown")],
            "fake", capstone_gen, lambda p: "train", "capstone", ("full",), 1500, mtcnn, args.seed)),
        ("capstone_zimage_full", lambda: process_source(
            "capstone", [p for p in list_images(Path("/src_data/ai_data/fake")) if capstone_gen(p) == "Z-Image"],
            "fake", capstone_gen, lambda p: "test", "capstone", ("full",), 100000, mtcnn, args.seed)),
        ("h1_klein", lambda: process_source(
            "h1_klein", list_images(Path("data/generated/h1/klein")), "fake", lambda p: "FLUX.2-klein-4B (H1)",
            lambda p: "train", "h1", ("crop", "full"), 100000, mtcnn, args.seed)),
        ("h1_zimage", lambda: process_source(
            "h1_zimage", list_images(Path("data/generated/h1/zimage")), "fake", lambda p: "Z-Image (H1)",
            lambda p: "test", "h1", ("crop", "full"), 100000, mtcnn, args.seed)),
        # v2: real 웹 사진 캡션으로 만든 fake (내용 분포를 real 에 맞춤). klein 은 해시 15% 를 테스트로, Z-Image 는 전량 테스트
        ("h1c_klein", lambda: process_source(
            "h1c_klein", list_images(Path("data/generated/h1c/klein")), "fake", lambda p: "FLUX.2-klein-4B (캡션)",
            lambda p: stable_split(p.stem, 0.15), "h1c", ("crop", "full"), 100000, mtcnn, args.seed)),
        ("h1c_zimage", lambda: process_source(
            "h1c_zimage", list_images(Path("data/generated/h1c/zimage")), "fake", lambda p: "Z-Image (캡션)",
            lambda p: "test", "h1c", ("crop", "full"), 100000, mtcnn, args.seed)),
        ("h2", lambda: from_h2(Path("data/generated/h2/meta.jsonl"))),
        # Treasure 의 real 은 재배포 안 됨 -> 같은 출처(CC12M 2MP 실사)를 URL 로 직접 수집한 것
        ("cc12m_real", lambda: process_source(
            "cc12m_real", list_images(Path("data/real_web/cc12m")), "real", lambda p: "real",
            lambda p: stable_split(p.stem, 0.35), "cc12m_real", ("crop", "full"), 100000, mtcnn, args.seed)),
        ("julien_train_real", lambda: process_source(
            "julien_train_real", list_images(jl / "train" / "real"), "real", lambda p: "real",
            lambda p: "train", "julien", ("crop", "full"), 3000, mtcnn, args.seed)),
        ("julien_test_real", lambda: process_source(
            "julien_test_real", list_images(jl / "test" / "real"), "real", lambda p: "real",
            lambda p: "test", "julien", ("crop", "full"), 100000, mtcnn, args.seed)),
        ("julien_fake", lambda: process_source(
            "julien_fake", list_images(jl / "train" / "fake") + list_images(jl / "test" / "fake"), "fake",
            lambda p: "julien 혼합(MJ·DALL-E·SD·NanoBananaPro)", lambda p: "test", "julien",
            ("crop", "full"), 1500, mtcnn, args.seed)),
    ]
    if (tr / "fake").exists():
        for g in sorted(d for d in (tr / "fake").iterdir() if d.is_dir()):
            grp = "treasure_commercial" if g.name in COMMERCIAL else "treasure_open"
            jobs.append((f"treasure_{sid(g.name)}", (lambda g=g, grp=grp: process_source(
                f"treasure_{sid(g.name)}", list_images(g), "fake", lambda p: g.name, lambda p: "test",
                grp, ("crop", "full"), 100000, mtcnn, args.seed))))
    if args.include_v3:
        # 학습용: 테스트 생성기(상용 6 + 오픈 4)와 다른 Treasure 오픈 생성기 / 보정용: 학습·테스트 어디에도 없는 생성기
        for root, split, grp in ((Path("data/commercial/treasure_train/fake"), "train", "treasure_train"),
                                 (Path("data/commercial/treasure_calib/fake"), "calib", "treasure_calib")):
            if not root.exists():
                continue
            for g in sorted(d for d in root.iterdir() if d.is_dir()):
                nm = f"{grp}_{sid(g.name)}"
                jobs.append((nm, (lambda g=g, nm=nm, split=split, grp=grp: process_source(
                    nm, list_images(g), "fake", lambda p: g.name, lambda p: split, grp, ("crop", "full"),
                    100000, mtcnn, args.seed))))
        jobs.append(("aligned_vae", lambda: from_aligned(Path("data/generated/aligned/meta.jsonl"))))
    if args.include_v6:
        # 학습용 구세대 상용: Midjourney V6.1 / Seedream 3.0 / sora-image (테스트 상용 6종의 이전 버전, 테스트 이미지와 안 겹침)
        root = Path("data/commercial/treasure_prev/fake")
        if root.exists():
            for g in sorted(d for d in root.iterdir() if d.is_dir()):
                nm = f"treasure_prev_{sid(g.name)}"
                jobs.append((nm, (lambda g=g, nm=nm: process_source(
                    nm, list_images(g), "fake", lambda p: g.name, lambda p: "train", "treasure_prev", ("crop", "full"),
                    100000, mtcnn, args.seed))))
    if args.include_v7:
        # v7: OpenFake core/train (scripts/dl_v7.sh) — 생성기 다양화 + 새 실제 사진 출처(LAION·Pexels), 학습 전용.
        #   테스트 생성기·2026 최신 테스트·OpenFake core/test 생성기는 다운로드 단계에서 이미 뺐다. 기존 행 뒤에 붙으므로 테스트 표본은 그대로
        root = Path("data/external/openfake_train/core")
        for label in ("real", "fake"):
            if not (root / label).exists():
                continue
            for g in sorted(d for d in (root / label).iterdir() if d.is_dir()):
                nm = f"oftrain_{label}_{sid(g.name)}"
                grp = f"openfake_train_{label}"
                jobs.append((nm, (lambda g=g, nm=nm, label=label, grp=grp: process_source(
                    nm, list_images(g), label, lambda p: (g.name if label == "fake" else "real"), lambda p: "train", grp,
                    ("crop", "full"), 100000, mtcnn, args.seed))))

    if args.include_v8:
        # v8: 원본이 학습 분할(stable_split == train)인 사진만 편집했으므로 테스트 원본과 겹치지 않는다. 기존 행 뒤에 붙음.
        #   Kontext 테스트(h2k_test)는 기존 테스트 표본을 바꾸지 않도록 풀에 넣지 않고 따로 평가한다 (src/vlm/eval_h2_extra.py)
        for tag in ("h2b", "h2k"):
            jobs.append((tag, (lambda tag=tag: from_h2(Path(f"data/generated/{tag}/meta.jsonl"), tag, "train"))))

    frames = []
    for name, build in jobs:
        if any(name.startswith(x) for x in args.skip_prefix):
            print(f"[skip-prefix] {name}")
            continue
        cache = VIEWS / "_meta" / f"{name}.csv"
        refresh = name in args.refresh or any(name.startswith(x) for x in args.refresh_prefix)
        if cache.exists() and not refresh:
            frames.append(pd.read_csv(cache))
            continue
        try:
            df = build()
        except FileNotFoundError as e:
            print(f"[skip] {name}: {e}")
            continue
        if df is None or df.empty:
            print(f"[skip] {name}: 비어 있음 (아직 생성/다운로드 전?)")
            continue
        df.to_csv(cache, index=False, encoding="utf-8-sig")
        frames.append(df)
        print(f"[ok] {name}: {len(df)} views")

    pool = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("\n== pool (split x view x label)")
    print(pool.groupby(["split", "view", "label"]).size().unstack(fill_value=0))
    print("\n== source x split")
    print(pool.groupby(["source", "split"]).size().unstack(fill_value=0))
    print(f"\nsaved -> {args.out} ({len(pool)} rows)")


if __name__ == "__main__":
    main()
