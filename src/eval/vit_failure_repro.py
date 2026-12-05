"""기존 ViT+SRM+FFT 탐지기(2026-03)의 실패를 재현하고 원인을 분리하는 실험.

실험 구성
  [A] 기존 데이터 (in-distribution)  : 학습에 쓴 데이터와 같은 분포. 원본 학습이 시드 없이 random_split
                                       했기 때문에 학습/검증 구분 복원 불가 -> '낙관적 상한' 으로만 해석
  [B] 새 파이프라인 데이터            : real/fake 동일 처리(확대 금지, 384 축소). shortcut 을 없앴을 때도 맞히나?
  [C] 섭동(perturbation) 탐침         : '진짜' 사진에 리사이즈/보정/압축만 가했을 때 fake 판정이 늘어나나?
                                       -> 포토샵 앱 편집 오판을 통제된 조건에서 재현 (내용은 그대로, 처리만 다름)
  [D] 상용/최신 생성기 (Treasure)    : 처음 보는 생성기에서 얼마나 놓치나? (data/commercial 이 있을 때만)
  [E] 예전에 시험했던 사진들          : predict_data_picture (정답 라벨 없음 -> 판정 분포만)

사용 (컨테이너 안):
    python -m src.eval.vit_failure_repro --n 300 --tag smoke
    python -m src.eval.vit_failure_repro --n 2000 --tag full
"""
from __future__ import annotations

import argparse
import io
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

from src.data.common import list_images, parse_generator
from src.legacy.vit_detector import LegacyDetector, legacy_face_crop

EXCLUDE_SUBSTR = ("KakaoTalk",)   # fake 폴더에 섞여 있던 메신저 이미지 (라벨 불확실) 제외


# ---------------------------------------------------------------- 섭동 (실제 사진에 적용)
def _jpeg(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _down_up(im: Image.Image, s: float) -> Image.Image:
    """작게 줄였다가 다시 키움 = 기존 fake 크롭이 학습 때 겪은 '확대' 를 real 에 그대로 재현."""
    w, h = im.size
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC).resize((w, h), Image.BICUBIC)


def _beauty(im: Image.Image) -> Image.Image:
    """보정 앱의 피부 보정(엣지 보존 스무딩) 근사."""
    a = cv2.bilateralFilter(np.array(im), d=9, sigmaColor=60, sigmaSpace=60)
    return Image.fromarray(a)


def _rot_shift(im: Image.Image, deg: float = 12, dx: float = 0.08) -> Image.Image:
    """확대 없이 구도만 바꿈 (회전 + 이동, 빈 곳은 반사 패딩). 정렬 얼굴 shortcut 탐침."""
    a = np.array(im)
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    M[0, 2] += dx * w
    M[1, 2] += dx * h
    return Image.fromarray(cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REFLECT_101))


def _zoom_out(im: Image.Image, s: float = 0.7) -> Image.Image:
    """얼굴을 작게(축소만) 만들고 원래 크기 캔버스에 반사 패딩. 확대 흔적 없음."""
    a = np.array(im)
    h, w = a.shape[:2]
    small = cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    t, l = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    return Image.fromarray(cv2.copyMakeBorder(small, t, h - small.shape[0] - t, l, w - small.shape[1] - l,
                                              cv2.BORDER_REFLECT_101))


PERTURBATIONS = {
    "원본": lambda im: im,
    "JPEG q70": lambda im: _jpeg(im, 70),
    "샤픈": lambda im: im.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2)),
    "피부보정": _beauty,
    "축소-확대 x0.5": lambda im: _down_up(im, 0.5),
    "축소-확대 x0.35": lambda im: _down_up(im, 0.35),
    "보정앱 편집(보정+샤픈+JPEG85)": lambda im: _jpeg(
        _beauty(im).filter(ImageFilter.UnsharpMask(radius=2, percent=100, threshold=2)), 85),
    # --- 구도(정렬) shortcut 탐침: 화질은 그대로, 얼굴 위치/크기만 바꿈
    "구도: 회전12도+이동": _rot_shift,
    "구도: 얼굴 작게(축소+패딩)": _zoom_out,
    "구도: 얼굴 작게 x0.5": lambda im: _zoom_out(im, 0.5),
}


# ---------------------------------------------------------------- 데이터셋 정의
@dataclass
class EvalSet:
    group: str          # A/B/D/E
    name: str
    paths: list[Path]
    label: str          # real | fake | unknown
    crop: str           # none(이미 얼굴 크롭) | mtcnn(predict.py 방식)


def sample(paths: list[Path], n: int, seed: int) -> list[Path]:
    paths = [p for p in paths if not any(s in p.name for s in EXCLUDE_SUBSTR)]
    return random.Random(seed).sample(paths, n) if len(paths) > n else paths


def build_sets(args) -> list[EvalSet]:
    sets: list[EvalSet] = []
    # [A] 기존 데이터
    sets.append(EvalSet("A", "기존 real", sample(list_images(args.legacy_real), args.n, args.seed), "real", "none"))
    fake_all = sample(list_images(args.legacy_fake), args.n * 3, args.seed)   # 생성기별로 나눌 거라 넉넉히
    by_gen: dict[str, list[Path]] = {}
    for p in fake_all:
        by_gen.setdefault(parse_generator(p, "fake"), []).append(p)
    for gen, ps in sorted(by_gen.items()):
        if gen != "unknown" and len(ps) >= 20:
            sets.append(EvalSet("A", f"기존 fake: {gen}", ps[: args.n], "fake", "none"))
    # [B] 새 파이프라인
    for lab in ("real", "fake"):
        d = args.processed / lab
        if d.exists():
            sets.append(EvalSet("B", f"새 파이프라인 {lab}", sample(list_images(d), args.n, args.seed), lab, "none"))
    # [D] Treasure
    tdir = args.treasure / "fake"
    if tdir.exists():
        for g in sorted(p for p in tdir.iterdir() if p.is_dir()):
            ps = sample(list_images(g), args.n, args.seed)
            if ps:
                sets.append(EvalSet("D", f"상용/최신: {g.name}", ps, "fake", "mtcnn"))
    treal = args.treasure / "real"
    if treal.exists():
        sets.append(EvalSet("D", "Treasure real", sample(list_images(treal), args.n, args.seed), "real", "mtcnn"))
    # [D] 공개셋(미학습) — 기존 ViT 가 본 적 없는 real / 상용 혼합 fake
    for lab in ("real", "fake"):
        d = args.heldout / lab
        if d.exists():
            sets.append(EvalSet("D", f"공개셋(미학습) {lab}", sample(list_images(d), args.n, args.seed), lab, "mtcnn"))
    # [E] 예전 시험 사진
    if args.old_tests.exists():
        sets.append(EvalSet("E", "예전 시험 사진", list_images(args.old_tests), "unknown", "mtcnn"))
    return sets


# ---------------------------------------------------------------- 평가
def load_img(p: Path, crop: str, mtcnn) -> tuple[Image.Image, bool | None]:
    im = Image.open(p).convert("RGB")
    if crop == "mtcnn":
        return legacy_face_crop(im, mtcnn)
    return im, None


def run_set(det: LegacyDetector, es: EvalSet, mtcnn, bs: int) -> list[dict]:
    rows, buf, meta = [], [], []
    for p in tqdm(es.paths, desc=es.name, leave=False):
        try:
            im, face = load_img(p, es.crop, mtcnn)
        except Exception as e:
            rows.append({"group": es.group, "set": es.name, "path": str(p), "label": es.label, "error": repr(e)})
            continue
        buf.append(im); meta.append((p, im.size, face))
        if len(buf) == bs:
            rows += _flush(det, es, buf, meta); buf, meta = [], []
    if buf:
        rows += _flush(det, es, buf, meta)
    return rows


def _flush(det, es, buf, meta):
    probs = det.fake_prob(buf)
    return [{"group": es.group, "set": es.name, "path": str(p), "label": es.label,
             "w": sz[0], "h": sz[1], "face_found": face, "p_fake": float(pr)}
            for (p, sz, face), pr in zip(meta, probs)]


def run_perturb(det: LegacyDetector, base: list[tuple[Path, Image.Image]], bs: int,
                group: str, prefix: str) -> list[dict]:
    """base = (경로, 이미 얼굴 크롭된 real 이미지). 같은 이미지에 섭동만 바꿔 가며 p_fake 변화를 본다."""
    rows = []
    for name, fn in PERTURBATIONS.items():
        for i in tqdm(range(0, len(base), bs), desc=f"{prefix} {name}", leave=False):
            chunk = base[i:i + bs]
            for (p, _), pr in zip(chunk, det.fake_prob([fn(im) for _, im in chunk])):
                rows.append({"group": group, "set": f"{prefix} + {name}", "perturb": name,
                             "path": str(p), "label": "real", "p_fake": float(pr)})
    return rows


def summarize(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    df = df[df["p_fake"].notna()].copy()
    df["pred_fake"] = df["p_fake"] >= thr
    g = df.groupby(["group", "set", "label"], sort=False)
    out = g.agg(n=("p_fake", "size"), fake_판정률=("pred_fake", "mean"), 평균_p_fake=("p_fake", "mean")).reset_index()
    out["정확도"] = np.where(out.label == "real", 1 - out.fake_판정률,
                    np.where(out.label == "fake", out.fake_판정률, np.nan))
    out["해석"] = np.select([out.label == "real", out.label == "fake"],
                          ["오판율(real→fake)=" + (out.fake_판정률 * 100).round(1).astype(str) + "%",
                           "놓침률(fake→real)=" + ((1 - out.fake_판정률) * 100).round(1).astype(str) + "%"],
                          "판정 분포만")
    return out


def plot(summary: pd.DataFrame, out: Path) -> None:
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    s = summary.copy()
    colors = {"A": "#4C72B0", "B": "#55A868", "C1": "#E8A0A2", "C2": "#C44E52", "D": "#8172B2", "E": "#937860"}
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(s) + 1.5))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s["fake_판정률"] * 100, color=[colors[g] for g in s.group])
    ax.set_yticks(y, [f"[{g}] {n}" for g, n in zip(s.group, s.set)], fontsize=8)
    ax.set_xlabel("P(pred = fake) %")
    ax.set_xlim(0, 100)
    for yi, v in zip(y, s["fake_판정률"] * 100):
        ax.text(v + 1, yi, f"{v:.0f}", va="center", fontsize=7)
    ax.set_title("Legacy ViT: fake-prediction rate per set\n(real sets: lower is better / fake sets: higher is better)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/src_capstone/best_vit_deepfake_model.pth")
    ap.add_argument("--legacy-real", type=Path, default=Path("/src_data/ai_data_cropped/real"))
    ap.add_argument("--legacy-fake", type=Path, default=Path("/src_data/ai_data_cropped/fake"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed/v1"))
    ap.add_argument("--treasure", type=Path, default=Path("data/commercial/treasure"))
    ap.add_argument("--heldout", type=Path, default=Path("data/heldout/julienlucas/test"))
    ap.add_argument("--old-tests", type=Path, default=Path("/src_capstone/predict_data_picture"))
    ap.add_argument("--n", type=int, default=300, help="세트당 최대 이미지 수")
    ap.add_argument("--n-perturb", type=int, default=None, help="섭동 실험용 real 개수 (기본 = n)")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    out = Path("outputs/vit_repro") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    det = LegacyDetector(args.ckpt, device)
    print(f"checkpoint: {det.meta}")
    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(keep_all=False, device=device)

    sets = build_sets(args)
    print("평가 세트:", *[f"  [{s.group}] {s.name}: {len(s.paths)}" for s in sets], sep="\n")

    rows: list[dict] = []
    for es in sets:
        rows += run_set(det, es, mtcnn, args.bs)
    # [C1] 섭동 - 학습에 쓰인 real (암기 때문에 반응이 없을 수 있음 -> 대조군)
    n_p = args.n_perturb or args.n
    seen = [(p, Image.open(p).convert("RGB")) for p in sample(list_images(args.legacy_real), n_p, args.seed)]
    rows += run_perturb(det, seen, args.bs, "C1", "학습 real")
    # [C2] 섭동 - 미학습 real (얼굴이 검출된 것만, predict.py 와 같은 크롭)
    if (args.heldout / "real").exists():
        unseen = []
        for p in sample(list_images(args.heldout / "real"), n_p * 3, args.seed):
            im, face = legacy_face_crop(Image.open(p).convert("RGB"), mtcnn)
            if face and min(im.size) >= 112:
                unseen.append((p, im))
            if len(unseen) >= n_p:
                break
        print(f"[C2] 미학습 real 얼굴: {len(unseen)}장")
        rows += run_perturb(det, unseen, args.bs, "C2", "미학습 real")

    df = pd.DataFrame(rows)
    df.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    summary = summarize(df, args.thr)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    plot(summary, out / "fake_rate.png")

    md = [f"# Legacy ViT 실패 재현 ({args.tag})", "",
          f"- checkpoint: epoch={det.meta['epoch']}, 원 학습 당시 val_acc={det.meta['val_acc']:.2f}%",
          f"- 임계값 thr={args.thr}, 세트당 최대 {args.n}장, seed={args.seed}",
          "- **주의**: [A] 는 학습 데이터와 겹친다 (원본이 시드 없이 random_split) → 낙관적 상한",
          "", summary.to_markdown(index=False, floatfmt=".3f")]
    if "error" in df:
        md += ["", f"- 읽기 실패: {int(df['error'].notna().sum())}장"]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
