"""모델은 무엇을 보고 AI 로 판정하나 — 단서(cue) 분석. 평가 전용 (학습·문턱은 그대로)

같은 테스트 이미지에서 정보를 하나씩 지운 뒤 P(AI) 가 어떻게 변하는지 잰다. 모든 변형은 원본에 건 다음 JPEG 90 으로 저장한
것(기본 평가 조건과 같은 순서)을 넣는다.
  A. 세부 지우기 (구도·색은 남김): 가우시안 흐림 1·2px / 1/2·1/4 축소 후 원래 크기로 / JPEG 30 / 흑백 / 노이즈 추가
  B. 구도 지우기 (조각 안 세부는 남김): 96px·32px 조각으로 잘라 무작위로 섞음. 32px = 시각 토큰 1개 크기라
     토큰 하나하나의 내용은 그대로이고 배치만 바뀜
     → A 에서 무너지고 B 에서 버티면 '국소 질감' 단서, 반대면 '전체 구조·내용' 단서
  C. 가리기 지도 (occlusion): 8×8 격자의 칸 하나를 강하게 흐린 칸으로 바꿀 때마다 P(AI) 가 얼마나 떨어지는지
     - 부분 편집 테스트 (편집 마스크가 있음): 떨어진 양 중 실제 편집 영역에 있는 비율 (면적 비율과 비교),
       가장 크게 떨어진 칸이 편집 영역 안인지 (무작위로 칸을 고를 때와 비교)
     - AI 얼굴 crop 평균 지도, 예시 그림 (AI 사진·부분 편집·실제 사진)

    python -m src.vlm.cue_analysis --op configs/operating_point_v8b.json --pred outputs/eval/v8/predictions.csv \
        --pool data/manifests/pool_v8.csv --out outputs/cue/v8
    python -m src.vlm.cue_analysis ... --dry-run --limit 40   # 모델 없이 흐름만 점검 (가짜 점수 = 고주파 에너지)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from src.data import sns

TRANSFORMS = ["base", "blur1", "blur2", "down2", "down4", "jpeg30", "noise6", "gray", "shuffle96", "shuffle32"]
T_KR = {"base": "그대로 (JPEG 90)", "blur1": "흐림 1px", "blur2": "흐림 2px", "down2": "1/2 축소 후 확대",
        "down4": "1/4 축소 후 확대", "jpeg30": "JPEG 30 (강한 압축)", "noise6": "노이즈 추가 (σ 6)", "gray": "흑백",
        "shuffle96": "96px 조각 섞기", "shuffle32": "32px 조각 섞기 (토큰 단위)"}
T_KIND = {"blur1": "A 세부", "blur2": "A 세부", "down2": "A 세부", "down4": "A 세부", "jpeg30": "A 세부",
          "noise6": "A 세부", "gray": "A 색", "shuffle96": "B 구도", "shuffle32": "B 구도", "base": "-"}
EDIT_SETS = [("H2 klein (기존 테스트)", Path("data/generated/h2/meta.jsonl")),
             ("Kontext (새 테스트)", Path("data/generated/h2k_test/meta.jsonl")),
             ("Qwen-Image-Edit (새 테스트)", Path("data/generated/h2q_test/meta.jsonl"))]
REGION_KR = {"eyes": "눈", "mouth": "입", "hair": "머리카락", "background": "배경"}


def seed_of(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def shuffle_patches(im: Image.Image, ps: int, rng: random.Random) -> Image.Image:
    w, h = (im.width // ps) * ps, (im.height // ps) * ps
    if w < 2 * ps or h < ps:
        return im
    im = im.crop((0, 0, w, h))
    boxes = [(x, y, x + ps, y + ps) for y in range(0, h, ps) for x in range(0, w, ps)]
    tiles = [im.crop(b) for b in boxes]
    order = list(range(len(tiles)))
    rng.shuffle(order)
    out = Image.new("RGB", (w, h))
    for b, k in zip(boxes, order):
        out.paste(tiles[k], b[:2])
    return out


def transform(raw: Image.Image, name: str, key: str) -> Image.Image:
    """원본에 변형 → JPEG 90 → 32 배수. base 는 기본 평가의 jpeg90 조건과 같다 (condition_image)."""
    im = raw
    if name.startswith("blur"):
        im = raw.filter(ImageFilter.GaussianBlur(int(name[4:])))
    elif name.startswith("down"):
        f = int(name[4:])
        im = raw.resize((max(32, raw.width // f), max(32, raw.height // f)), Image.BICUBIC).resize(raw.size, Image.BICUBIC)
    elif name.startswith("jpeg"):
        im = sns.jpeg(raw, int(name[4:]))
    elif name.startswith("noise"):
        rng = np.random.default_rng(seed_of(f"{name}:{key}"))
        a = np.asarray(raw, np.float32) + rng.normal(0, int(name[5:]), (raw.height, raw.width, 3))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif name == "gray":
        im = raw.convert("L").convert("RGB")
    elif name.startswith("shuffle"):
        im = shuffle_patches(raw, int(name[7:]), random.Random(f"{name}:{key}"))
    return sns.snap32(sns.jpeg(im, 90))


def occlusion_variants(raw: Image.Image, grid: int, radius: int) -> list[Image.Image]:
    """칸 하나씩 강하게 흐린 칸으로 바꾼 grid*grid 장 (행 우선). 색·밝기는 남고 세부만 사라진다."""
    blurred = raw.filter(ImageFilter.GaussianBlur(radius))
    xs = np.linspace(0, raw.width, grid + 1).round().astype(int)
    ys = np.linspace(0, raw.height, grid + 1).round().astype(int)
    out = []
    for i in range(grid):
        for j in range(grid):
            b = (int(xs[j]), int(ys[i]), int(xs[j + 1]), int(ys[i + 1]))
            x = raw.copy()
            x.paste(blurred.crop(b), b[:2])
            out.append(sns.snap32(sns.jpeg(x, 90)))
    return out


def cell_mean(a: np.ndarray, grid: int) -> np.ndarray:
    ys = np.linspace(0, a.shape[0], grid + 1).round().astype(int)
    xs = np.linspace(0, a.shape[1], grid + 1).round().astype(int)
    return np.array([[a[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(grid)] for i in range(grid)])


def edit_mask(meta_path: Path, r: dict, size: tuple[int, int]) -> np.ndarray:
    """생성 때 쓴 부드러운 마스크(comfy/input/<묶음>/<uid>_mask.png)를 crop 좌표로 잘라 0~1 배열로."""
    m = Image.open(Path("comfy/input") / meta_path.parent.name / f"{r['uid']}_mask.png").convert("L")
    return np.asarray(m.crop(tuple(r["crop_box"])).resize(size, Image.BILINEAR), np.float32) / 255.0


def overlay(im: Image.Image, d: np.ndarray, mask: np.ndarray | None = None) -> Image.Image:
    """가리기 지도(양수 = 가리면 P(AI) 가 떨어짐)를 사진 위에 겹침. 마스크가 있으면 경계를 하늘색 선으로."""
    from matplotlib import colormaps
    pos = np.clip(d, 0, None)
    heat = pos / pos.max() if pos.max() > 1e-6 else pos
    hm = Image.fromarray((heat * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
    rgb = (colormaps["inferno"](np.asarray(hm) / 255.0)[..., :3] * 255).astype(np.uint8)
    alpha = (np.asarray(hm, np.float32) / 255.0 * 0.6)[..., None]
    out = (np.asarray(im.convert("RGB"), np.float32) * (1 - alpha) + rgb * alpha).astype(np.uint8)
    if mask is not None:
        edge = np.asarray(Image.fromarray(((mask > 0.5) * 255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES)
                          .filter(ImageFilter.MaxFilter(3))) > 0
        out[edge] = (80, 220, 255)
    return Image.fromarray(out)


def dry_scorer():
    """--dry-run: 모델 없이 흐름 점검용 가짜 점수 (라플라시안 분산이 클수록 'AI')."""
    def score(ims, bs=8):
        out = []
        for im in ims:
            g = np.asarray(im.convert("L"), np.float32)
            lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
            out.append(float(1 / (1 + np.exp(-(np.log(lap.var() + 1) - 5.0)))))
        return out
    return score


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True, help="같은 모델의 기존 테스트 predictions.csv (표본 선택용)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-fake-set", type=int, default=12, help="AI 세트(생성기×뷰)당 표본")
    ap.add_argument("--n-real-set", type=int, default=50, help="실제 세트(출처×뷰)당 표본")
    ap.add_argument("--transforms", nargs="*", default=TRANSFORMS)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--occ-radius", type=int, default=8)
    ap.add_argument("--occ-gen", type=int, default=60, help="평균 지도용 AI 얼굴 crop 수 (AI 로 판정한 것 중)")
    ap.add_argument("--occ-edit-max", type=int, default=200, help="부분 편집 세트당 가리기 지도 최대 장수")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="점검용: 표본 수 제한")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from src.vlm.evaluate import condition_image, stable_key
    op = json.loads(args.op.read_text(encoding="utf-8"))
    lo, hi = op["real_below"], op["ai_from"]
    tag = Path(op["adapter"]).parent.name
    if args.dry_run:
        score = dry_scorer()
    else:
        from src.vlm.evaluate import score_pfake
        from src.vlm.qwen import load
        model, proc = load(args.model, quant4=True, adapter=op["adapter"])

        def score(ims, bs=args.bs):
            return score_pfake(model, proc, ims, bs=bs)

    def score_all(ims: list[Image.Image], bs: int | None = None) -> list[float]:
        out = []
        for s in range(0, len(ims), 64):
            out += score(ims[s:s + 64], bs or args.bs)
        return out

    # ------------------------------------------------------------ A·B 표본: 기존 테스트의 JPEG 90 행에서 세트별로 고르게
    pred = pd.read_csv(args.pred, low_memory=False)
    j = pred[pred.cond == "jpeg90"].drop_duplicates("id").copy()
    j["kind"] = np.where(j.label == "real", "real",
                         np.where(j.generator.astype(str).str.contains("부분편집"), "edit", "gen"))
    j["_h"] = j.id.map(stable_key)
    j = j.sort_values("_h")
    s = pd.concat([j[j.label == "fake"].groupby("set", group_keys=False).head(args.n_fake_set),
                   j[j.label == "real"].groupby("set", group_keys=False).head(args.n_real_set)])
    if args.limit:
        s = s.groupby("kind", group_keys=False).head(max(4, args.limit // 3))
    pool = pd.read_csv(args.pool, low_memory=False).set_index("id")
    s["file"] = s.id.map(pool.file)
    s = s.dropna(subset=["file"]).sort_values(["view", "_h"]).reset_index(drop=True)   # 크기가 같은 것끼리 배치
    print(f"[A·B] 표본 {len(s)} (AI 생성 {int((s.kind == 'gen').sum())} · 부분 편집 {int((s.kind == 'edit').sum())} · "
          f"실제 {int((s.kind == 'real').sum())}) × 변형 {len(args.transforms)}", flush=True)

    rows = []
    for t in args.transforms:
        ps = []
        for k in range(0, len(s), 64):
            c = s.iloc[k:k + 64]
            ims = [transform(Image.open(f).convert("RGB"), t, i) for f, i in zip(c.file, c.id)]
            ps += score(ims, args.bs)
        rows.append(s[["id", "set", "label", "kind", "view", "generator"]].assign(variant=t, p=ps))
        print(f"  {t}: 완료", flush=True)
    tf = pd.concat(rows, ignore_index=True)
    tf.to_csv(args.out / "transforms.csv", index=False, encoding="utf-8-sig")
    if "base" in args.transforms:   # 같은 실행의 base 가 기존 평가 점수와 맞는지 (배치 구성 차이로 0.01~0.02 정도 흔들림)
        b = tf[tf.variant == "base"].set_index("id").p
        ref = s.set_index("id").p_vlm
        print(f"[점검] base vs 기존 평가 점수 차 중앙값 {np.median(np.abs(b - ref.loc[b.index])):.4f}", flush=True)

    # ------------------------------------------------------------ C1. 부분 편집 가리기 지도 (마스크 = 정답 위치)
    occ_rows, maps = [], {}
    for name, mp in EDIT_SETS:
        if not mp.exists():
            print(f"[C] {name}: 없음 ({mp}) -> 건너뜀", flush=True)
            continue
        recs = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = [r for r in recs if r.get("split") == "test"][: args.occ_edit_max]
        if args.limit:
            recs = recs[: max(4, args.limit // 4)]
        key = mp.parent.name
        p0 = score_all([condition_image(r["crop_file"], "jpeg90", "crop", f"{key}_{r['uid']}") for r in recs])
        todo = [(r, p) for r, p in zip(recs, p0) if p >= lo]          # AI·보류로 본 것만 (P 가 낮으면 떨어질 양이 없음)
        print(f"[C] {name}: {len(recs)}장 중 P(AI) ≥ {lo} {len(todo)}장 -> 가리기 지도", flush=True)
        for r, p in todo:
            raw = Image.open(r["crop_file"]).convert("RGB")
            d = (p - np.array(score_all(occlusion_variants(raw, args.grid, args.occ_radius), args.bs * 2))).reshape(
                args.grid, args.grid)
            m = edit_mask(mp, r, raw.size)
            ov = cell_mean(m, args.grid)
            pos = np.clip(d, 0, None)
            area = float(m.mean())
            ok = pos.sum() >= 0.05
            occ_rows.append({"set": name, "uid": r["uid"], "region": r["region"], "p0": p, "area": area,
                             "drop_sum": float(pos.sum()), "drop_max": float(d.max()),
                             "mass_in_edit": float((pos * ov).sum() / pos.sum()) if ok else np.nan,
                             "hit": bool(ov.flat[int(np.argmax(d))] >= 0.5) if ok else np.nan,
                             "hit_chance": float((ov >= 0.5).mean())})
            maps[f"{key}_{r['uid']}"] = d
    occ = pd.DataFrame(occ_rows)
    occ.to_csv(args.out / "occlusion_edit.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ C2. AI 얼굴 crop 평균 지도 + 예시
    base = tf[tf.variant == "base"].merge(s[["id", "file"]], on="id") if "base" in args.transforms else None
    avg_txt = []
    if base is not None:
        g = base[(base.kind == "gen") & (base.view == "crop") & (base.p >= hi)].head(args.occ_gen)
        acc = []
        for f, p in zip(g.file, g.p):
            d = p - np.array(score_all(occlusion_variants(Image.open(f).convert("RGB"), args.grid, args.occ_radius),
                                       args.bs * 2))
            pos = np.clip(d, 0, None)
            if pos.sum() >= 0.05:
                acc.append((pos / pos.sum()).reshape(args.grid, args.grid))
        if acc:
            avg = np.mean(acc, 0)
            np.save(args.out / "avg_map_gen_crop.npy", avg)
            q = args.grid // 4
            center = float(avg[q:-q, q:-q].sum())
            avg_txt = [f"- AI 얼굴 crop {len(acc)}장 (AI 로 판정, 가리면 P 가 0.05 이상 떨어진 것) 평균 지도: "
                       f"가운데 {args.grid - 2 * q}×{args.grid - 2 * q} 칸 (면적 {((args.grid - 2 * q) / args.grid) ** 2:.0%}, "
                       f"대개 얼굴)이 하락량의 {center:.0%}"]
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from src.vlm.report import setup_font
            setup_font()
            fig, ax = plt.subplots(figsize=(3.2, 3.2))
            ax.imshow(avg, cmap="inferno")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"AI 얼굴 crop 평균 가리기 지도 ({tag}, {len(acc)}장)", fontsize=8)
            fig.savefig(args.out / "avg_map_gen_crop.png", bbox_inches="tight")
            plt.close(fig)

        # 예시: AI 생성 (서로 다른 생성기, crop 3 + 장면 2) / 부분 편집 2 / 실제 2 (가장 높은 P, 중앙값)
        ex = []
        for view, n in [("crop", 3), ("full", 2)]:
            c = base[(base.kind == "gen") & (base.view == view) & (base.p >= hi)].sort_values("p", ascending=False)
            ex += [("AI 생성", r) for _, r in c.drop_duplicates("generator").head(n).iterrows()]
        reals = base[base.kind == "real"].sort_values("p")
        if len(reals):
            ex += [("실제 (가장 높은 P)", reals.iloc[-1]), ("실제 (중앙값)", reals.iloc[len(reals) // 2])]
        tiles = []
        for lab, r in ex:
            raw = Image.open(r.file).convert("RGB")
            d = (r.p - np.array(score_all(occlusion_variants(raw, args.grid, args.occ_radius), args.bs * 2))).reshape(
                args.grid, args.grid)
            tiles.append((f"{lab} · {r.generator if r.kind != 'real' else r.set.split('|')[1].strip()}\nP(AI) {r.p:.2f}",
                          overlay(sns.snap32(sns.jpeg(raw, 90)), d)))
        if len(occ):
            for reg in [("eyes", "mouth"), ("hair", "background")]:
                c = occ[occ.region.isin(reg)].sort_values("p0", ascending=False).head(1)
                for _, r in c.iterrows():
                    mp = dict(EDIT_SETS)[r.set]
                    rec = next(json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines()
                               if l.strip() and json.loads(l)["uid"] == r.uid)
                    raw = Image.open(rec["crop_file"]).convert("RGB")
                    tiles.append((f"부분 편집 ({REGION_KR.get(r.region, r.region)}) · {r.set}\nP(AI) {r.p0:.2f}",
                                  overlay(sns.snap32(sns.jpeg(raw, 90)), maps[f"{mp.parent.name}_{r.uid}"],
                                          edit_mask(mp, rec, raw.size))))
        if tiles:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from src.vlm.report import setup_font
            setup_font()
            cols = 3
            rows_n = (len(tiles) + cols - 1) // cols
            fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.2, rows_n * 3.5))
            for ax in np.atleast_1d(axes).ravel():
                ax.axis("off")
            for ax, (title, im) in zip(np.atleast_1d(axes).ravel(), tiles):
                ax.imshow(im)
                ax.set_title(title, fontsize=7)
            fig.suptitle(f"가리기 지도 ({tag}): 밝을수록 그 칸의 세부를 지우면 P(AI) 가 크게 떨어짐 · 하늘색 = 실제 편집 영역",
                         fontsize=8)
            fig.savefig(args.out / "occlusion_examples.jpg", bbox_inches="tight", dpi=150)
            plt.close(fig)
    np.savez_compressed(args.out / "occlusion_maps.npz", **maps)

    # ------------------------------------------------------------ 요약
    lines = [f"# 단서 분석 ({tag}, 판정 문턱 {lo}/{hi})", "",
             f"- 표본: 기존 테스트 JPEG 90 에서 AI 세트당 {args.n_fake_set}장 · 실제 세트당 {args.n_real_set}장 "
             f"(AI 생성 {int((s.kind == 'gen').sum())} · 부분 편집 {int((s.kind == 'edit').sum())} · 실제 {int((s.kind == 'real').sum())})",
             "- 변형은 원본에 건 뒤 JPEG 90 으로 저장 (기본 평가와 같은 순서). AUC 는 AI 생성 vs 실제, 부분 편집 vs 실제", "",
             "| 변형 | 무엇을 지우나 | AUC (AI 생성) | AUC (부분 편집) | AI 생성 탐지 | 실제 오판 (보류) | P 중앙값 AI·실제 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for t in args.transforms:
        d = tf[tf.variant == t]
        gen, edit, real = d[d.kind == "gen"], d[d.kind == "edit"], d[d.kind == "real"]
        a_gen = auc([1] * len(gen) + [0] * len(real), list(gen.p) + list(real.p))
        a_edit = auc([1] * len(edit) + [0] * len(real), list(edit.p) + list(real.p))
        det = (gen.p >= hi).mean() * 100
        fp, hold = (real.p >= hi).mean() * 100, ((real.p >= lo) & (real.p < hi)).mean() * 100
        summary[t] = {"auc_gen": a_gen, "auc_edit": a_edit, "det_gen": det, "fp_real": fp, "hold_real": hold,
                      "auc_gen_crop": auc([1] * int((gen.view == "crop").sum()) + [0] * int((real.view == "crop").sum()),
                                          list(gen[gen.view == "crop"].p) + list(real[real.view == "crop"].p)),
                      "auc_gen_full": auc([1] * int((gen.view == "full").sum()) + [0] * int((real.view == "full").sum()),
                                          list(gen[gen.view == "full"].p) + list(real[real.view == "full"].p))}
        lines.append(f"| {T_KR[t]} | {T_KIND[t]} | {a_gen:.3f} | {a_edit:.3f} | {det:.1f}% | {fp:.1f}% ({hold:.1f}%) | "
                     f"{gen.p.median():.2f} · {real.p.median():.2f} |")
    lines += ["", "뷰별 AUC (AI 생성 vs 실제): " + " · ".join(
        f"{T_KR[t]} crop {v['auc_gen_crop']:.3f} / 장면 {v['auc_gen_full']:.3f}" for t, v in summary.items()), ""]
    if len(occ):
        lines += ["## 가리기 지도: 부분 편집에서 실제 편집 영역을 보고 판단하나", "",
                  "- 칸 하나의 세부를 지울 때 P(AI) 가 떨어지는 양(하락량)을 8×8 칸마다 잼. AI·보류로 본 것만",
                  "- '편집 영역 비중' = 전체 하락량 중 실제 편집 영역(마스크)에 있는 비율. 무작위라면 면적 비율과 같아야 함",
                  "- '최대 칸 적중' = 가장 크게 떨어진 칸의 절반 이상이 편집 영역. 무작위로 칸을 고를 때의 적중률과 비교", "",
                  "| 편집 세트 | 부위 | n (하락량 있음) | 편집 영역 비중 | 면적 비율 | 최대 칸 적중 | 무작위 적중 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for (name, reg), g in list(occ.groupby(["set", "region"], sort=False)) + [(("전체", "전체"), occ)]:
            v = g.dropna(subset=["mass_in_edit"])
            lines.append(f"| {name} | {REGION_KR.get(reg, reg)} | {len(g)} ({len(v)}) | {v.mass_in_edit.mean() * 100:.0f}% | "
                         f"{v.area.mean() * 100:.0f}% | {v.hit.astype(float).mean() * 100:.0f}% | {v.hit_chance.mean() * 100:.0f}% |")
        lines.append("")
    lines += avg_txt
    txt = "\n".join(lines)
    (args.out / "summary.md").write_text(txt, encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps({"tag": tag, "op": [lo, hi], "transforms": summary},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
