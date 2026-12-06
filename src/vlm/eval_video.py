"""동영상 평가 (프레임 단위 적용) — 이미지로 학습한 v6 를 동영상에 그대로 쓰면 어떤가.

클립마다 균등 K 프레임(앞뒤 5% 제외) -> 학습 뷰 모양(explain.make_view: 얼굴 중심 세로/정사각, 확대 금지) -> JPEG 90
-> 프레임 P(AI) -> 클립 점수 = 프레임 평균. 판정은 이미지용 운영 문턱 그대로 + '동영상용 문턱'(실제 클립 절반으로 정하고
나머지 절반으로 검증)도 따로 보고한다.

데이터 (CC-BY-NC / Apache-2.0, 학습에 전혀 없음):
  AI   : ShareVeo3 (Veo 3) https://huggingface.co/datasets/WenhaoWang/ShareVeo3
         Ivy-Fake 동영상 테스트의 옛 생성기 (Gen2·ModelScope·Lavie·Show-1·MoonValley 등) https://huggingface.co/datasets/AI-Safeguard/Ivy-Fake
  실제 : Ivy-Fake 동영상 테스트의 Kinetics-400 val · MSR-VTT

    python -m src.vlm.eval_video --out outputs/eval_video/v6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def list_clips(ivy_root: Path, veo_root: Path, n_real: int, n_fake_per_src: int, n_veo: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    lab = {}
    tj = ivy_root / "test.jsonl"
    if tj.exists():
        for line in tj.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            parts = r["file_path"].split("/")
            if parts[1] == "video":
                lab["/".join(parts[-4:])] = (r["label"], parts[3])           # (label, 출처)
    for f in ivy_root.rglob("*"):
        if f.suffix.lower() in VIDEO_EXT:
            key = "/".join(f.parts[-4:])
            if key in lab:
                rows.append({"file": str(f), "label": lab[key][0], "source": f"ivy:{lab[key][1]}"})
    for f in veo_root.rglob("*"):
        if f.suffix.lower() in VIDEO_EXT:
            rows.append({"file": str(f), "label": "fake", "source": "ShareVeo3:Veo-3"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out = []
    for (label, src), g in df.groupby(["label", "source"]):
        idx = list(g.index)
        rng.shuffle(idx)
        n = n_veo if src.startswith("ShareVeo3") else (n_real // max(1, df[df.label == "real"].source.nunique())
                                                       if label == "real" else n_fake_per_src)
        out.append(df.loc[idx[:n]])
    return pd.concat(out, ignore_index=True)


def list_df26(root: Path) -> pd.DataFrame:
    """DF26 (2026, 720p 인물 발화 영상): real/<장면>/*.mp4, fake/<장면>/<생성기>/*.mp4 -> 받은 것 전부 (선별은 다운로드 때)."""
    rows = []
    for f in sorted(root.rglob("*.mp4")):
        rel = f.relative_to(root).parts
        if rel[0] == "real":
            rows.append({"file": str(f), "label": "real", "source": "df26:real", "scene": rel[1]})
        elif rel[0] == "fake" and len(rel) >= 4:
            rows.append({"file": str(f), "label": "fake", "source": f"df26:{rel[2]}", "scene": rel[1]})
    return pd.DataFrame(rows)


def video_meta(path: str) -> dict:
    import cv2
    cap = cv2.VideoCapture(path)
    m = {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "fps": cap.get(cv2.CAP_PROP_FPS), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return m


def split_half(s: str) -> str:
    return "calib" if int(hashlib.md5(f"video:{s}".encode()).hexdigest(), 16) % 2 == 0 else "test"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ivy", type=Path, default=Path("data/external/ivyfake"))
    ap.add_argument("--veo", type=Path, default=Path("data/external/shareveo3"))
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-fake-per-src", type=int, default=25)
    ap.add_argument("--n-veo", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--df26", type=Path, default=None, help="DF26 폴더를 주면 이것만 평가 (scripts/dl_df26.sh)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from src.vlm.evaluate import score_pfake
    from src.vlm.explain import make_view, sample_frames, to_view
    from src.vlm.qwen import load
    op = json.loads(args.op.read_text(encoding="utf-8"))
    clips = (list_df26(args.df26) if args.df26 else
             list_clips(args.ivy, args.veo, args.n_real, args.n_fake_per_src, args.n_veo, args.seed))
    print(clips.groupby(["label", "source"]).size().to_string(), flush=True)
    model, proc = load(args.model, quant4=True, adapter=op["adapter"])
    args.out.mkdir(parents=True, exist_ok=True)
    recs = []
    for k, r in enumerate(clips.itertuples()):
        try:
            frames, times = sample_frames(r.file, args.frames)
        except Exception as e:                                   # 깨진 파일은 건너뛰고 기록
            recs.append({"file": r.file, "label": r.label, "source": r.source, "error": str(e)[:200]})
            continue
        mv = [make_view(f) for f in frames]
        views = [to_view(v, "jpeg90", f"{Path(r.file).stem}:{t:.2f}") for (v, _), t in zip(mv, times)]
        ps = score_pfake(model, proc, views)
        notes = [n for _, n in mv]
        recs.append({"file": r.file, "label": r.label, "source": r.source, **video_meta(r.file),
                     "view_wh": f"{views[0].size[0]}x{views[0].size[1]}",
                     "face_frames": float(np.mean(["noface" not in n for n in notes])),
                     "small_view": float(np.mean(["small" in n for n in notes])),
                     "p_mean": float(np.mean(ps)), "p_median": float(np.median(ps)), "p_max": float(np.max(ps)),
                     "frame_p": json.dumps([round(x, 4) for x in ps]), "split": split_half(r.file)})
        if k % 50 == 0:
            print(f"{k}/{len(clips)} clips", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(args.out / "clips.csv", index=False, encoding="utf-8-sig")

    from sklearn.metrics import roc_auc_score
    ok = df[df.p_mean.notna()] if "p_mean" in df else df
    lo, hi = op["real_below"], op["ai_from"]
    real_cal = ok[(ok.label == "real") & (ok.split == "calib")]
    t_vid = float(np.quantile(real_cal.p_mean, 0.98)) if len(real_cal) else hi
    tag = Path(op["adapter"]).parent.name            # outputs/train/v7/adapter -> v7
    rule = f"{lo} 미만 실제 / {hi} 이상 AI (보류 구간 없음)" if lo == hi else f"{lo} 미만 실제 / {lo}~{hi} 보류 / {hi} 이상 AI"
    lines = [f"# 동영상 (프레임 {args.frames}장 평균, {tag})", "",
             f"- 이미지 운영 문턱: {rule}",
             f"- 동영상용 문턱(실제 클립 calib 절반의 98% 분위수): {t_vid:.3f} -> test 절반에서 평가", ""]
    lines.append("| 출처 | 라벨 | 클립 | 해상도(중앙값) | 얼굴 프레임 | AI% (이미지 문턱) | 보류% | 실제% | AI% (동영상 문턱, test 절반) | P 중앙값 | AUC vs 실제 |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    real = ok[ok.label == "real"]
    for (src, label), g in ok.groupby(["source", "label"]):
        p = g.p_mean.to_numpy()
        gt = g[g.split == "test"]
        a = roc_auc_score([0] * len(real) + [1] * len(g), list(real.p_mean) + list(g.p_mean)) if label == "fake" else float("nan")
        lines.append(f"| {src} | {label} | {len(g)} | {int(g.h.median())}p | {100 * g.face_frames.mean():.0f}% | "
                     f"{100 * (p >= hi).mean():.1f} | {100 * ((p >= lo) & (p < hi)).mean():.1f} | {100 * (p < lo).mean():.1f} | "
                     f"{100 * (gt.p_mean >= t_vid).mean():.1f} | {np.median(p):.3f} | {a:.3f} |")
    fk = ok[ok.label == "fake"]
    if len(fk) and len(real):
        lines += ["", f"- 전체 AUC (실제 vs AI 클립): {roc_auc_score([0] * len(real) + [1] * len(fk), list(real.p_mean) + list(fk.p_mean)):.3f}"]
        face = ok[ok.face_frames >= 0.5]
        fr, ff = face[face.label == "real"], face[face.label == "fake"]
        if len(fr) and len(ff):
            lines.append(f"- 얼굴이 절반 이상 프레임에 나오는 클립만: AUC {roc_auc_score([0] * len(fr) + [1] * len(ff), list(fr.p_mean) + list(ff.p_mean)):.3f}"
                         f" (실제 {len(fr)} / AI {len(ff)})")
    txt = "\n".join(lines)
    (args.out / "summary.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
