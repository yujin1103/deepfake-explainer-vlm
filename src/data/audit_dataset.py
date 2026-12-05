"""기존 데이터셋 감사(audit): real/fake 사이에 '내용 외' 차이(해상도·포맷·용량)가 있는지 확인.

이전 ViT 탐지기가 포토샵 편집 사진을 AI 로 오판한 원인 후보(shortcut)를 수치로 보여주기 위한 스크립트.

사용 (컨테이너 안):
    python -m src.data.audit_dataset \
        --real /src_data/ai_data_cropped/real \
        --fake /src_data/ai_data_cropped/fake \
        --tag cropped_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.common import list_images, parse_generator


def scan(root: Path, label: str, limit: int | None) -> list[dict]:
    rows = []
    paths = list_images(root)
    if limit:
        paths = paths[:limit]
    for p in tqdm(paths, desc=f"scan {label}"):
        try:
            with Image.open(p) as im:      # 헤더만 읽음 (빠름)
                w, h = im.size
                mode = im.mode
        except Exception as e:             # 깨진 파일도 기록해 둔다
            rows.append({"path": str(p), "label": label, "error": repr(e)})
            continue
        rows.append({
            "path": str(p), "label": label,
            "generator": parse_generator(p, label),
            "ext": p.suffix.lower(), "width": w, "height": h,
            "short_side": min(w, h), "mode": mode,
            "kb": p.stat().st_size / 1024,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--fake", type=Path, required=True)
    ap.add_argument("--tag", default="audit")
    ap.add_argument("--out", type=Path, default=Path("outputs/audit"))
    ap.add_argument("--limit", type=int, default=None, help="smoke test 용 클래스당 최대 개수")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(scan(args.real, "real", args.limit) + scan(args.fake, "fake", args.limit))
    csv = args.out / f"{args.tag}.csv"
    df.to_csv(csv, index=False, encoding="utf-8-sig")

    ok = df[df.get("error").isna()] if "error" in df else df
    lines = [f"# Dataset audit: {args.tag}", ""]
    lines.append(f"- 깨진 파일: {int(df['error'].notna().sum()) if 'error' in df else 0}")
    for label, g in ok.groupby("label"):
        lines += [
            f"\n## {label} (n={len(g)})",
            f"- 포맷: {g['ext'].value_counts().to_dict()}",
            f"- 해상도 상위: {g.groupby(['width','height']).size().sort_values(ascending=False).head(5).to_dict()}",
            f"- 짧은 변: median={g['short_side'].median():.0f}, "
            f"<256: {(g['short_side']<256).mean()*100:.1f}%, <384: {(g['short_side']<384).mean()*100:.1f}%",
            f"- 파일 크기(KB): median={g['kb'].median():.0f}",
        ]
    lines.append("\n## 생성기 분포 (fake)")
    lines.append(ok[ok.label == "fake"]["generator"].value_counts().to_string())
    summary = "\n".join(lines)
    (args.out / f"{args.tag}_summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    # 그림: 클래스별 짧은 변 분포 -> 발표 슬라이드용
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for label, color in [("real", "tab:blue"), ("fake", "tab:orange")]:
        g = ok[ok.label == label]
        ax[0].hist(g["short_side"], bins=50, alpha=0.6, label=label, color=color)
        ax[1].scatter(g["width"], g["height"], s=3, alpha=0.3, label=label, color=color)
    ax[0].axvline(224, ls="--", c="gray"); ax[0].text(226, ax[0].get_ylim()[1]*0.9, "ViT input 224", fontsize=8)
    ax[0].set_xlabel("short side (px)"); ax[0].set_ylabel("count"); ax[0].legend(); ax[0].set_title("Short-side distribution")
    ax[1].set_xlabel("width"); ax[1].set_ylabel("height"); ax[1].legend(); ax[1].set_title("Resolution scatter")
    fig.tight_layout()
    fig.savefig(args.out / f"{args.tag}_resolution.png", dpi=150)
    print(f"\nsaved: {csv}")


if __name__ == "__main__":
    main()
