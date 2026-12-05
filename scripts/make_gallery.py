"""학습·평가에 쓴 이미지/영상을 눈으로 확인하기 위한 미리보기 (호스트에서 실행, GPU 불필요).

    python scripts/make_gallery.py                 # outputs/gallery/ 에 출처별 모아보기 그림 + index.md

만드는 것
  v6_train/<출처>.jpg     v6 학습에 실제로 쓴 뷰 (outputs/train/v6/train_rows.csv) 에서 무작위 24장
  v7_openfake/<출처>.jpg  v7 에 추가하는 OpenFake 학습 후보 뷰 (data/views/_meta/oftrain_*.csv)
  test/<세트>.jpg         평가용 테스트 뷰 (pool_v6.csv 의 test)
  videos/<출처>.jpg       평가용 동영상의 가운데 프레임
outputs/ 는 git 에 안 올라가므로 실제 인물 사진도 블러 없이 그대로 (개인 확인용).
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "gallery"
TH = 160


def sheet(files: list[str], title: str, dst: Path, cols: int = 8) -> None:
    ims = []
    for f in files:
        try:
            im = Image.open(ROOT / f).convert("RGB")
        except Exception:
            continue
        im.thumbnail((TH, TH))
        tile = Image.new("RGB", (TH, TH), (24, 24, 28))
        tile.paste(im, ((TH - im.size[0]) // 2, (TH - im.size[1]) // 2))
        ims.append(tile)
    if not ims:
        return
    rows = (len(ims) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * TH, rows * TH + 28), (16, 16, 20))
    ImageDraw.Draw(canvas).text((8, 8), title, fill=(240, 240, 240))
    for k, im in enumerate(ims):
        canvas.paste(im, ((k % cols) * TH, 28 + (k // cols) * TH))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, quality=85)


def by_group(df: pd.DataFrame, key: str, sub: str, n: int = 24) -> list[str]:
    lines = []
    for g, d in df.groupby(key):
        pick = d.sample(min(n, len(d)), random_state=0)
        name = str(g).replace("/", "_").replace("|", "_").replace(" ", "")
        sheet(list(pick.file), f"{g}  ({len(d)} views, label={','.join(sorted(d.label.unique()))})", OUT / sub / f"{name}.jpg")
        lines.append(f"| {sub} | {g} | {len(d)} | {sub}/{name}.jpg |")
    return lines


def video_frames(root: Path, sub: str, n: int = 16) -> list[str]:
    import cv2
    lines = []
    groups: dict[str, list[Path]] = {}
    for f in sorted(root.rglob("*.mp4")):
        rel = f.relative_to(root).parts
        g = "/".join(rel[:-1][-2:]) or root.name
        groups.setdefault(g, []).append(f)
    tmp = OUT / "_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    for g, fs in groups.items():
        random.Random(0).shuffle(fs)
        frames = []
        for k, f in enumerate(fs[:n]):
            cap = cv2.VideoCapture(str(f))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
            ok, fr = cap.read()
            cap.release()
            if ok:
                p = tmp / f"{sub}_{g.replace('/', '_')}_{k}.jpg"
                Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).save(p, quality=85)
                frames.append(str(p.relative_to(ROOT)))
        name = g.replace("/", "_")
        sheet(frames, f"{sub}: {g} ({len(fs)} clips)", OUT / "videos" / f"{sub}_{name}.jpg")
        lines.append(f"| videos | {sub}: {g} | {len(fs)} clips | videos/{sub}_{name}.jpg |")
    return lines


def main() -> None:
    lines = ["# 학습·평가 데이터 모아보기", "", "| 구분 | 출처 | 개수 | 그림 |", "|---|---|---:|---|"]
    tr = pd.read_csv(ROOT / "outputs/train/v6/train_rows.csv", low_memory=False)
    lines += by_group(tr, "source", "v6_train")
    metas = sorted((ROOT / "data/views/_meta").glob("oftrain_*.csv"))
    if metas:
        of = pd.concat([pd.read_csv(m) for m in metas], ignore_index=True)
        lines += by_group(of, "source", "v7_openfake")
    pool = pd.read_csv(ROOT / "data/manifests/pool_v6.csv", low_memory=False)
    te = pool[pool.split == "test"].copy()
    te["set"] = te.label + "_" + te.generator.astype(str) + "_" + te.view
    lines += by_group(te, "set", "test")
    for root, sub in ((ROOT / "data/external/shareveo3", "veo3"), (ROOT / "data/external/ivyfake", "ivyfake"),
                      (ROOT / "data/external/df26", "df26")):
        if root.exists():
            lines += video_frames(root, sub)
    (OUT / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUT}: {len(lines) - 4} 그림")


if __name__ == "__main__":
    main()
