"""Treasure(ICML 2026, ThreeLiu/Treasure) 에서 상용/최신 생성기 + real 이미지를 선택 다운로드.

- 게이트 데이터셋: HF 접근 승인 + 토큰(.env 의 HF_TOKEN) 필요 / 라이선스 CC-BY-NC-4.0 (연구·교육용)
- metadata.csv 에는 캡션이 없다 (file_name, label, source, availability 뿐)
  -> annotations/art_style/*.csv 의 화풍 라벨로 'realistic_photography' 만 고른다.
     (일러스트·3D 렌더를 빼야 real 사진과 내용 분포가 맞는다)
  -> 사람/얼굴 여부는 다운로드 후 MTCNN 으로 다시 거른다 (src/vlm/build_pool.py)

사용 (컨테이너 안):
    python -m src.data.download_treasure --inspect
    python -m src.data.download_treasure --per-gen 600 --real 3000
"""
from __future__ import annotations

import argparse
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from tqdm import tqdm

REPO = "ThreeLiu/Treasure"

# 전부 테스트용(학습에 안 씀): 상용 API + 최신 오픈 웨이트
DEFAULT_GENS = [
    # 상용(API)
    "gpt-image-1.5", "Imagen4", "Nano-Banana-Pro", "Nano Banana", "Midjourney V7", "doubao-seedream-4.0",
    # 최신 오픈 웨이트
    "Qwen-Image", "HunyuanImage-3.0", "FLUX.2", "Z-Image-Turbo",
]
REAL_DIR = "real/cc12m-2mp-realistic"
REAL_STYLE_CSV = "real_cc12m.csv"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def style_table(token: str | None) -> dict[str, pd.DataFrame]:
    """art_style CSV 들을 {정규화된 이름: DataFrame(file, style)} 로."""
    api = HfApi(token=token)
    out = {}
    for f in api.list_repo_tree(REPO, path_in_repo="annotations/art_style", repo_type="dataset", token=token):
        if not f.path.endswith(".csv"):
            continue
        d = pd.read_csv(hf_hub_download(REPO, f.path, repo_type="dataset", token=token))
        d = d.iloc[:, [1, 2]]
        d.columns = ["file", "style"]
        out[_norm(Path(f.path).stem)] = d
    return out


def pick(meta: pd.DataFrame, styles: dict[str, pd.DataFrame], folder: str, n: int, seed: int,
         style: str) -> list[str]:
    if folder == REAL_DIR:
        # metadata.csv 에는 fake 만 있다 (real 행 0개) -> 화풍 라벨 CSV 의 파일명으로 경로를 만든다
        st = styles[_norm(REAL_STYLE_CSV[:-4])]
        names = st.loc[st["style"] == style, "file"].tolist() if style else st["file"].tolist()
        print(f"  {folder}: art_style 기준 {len(st)} -> {style or '전체'} {len(names)}")
        random.Random(seed).shuffle(names)
        return [f"{REAL_DIR}/{x}" for x in names[:n]]
    sub = meta[meta["file_name"].str.startswith(folder + "/")]
    if "availability" in sub:
        sub = sub[sub["availability"].astype(str).str.lower() == "included"]
    files = sub["file_name"].tolist()
    key = _norm(REAL_STYLE_CSV[:-4]) if folder == REAL_DIR else _norm(folder.split("/", 1)[1])
    st = styles.get(key)
    if st is not None and style:
        ok = set(st.loc[st["style"] == style, "file"])
        before = len(files)
        files = [f for f in files if Path(f).name in ok]
        print(f"  {folder}: {before} -> {style} {len(files)}")
    else:
        print(f"  {folder}: 화풍 라벨 없음 -> 필터 없이 {len(files)}")
    random.Random(seed).shuffle(files)
    return files[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", nargs="*", default=DEFAULT_GENS)
    ap.add_argument("--per-gen", type=int, default=600)
    ap.add_argument("--real", type=int, default=3000)
    ap.add_argument("--style", default="realistic_photography", help="빈 문자열이면 화풍 필터 끔")
    ap.add_argument("--out", type=Path, default=Path("data/commercial/treasure"))
    ap.add_argument("--workers", type=int, default=3)   # 8 은 429 발생
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--inspect-styles", action="store_true", help="생성기별 포함 파일 수 / 실사 화풍 수")
    # 같은 seed 의 섞인 순서에서 앞 N 개(= 이미 테스트로 쓰는 파일)를 건너뛰고 그 뒤를 받는다 -> 학습용이 테스트와 안 겹침
    ap.add_argument("--skip-first", type=int, default=0)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        print("[warn] HF_TOKEN 없음 -> 게이트 데이터셋이라 401/403 가능")
    meta = pd.read_csv(hf_hub_download(REPO, "metadata.csv", repo_type="dataset", token=token))
    print(f"metadata.csv: {len(meta)} rows, columns={list(meta.columns)}")
    if args.inspect:
        print(meta.groupby(["label", "source"]).size().to_string())
        return
    styles = style_table(token)
    if args.inspect_styles:
        m = meta[meta["file_name"].str.startswith("fake/")].copy()
        if "availability" in m:
            m = m[m["availability"].astype(str).str.lower() == "included"]
        m["folder"] = m["file_name"].str.split("/").str[1]
        for g, sub in sorted(m.groupby("folder"), key=lambda kv: -len(kv[1])):
            st = styles.get(_norm(g))
            n_style = int(sub["file_name"].map(lambda f: Path(f).name).isin(
                set(st.loc[st["style"] == args.style, "file"])).sum()) if st is not None else -1
            print(f"{g:40s} included={len(sub):6d}  {args.style}={n_style}")
        return

    todo: list[str] = []
    for g in args.gens:
        todo += pick(meta, styles, f"fake/{g}", args.skip_first + args.per_gen, args.seed, args.style)[args.skip_first:]
    if args.real > 0:
        todo += pick(meta, styles, REAL_DIR, args.real, args.seed, args.style)
    print(f"총 {len(todo)} 파일")

    def fetch(repo_path: str) -> str:
        dst = args.out / repo_path
        if dst.exists() and dst.stat().st_size > 0:      # 이미 받음 -> 서버 요청 안 함 (rate limit 절약)
            return "skip"
        for attempt in range(10):
            try:
                return hf_hub_download(REPO, repo_path, repo_type="dataset", token=token, local_dir=args.out)
            except HfHubHTTPError as e:
                code = getattr(e.response, "status_code", None)
                if code in (429, 500, 502, 503, 504):
                    time.sleep(min(300, 10 * 2 ** attempt) + random.uniform(0, 5))   # 지수 백오프
                    continue
                raise
        raise RuntimeError(f"retry exhausted: {repo_path}")

    fails = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, f): f for f in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="download", mininterval=10):
            try:
                fut.result()
            except Exception as e:
                fails += 1
                if fails <= 5:
                    print(f"[fail] {futs[fut]}: {e!r}")
    print(f"done. ok={len(todo) - fails}, fail={fails}, out={args.out}")


if __name__ == "__main__":
    main()
