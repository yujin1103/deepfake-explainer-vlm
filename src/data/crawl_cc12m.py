"""real 전체 장면 사진 확보: CC12M 2MP+ 실사 부분집합에서 '인물' 사진만 URL 로 수집.

Treasure 의 real(Non-AI) 기준 데이터가 이것인데, 이미지가 재배포되지 않고 URL 목록만 있다.
  upstream: https://huggingface.co/datasets/opendiffusionai/cc12m-2mp-realistic  (img2dataset 용 jsonl)
  - CC12M 은 생성 AI 확산 이전(2021) 웹 수집 -> AI 이미지 혼입 가능성 낮음
  - WD14 태그로 인물(portrait/upper body 등) 사진만 고르고, 'no humans' 는 제외
  - 연구·교육 목적 사용, 재배포하지 않음. 실패(죽은 링크)는 건너뜀

    python -m src.data.crawl_cc12m --n 3000 --workers 16
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

REPO = "opendiffusionai/cc12m-2mp-realistic"
PERSON_TAGS = {"portrait", "upper body", "close-up", "solo", "1girl", "1boy", "smile", "looking at viewer",
               "multiple boys", "multiple girls", "2girls", "2boys"}
FACE_HINT = {"portrait", "upper body", "close-up", "looking at viewer", "smile"}
UA = "Mozilla/5.0 (compatible; research-image-fetcher/1.0)"


def candidates(seed: int) -> list[dict]:
    p = hf_hub_download(REPO, "cleaned+moon+wd.jsonl.gz", repo_type="dataset")
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            tags = {t.strip() for t in str(r.get("wd-eva02-large-v3", "")).split(",")}
            if "no humans" in tags or not (tags & PERSON_TAGS) or not (tags & FACE_HINT):
                continue
            rows.append({"url": r["url"], "tags": ",".join(sorted(tags & (PERSON_TAGS | FACE_HINT))),
                         "caption": str(r.get("caption_llava_short", ""))[:300]})
    random.Random(seed).shuffle(rows)
    return rows


def fetch(i: int, r: dict, out: Path, timeout: float) -> dict | None:
    try:
        resp = requests.get(r["url"], timeout=timeout, headers={"User-Agent": UA}, stream=True)
        if resp.status_code != 200:
            return None
        data = resp.raw.read(15_000_000 + 1, decode_content=True)
        if len(data) > 15_000_000:
            return None
        im = Image.open(io.BytesIO(data))
        im.verify()
        im = Image.open(io.BytesIO(data))
        if max(im.size) < 1024 or im.format not in ("JPEG", "PNG", "WEBP"):
            return None
        ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[im.format]
        f = out / f"cc12m_{i:06d}.{ext}"
        f.write_bytes(data)                       # 원본 바이트 그대로 (재인코딩 금지)
        return {"file": f.name, "w": im.size[0], "h": im.size[1], "format": im.format, **r}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="시도할 URL 수 (성공률 보통 50~70%)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/real_web/cc12m"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cands = candidates(args.seed)
    print(f"인물 태그 후보: {len(cands)} -> 시도 {min(args.n, len(cands))}")
    cands = cands[: args.n]
    ok = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch, i, r, args.out, args.timeout) for i, r in enumerate(cands)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="crawl", mininterval=10):
            r = fut.result()
            if r:
                ok.append(r)
    (args.out / "meta.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ok), encoding="utf-8")
    print(f"done: {len(ok)}/{len(cands)} 성공 -> {args.out}")


if __name__ == "__main__":
    main()
