"""외부 테스트셋: OpenFake (ComplexDataLab, CC-BY-NC-4.0) 에서 parquet 샤드를 받아 이미지를 '원본 바이트 그대로' 푼다.

  - 재압축하지 않는다: 압축 흔적도 판정 단서라 원본 인코딩을 보존해야 공정한 평가가 됨 (datasets 의 PIL 디코딩·뷰어 이미지 사용 안 함)
  - core/test : OpenFake 기준 학습에 없는 생성기(OOD) + 학습과 다른 real 출처(DOCCI·ImageNet)
                -> 우리 기준 '처음 보는 최신 생성기' (GPT Image 2, Seedream 5.0, ERNIE-Image 등)와 동영상 생성기 프레임(Veo 3, Sora 2, Wan 2.5)
  - reddit/test : 실제 SNS 에서 돈 이미지 (AI 생성 서브레딧 vs 사진 서브레딧, 플랫폼 압축 그대로)
  - supplement/t2i, supplement/civitai (v2.1, 2026-05~11 게시): 지금 쓰이는 최신 생성기
    (Krea 2, Ideogram 4, ChatGPT Images, Grok Imagine, Nano Banana, ERNIE-Image, Qwen-Image-2512 등) -> revision v2.1
  - 카드: https://huggingface.co/datasets/ComplexDataLab/OpenFake  · 논문: https://arxiv.org/abs/2509.09495

    python -m src.data.download_openfake --files core/test-00000-of-00013.parquet reddit/test-00000-of-00005.parquet \
        --max-per-model 400 --out data/external/openfake
"""
from __future__ import annotations

import argparse
import io
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "ComplexDataLab/OpenFake"
META_COLS = ["label", "model", "type", "release_date", "row_id", "prompt", "base_model"]   # 없는 열은 건너뜀


def ext_of(b: bytes) -> str:
    try:
        fmt = (Image.open(io.BytesIO(b)).format or "bin").lower()
    except Exception:
        return "bin"
    return {"jpeg": "jpg"}.get(fmt, fmt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="repo 안의 parquet 경로")
    ap.add_argument("--revision", default="v2.0", help="고정 버전 태그 (core·reddit 은 v2.0 에서 고정, 논문 수치 기준)")
    ap.add_argument("--max-per-model", type=int, default=400, help="(config, label, model) 당 최대 장수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="model 이름에 맞으면 버릴 정규식 (학습용으로 받을 때 테스트 생성기와 겹치지 않게)")
    ap.add_argument("--skip-types", nargs="*", default=[], help="버릴 type (예: video = 동영상 생성기 프레임)")
    ap.add_argument("--out", type=Path, default=Path("data/external/openfake"))
    args = ap.parse_args()
    import re
    excl = [re.compile(x, re.I) for x in args.exclude]

    rng = random.Random(args.seed)
    rows = []
    for rel in args.files:
        parts = rel.split("/")
        config = parts[0] if parts[0] != "supplement" else f"supplement_{parts[1]}"   # supplement/t2i -> supplement_t2i
        path = hf_hub_download(REPO, rel, repo_type="dataset", revision=args.revision)
        pf = pq.ParquetFile(path)
        meta = pf.read(columns=[c for c in META_COLS if c in pf.schema_arrow.names]).to_pandas()
        meta["_i"] = range(len(meta))
        meta.index = meta["_i"]                      # 행 번호(parquet 순서)로 찾는다 -> 걸러낸 뒤에도 위치가 안 어긋남
        drop = meta.model.astype(str).map(lambda m: any(r.search(m) for r in excl))
        if "type" in meta and args.skip_types:
            drop |= meta["type"].astype(str).str.lower().isin([t.lower() for t in args.skip_types])
        if drop.any():
            print(f"{rel}: 제외 {int(drop.sum())}행 ({', '.join(sorted(meta.model[drop].astype(str).unique())[:12])} ...)")
        meta = meta[~drop]
        # (label, model) 마다 무작위 max-per-model 장 -> 어떤 행을 쓸지 먼저 정하고 이미지는 그 행만 디코딩
        keep = set()
        for _, g in meta.groupby(["label", "model"], sort=True):
            idx = list(g._i)
            rng.shuffle(idx)
            keep.update(idx[:args.max_per_model])
        print(f"{rel}: {len(meta)} rows -> {len(keep)} kept | " +
              ", ".join(f"{k}={v}" for k, v in Counter(meta.loc[sorted(keep), 'label']).items()))
        base = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["image"])
            n = t.num_rows
            want = [i for i in range(base, base + n) if i in keep]
            if want:
                col = t.column("image").to_pylist()
                for i in want:
                    m = meta.loc[i]
                    b = col[i - base]["bytes"]
                    d = args.out / config / m.label / str(m.model).replace("/", "_")
                    d.mkdir(parents=True, exist_ok=True)
                    f = d / f"{str(m.row_id).replace('/', '_')}.{ext_of(b)}"      # supplement 의 row_id 에는 '/' 가 있음
                    if not f.exists():
                        f.write_bytes(b)
                    rows.append({"config": config, "shard": rel, "file": str(f), **{c: m.get(c) for c in META_COLS if c in m}})
            base += n
    out = pd.DataFrame(rows)
    man = args.out / "meta.csv"
    if man.exists():
        out = pd.concat([pd.read_csv(man), out]).drop_duplicates("file", keep="last")
    out.to_csv(man, index=False, encoding="utf-8-sig")
    print(out.groupby(["config", "label", "model"]).size().to_string())


if __name__ == "__main__":
    main()
