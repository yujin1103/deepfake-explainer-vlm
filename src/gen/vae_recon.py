"""정렬 쌍(aligned pair) fake: 학습 real 뷰를 생성기 VAE 로 '인코딩 -> 디코딩'만 한 이미지.

왜: v1 은 fake 의 '내용'(우리 프롬프트 분포)을 단서로 외웠다 (docs/troubleshooting.md #37).
real 뷰와 그 VAE 재구성은 내용·구도·해상도가 완전히 같고, 디코더(업샘플링)가 남기는 미세 흔적만 다르다.
-> 내용으로는 둘을 구분할 수 없으므로 모델이 생성기 공통의 디코더 흔적을 배우도록 강제한다
   (Rajan et al., ICLR 2025, "Aligned Datasets Improve Detection of Latent Diffusion-Generated Images").
   lec04 의 업샘플링(전치 합성곱) 흔적, lec05 의 hard negative 쌍과 같은 발상.

VAE: 학습 생성기의 것만 쓴다 (SDXL VAE, FLUX.2 VAE). Z-Image 가 쓰는 FLUX.1 VAE(ae)는 테스트 생성기 계열이라 제외.
대상 real: v3 학습 표본에 실제로 들어가는 real 뷰 (쌍의 양쪽이 모두 학습에 보이도록), val 은 제외.
뷰 크기(384 / 768)에서 바로 재구성 -> 다시 크롭·축소하지 않음 (흔적 보존). 이어하기 지원.

    python -m src.gen.vae_recon --n-crop 500 --n-full 500
결과: data/generated/aligned/<vae>/<id>_00001_.png + data/generated/aligned/meta.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import uuid
from pathlib import Path

import pandas as pd

from src.gen.generate_h1 import submit, wait
from src.vlm.sft_data import sample_train, split_train_val

VAES = {"sdxl": "sdxl_vae.safetensors", "flux2": "flux2-vae.safetensors"}


def ensure_sdxl_vae() -> None:
    dst = Path("comfy/models/vae/sdxl_vae.safetensors")
    if dst.exists():
        return
    from huggingface_hub import hf_hub_download       # 공개 모델 (토큰 불필요)
    shutil.copy(hf_hub_download("stabilityai/sdxl-vae", "sdxl_vae.safetensors"), dst)
    print(f"SDXL VAE -> {dst}")


def workflow(vae_file: str, img: str, prefix: str) -> dict:
    return {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        "2": {"class_type": "LoadImage", "inputs": {"image": img}},
        "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["1", 0]}},
        "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["1", 0]}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": prefix}},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool.csv"))
    ap.add_argument("--quota-set", default="v3")
    ap.add_argument("--n-crop", type=int, default=500)
    ap.add_argument("--n-full", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from src.vlm.train_qlora import QUOTA_SETS
    ensure_sdxl_vae()
    pool = pd.read_csv(args.pool)
    tr_all, _ = split_train_val(pool)                  # val 은 여기서 이미 빠짐
    picked = sample_train(tr_all[tr_all.label == "real"], QUOTA_SETS[args.quota_set], args.seed)
    rows = []
    for view, n in (("crop", args.n_crop), ("full", args.n_full)):
        rows += picked[picked.view == view].sample(frac=1, random_state=args.seed).head(n).to_dict("records")
    print(f"재구성 대상 real 뷰 {len(rows)}개:",
          pd.DataFrame(rows).groupby(["source", "view"]).size().to_dict())

    out_dir = Path("data/generated/aligned")
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = Path("comfy/input/aligned")
    in_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.jsonl"
    done = set()
    if meta_path.exists():
        done = {json.loads(l)["real_id"] for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    rng = random.Random(args.seed)
    vae_of = {r["id"]: rng.choice(sorted(VAES)) for r in rows}   # 재실행해도 같은 배정
    client_id = str(uuid.uuid4())
    t0 = time.time()
    with meta_path.open("a", encoding="utf-8") as mf:
        for k, r in enumerate(rows):
            if r["id"] in done:
                continue
            vae = vae_of[r["id"]]
            img = f"aligned/{r['id']}.png"
            shutil.copy(r["file"], Path("comfy/input") / img)
            files = wait(submit(workflow(VAES[vae], img, f"aligned/{vae}/{r['id']}"), client_id))
            rec = {"real_id": r["id"], "real_file": r["file"], "source": r["source"], "view": r["view"], "vae": vae,
                   "file": f"data/generated/{files[0]}"}
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            if (k + 1) % 50 == 0:
                print(f"[{k + 1}/{len(rows)}] {(time.time() - t0) / (k + 1):.2f}s/장", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {meta_path}")


if __name__ == "__main__":
    main()
