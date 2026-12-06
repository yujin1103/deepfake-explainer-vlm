#!/usr/bin/env bash
# v8 부분 편집용 두 번째 편집 모델: FLUX.1 Kontext [dev] (ComfyUI fp8 재패키지, 승인 절차 없음) + FLUX.1 텍스트 인코더
#   라이선스: FLUX.1 [dev] Non-Commercial License (연구용). VAE(ae.safetensors)는 Forge 모델 폴더에 이미 있음.
#   테스트 생성기(FLUX.2 · Qwen-Image · HunyuanImage-3.0 …)와 다른 계열이라 학습에 써도 '처음 보는 생성기' 평가가 유지된다.
#   실행: docker compose run --rm -T -e HF_HUB_OFFLINE=0 cv bash scripts/dl_kontext.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
python - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
M = Path("comfy/models")
jobs = [("Comfy-Org/flux1-kontext-dev_ComfyUI", "split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors", "diffusion_models"),
        ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders"),
        ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders")]
for repo, fn, sub in jobs:
    dst = M / sub / Path(fn).name
    if dst.exists():
        print("있음:", dst); continue
    tmp = hf_hub_download(repo, fn, local_dir="comfy/models/_dl")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(tmp, dst)
    print(f"{dst} {dst.stat().st_size / 1e9:.1f} GB", flush=True)
shutil.rmtree("comfy/models/_dl", ignore_errors=True)
print("DL_KONTEXT_DONE")
PY
