#!/usr/bin/env bash
# 부분 편집 '시험 문제'용 최신 편집 모델: Qwen-Image-Edit-2509 (fp8) + 4단계 Lightning LoRA + Qwen2.5-VL-7B 텍스트 인코더 + VAE
#   테스트 생성기 Qwen-Image 와 같은 계열이라 학습에는 절대 넣지 않는다 (h2q_test 로만, 테스트 분할 원본만 편집).
#   라이선스 Apache-2.0, 승인 절차 없음. 실행: docker compose run --rm -T -e HF_HUB_OFFLINE=0 cv bash scripts/dl_qwen_edit.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
python - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
M = Path("comfy/models")
jobs = [("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors", "diffusion_models"),
        ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
        ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae"),
        ("lightx2v/Qwen-Image-Lightning", "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors", "loras")]
for repo, fn, sub in jobs:
    dst = M / sub / Path(fn).name
    if dst.exists():
        print("있음:", dst); continue
    tmp = hf_hub_download(repo, fn, local_dir="comfy/models/_dl_q")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(tmp, dst)
    print(f"{dst} {dst.stat().st_size / 1e9:.1f} GB", flush=True)
shutil.rmtree("comfy/models/_dl_q", ignore_errors=True)
print("DL_QWEN_EDIT_DONE")
PY
