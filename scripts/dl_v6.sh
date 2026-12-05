#!/usr/bin/env bash
# v6 데이터 다운로드 (네트워크만 사용, GPU 학습과 병행 가능)
#   학습용 '구세대 상용' 3종: 테스트 상용 생성기의 이전 버전 (Midjourney V6.1 -> V7, Seedream 3.0 -> 4.0, sora-image(OpenAI) -> gpt-image-1.5)
#   제외: wan2.5-t2i-preview / wan2.2 (Qwen-Image 와 같은 Wan VAE 계열), Cogview3-plus (학습의 CogView4 와 같은 계열)
#   테스트 이미지·보정셋(LongCat-Image)은 그대로 -> 같은 계열(MJ·Seedream·OpenAI) vs 다른 계열(Google 3종·오픈 4종)로 나눠 효과를 본다
set -euo pipefail
python -m src.data.download_treasure --gens "Midjourney V6.1" doubao-seedream-3.0-t2i sora-image \
    --per-gen 1400 --real 0 --out data/commercial/treasure_prev
echo DL_DONE
