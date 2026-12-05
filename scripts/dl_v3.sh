#!/usr/bin/env bash
# v3 데이터 다운로드 (네트워크만 사용, GPU 작업과 병행 가능)
#   학습용: 테스트 생성기와 겹치지 않는 Treasure 오픈 생성기 7종 (Z-Image 와 같은 FLUX.1 VAE 계열로 알려진
#           HiDream·Lumina·BAGEL·OmniGen 과, Qwen-Image 와 같은 Wan VAE 계열인 Show-o2 는 제외)
#   보정용: LongCat-Image (학습·테스트 어디에도 없음 -> 판단 보류 구간을 '처음 보는 생성기'로 정하는 데만 사용)
set -euo pipefail
python -m src.data.download_treasure --gens SD3-Medium CogView4 Playground_v2.5 Playground_v2 Kolors Sana_v1.5 HunyuanDiT \
    --per-gen 1400 --real 0 --out data/commercial/treasure_train
python -m src.data.download_treasure --gens LongCat-Image --per-gen 700 --real 0 --out data/commercial/treasure_calib
echo DL_DONE
