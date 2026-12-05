#!/usr/bin/env bash
# Phase C: 8B 본 학습 -> H1 Z-Image 테스트셋 생성 -> 평가 -> 발표용 그림
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 크기가 제각각인 이미지(캡처 세탁은 최대 ~1.3배) 단편화 OOM 완화
# 0) 최종 풀 = 캐시(h2·treasure 포함)만 모아 pool.csv 재작성 (h1_zimage 는 아직 생성 전)
python -m src.vlm.build_pool --skip-prefix h1_zimage
# 1) Qwen3-VL-8B QLoRA 본 학습 (중간 체크포인트 outputs/train/main8b/last, 끊기면 같은 명령으로 이어하기)
python -m src.vlm.train_qlora --tag main8b
# 2) H1 Z-Image 테스트셋: klein 학습셋과 같은 프롬프트·seed(idx 0~249), 생성기만 다름
python -m src.gen.generate_h1 --model zimage --n 250
python -m src.gen.comfy_free
python -m src.vlm.build_pool --refresh h1_zimage
# 3) 평가: QLoRA(+기존 ViT) 7조건 전부 / zero-shot 은 주요 조건만
python -m src.vlm.evaluate --adapter outputs/train/main8b/adapter --tag main8b
python -m src.vlm.evaluate --zero-shot --tag zeroshot8b --conditions jpeg90 insta multihop phoneedit \
  --n-per-set 100 --n-robust 60 --n-explain 40 --no-legacy
# 4) 그림/표
python -m src.vlm.report --ft outputs/eval/main8b --zs outputs/eval/zeroshot8b
echo PHASE_C_DONE
