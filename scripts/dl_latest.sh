#!/usr/bin/env bash
# 지금 쓰이는 최신 생성기 (OpenFake v2.1 supplement, 2026-05~11 게시) — 'forward-in-time' 평가용
#   t2i 샤드 2개 (샤드마다 생성기가 몰려 있음: 00000 = Ideogram 4, 00002 = Krea-2-Turbo)
#   civitai 샤드 2개: ChatGPT Images, Grok Imagine, Nano Banana, ERNIE-Image, Qwen-Image-2512, Seedream, FLUX.2 Klein,
#                    Z Image Base, HiDream O1 + 동영상 프레임(Kling, Seedance, LTXV, Wan, Veo 3, Sora 2)
set -euo pipefail
export PYTHONUNBUFFERED=1
rm -rf data/external/openfake_latest            # 첫 시도(row_id 의 '/' 로 실패, #58)의 부분 결과 정리
python -m src.data.download_openfake --revision v2.1 --max-per-model 300 \
    --files supplement/t2i/2026-11/supplement_t2i-2026-11-00000.parquet \
            supplement/t2i/2026-11/supplement_t2i-2026-11-00002.parquet \
            supplement/civitai/2026-11/supplement_civitai-2026-11-00000.parquet \
            supplement/civitai/2026-11/supplement_civitai-2026-11-00001.parquet \
    --out data/external/openfake_latest
echo DL_LATEST_DONE
