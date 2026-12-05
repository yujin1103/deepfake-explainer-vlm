#!/usr/bin/env bash
# 1차 체인이 429 로 끊긴 뒤 재개. 학습에 먼저 필요한 것부터:
#   julienlucas train(real 전체 장면) -> CC12M 인물(real 전체 장면) -> 8B(학습) -> Treasure fake 채우기(평가)
set -uo pipefail
python -m src.data.download_heldout --split train || echo "[warn] julien train failed"
python -m src.data.crawl_cc12m --n 3000 --workers 16 || echo "[warn] cc12m crawl failed"
python -m src.data.fetch_models Qwen/Qwen3-VL-8B-Instruct || echo "[warn] 8B failed"
python -m src.data.download_treasure --per-gen 600 --real 0 --workers 3 || echo "[warn] treasure fill failed"
echo ALL_DOWNLOADS_DONE
