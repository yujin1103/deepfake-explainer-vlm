#!/usr/bin/env bash
# 필요한 순서대로: teacher(4B) -> Treasure -> julienlucas train -> 학습용(8B)
set -euo pipefail
python -m src.data.fetch_models Qwen/Qwen3-VL-4B-Instruct
python -m src.data.download_treasure --per-gen 600 --real 3000
python -m src.data.download_heldout --split train
python -m src.data.fetch_models Qwen/Qwen3-VL-8B-Instruct
echo ALL_DOWNLOADS_DONE
