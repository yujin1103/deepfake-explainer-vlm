#!/usr/bin/env bash
# phase_b_early.sh 가 evaluate smoke 에서 멈춘 뒤(pandas 3 groupby.apply 변경, troubleshooting #33) 나머지 재개
set -euo pipefail
POOL=data/manifests/pool_train.csv
echo "== GPU smoke: evaluate"
python -m src.vlm.evaluate --pool "$POOL" --model Qwen/Qwen3-VL-4B-Instruct --adapter outputs/train/smoke4b/adapter \
  --tag smoke4b --n-per-set 4 --n-robust 2 --n-val 20 --n-explain 3
echo "SMOKE_OK"
python -m src.vlm.teacher_checklist --pool "$POOL" --split train --max-real 900
python -m src.vlm.teacher_checklist --pool "$POOL" --leading --max-fake 0 --max-real 300 --out data/manifests/teacher_leading.jsonl
python -m src.vlm.teacher_checklist --pool "$POOL" --stats
echo PHASE_B_DONE
