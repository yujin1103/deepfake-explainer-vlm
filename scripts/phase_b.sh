#!/usr/bin/env bash
# H2 + pool 이후: GPU smoke(4B) -> teacher 라벨링 -> 유도질문 실험 -> 항목 신뢰도
set -euo pipefail
echo "[$(date +%T)] comfy free"; python -m src.gen.comfy_free
echo "[$(date +%T)] pool refresh"; python -m src.vlm.build_pool --refresh h2
echo "[$(date +%T)] smoke teacher"; python -m src.vlm.teacher_checklist --max-fake 8 --max-real 8 --out data/manifests/teacher_smoke.jsonl
echo "[$(date +%T)] smoke train 4B"; python -m src.vlm.train_qlora --model Qwen/Qwen3-VL-4B-Instruct --max-steps 3 --accum 2 --tag smoke4b --no-val
echo "[$(date +%T)] smoke eval 4B"; python -m src.vlm.evaluate --model Qwen/Qwen3-VL-4B-Instruct --adapter outputs/train/smoke4b/adapter --tag smoke4b --n-per-set 4 --n-robust 2 --n-val 20 --n-explain 3
echo "[$(date +%T)] teacher full"; python -m src.vlm.teacher_checklist --split train --max-real 900
echo "[$(date +%T)] teacher leading"; python -m src.vlm.teacher_checklist --leading --max-fake 0 --max-real 300 --out data/manifests/teacher_leading.jsonl
echo "[$(date +%T)] teacher stats"; python -m src.vlm.teacher_checklist --stats
echo "[$(date +%T)] PHASE_B_DONE"
