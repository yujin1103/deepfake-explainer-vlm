#!/usr/bin/env bash
# teacher 라벨링을 '학습 샘플에 실제로 뽑히는 fake'(약 2,000장)로 한정해 재개 — 전체 5,664장 라벨링은 80분, 이쪽은 약 35분
# (이미 라벨링된 것은 id 로 건너뜀, 끊긴 마지막 줄은 read_jsonl 이 무시)
set -euo pipefail
POOL=data/manifests/pool_train.csv
python -m src.vlm.teacher_checklist --pool "$POOL" --split train --max-real 900 --train-sample
python -m src.vlm.teacher_checklist --pool "$POOL" --leading --max-fake 0 --max-real 300 --out data/manifests/teacher_leading.jsonl
python -m src.vlm.teacher_checklist --pool "$POOL" --stats
echo PHASE_B_DONE
