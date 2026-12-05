#!/usr/bin/env bash
# Phase B (조기 시작판): 상용 테스트셋(treasure_*) 뷰 생성이 끝나기를 기다리지 않고,
# 학습 split 만으로 된 임시 풀(pool_train.csv)로 GPU smoke test + teacher 라벨링을 먼저 돌린다.
#  - treasure_* / h1_zimage 는 전부 test 라서 학습 split 은 최종 pool.csv 와 동일
#  - h2 캐시(data/views/_meta/h2.csv)는 여기서 만들어지고, 최종 pool.csv 는 나중에 캐시만 모아 재작성
set -euo pipefail
POOL=data/manifests/pool_train.csv
python -m src.gen.comfy_free
python -m src.vlm.build_pool --skip-prefix treasure_ h1_zimage --out "$POOL"
echo "== GPU smoke: teacher"
python -m src.vlm.teacher_checklist --pool "$POOL" --max-fake 8 --max-real 8 --out data/manifests/teacher_smoke.jsonl
echo "== GPU smoke: QLoRA 4B"
python -m src.vlm.train_qlora --pool "$POOL" --model Qwen/Qwen3-VL-4B-Instruct --max-steps 3 --accum 2 --tag smoke4b --no-val
echo "== GPU smoke: evaluate"
python -m src.vlm.evaluate --pool "$POOL" --model Qwen/Qwen3-VL-4B-Instruct --adapter outputs/train/smoke4b/adapter \
  --tag smoke4b --n-per-set 4 --n-robust 2 --n-val 20 --n-explain 3
echo "SMOKE_OK"
python -m src.vlm.teacher_checklist --pool "$POOL" --split train --max-real 900
python -m src.vlm.teacher_checklist --pool "$POOL" --leading --max-fake 0 --max-real 300 --out data/manifests/teacher_leading.jsonl
python -m src.vlm.teacher_checklist --pool "$POOL" --stats
echo PHASE_B_DONE
