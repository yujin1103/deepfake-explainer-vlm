#!/usr/bin/env bash
# phase J-1 (v8 데이터): 부분 편집 보강 — 학습 분할 원본(stable_split == train)만 편집해 학습 전용으로.
#   편집 모델 2개: FLUX.2-klein (기존 H2 와 같음) + FLUX.1 Kontext [dev] (테스트 생성기와 다른 계열)
#   + Kontext 추가 테스트 150건: 테스트 분할 원본만, 학습에 넣지 않고 eval_h2_extra.py 로 따로 평가
#   전제: comfyui 실행 중 (docker compose up -d comfyui), scripts/dl_kontext.sh 완료,
#         성인 허용 목록 확장 (python -m src.vlm.filter_adults --n 6000: 같은 seed 라 기존 1,600장 판정은 그대로 포함)
#   원본 하나는 한 묶음에서만 쓴다 (--exclude-meta). 이어서 실행하면 meta.jsonl 에 있는 건 건너뜀
set -euo pipefail
export PYTHONUNBUFFERED=1
M=data/generated
python -m src.gen.generate_h2 --tag h2b --model klein --only-split train --n 400 --seed 8 \
    --exclude-meta $M/h2/meta.jsonl $M/h2k/meta.jsonl $M/h2k_test/meta.jsonl
python -m src.gen.comfy_free        # klein 을 내려야 Kontext(12B)가 부분 적재 없이 올라감 (#41)
python -m src.gen.generate_h2 --tag h2k --model kontext --only-split train --n 400 --seed 9 \
    --exclude-meta $M/h2/meta.jsonl $M/h2b/meta.jsonl $M/h2k_test/meta.jsonl
python -m src.gen.generate_h2 --tag h2k_test --model kontext --only-split test --n 150 --seed 10 \
    --exclude-meta $M/h2/meta.jsonl $M/h2b/meta.jsonl $M/h2k/meta.jsonl
python -m src.gen.comfy_free
echo PHASE_J_GEN_DONE
