#!/usr/bin/env bash
# phase G — v5: v4 + 보정 필터 증강 (#47).
#   v4 는 같은 기준(real 오판 2%)에서 v3 와 탐지력이 같지만, 보정앱 편집 조건에서 AUC 0.79 (JPEG90 0.90) — 사람의 보정이 판정을 흔든다.
#   학습 샘플의 25% 에 보정 필터(스무딩·샤픈·색조·CLAHE; 평가 조건 phoneedit 의 양방향 필터·언샤프 마스크는 안 씀)를 두 클래스 똑같이 적용.
#   데이터·샘플 순서·SNS 세탁은 같은 micro-step 의 v4 와 동일 (보정 필터는 별도 난수열) -> v4 와의 차이는 보정 필터뿐.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m src.vlm.train_qlora --tag v5 --quota-set v4 --p-edit 0.25 --pool data/manifests/pool_v4.csv
python -m src.vlm.evaluate --adapter outputs/train/v5/adapter --tag v5 --calib-split calib --pool data/manifests/pool_v4.csv
python -m src.vlm.report --ft outputs/eval/v5 --zs outputs/eval/zeroshot8b --out outputs/report_v5
python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 v4=outputs/eval/v4 v5=outputs/eval/v5 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare
echo PHASE_G_DONE
