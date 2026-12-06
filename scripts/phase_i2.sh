#!/usr/bin/env bash
# phase I 이어서 — v7 외부·조건 재평가 (phase_i.sh 5단계).
#   phase_i.sh 는 report_compare 에서 멈췄음 (KeyError 'v7': 버전별 색·이름 표에 v7 이 없었음 → 2026-12-06 추가).
#   학습·기존 테스트 평가·v7 문턱·report_v7·report_compare_v7 은 끝났으므로 그 뒤만 돈다.
#   평가끼리는 서로 독립이라 하나가 실패해도 나머지는 계속 돌고, 끝에 실패한 것을 모아 알린다.
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OP7=configs/operating_point_v7.json
FAILED=()
step() {
    local name=$1; shift
    echo "[phase_i2] $(date +%H:%M) $name 시작"
    "$@" || FAILED+=("$name")
}

step openfake python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --op $OP7 --tag v7 --no-aux \
    --out outputs/eval_external/v7_openfake
step latest python -m src.vlm.eval_external --meta data/external/openfake_latest/meta.csv --op $OP7 --tag v7 --no-aux \
    --out outputs/eval_external/v7_latest
step beauty python -m src.vlm.eval_beauty --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP7 \
    --examples 0 --out outputs/eval_beauty/v7
step filters python -m src.vlm.eval_filters --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP7 \
    --out outputs/eval_filters/v7
step video python -m src.vlm.eval_video --op $OP7 --out outputs/eval_video/v7

if [ ${#FAILED[@]} -eq 0 ]; then echo PHASE_I2_DONE; else echo "PHASE_I2_FAILED: ${FAILED[*]}"; exit 1; fi
