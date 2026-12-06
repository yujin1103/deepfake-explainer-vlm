#!/usr/bin/env bash
# 최종 모델 v7 + 새 판정 규칙 (#68): 0.5 미만 실제 / 0.5~0.818 보류 / 0.818 이상 AI
#   1) 문턱: val 실제 사진을 출처 묶음별로 고르게 + 그대로·보정앱·뷰티 보정 -> 같은 가중 98% 분위수 (test 미사용)
#      (이미 만든 파일이 있으면 건너뜀. v6 도 같은 규칙으로 계산해 비교에 씀: operating_point_v6b.json = 0.755)
#   2) 외부·조건·동영상 요약을 최종 문턱으로 다시 만듦. 점수 P(AI) 는 문턱과 무관하고 추론이 결정적이라
#      phase_i2 와 같고, 요약의 AI / 보류 / 실제 비율만 바뀐다.
#   3) 데모 렌더 (scripts/demo_v7.sh)
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OP=configs/operating_point.json
FAILED=()
step() {
    local name=$1; shift
    echo "[final_v7] $(date +%H:%M) $name 시작"
    "$@" || FAILED+=("$name")
}

for v in v6 v7; do
    [ -f outputs/eval/$v/val_real_scores.csv ] || step "val_real_$v" python -m src.vlm.score_val_real \
        --adapter outputs/train/$v/adapter --out outputs/eval/$v/val_real_scores.csv
    [ -f configs/operating_point_${v}b.json ] || step "op_$v" python -m src.vlm.operating_point --eval outputs/eval/$v \
        --adapter outputs/train/$v/adapter --val-real outputs/eval/$v/val_real_scores.csv --out configs/operating_point_${v}b.json
done
cmp -s configs/operating_point_v7b.json $OP || { echo "operating_point.json 이 v7b 와 다름 -> 복사"; cp configs/operating_point_v7b.json $OP; }

step openfake python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --op $OP --tag v7 --no-aux \
    --out outputs/eval_external/v7_openfake
step latest python -m src.vlm.eval_external --meta data/external/openfake_latest/meta.csv --op $OP --tag v7 --no-aux \
    --out outputs/eval_external/v7_latest
step beauty python -m src.vlm.eval_beauty --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP \
    --examples 0 --out outputs/eval_beauty/v7
step filters python -m src.vlm.eval_filters --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP \
    --out outputs/eval_filters/v7
step video python -m src.vlm.eval_video --op $OP --out outputs/eval_video/v7
step df26 python -m src.vlm.eval_video --df26 data/external/df26 --op $OP --out outputs/eval_video/v7_df26
step demo bash scripts/demo_v7.sh

if [ ${#FAILED[@]} -eq 0 ]; then echo FINAL_V7_DONE; else echo "FINAL_V7_FAILED: ${FAILED[*]}"; exit 1; fi
