#!/usr/bin/env bash
# 뷰티앱 보정 조건 (턱 깎기·눈 키우기·피부 보정·화이트닝, sns.op_beauty) — 재학습 없이 추가 평가
#   phoneedit 표본과 같은 이미지(세트당 100장)로 v6, 그리고 실제 사진만 zero-shot 비교
set -euo pipefail
export PYTHONUNBUFFERED=1
python -m src.vlm.eval_beauty --pred outputs/eval/v6/predictions.csv --pool data/manifests/pool_v6.csv --out outputs/eval_beauty/v6
python -m src.vlm.eval_beauty --pred outputs/eval/v6/predictions.csv --pool data/manifests/pool_v6.csv --zero-shot --real-only \
    --examples 0 --out outputs/eval_beauty/zeroshot8b
echo EVAL_BEAUTY_DONE
