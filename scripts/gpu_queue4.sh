#!/usr/bin/env bash
# (호스트에서 실행) gpu_queue3 (v6 남은 평가 + v7 전체) 가 끝난 뒤: DF26 동영상 평가 (v6, v7 각각의 판정 문턱으로)
#   DF26 라이선스: 평가 전용·재배포 금지 -> 결과는 집계(summary.md)만 공개
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
run() {
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/$log.log" 2>&1
    echo "exit: $?" >> "outputs/logs/$log.log"
    echo "[queue4] $(date +%H:%M) $log done: $(tail -1 outputs/logs/$log.log)"
}
until grep -q "all done" outputs/logs/gpu_queue3.log 2>/dev/null; do sleep 60; done
until grep -qE "^exit: " outputs/logs/dl_df26.log 2>/dev/null; do sleep 60; done
run eval_df26_v6 python -m src.vlm.eval_video --df26 data/external/df26 --op configs/operating_point.json --out outputs/eval_video/v6_df26
[ -f configs/operating_point_v7.json ] && run eval_df26_v7 python -m src.vlm.eval_video --df26 data/external/df26 \
    --op configs/operating_point_v7.json --out outputs/eval_video/v7_df26
echo "[queue4] $(date +%H:%M) all done"
