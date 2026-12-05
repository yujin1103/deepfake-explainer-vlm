#!/usr/bin/env bash
# (호스트에서 실행) 재개 큐: v6 남은 평가 -> 데모 재렌더 -> (v7 준비 완료 표시가 생기면) v7 전체 (scripts/phase_i.sh)
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
run() {
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/$log.log" 2>&1
    echo "exit: $?" >> "outputs/logs/$log.log"
    echo "[queue3] $(date +%H:%M) $log done: $(tail -1 outputs/logs/$log.log)"
}
run eval_video python -m src.vlm.eval_video --out outputs/eval_video/v6
run eval_external_core python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --tag v6 \
    --out outputs/eval_external/v6_openfake
run eval_filters python -m src.vlm.eval_filters --out outputs/eval_filters/v6
run demo_v6 bash scripts/demo_v6.sh
until [ -f outputs/logs/v7_ready.flag ]; do sleep 30; done
run phase_i bash scripts/phase_i.sh
echo "[queue3] $(date +%H:%M) all done"
