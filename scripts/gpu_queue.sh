#!/usr/bin/env bash
# (호스트에서 실행) GPU 작업을 하나씩 순서대로: 다운로드가 끝나기를 기다렸다가 다음 평가를 시작한다.
#   GPU 16GB 에 8B 모델 두 개를 동시에 올리면 OOM 위험 -> 직렬 실행
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
wait_for() { until grep -qE "^exit: " "outputs/logs/$1.log" 2>/dev/null; do sleep 20; done; }
run() {  # run <log> <cmd...>
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/$log.log" 2>&1
    echo "exit: $?" >> "outputs/logs/$log.log"
    echo "[queue] $log done: $(tail -1 outputs/logs/$log.log)"
}
wait_for eval_beauty
wait_for dl_external
run eval_external_core python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --tag v6 \
    --out outputs/eval_external/v6_openfake
run demo_v6 bash scripts/demo_v6.sh
wait_for dl_latest
run eval_external_latest python -m src.vlm.eval_external --meta data/external/openfake_latest/meta.csv --tag v6 \
    --out outputs/eval_external/v6_latest
wait_for dl_video_real
run eval_video python -m src.vlm.eval_video --out outputs/eval_video/v6
echo "[queue] all done"
