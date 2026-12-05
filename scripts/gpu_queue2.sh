#!/usr/bin/env bash
# (호스트에서 실행) gpu_queue.sh 가 끝난 뒤 이어서: OpenFake 재평가 -> 필터 조건 -> 데모 재렌더 -> v7 뷰 만들기(데이터 준비만)
#   v7 학습은 사용자가 시작하라고 할 때 따로 실행 (여기서는 안 함)
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
run() {
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/$log.log" 2>&1
    echo "exit: $?" >> "outputs/logs/$log.log"
    echo "[queue2] $log done: $(tail -1 outputs/logs/$log.log)"
}
until grep -q "all done" outputs/logs/gpu_queue.log 2>/dev/null; do sleep 30; done
until grep -qE "^exit: " outputs/logs/demo_user.log 2>/dev/null; do sleep 10; done
run eval_external_core python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --tag v6 \
    --out outputs/eval_external/v6_openfake
run eval_filters python -m src.vlm.eval_filters --out outputs/eval_filters/v6
run demo_v6 bash scripts/demo_v6.sh
until grep -qE "^exit: " outputs/logs/dl_v7.log 2>/dev/null; do sleep 30; done
run build_pool_v7 python -m src.vlm.build_pool --include-v3 --include-v6 --include-v7 --skip-prefix aligned_vae \
    --out data/manifests/pool_v7.csv
echo "[queue2] all done (v7 학습은 대기)"
