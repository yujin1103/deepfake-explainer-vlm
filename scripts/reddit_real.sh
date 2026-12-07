#!/usr/bin/env bash
# (호스트에서 실행) #74 고친 뒤: 레딧 실제 사진(사진 서브레딧, SNS 압축 그대로 400장)을 처음으로 평가 -> 외부 실제 사진 오판
#   예전 결과는 캐시 이름 충돌로 실제 400장 대신 AI 뷰가 두 번 들어갔음 (AI 판정률 차이는 0.6%p 이하, n 만 두 배)
#   queue8 이 끝난 뒤 실행 (GPU 작업은 하나씩). 결과: outputs/eval_external/{v8,v7,v6}_reddit/
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
until grep -q 'all done' outputs/logs/gpu_queue8.log 2>/dev/null; do sleep 60; done
for v in v8 v7 v6; do
    docker compose run --rm -T cv python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --configs reddit \
        --op "configs/operating_point_${v}b.json" --tag "$v" --no-aux --out "outputs/eval_external/${v}_reddit" \
        > "outputs/logs/reddit_real_$v.log" 2>&1
    echo "[reddit_real] $(date +%H:%M) $v: exit $?"
done
echo "[reddit_real] $(date +%H:%M) all done"
