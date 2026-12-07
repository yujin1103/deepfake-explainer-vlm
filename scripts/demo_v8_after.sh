#!/usr/bin/env bash
# (호스트에서 실행) 레딧 실제 사진 평가(scripts/reddit_real.sh)가 끝나면 최종 v8 데모 렌더 (GPU 작업은 하나씩)
#   렌더 결과 outputs/demo/ (v7 렌더는 outputs/demo_v7/ 로 옮김) -> 사용자가 실존 인물 닮음 확인 -> outputs/demo_vetted/
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
until grep -q 'all done' outputs/logs/reddit_real.log 2>/dev/null; do sleep 60; done
docker compose run --rm -T cv bash scripts/demo_v8.sh > outputs/logs/demo_v8.log 2>&1
echo "[demo_v8] $(date +%H:%M) exit $?"
