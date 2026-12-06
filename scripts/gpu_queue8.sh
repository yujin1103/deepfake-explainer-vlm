#!/usr/bin/env bash
# (호스트에서 실행) 서명 데모용: 사용자가 ChatGPT 로 만든 사진(OpenAI C2PA 서명)을 2단계 탐지기로도 판정해 둔다.
#   원본 셀카 5장 + 화면 캡처본 5장(서명 사라짐) + 콜라주 2장. 웹 데모 기본값과 같은 조건(JPEG 90)·같은 함수(explain.py)
#   queue7 이 끝난 뒤 실행 (GPU 작업은 하나씩)
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
D=outputs/provenance/demo_candidates
until grep -q 'all done' outputs/logs/gpu_queue7.log 2>/dev/null; do sleep 60; done
imgs=("$D"/창가*.png "$D"/capture/*.png "$D/일상 속 서른 장의 포토덤프-2.png" "$D/일상을 담은 감성 포토 콜라주-3.png")
for v in v8 v7; do
    op=configs/operating_point_${v}b.json
    [ -f "$op" ] || { echo "[queue8] $op 없음 -> $v 건너뜀"; continue; }
    docker compose run --rm -T cv python -m src.vlm.explain --op "$op" --cond jpeg90 --images "${imgs[@]}" \
        --render "outputs/demo_user/$v" > "outputs/logs/q8_demo_user_$v.log" 2>&1
    echo "[queue8] $(date +%H:%M) demo_user $v: exit $?"
done
echo "[queue8] $(date +%H:%M) all done"
