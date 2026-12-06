#!/usr/bin/env bash
# (호스트에서 실행) v8: ComfyUI 켜기 -> 부분 편집 생성 (phase_j_gen) -> ComfyUI 끄기 (GPU 반환) -> 학습·평가 (phase_j)
#   전제: 성인 허용 목록 확장 (filter_adults --n 6000) 과 Kontext 몇 장 시험 생성을 먼저 눈으로 확인
#   ComfyUI 는 127.0.0.1 에만 열림 (#52)
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
run() {
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/$log.log" 2>&1
    local rc=$?
    echo "exit: $rc" >> "outputs/logs/$log.log"
    echo "[queue6] $(date +%H:%M) $log done: exit $rc"
    return $rc
}
docker compose up -d comfyui
until curl -s http://127.0.0.1:8188/ > /dev/null; do sleep 10; done  # -o /dev/null 은 MSYS_NO_PATHCONV=1 에서 E:/dev/null 파일로 감 (#69)
run phase_j_gen bash scripts/phase_j_gen.sh || { echo "[queue6] 생성 실패 -> 멈춤"; exit 1; }
docker compose stop comfyui
run phase_j bash scripts/phase_j.sh
echo "[queue6] $(date +%H:%M) all done"
