#!/usr/bin/env bash
# (호스트에서 실행) gpu_queue4 (DF26 v6·v7) 가 끝난 뒤: v7 외부·조건 재평가 (scripts/phase_i2.sh)
#   GPU 16GB 에 8B 모델 두 개(각 약 9.4GB)는 같이 못 올라가므로, 앞 큐 프로세스와 평가 컨테이너가 모두 끝날 때까지 기다린다.
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
busy() { ps -ef | grep -q "[g]pu_queue4.sh" || [ -n "$(docker ps -q --filter name=cv_project-cv-run)" ]; }
while busy; do sleep 60; done
echo "[queue5] $(date +%H:%M) phase_i2 시작"
docker compose run --rm -T cv bash scripts/phase_i2.sh > outputs/logs/phase_i2.log 2>&1
echo "exit: $?" >> outputs/logs/phase_i2.log
echo "[queue5] $(date +%H:%M) phase_i2 done: $(tail -1 outputs/logs/phase_i2.log)"
echo "[queue5] $(date +%H:%M) all done"
