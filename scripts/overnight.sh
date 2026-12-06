#!/usr/bin/env bash
# (호스트에서 실행) 세션과 떨어져 도는 밤샘 이어 달리기:
#   phase_j(v8 학습·평가) 컨테이너가 끝나길 기다림 -> gpu_queue7(동영상·Qwen 편집·단서 분석) -> gpu_queue8(사용자 셀카 판정)
#   Claude Code 세션을 다시 시작하면 그 세션이 띄운 백그라운드 셸이 같이 꺼질 수 있어서 PowerShell Start-Process 로 따로 띄움.
#   컨테이너는 Docker 가 돌리므로 세션과 무관. 다만 원래 감시 셸이 꺼지면 phase_j.log 기록과 'exit:' 표시가 끊기므로
#   여기서 컨테이너 전체 로그 사본(phase_j_container.log)을 받고, 'exit:' 표시가 없으면 대신 남김 (queue7 이 이걸 기다림)
#   띄우기: powershell Start-Process "C:\Program Files\Git\bin\bash.exe" -WindowStyle Hidden -ArgumentList '-l -c "cd /e/Cv_project && bash scripts/overnight.sh >> outputs/logs/overnight.log 2>&1"'
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
L=outputs/logs
echo "[overnight] $(date '+%m-%d %H:%M') 시작 (pid $$)"
cid=$(docker ps --no-trunc --format '{{.ID}} {{.Command}}' | awk '/phase_j\.sh/ {print $1; exit}')
rc="?"
if [ -n "$cid" ]; then
    echo "[overnight] phase_j 컨테이너 ${cid:0:12} 기다림 (전체 로그 사본: $L/phase_j_container.log)"
    docker logs -f "$cid" > "$L/phase_j_container.log" 2>&1 &
    lp=$!
    rc=$(docker wait "$cid" 2>/dev/null) || rc="?"
    while docker ps -q --no-trunc | grep -q "$cid"; do sleep 10; done
    sleep 5; kill "$lp" 2>/dev/null
    echo "[overnight] $(date '+%m-%d %H:%M') phase_j 컨테이너 끝: exit $rc"
else
    echo "[overnight] 돌고 있는 phase_j 컨테이너 없음"
fi
sleep 30   # 원래 감시 셸이 살아 있으면 마지막 줄과 'exit:' 를 먼저 쓰게 둠
grep -q '^exit:' "$L/phase_j.log" 2>/dev/null || echo "exit: $rc (overnight.sh)" >> "$L/phase_j.log"
bash scripts/gpu_queue7.sh > "$L/gpu_queue7.log" 2>&1
echo "[overnight] $(date '+%m-%d %H:%M') queue7 끝: $(tail -1 "$L/gpu_queue7.log")"
bash scripts/gpu_queue8.sh > "$L/gpu_queue8.log" 2>&1
echo "[overnight] $(date '+%m-%d %H:%M') queue8 끝: $(tail -1 "$L/gpu_queue8.log")"
echo "[overnight] $(date '+%m-%d %H:%M') all done"
