#!/usr/bin/env bash
# (호스트에서 실행) #71 고친 뒤 v8 재학습: phase_j (풀·학습·평가·문턱·외부) -> gpu_queue7 -> gpu_queue8
#   버그판 v8 결과는 *_bug 로 옮겨 둠 (outputs/train/v8 이 남아 있으면 last/state.pt 로 '이어하기'가 되므로 반드시 옮긴 뒤 실행)
#   gpu_queue7 은 phase_j.log 의 'exit:' 줄과 configs/operating_point_v8b.json 존재로 v8 단계 진행 여부를 정함
#   세션과 분리해서 띄우기:
#     powershell Start-Process "C:\Program Files\Git\bin\bash.exe" -WindowStyle Hidden -ArgumentList '-l -c "cd /e/Cv_project && bash scripts/retrain_v8.sh >> outputs/logs/retrain_v8.log 2>&1"'
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
L=outputs/logs
echo "[retrain_v8] $(date '+%m-%d %H:%M') 시작 (pid $$)"
if [ -e outputs/train/v8 ] || [ -e configs/operating_point_v8b.json ]; then
    echo "[retrain_v8] 버그판 v8 결과가 남아 있음 (이어하기·옛 문턱 위험) -> 멈춤"; exit 1
fi
docker compose run --rm -T cv bash scripts/phase_j.sh > "$L/phase_j.log" 2>&1
rc=$?
echo "exit: $rc" >> "$L/phase_j.log"
echo "[retrain_v8] $(date '+%m-%d %H:%M') phase_j 끝: exit $rc / $(grep -E 'PHASE_J_(DONE|PARTIAL|FAILED)' "$L/phase_j.log" | tail -1)"
bash scripts/gpu_queue7.sh > "$L/gpu_queue7.log" 2>&1
echo "[retrain_v8] $(date '+%m-%d %H:%M') queue7 끝: $(tail -1 "$L/gpu_queue7.log")"
bash scripts/gpu_queue8.sh > "$L/gpu_queue8.log" 2>&1
echo "[retrain_v8] $(date '+%m-%d %H:%M') queue8 끝: $(tail -1 "$L/gpu_queue8.log")"
echo "[retrain_v8] $(date '+%m-%d %H:%M') all done"
