#!/usr/bin/env bash
# (호스트에서 실행) gpu_queue7 -> gpu_queue8 만 다시 돌림
#   12/7: Qwen-Image-Edit 를 불러오다 ComfyUI 가 메모리 부족으로 죽어(exit 137 OOMKilled) Qwen 시험이 건너뛰어졌음 (WSL2 메모리 31.9GB)
#   -> .wslconfig memory=48GB + Qwen 전용 --reserve-vram 5 (docker/comfyui/compose.qwen.yml) 로 고친 뒤 다시: 이미 끝난 동영상 결과는 건너뛰고 Qwen 생성 -> h2q 평가 -> 단서 분석 -> 데모 설명
#   세션과 분리해서 띄우기:
#     powershell Start-Process "C:\Program Files\Git\bin\bash.exe" -WindowStyle Hidden -ArgumentList '-l -c "cd /e/Cv_project && bash scripts/rerun_q78.sh >> outputs/logs/retrain_v8.log 2>&1"'
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
L=outputs/logs
echo "[rerun_q78] $(date '+%m-%d %H:%M') 시작 (pid $$)"
bash scripts/gpu_queue7.sh > "$L/gpu_queue7.log" 2>&1
echo "[rerun_q78] $(date '+%m-%d %H:%M') queue7 끝: $(tail -1 "$L/gpu_queue7.log")"
bash scripts/gpu_queue8.sh > "$L/gpu_queue8.log" 2>&1
echo "[rerun_q78] $(date '+%m-%d %H:%M') queue8 끝: $(tail -1 "$L/gpu_queue8.log")"
echo "[rerun_q78] $(date '+%m-%d %H:%M') all done"
