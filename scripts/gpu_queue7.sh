#!/usr/bin/env bash
# (호스트에서 실행) v8 학습·평가(phase_j) 뒤에 이어서: 동영상 그대로 넣기 -> Qwen-Image-Edit 부분 편집 시험 -> 단서 분석
#   v7 · v8 둘 다 (최종 모델은 v7 vs v8 비교를 보고 정함). v8 문턱 파일이 없으면(학습 실패) v8 단계는 건너뜀
#   GPU 작업은 하나씩만 (ComfyUI 는 생성 때만 켬, 127.0.0.1 전용 #52, --reserve-vram 1.5 로 화면 여유)
#   각 단계는 실패해도 다음으로 (로그: outputs/logs/q7_*.log)
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
M=data/generated
run() {
    local log=$1; shift
    docker compose run --rm -T cv "$@" > "outputs/logs/q7_$log.log" 2>&1
    local rc=$?
    echo "exit: $rc" >> "outputs/logs/q7_$log.log"
    echo "[queue7] $(date +%H:%M) $log: exit $rc"
    return $rc
}
has_v8() { [ -f configs/operating_point_v8b.json ]; }

until grep -q '^exit:' outputs/logs/phase_j.log 2>/dev/null; do sleep 60; done
echo "[queue7] $(date +%H:%M) phase_j 끝: $(tail -1 outputs/logs/phase_j.log) / $(grep -E 'PHASE_J_(DONE|PARTIAL|FAILED)' outputs/logs/phase_j.log | tail -1)"

# 1) 동영상 그대로 넣기 (프레임 16장 + 시간 정보, 사진으로만 학습한 같은 어댑터) vs 프레임 평균
for v in v8 v7; do
    [ "$v" = v8 ] && ! has_v8 && { echo "[queue7] v8 문턱 없음 -> v8 동영상 건너뜀"; continue; }
    op=configs/operating_point_${v}b.json
    # 다시 돌릴 때(12/7 Qwen OOM 뒤) 이미 끝난 결과(summary.md)는 건너뜀
    [ -f "outputs/eval_video_native/$v/summary.md" ] || \
    run "native_$v" python -m src.vlm.eval_video_native --op "$op" --frame-clips "outputs/eval_video/$v/clips.csv" \
        --out "outputs/eval_video_native/$v"
    [ -f "outputs/eval_video_native/${v}_df26/summary.md" ] || \
    run "native_${v}_df26" python -m src.vlm.eval_video_native --df26 data/external/df26 --op "$op" \
        --frame-clips "outputs/eval_video/${v}_df26/clips.csv" --out "outputs/eval_video_native/${v}_df26"
done

# 2) Qwen-Image-Edit-2509 부분 편집 시험 문제 (테스트 분할 원본만, 학습에 절대 안 넣음): 2장 시험 생성 -> 150장
#   Qwen-Image-Edit(fp8 20GB)는 기본 설정(--disable-mmap, 모델을 RAM 에 통째로)에서 텍스트 인코더 8GB 와 합쳐 RAM ~32GB 가 필요
#   -> WSL2 메모리가 기본값(호스트 RAM 의 절반 = 31.9GB)이면 적재 중 OOM. %USERPROFILE%\.wslconfig 의 memory=48GB 로 해결 (12/7)
#   (mmap 으로 읽게 바꿔 보았으나 E: 바인드 마운트에서 장당 13분 + 두 번째 장에서 CUDA 오류로 ComfyUI 종료 -> --disable-mmap 유지)
#   장당 9~12분 걸린 원인 = RAM 에 둔 가중치의 LoRA 를 ComfyUI 가 매 단계 다시 합침 -> LoRA 를 미리 합친 모델 사용 (src/gen/bake_lora.py)
#   + 계산용 VRAM 여유 5GB 안전 장치 (docker/comfyui/compose.qwen.yml)
docker compose -f docker-compose.yml -f docker/comfyui/compose.qwen.yml up -d comfyui
until curl -s http://127.0.0.1:8188/ > /dev/null; do sleep 10; done
if run qwen_smoke python -m src.gen.generate_h2 --tag h2q_smoke --model qwen --only-split test --n 2 --seed 99 \
        --exclude-meta $M/h2/meta.jsonl $M/h2k_test/meta.jsonl \
   && [ "$(wc -l < $M/h2q_smoke/meta.jsonl)" -ge 2 ]; then
    run qwen_gen python -m src.gen.generate_h2 --tag h2q_test --model qwen --only-split test --n 150 --seed 11 \
        --exclude-meta $M/h2/meta.jsonl $M/h2k_test/meta.jsonl
else
    echo "[queue7] Qwen 시험 생성 실패 -> 150장 생성 건너뜀 (outputs/logs/q7_qwen_smoke.log)"
fi
run comfy_free python -m src.gen.comfy_free
docker compose stop comfyui

if [ -s $M/h2q_test/meta.jsonl ]; then
    for v in v8 v7 v6; do
        [ "$v" = v8 ] && ! has_v8 && continue
        run "h2q_$v" python -m src.vlm.eval_h2_extra --bs 8 --gen-bs 8 --meta $M/h2q_test/meta.jsonl \
            --op "configs/operating_point_${v}b.json" --pred "outputs/eval/$v/predictions.csv" \
            --out "outputs/eval_h2_extra/${v}_qwen"
    done
fi

# 3) 단서 분석: 세부 지우기 / 조각 섞기 / 가리기 지도 (부분 편집 세트 3종의 실제 편집 영역과 비교)
for v in v8 v7; do
    [ "$v" = v8 ] && ! has_v8 && continue
    pool=data/manifests/pool_$v.csv
    run "cue_$v" python -m src.vlm.cue_analysis --op "configs/operating_point_${v}b.json" \
        --pred "outputs/eval/$v/predictions.csv" --pool "$pool" --out "outputs/cue/$v"
done
echo "[queue7] $(date +%H:%M) all done"
