#!/usr/bin/env bash
# 데모 렌더 (최종 v8, 판정 규칙 configs/operating_point.json = 0.5 미만 실제 / 0.5~0.679 보류 / 0.679 이상 AI)
#   데모 이미지는 전부 test split (어느 버전에서도 학습에 없음). v6 렌더는 outputs/demo_v6/, v7 렌더는 outputs/demo_v7/ 에 보관.
#   main 묶음은 기능별 대표 예시(맞힌 것 위주 + 실패 1장), random 묶음은 seed 0 무작위 (성능 그대로)
#   --exclude / --prefer 는 demo_v6.sh 와 같은 목록 (아동으로 보이는 합성 제외, 눈으로 확인한 일반 인물 우선, #61)
#   렌더 뒤 사용자가 실존 인물 닮음을 눈으로 확인한 그림만 outputs/demo_vetted/ 로 (GitHub)
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

grep -q '"outputs/train/v8/adapter"' configs/operating_point.json || { echo 'operating_point.json 이 v8 이 아님'; exit 1; }
[ -d outputs/demo_v7 ] || { [ -d outputs/demo ] && mv outputs/demo outputs/demo_v7; }   # v7 렌더 보관 (한 번만)
mkdir -p outputs/demo
python -m src.vlm.pick_demo --eval outputs/eval/v8 --pool data/manifests/pool_v8.csv --out outputs/demo/picks.csv \
    --exclude treasure_Nano-Banana-Pro__04354_BLIP3o_Pretrain_Short_Caption_cls2__full \
              treasure_Z-Image-Turbo__03822_LAION_COCO_Aesthetic_cls3__full \
              treasure_Nano_Banana__01943_BLIP3o_Pretrain_Short_Caption_cls2__full \
    --prefer treasure_gpt-image-1.5__00154_LAION_COCO_Aesthetic_cls3__full \
             treasure_Imagen4__01956_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_Nano_Banana__00995_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_Midjourney_V7__03087_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_doubao-seedream-4.0__02977_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_FLUX.2__01863_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_Qwen-Image__03571_LAION_COCO_Aesthetic_cls3__full \
             treasure_HunyuanImage-3.0__03251_BLIP3o_Pretrain_Short_Caption_cls2__full \
             treasure_Z-Image-Turbo__10132_BLIP3o_Pretrain_Short_Caption_cls2__full \
             h1c_zimage__zimage_00037_00001___crop
rm -f outputs/demo/results.jsonl outputs/demo/*.jpg
python -m src.vlm.explain --manifest outputs/demo/picks.csv --render outputs/demo

# explain.py 의 P(AI) 가 평가(predictions.csv)와 같은 이미지·같은 조건에서 같은지 확인
python - <<'PY'
import json
import pandas as pd
r = pd.DataFrame([json.loads(l) for l in open("outputs/demo/results.jsonl", encoding="utf-8")])
r["p_eval"] = r.meta_p_eval.astype(float)
r["diff"] = (r.p - r.p_eval).abs()
print(r[["name", "cond", "p_eval", "p", "diff", "verdict"]].to_string())
op = json.load(open("configs/operating_point.json", encoding="utf-8"))
v = lambda p: "AI" if p >= op["ai_from"] else ("실제" if p < op["real_below"] else "보류")
same = (r.p.map(v) == r.p_eval.map(v)).mean()
print(f"[check] 평가 점수 재현: 최대 차이 {r['diff'].max():.4f}, 판정 일치 {same:.0%} "
      f"(평가는 4장 배치·demo 는 1장이라 bf16 패딩 차이로 0.02 안쪽 오차는 정상, 문턱 근처면 판정이 갈릴 수 있음)")
PY
echo DEMO_DONE
