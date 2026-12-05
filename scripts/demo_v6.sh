#!/usr/bin/env bash
# 데모 렌더 (v6): 운영 문턱 계산 -> test 에서 데모 이미지 고르기 -> 렌더 -> 평가 점수 재현 확인
#   운영 문턱: val real 98% 분위수 (test 미사용). 데모 이미지는 전부 test split (어느 버전에서도 학습에 없음)
#   main 묶음은 기능별 대표 예시(맞힌 것 위주 + 실패 1장), random 묶음은 seed 0 무작위 (성능 그대로)
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m src.vlm.operating_point --eval outputs/eval/v6 --adapter outputs/train/v6/adapter --out configs/operating_point.json
# 발표 영상에는 성인 인물만: 아동으로 보이는 합성 이미지는 main 묶음에서 제외 (실존 인물은 아니지만 H2 성인 필터와 같은 원칙).
#   random 묶음에는 적용하지 않음 (무작위성 유지). 첫 렌더(2026-12-05)를 눈으로 보고 정한 목록
# --prefer: Treasure 프롬프트(웹 캡션)에는 실명이 섞여 있어 정치인·운동선수·배우를 닮은 합성 이미지가 뽑힘 (#61)
#   -> '학습 전 모델도 속은 AI 사진' 후보 55장을 눈으로 보고, 실존 유명인 닮음·실명 문구·아동이 없는 일반 인물만 고름
python -m src.vlm.pick_demo --eval outputs/eval/v6 --pool data/manifests/pool_v6.csv --out outputs/demo/picks.csv     --exclude treasure_Nano-Banana-Pro__04354_BLIP3o_Pretrain_Short_Caption_cls2__full               treasure_Z-Image-Turbo__03822_LAION_COCO_Aesthetic_cls3__full               treasure_Nano_Banana__01943_BLIP3o_Pretrain_Short_Caption_cls2__full     --prefer treasure_gpt-image-1.5__00154_LAION_COCO_Aesthetic_cls3__full              treasure_Imagen4__01956_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_Nano_Banana__00995_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_Midjourney_V7__03087_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_doubao-seedream-4.0__02977_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_FLUX.2__01863_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_Qwen-Image__03571_LAION_COCO_Aesthetic_cls3__full              treasure_HunyuanImage-3.0__03251_BLIP3o_Pretrain_Short_Caption_cls2__full              treasure_Z-Image-Turbo__10132_BLIP3o_Pretrain_Short_Caption_cls2__full              h1c_zimage__zimage_00037_00001___crop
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
import json as _j
op = _j.load(open("configs/operating_point.json", encoding="utf-8"))
v = lambda p: "AI" if p >= op["ai_from"] else ("실제" if p < op["real_below"] else "보류")
same = (r.p.map(v) == r.p_eval.map(v)).all()
print(f"[check] 평가 점수 재현: 최대 차이 {r['diff'].max():.4f}, 판정 일치 {same} "
      f"(평가는 4장 배치·demo 는 1장이라 bf16 패딩 차이로 0.02 안쪽 오차는 정상)")
PY
echo DEMO_DONE
