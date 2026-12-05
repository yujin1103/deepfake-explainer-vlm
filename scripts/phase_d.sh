#!/usr/bin/env bash
# phase D — v1 의 '프롬프트 내용 암기' 가설 검증 + v2 (real 캡션 프롬프트 fake 추가) 학습·평가
#   1) klein 으로 real 웹 사진(CC12M) 캡션 프롬프트 fake 생성 (학습 생성기 그대로, 내용만 real 분포)
#   2) 진단: v1(main8b)이 이 fake 를 잡는가?  못 잡으면(<50%) '내용 암기' 가설 지지 -> v2 진행, 잡으면 중단
#   3) Z-Image 로 캡션 fake 테스트셋 (미학습 생성기 + real 과 같은 내용 분포 = 일반화의 정직한 측정)
#   4) v2 학습 -> 평가 -> 그림
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m src.gen.generate_h1 --model klein --n 1800 --tag h1c --prompt-source cc12m
python -m src.gen.comfy_free
python -m src.vlm.build_pool --refresh h1c_klein
python -m src.vlm.evaluate --adapter outputs/train/main8b/adapter --tag diag_v1_caption --conditions jpeg90 \
    --sets-regex "klein-4B \(캡션\)|^real" --no-legacy --no-explain --n-per-set 300

python - <<'EOF'
import sys
import pandas as pd
s = pd.read_csv("outputs/eval/diag_v1_caption/summary_sets.csv")
s = s[(s.model == "vlm") & s.set.str.contains("캡션")]
r = float((s.fake_rate * s.n).sum() / s.n.sum())
print(s[["set", "n", "fake_rate", "mean_p"]].to_string(index=False))
print(f"[gate] v1 이 real 캡션 프롬프트 klein fake 를 AI 로 판정한 비율 = {r:.3f}")
sys.exit(0 if r < 0.5 else 3)
EOF

python -m src.gen.generate_h1 --model zimage --n 150 --tag h1c --prompt-source cc12m --caption-offset 5000
python -m src.gen.comfy_free
python -m src.vlm.build_pool --refresh h1c_zimage
python -m src.vlm.evaluate --adapter outputs/train/main8b/adapter --tag diag_v1_caption_zimage --conditions jpeg90 \
    --sets-regex "Z-Image \(캡션\)|^real" --no-legacy --no-explain --n-per-set 300
python -m src.vlm.evaluate --zero-shot --tag zeroshot8b_caption --conditions jpeg90 \
    --sets-regex "캡션" --no-legacy --no-explain --n-per-set 150

python -m src.vlm.train_qlora --tag v2 --quota-set v2
python -m src.vlm.evaluate --adapter outputs/train/v2/adapter --tag v2
python -m src.vlm.report --ft outputs/eval/v2 --zs outputs/eval/zeroshot8b --out outputs/report_v2
echo PHASE_D_DONE
