#!/usr/bin/env bash
# phase E — v3: v2 + ① 생성기 다양화(Treasure 의 다른 오픈 생성기 7종, 테스트 생성기와 안 겹침)
#                   ② VAE 정렬 쌍(학습 real 뷰를 SDXL/FLUX.2 VAE 로 왕복 -> 내용 같고 디코더 흔적만 다름)
#                   ③ 판단 보류 구간을 '처음 보는 생성기'(LongCat-Image) 섞어서 보정
# 전제: phase D(v2) 와 scripts/dl_v3.sh(다운로드) 완료. 테스트 세트는 v1·v2 와 같은 이미지.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m src.gen.vae_recon --n-crop 500 --n-full 500
python -m src.gen.comfy_free
python -m src.vlm.build_pool --include-v3 --refresh aligned_vae
python -m src.vlm.train_qlora --tag v3 --quota-set v3
python -m src.vlm.evaluate --adapter outputs/train/v3/adapter --tag v3 --calib-split calib
python -m src.vlm.report --ft outputs/eval/v3 --zs outputs/eval/zeroshot8b --out outputs/report_v3
python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare
echo PHASE_E_DONE
