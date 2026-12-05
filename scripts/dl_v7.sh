#!/usr/bin/env bash
# v7 학습 데이터: OpenFake core/train 샤드 4개 (생성기 다양화 + 새 실제 사진 출처 LAION·Pexels)
#   제외 (테스트 독립성): 우리 테스트 생성기 · 2026 최신 테스트(supplement) · OpenFake core/test 생성기 · 애니풍 · 동영상 프레임
set -euo pipefail
export PYTHONUNBUFFERED=1
python -m src.data.download_openfake --revision v2.0 --max-per-model 300 --skip-types video \
    --exclude 'imagen-?4' 'nano-?banana' 'gpt-image-1\.5' 'gpt-image-2' 'midjourney-?7' 'seedream' 'qwen-?image' \
              'hunyuanimage' '^flux\.2(-dev)?$' 'z-?image' \
              'grok-imagine' 'krea' 'ideogram-4' 'chatgpt' 'ernie' 'hidream-o1' 'flux\.2-klein-9b' \
              'illustrious' 'veo' 'wan' 'recraft' 'sora' 'lumina' 'frames' 'aurora' 'ideogram-2' 'halfmoon' \
              'anim' 'pony' 'ghibli' 'nova' 'noob' \
    --files core/train-00000-of-00032-00000.parquet core/train-00008-of-00032-00004.parquet \
            core/train-00016-of-00032-00008.parquet core/train-00024-of-00032-00012.parquet \
    --out data/external/openfake_train
echo DL_V7_DONE
