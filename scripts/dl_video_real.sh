#!/usr/bin/env bash
# 실제 동영상: Ivy-Fake 동영상 테스트 (Apache-2.0, https://huggingface.co/datasets/AI-Safeguard/Ivy-Fake)
#   실제 클립 1,250개 (Kinetics-400 val 644 + MSR-VTT 606) + 옛 생성기 AI 클립 1,250개 (Gen2·ModelScope·Lavie·Sora 등)
#   7z 분할 압축 (.001 + .002, 11.8GB) -> 둘 다 받아야 풀림
set -euo pipefail
export PYTHONUNBUFFERED=1
SNAP=$(python - <<'PY'
import os
from huggingface_hub import hf_hub_download
ps = [hf_hub_download("AI-Safeguard/Ivy-Fake", f, repo_type="dataset")
      for f in ["media/video/video_test.7z.001", "media/video/video_test.7z.002", "clean_data/test.jsonl"]]
print(os.path.dirname(ps[0]))
PY
)
echo "snapshot: $SNAP"
apt-get update -qq >/dev/null && apt-get install -y -qq p7zip-full >/dev/null
mkdir -p data/external/ivyfake
7z x -y "$SNAP/video_test.7z.001" -odata/external/ivyfake > data/external/ivyfake/7z.log
cp -L "$(dirname "$(dirname "$SNAP")")/clean_data/test.jsonl" data/external/ivyfake/test.jsonl
find data/external/ivyfake -type f \( -name "*.mp4" -o -name "*.avi" -o -name "*.webm" -o -name "*.mkv" -o -name "*.mov" \) \
    | sed 's|/[^/]*$||' | sort | uniq -c
echo DL_VIDEO_DONE
