#!/usr/bin/env bash
# DF26 (2026, https://huggingface.co/datasets/DF26/DF26): 실제 271 + AI 2,420 개의 720p 인물 발화 영상 (사람 정답률 52.6%).
#   게이트(자동 승인): HF 계정으로 페이지에서 라이선스 동의 후 받을 수 있음. 생성 모델 학습 금지 -> 평가 전용 (학습에 안 씀)
#   실제는 전부, AI 는 (장면, 생성기) 마다 25개 (seed 고정) -> 약 1,000개 클립
set -euo pipefail
export PYTHONUNBUFFERED=1
python - <<'PY'
import random
from collections import defaultdict
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
REPO = "DF26/DF26"
files = HfApi().list_repo_files(REPO, repo_type="dataset")
real = [f for f in files if f.startswith("real/") and f.endswith(".mp4")]
fake = defaultdict(list)
for f in files:
    if f.startswith("fake/") and f.endswith(".mp4"):
        fake["/".join(f.split("/")[:3])].append(f)
rng = random.Random(0)
pick = list(real)
for k in sorted(fake):
    v = sorted(fake[k]); rng.shuffle(v); pick += v[:25]
pick += [f for f in files if f.startswith("metadata/") or f in ("README.md", "LICENSE.md", "prompts.csv")]
out = Path("data/external/df26")
for i, f in enumerate(pick):
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=out)
    if i % 100 == 0:
        print(f"{i}/{len(pick)}", flush=True)
print(f"df26: real {len(real)}, fake {len(pick) - len(real)} (메타 포함)")
PY
echo DL_DF26_DONE
