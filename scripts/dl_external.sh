#!/usr/bin/env bash
# 외부 테스트 데이터 다운로드 (네트워크만, GPU 작업과 병행 가능)
#   1) OpenFake core/test 샤드 1개: 처음 보는 최신 생성기 + 동영상 생성기 프레임 + 다른 출처 real (DOCCI·ImageNet)
#   2) OpenFake reddit/test 샤드 1개: 실제 SNS 에서 돈 이미지 (플랫폼 압축 그대로)
#   3) ShareVeo3 tar 1개 (~135 개 Veo 3 동영상, CC-BY-NC-4.0): 동영상 데모·프레임 단위 실험용
set -euo pipefail
export PYTHONUNBUFFERED=1
python -m src.data.download_openfake --revision v2.0 --max-per-model 400 \
    --files core/test-00000-of-00013.parquet reddit/test-00000-of-00005.parquet
python - <<'PY'
import pathlib
import tarfile
from huggingface_hub import hf_hub_download
p = hf_hub_download("WenhaoWang/ShareVeo3", "generated_videos_veo3_tar/veo3_videos_1.tar", repo_type="dataset")
out = pathlib.Path("data/external/shareveo3")
out.mkdir(parents=True, exist_ok=True)
with tarfile.open(p) as t:
    ms = [m for m in t.getmembers() if m.isfile() and not m.name.startswith("/") and ".." not in pathlib.PurePath(m.name).parts]
    try:
        t.extractall(out, members=ms, filter="data")
    except TypeError:                      # filter 인자가 없는 옛 Python
        t.extractall(out, members=ms)
print(f"shareveo3: {len(ms)} files -> {out}")
PY
echo DL_EXTERNAL_DONE
