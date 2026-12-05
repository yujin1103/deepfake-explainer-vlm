"""HF 모델 스냅샷 다운로드 (HF_HOME=/hf_cache -> E:/Cv_project/hf_cache).

    python -m src.data.fetch_models Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct
"""
import sys

from huggingface_hub import snapshot_download

for repo in sys.argv[1:]:
    print(repo, "->", snapshot_download(repo), flush=True)
