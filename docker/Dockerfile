# Deepfake Explainer VLM - 작업 환경
# RTX 5080 (Blackwell, sm_120) -> CUDA 12.8 이상 빌드 필수 (cu121 이하는 "no kernel image" 에러)
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HOME=/hf_cache \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 git fonts-nanum \
    && rm -rf /var/lib/apt/lists/*

# torch 는 베이스 이미지 것을 그대로 쓴다 (재설치되면 cu128 빌드가 깨질 수 있음)
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# facenet-pytorch(MTCNN) 는 torch<2.3 을 핀으로 걸어서 그냥 설치하면 torch 를 다운그레이드한다.
# --no-deps 로 설치해 베이스 torch 를 보호한다.
RUN pip install --no-deps facenet-pytorch==2.6.0

# 설치 후 torch 가 그대로인지 빌드 시점에 검증
RUN python -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

WORKDIR /workspace
CMD ["/bin/bash"]
