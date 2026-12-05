# ComfyUI (고품질 fake 생성용) - RTX 5080(sm_120) 이라 cu128 베이스 재사용
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# build-essential: comfy_kitchen 이 import 시 Triton 커널을 컴파일 -> runtime 이미지엔 gcc 가 없어
#   "RuntimeError: Failed to find C compiler" 로 서버가 죽는다
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG COMFY_REF=master
RUN git clone https://github.com/comfyanonymous/ComfyUI /opt/ComfyUI \
    && cd /opt/ComfyUI && git checkout ${COMFY_REF} \
    && git rev-parse HEAD > /opt/ComfyUI/COMMIT && cat /opt/ComfyUI/COMMIT

# requirements 의 torch/torchvision/torchaudio 는 빼고 설치 (베이스 cu128 torch 보호)
RUN cd /opt/ComfyUI \
    && grep -viE '^(torch|torchvision|torchaudio)([<>=~! ]|$)' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt huggingface_hub \
    && python -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__; print('torch', torch.__version__)"

WORKDIR /opt/ComfyUI
EXPOSE 8188
CMD ["python", "main.py", "--listen", "0.0.0.0", "--port", "8188", \
     "--extra-model-paths-config", "/config/extra_model_paths.yaml"]
