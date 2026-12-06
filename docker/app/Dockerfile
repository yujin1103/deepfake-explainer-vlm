# 로컬 웹 데모용: 학습·평가 이미지에 gradio 만 얹는다 (기존 이미지는 그대로 두어 실행 중인 작업에 영향 없음)
FROM cv-deepfake-vlm:latest
RUN pip install --no-cache-dir "gradio>=5,<6"
# 1단계 서명 확인 (C2PA 콘텐츠 자격증명 읽기·검증, src/vlm/provenance.py). 학습·평가 이미지에는 넣지 않음
RUN pip install --no-cache-dir c2pa-python
