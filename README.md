# Deepfake Explainer VLM

> 컴퓨터비전 및 시각지능 기말 프로젝트 · 제출 2026-12-09

"이 사진은 AI 생성인가?"에 **판정 + 근거(부위·위치) + 설명**으로 답하는 VLM 을 QLoRA 로 학습한다.
근거가 없으면 지어내지 않고, 애매하면 **판단 보류**한다. 설계 상세: [docs/design_vlm.md](docs/design_vlm.md)

## 연구 질문
1. 예전 탐지기(ViT)는 실제로 무엇을 보고 판정했나? → [docs/results_vit_repro.md](docs/results_vit_repro.md) (답: 좁은 real 분포 암기 + 해상도 지름길)
2. 오픈 생성기로 학습한 탐지기가 **상용·최신 생성기**(GPT-image-1.5, Imagen4, Nano Banana Pro, Midjourney v7 …)에도 통하나?
3. SNS(인스타·메신저·캡처) 세탁 후에도 구분되나?
4. VLM 의 설명은 근거에 기반하나, 지어낸 것인가?

## 사용 모델 / 데이터 / 코드 (링크)
| 구분 | 이름 | 링크 |
|---|---|---|
| Foundation VLM | Qwen3-VL-8B-Instruct (QLoRA 학습) | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| Teacher / 필터 | Qwen3-VL-4B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct |
| 생성 (H1/H2) | FLUX.2-klein-4B, Z-Image (ComfyUI 패키징) | https://huggingface.co/Comfy-Org/flux2-klein-4B , https://huggingface.co/Comfy-Org/z_image |
| 부분 편집 (v8) | FLUX.1 Kontext [dev] (학습용 부분 편집) · Qwen-Image-Edit-2509 + Lightning 4단계 LoRA (시험 문제 전용, 학습 X) | https://huggingface.co/Comfy-Org/flux1-kontext-dev_ComfyUI , https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI , https://huggingface.co/lightx2v/Qwen-Image-Lightning |
| 생성 엔진 | ComfyUI | https://github.com/comfyanonymous/ComfyUI |
| 얼굴 검출 | facenet-pytorch MTCNN | https://github.com/timesler/facenet-pytorch |
| LoRA | PEFT / bitsandbytes | https://github.com/huggingface/peft , https://github.com/bitsandbytes-foundation/bitsandbytes |
| 상용 생성기 테스트 | Treasure (ICML 2026, CC-BY-NC-4.0) | https://huggingface.co/datasets/ThreeLiu/Treasure |
| real 웹 사진 | CC12M 2MP 실사 (URL 목록 → 인물만 수집) | https://huggingface.co/datasets/opendiffusionai/cc12m-2mp-realistic |
| 공개 평가셋 | midjourney-dalle-sd-nanobananapro (MIT) | https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset |
| 기존 탐지기 | ViT-B/16 + SRM + FFT (이전 프로젝트에서 만든 것을 재사용, 2026-03) | torchvision vit_b_16 |
| 자체 생성 데이터 (재사용) | 이전 프로젝트에서 생성한 이미지 (SDXL 3종, FLUX.2-klein-4B, Z-Image, 2026-03) | 직접 생성 |
| 외부 테스트 (이미지) | OpenFake v2 / v2.1 (최신 생성기·레딧 실사용·2026-11 추가분, CC-BY-NC-4.0) | https://huggingface.co/datasets/ComplexDataLab/OpenFake |
| 외부 테스트 (AI 동영상) | ShareVeo3 (Veo 3, CC-BY-NC-4.0) | https://huggingface.co/datasets/WenhaoWang/ShareVeo3 |
| 외부 테스트 (실제 동영상) | Ivy-Fake 동영상 테스트 (Kinetics-400 · MSR-VTT, Apache-2.0) | https://huggingface.co/datasets/AI-Safeguard/Ivy-Fake |
| 외부 테스트 (딥페이크 동영상) | DF26 (2026, 720p 인물 발화 영상. 평가 전용·재배포 금지라 집계만 공개) | https://huggingface.co/datasets/DF26/DF26 |
| v7 학습 추가 | OpenFake core/train v2.0 (생성기 다양화 + 실제 사진 LAION·Pexels. 테스트에 쓰는 생성기는 제외) | https://huggingface.co/datasets/ComplexDataLab/OpenFake |

## 최종 모델
<!-- FINAL_MODEL -->
- **v8** (`outputs/train/v8/adapter`, LoRA 가중치는 데이터셋 링크에 포함).
- 판정 규칙 `configs/operating_point.json`: P(AI) 0.5 미만 실제 / 0.5~0.679 판단 보류 / 0.679 이상 AI. ai_from = val 실제 사진 451장 × 조건 jpeg90·phoneedit·beauty 점수의 98% 분위수 (출처 묶음 OpenFake 실제·julien·아카이브·웹 사진 × 조건마다 같은 가중, test 미사용).
- 테스트 3,652장 (처음 보는 상용 6종·오픈 4종 포함) JPEG 90: AUC 0.942, AI 탐지 79.5% / 실제 오판 3.5%.
  보정앱 편집 실제 사진 오판 3.7% (보류 10.2%), 뷰티앱식 보정 3.4% (보류 6.3%).
<!-- /FINAL_MODEL -->
- v6 → v7: v6 데이터 + OpenFake 학습 데이터 (테스트 생성기 제외) + 어려운 예제 우선. 판정 문턱은 두 모델 모두 같은 규칙으로 다시 정함 (v6 0.755 / v7 0.818, [#68](docs/troubleshooting.md)).
- v7 → v8: 부분 편집 800장 보강 (FLUX.2-klein 400 + FLUX.1 Kontext 400, 학습 분할 원본만). 첫 학습은 정답 설명 버그로 다시 함 ([#71](docs/troubleshooting.md)).
  같은 규칙으로 정한 문턱 0.679.
- 부분 편집 (각자 문턱, AI 판정 %): 기존 테스트 34.5 → 57.9, Kontext 시험 28.7 → 43.3, **처음 보는 편집 모델 Qwen-Image-Edit 31.3 → 58.0**
  (실제 사진 오판을 v7 과 같게 맞춰도 31.3 → 46.7). 편집 위치 설명 IoU 0.35 → 0.54.
- 외부 평가 (v6 → v7 → v8, 각자 문턱, AI 판정 %): OpenFake 2025 생성기 59.9 → 73.3 → 76.4, 레딧에 올라온 AI 이미지 42.5 → 67.8 → 72.4, 2026 Civitai 80.1 → 85.5 → 87.2.
  DF26 동영상 AUC 0.727 → 0.761 → 0.776 (Kling 3.0 20 → 70 → 90%).
  레딧에 올라온 실제 사진 (#74 고친 뒤): v8 AI 오판 장면 2/68 · 얼굴 3/65 (v6·v7 도 0~2장).
- 판정 근거 분석 (v8): 세부를 지워도(흐림·축소) AUC 는 그대로이고, 흐린 실제 사진은 AI 로 보는 비율이 오른다 ('매끈함' 단서).
  부분 편집에서는 판정을 가장 크게 바꾸는 칸이 실제 편집 영역인 경우가 51% (무작위 17%) → 모델이 바뀐 곳을 보고 판단한다.
- 한계: v8 은 실제 사진 오판이 v7 의 두 배 남짓이고 (JPEG 90 출처 평균 2.6 → 5.2%), 오판을 같게 맞추면 사진풍 전체 생성 탐지가 1~6%p (FLUX.2-klein-9B 13%p) 낮다.
  가장 사진 같은 Ideogram 4 는 20%. 정확도를 가장 크게 올린 것은 학습 생성기 다양화(v6·v7)라, 다음 단계도 데이터다.
  v7 어댑터·문턱(`configs/operating_point_v7b.json`)도 함께 제공. 상세: [docs/results_vlm.md](docs/results_vlm.md) 10·11·13절.
- 데모: 눈으로 확인한 렌더만 [`outputs/demo_vetted/`](outputs/demo_vetted/) 에 공개 (v8, 32장).

## 파이프라인
```
[R]  src/eval/vit_failure_repro.py   기존 ViT 실패 재현 (암기·해상도 지름길)
[D]  src/data/preprocess_faces.py    동일 절차 얼굴 정규화 (확대 금지)
     src/data/download_treasure.py   상용/최신 생성기 (화풍 라벨로 실사만, 429 백오프)
     src/data/crawl_cc12m.py         real 웹 인물 사진 (WD14 태그 필터)
     src/data/sns.py                 SNS 세탁 시뮬레이션 + 실제 왕복 파일 분석(JPEG 품질 추정)
[G]  src/gen/generate_h1.py          H1 고품질 일상 사진 (ComfyUI API; klein=학습, Z-Image=테스트)
     src/gen/generate_h2.py          H2 부분 편집 (마스크 → 정답 bbox, 마스크 밖 원본 픽셀)
     src/vlm/filter_adults.py        H2 원본에서 미성년자 제외
[V]  src/vlm/build_pool.py           뷰 통일(crop 384 / full 768) + 출처별 분할
     src/vlm/teacher_checklist.py    teacher 결함 체크리스트 + 항목 신뢰도(환각률) 검증
     src/vlm/sft_data.py             정답 JSON 타깃, 증강, 토큰화(판정 토큰 가중)
     src/vlm/train_qlora.py          Qwen3-VL QLoRA
     src/vlm/evaluate.py             3모델 × 6조건 평가, 보류, 설명 품질
     src/vlm/explain.py              데모 (발표 영상용, bbox 렌더)
     src/vlm/report.py               결과 그림/표 (발표용, 실제 인물 편집본은 블러)
     src/vlm/report_compare.py       QLoRA 버전 비교 (v1 -> v2 -> v3, 같은 테스트 이미지)
[v2] src/gen/generate_h1.py --prompt-source cc12m   real 웹 사진 캡션 프롬프트 fake (내용 지름길 제거)
[v3] src/gen/vae_recon.py            VAE 정렬 쌍 (real 뷰 -> VAE 인코딩·디코딩, 내용 같고 디코더 흔적만 다름)
     src/data/download_treasure.py --skip-first / --inspect-styles   학습용 다른 오픈 생성기
[O]  src/vlm/operating_point.py      최종 판정 규칙 (val 실제 사진 98% 분위수, 테스트 미사용) -> configs/operating_point.json
     src/vlm/score_val_real.py       문턱용 val 실제 사진: 출처 묶음별로 고르게 × 그대로·보정앱·뷰티 보정 (--val-real, #68)
     src/vlm/compare_ops.py          두 모델을 각자의 문턱으로 나란히 비교 (저장된 점수만 다시 집계, GPU 불필요)
     src/vlm/pick_demo.py            데모용 테스트 이미지 고르기 (기능별 대표 예시 + seed 고정 무작위)
     src/vlm/explain.py              데모: 이미지·동영상 -> 판정·근거 bbox·설명 그림 (학습 뷰와 같은 전처리)
[X]  src/data/download_openfake.py   외부 테스트 OpenFake (원본 바이트 그대로)
     src/vlm/eval_external.py        외부·최신 생성기 평가 (생성기 계열 표시, '진짜 같은 AI 사진' 부분집합)
     src/vlm/eval_beauty.py          뷰티앱 보정 조건 (턱 깎기·눈 키우기·피부 보정·화이트닝, src/data/sns.py op_beauty)
     src/vlm/eval_video.py           동영상: 프레임 8장 -> 학습 뷰 -> P(AI) 평균 (--df26: DF26 딥페이크 동영상)
     src/vlm/eval_filters.py         인스타그램식 필터 7종 (필터만 씌운 실제 사진을 AI 로 오판하나)
[v7] src/vlm/score_hardness.py       어려운 예제 점수 (학습 전 모델 P(AI)) -> train_qlora.py --quota-set v7 --hardness
[v8] src/gen/generate_h2.py --model kontext|qwen   부분 편집 보강 (Kontext, 학습 분할 원본만) / 시험 문제 (Qwen-Image-Edit, 테스트 원본만)
     src/gen/bake_lora.py            fp8 확산 모델에 LoRA 를 미리 합침 (확률적 반올림, #73)
     src/vlm/eval_h2_extra.py        다른 편집 모델로 만든 부분 편집 시험 + 편집 위치(IoU)
     src/vlm/eval_video_native.py    동영상을 그대로 넣기 (프레임 16장 + 시간 정보) vs 프레임 평균
     src/vlm/cue_analysis.py         판정 근거 분석 (흐림·조각 섞기·가리기 지도 vs 실제 편집 영역)
     src/vlm/provenance.py           1단계 서명(C2PA)·AI 표시 확인 (웹 데모에서 VLM 판정 앞)
[App] src/vlm/app.py                 로컬 웹 데모 (이미지·동영상 끌어다 놓기 -> 판정·P(AI)·근거·설명, docker/app/Dockerfile)
scripts/phase_*.sh                   단계 실행 묶음 (a: 성인 필터 / b_*: smoke·teacher / c: v1 학습·평가 / d: v2 / e: v3 / f: v4 / g: v5 / h: v6 / i: v7 / j: v8)
scripts/dl_kontext.sh, phase_j_gen.sh, gpu_queue6.sh, retrain_v8.sh   v8 부분 편집 생성 -> 학습·평가·외부 재평가 (#71 뒤 재학습)
scripts/dl_qwen_edit.sh, gpu_queue7.sh, rerun_q78.sh, reddit_real.sh   Qwen 편집 시험·동영상 그대로·근거 분석 / 레딧 실제 사진 (#74)
scripts/demo_v6.sh, demo_v7.sh, demo_v8.sh, eval_beauty.sh   데모 렌더 / 뷰티앱 조건 평가
scripts/dl_external.sh, dl_latest.sh, dl_video_real.sh, gpu_queue.sh   외부 데이터 다운로드 -> GPU 평가 순서대로
scripts/dl_v7.sh, dl_df26.sh, gpu_queue3.sh, gpu_queue4.sh   v7 학습 데이터·DF26 다운로드 -> 남은 평가 -> v7 -> DF26 평가
scripts/phase_i2.sh, gpu_queue5.sh, final_v7.sh   v7 외부 재평가 (#66) / 최종 문턱으로 요약 다시 만들기 + 데모 렌더
```

## 실행 환경
```powershell
cd E:\Cv_project
copy .env.example .env        # HF_TOKEN
docker compose build
docker compose up -d comfyui   # 생성 서버 (Forge 모델 재사용, --disable-metadata --disable-mmap)
docker compose run --rm cv bash
docker compose up app          # 웹 데모 -> http://127.0.0.1:7860 (GPU 약 9GB: 학습·평가와 동시에 띄우지 않는다)
```
결과: [docs/results_vlm.md](docs/results_vlm.md) · 문제/해결 기록: [docs/troubleshooting.md](docs/troubleshooting.md) · 부분 편집 데이터 만들기: [docs/PARTIAL_EDIT_GUIDE.md](docs/PARTIAL_EDIT_GUIDE.md) ·
**코드 안내서 (처음 읽을 때): [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)**
