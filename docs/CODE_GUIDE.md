# 코드 안내서 (처음 읽는 사람용)

> 이 문서 하나로 "무엇이 어디에 있고, 어떤 순서로 돌고, 어디부터 읽으면 되는지"를 알 수 있게 정리했다.
> 결과 수치는 [results_vlm.md](results_vlm.md), 설계 이유는 [design_vlm.md](design_vlm.md), 문제·해결은 [troubleshooting.md](troubleshooting.md).
> 부분 편집(H2) 데이터를 어떻게 만드는지(어느 부위를 어떤 지시문으로 바꾸는지)는 [PARTIAL_EDIT_GUIDE.md](PARTIAL_EDIT_GUIDE.md).

## 1. 한눈에 보기

```
[데이터 모으기]          [데이터 만들기 (ComfyUI)]         [뷰 통일]            [라벨]                [학습]            [평가·데모]
 실제 사진 3출처   ──┐    H1 일상 사진 (템플릿 프롬프트)  ──┐                    teacher 체크리스트      Qwen3-VL-8B       evaluate.py (7조건)
 Treasure 상용·오픈 ─┼──▶ 캡션 fake (실제 웹 사진 캡션)  ─┼─▶ build_pool.py ──▶ (환각률 검증) ──▶   QLoRA        ──▶ operating_point.py (문턱)
 julien 공개셋     ──┘    H2 부분 편집 (마스크 = bbox)   ──┘    얼굴 384/장면 768   sft_data.py 정답 JSON  train_qlora.py      explain.py (데모)
                                                                                                                       eval_external/beauty/video
```

- 모든 코드는 Docker 컨테이너 `cv` 안에서 돈다 (`docker compose run --rm cv ...`). 생성은 `comfyui` 컨테이너에 HTTP 로 요청한다.
- 실행 묶음은 `scripts/*.sh`, 실제 로직은 `src/**.py`.
- 최종 모델: `outputs/train/v8/adapter` (LoRA 가중치) + 판정 규칙 `configs/operating_point.json` (0.5 미만 실제 / 0.5~0.679 보류 / 0.679 이상 AI, `operating_point_v8b.json` 과 같음).
  이전 최종 v7 은 `operating_point_v7b.json` (0.818). v6 의 예전 규칙은 `operating_point_v6.json` (0.68), 같은 새 규칙으로 정한 v6 는 `operating_point_v6b.json` (0.755),
  예전 규칙의 v7 은 `operating_point_v7.json` (0.5, #68), 버그판 v8 은 `operating_point_v8_bug.json` (0.731, #71).

## 2. 폴더 구조

```
Cv_project/
├─ README.md                 프로젝트 요약, 사용 모델·데이터 링크
├─ docker-compose.yml        cv(학습·평가) / comfyui(생성) 두 서비스. comfyui 포트는 127.0.0.1 에만 (#52)
├─ docker/                   Dockerfile 2개 + requirements.txt (PyTorch 2.7.1 + CUDA 12.8, RTX 5080 용)
├─ configs/
│  ├─ comfy/extra_model_paths.yaml   ComfyUI 가 찾을 모델 경로
│  └─ operating_point.json           최종 판정 규칙 (v8: 0.5 미만 실제 / 0.5~0.679 보류 / 0.679 이상 AI) + 버전별 operating_point_v*.json
├─ src/
│  ├─ data/                  데이터 수집·전처리
│  │  ├─ download_treasure.py     상용·오픈 생성기 이미지 (Treasure, 게이트 데이터셋)
│  │  ├─ crawl_cc12m.py           실제 웹 인물 사진 (CC12M URL 목록 → 인물 태그만)
│  │  ├─ download_heldout.py      julienlucas 공개셋
│  │  ├─ download_openfake.py     외부 테스트: OpenFake (원본 바이트 그대로)
│  │  ├─ preprocess_faces.py      실제·가짜를 같은 절차로 얼굴 크롭
│  │  ├─ sns.py                   ★ SNS 세탁·보정앱·뷰티앱 시뮬레이션 (학습 증강 + 평가 조건)
│  │  ├─ audit_dataset.py         클래스 간 해상도·포맷 차이 감사
│  │  └─ common.py                공통 유틸 (분할 해시, 그룹별 표본)
│  ├─ gen/                   데이터 생성 (ComfyUI API)
│  │  ├─ prompts.py               ★ H1 템플릿 프롬프트 + 캡션 프롬프트 + 부정 프롬프트
│  │  ├─ generate_h1.py           ★ 전체 생성 (FLUX.2-klein = 학습 / Z-Image = 테스트)
│  │  ├─ generate_h2.py           ★ 부분 편집 (눈·입·머리·배경 마스크 → 정답 bbox)
│  │  ├─ vae_recon.py             VAE 정렬 쌍 (v3 실험, v4 에서 뺌)
│  │  ├─ viz_h2.py / comfy_free.py   확인용 그리드 / ComfyUI VRAM 반환
│  ├─ vlm/                   모델·학습·평가
│  │  ├─ qwen.py                  Qwen3-VL 로딩(4-bit, 비전 bf16) · 추론 · 다음 토큰 확률
│  │  ├─ build_pool.py            ★ 학습·테스트 풀 + 뷰 이미지 생성 (지름길 통제 규칙)
│  │  ├─ filter_adults.py         H2 원본에서 미성년자로 보이는 사진 제외
│  │  ├─ teacher_checklist.py     teacher(4B) 결함 체크리스트 + 환각률 검증 + 유도 질문 실험
│  │  ├─ sft_data.py              ★ 프롬프트 · 정답 JSON · 증강 · 판정 토큰 가중
│  │  ├─ train_qlora.py           ★ QLoRA 학습 (버전별 데이터 비율 QUOTA_SETS)
│  │  ├─ evaluate.py              ★ 3모델 × 7조건 평가, P(AI) 점수, 설명 품질
│  │  ├─ operating_point.py       ★ val 로 판정 문턱 정하기 (테스트 미사용)
│  │  ├─ explain.py               ★ 데모 (이미지·동영상 → 판정·근거·설명 그림)
│  │  ├─ pick_demo.py             데모용 테스트 이미지 고르기 (대표 예시 + 무작위)
│  │  ├─ eval_beauty.py           뷰티앱 보정 조건 추가 평가
│  │  ├─ eval_filters.py          인스타그램식 필터 7종 조건 (필터만 씌운 실제 사진 오판 확인)
│  │  ├─ eval_external.py         외부·최신 생성기 평가 (OpenFake)
│  │  ├─ eval_video.py            동영상 평가 (프레임 단위, --df26: DF26 딥페이크 동영상)
│  │  ├─ eval_video_native.py     동영상을 '그대로' 넣어 판정 (프레임 16장 + 시간 정보) vs 프레임 평균
│  │  ├─ eval_h2_extra.py         v8: 다른 편집 모델(Kontext·Qwen-Image-Edit)로 만든 부분 편집 테스트 + 위치(IoU)
│  │  ├─ cue_analysis.py          무엇을 보고 판정하나: 세부 지우기 · 조각 섞기 · 가리기 지도 (편집 마스크와 비교)
│  │  ├─ provenance.py            1단계 서명·표시 확인 (C2PA 전자서명 · IPTC 출처 표시), 웹 데모 앞단
│  │  ├─ score_hardness.py        v7: 어려운 예제 점수 (학습 전 모델 P(AI)) → 학습 표본 선별
│  │  ├─ score_val_real.py        문턱용 val 실제 사진 점수 (출처 묶음별 × 그대로·보정앱·뷰티, #68)
│  │  ├─ compare_ops.py           두 모델을 각자의 문턱으로 비교 (저장된 점수만, GPU 불필요)
│  │  ├─ app.py                   로컬 웹 데모 (끌어다 놓기 → 판정·근거·설명, 127.0.0.1:7860)
│  │  └─ report.py / report_compare.py   결과 그림·표 (발표용)
│  ├─ eval/vit_failure_repro.py   예전 ViT 탐지기의 실패 재현 (출발점)
│  └─ legacy/vit_detector.py      예전 ViT+SRM+FFT 탐지기 (비교 기준)
├─ scripts/                  단계별 실행 묶음 (아래 3절 순서)
├─ docs/                     설계 · 결과 · 문제 해결 기록 · 이 안내서
└─ outputs/                  (zip 에는 결과 그림·표·요약만) report_*/, eval*/*/summary, demo/
```

`data/`(이미지), `hf_cache/`(모델), `comfy/models/`, `.env`(HF 토큰)는 코드 zip 에 넣지 않는다. 데이터는 데이터셋 링크 참고.

## 3. 실행 순서와 산출물

| 단계 | 실행 | 하는 일 | 산출물 |
|---|---|---|---|
| R | `python -m src.eval.vit_failure_repro` | 예전 ViT 의 실패 원인 분리 (암기·해상도) | `docs/results_vit_repro.md` |
| D1 | `scripts/download_all.sh`, `download_rest.sh` | 모델·Treasure·julien 다운로드 | `hf_cache/`, `data/commercial/` |
| D2 | `python -m src.data.crawl_cc12m` | 실제 웹 인물 사진 수집 | `data/real_web/` |
| G1 | `python -m src.gen.generate_h1 --model klein` / `--model zimage` | 일상 인물 사진 생성 (같은 프롬프트·seed) | `data/generated/h1/<model>/` + `meta.jsonl` |
| G2 | `scripts/phase_a.sh` → `python -m src.gen.generate_h2` | 성인 필터 → 부분 편집 | `data/generated/h2/` + 정답 bbox |
| V | `python -m src.vlm.build_pool` | 얼굴 384 / 장면 768 뷰, 출처별 분할 | `data/views/`, `data/manifests/pool*.csv` |
| T | `scripts/phase_b*.sh` | teacher 라벨링, 유도 질문 실험, 항목 신뢰도 | `data/manifests/teacher*.json*`, `docs/results_teacher.md` |
| 학습·평가 v1~v8 | `scripts/phase_c.sh` … `phase_j.sh` | 버전별 학습 → 평가 → 그림 | `outputs/train/vN/`, `outputs/eval/vN/`, `outputs/report_*` |
| 문턱 | `python -m src.vlm.score_val_real --adapter outputs/train/v8/adapter --out outputs/eval/v8/val_real_scores.csv` → `python -m src.vlm.operating_point --eval outputs/eval/v8 --adapter outputs/train/v8/adapter --val-real outputs/eval/v8/val_real_scores.csv --out configs/operating_point_v8b.json` | val 실제 사진(출처 묶음별로 고르게 × 그대로·보정앱·뷰티 보정)의 98% 분위수 → 판정 규칙 (#68) | `configs/operating_point.json` |
| 데모 | `scripts/demo_v8.sh` (v7: `demo_v7.sh`, v6: `demo_v6.sh`) → `python scripts/demo_sheet.py` (모음 그림) | 테스트 이미지 골라 렌더 + 평가 점수 재현 확인 → 사람이 실존 인물 닮음을 눈으로 확인 | `outputs/demo/*.jpg` (v7: `outputs/demo_v7/`, v6: `outputs/demo_v6/`), 확인된 것만 `outputs/demo_vetted/` (GitHub) |
| 최종 요약 | v8: `phase_j.sh` 가 문턱(v8b)을 먼저 정하고 그 문턱으로 외부·조건·동영상 평가 · v7: `scripts/final_v7.sh` (문턱을 나중에 바꿔 요약을 다시 만듦) | 최종 문턱 기준 요약 | `outputs/eval_*/v8*/summary.md` |
| 두 모델 비교 | `python -m src.vlm.compare_ops --a v7=configs/operating_point_v7b.json --b v8=configs/operating_point_v8b.json --out outputs/eval/compare_v7b_v8b.md` | 저장된 점수로 각자 문턱에서 다시 집계 (GPU 불필요) | `outputs/eval/compare_v7b_v8b.md` (v6 vs v7: `compare_v6b_v7b.md`) |
| 추가 평가 | `scripts/eval_beauty.sh`, `dl_external.sh`·`dl_latest.sh`·`dl_video_real.sh` → `gpu_queue.sh` | 뷰티앱 · OpenFake · 2026 생성기 · 동영상 | `outputs/eval_beauty/`, `outputs/eval_external/`, `outputs/eval_video/` |
| 필터 평가 | `python -m src.vlm.eval_filters --out outputs/eval_filters/v6` | 인스타그램식 필터 7종을 실제 사진에 걸어 오판 확인 | `outputs/eval_filters/` |
| v7 | `scripts/dl_v7.sh` → `build_pool --include-v7` → `scripts/phase_i.sh` | OpenFake 학습 데이터 + 어려운 예제 우선 → 학습 → 평가 → v7 문턱 → 외부 재평가 | `outputs/train/v7/`, `outputs/eval/v7/`, `configs/operating_point_v7.json` |
| DF26 동영상 | `scripts/dl_df26.sh` → `gpu_queue4.sh` (`eval_video --df26`) | 2026 딥페이크 동영상 (평가 전용, 집계만 공개) | `outputs/eval_video/v6_df26/`, `v7_df26/` |
| v8 | `scripts/dl_kontext.sh` → `gpu_queue6.sh` (`phase_j_gen.sh` → `phase_j.sh`), #71 뒤 재학습은 `scripts/retrain_v8.sh` | 부분 편집 보강 (klein 400 + FLUX.1 Kontext 400, 학습 분할 원본만) → 학습 → 평가 → v8 문턱 → Kontext 부분 편집 테스트 150 (v6·v7·v8) → 외부 재평가 → v7 과 비교 | `outputs/train/v8/`, `outputs/eval/v8/`, `outputs/eval_h2_extra/`, `outputs/eval/compare_v7b_v8b.md` |
| 추가 실험 | `scripts/dl_qwen_edit.sh` → `python -m src.gen.bake_lora …` (LoRA 미리 합치기, #73) → `gpu_queue7.sh` (`rerun_q78.sh`), `scripts/reddit_real.sh` | 동영상 그대로 넣기 (`eval_video_native`) · Qwen-Image-Edit 부분 편집 시험 150 (테스트 전용, ComfyUI 는 `docker/comfyui/compose.qwen.yml` 덧씌움) · 단서 분석 (`cue_analysis`) · 레딧 실제 사진 (#74) | `outputs/eval_video_native/`, `outputs/eval_h2_extra/*_qwen/`, `outputs/cue/`, `outputs/eval_external/*_reddit/` |
| 서명 확인 | `python -m src.vlm.provenance --scan data/external/openfake/core/fake/*` | AI 원본 파일에 남은 C2PA 서명·IPTC 표시 집계 (웹 데모 1단계와 같은 함수) | `outputs/provenance/summary.md` |
| 웹 데모 | `docker compose up app` | 브라우저(http://127.0.0.1:7860)에 이미지·동영상을 끌어다 놓으면 판정·근거·설명 | 화면 (발표 영상 녹화용) |

버전별로 무엇을 바꿨는지는 각 `scripts/phase_*.sh` 맨 위 주석과 `docs/design_vlm.md` 8절 표에 있다.

## 4. 어디부터 읽으면 되나 (핵심 10곳)

1. **생성 프롬프트** — `src/gen/prompts.py:15` 부터 항목 목록, `make_prompt()` 가 템플릿을 채운다. 캡션 프롬프트는 `caption_prompt()` (`"A real photograph. " + 캡션`), 미성년·실명 캡션 제외 정규식은 `_MINOR`, `_NAME`.
2. **ComfyUI 워크플로** — `src/gen/generate_h1.py:28` `MODELS` (klein 4 step·CFG 1 / Z-Image 30 step·CFG 4), `wf_klein()`·`wf_zimage()` 가 ComfyUI 노드 그래프(JSON)를 만든다.
3. **부분 편집** — `src/gen/generate_h2.py:35` `REGIONS` (편집 지시문 16종), `region_mask()` 가 랜드마크로 마스크, `workflow()` 가 마스크 안만 재생성하고 밖은 원본으로 합성, `norm_bbox()` 가 정답 bbox.
4. **지름길 통제** — `src/vlm/build_pool.py:48` `full_view()` (세로/정사각 버킷, 확대 금지), `process_source()` (얼굴 검출 → 384/768 뷰).
5. **SNS 세탁·보정** — `src/data/sns.py`: `apply_view()` (학습·평가 세탁), `op_phoneedit()` (보정앱), `op_beauty()` (뷰티앱: 턱·눈·피부·톤).
6. **근거 라벨** — `src/vlm/teacher_checklist.py:27` `CATS` 체크리스트, `stats()` 가 실제 사진 환각률로 쓸 항목을 고른다.
7. **정답 JSON·증강** — `src/vlm/sft_data.py:31` `PROMPT`, `build_target()` (판정·유형·근거·처리 흔적·설명), `augment()` (JPEG + 35% SNS), `encode_train()` 의 판정 토큰 가중.
8. **학습** — `src/vlm/train_qlora.py:34` `LORA_TARGET` (LLM q/k/v/o/gate/up/down + 비전 블록 + merger), `:151` LoRA 설정, `forward_loss()` 가중 손실.
9. **점수와 평가** — `src/vlm/evaluate.py:78` `score_pfake()` (판정 토큰 확률 P(AI)), `condition_image()` (7조건), `abstain_band()`.
10. **데모** — `src/vlm/explain.py:51` `make_view()` (임의 사진·동영상 프레임 → 학습 뷰 모양), `to_view()`, `render_image()`/`render_video()`.

## 5. 발표 슬라이드 ↔ 코드·결과

| 슬라이드 | 코드 | 결과 파일 |
|---|---|---|
| 예전 탐지기의 실패 | `src/eval/vit_failure_repro.py` | `docs/results_vit_repro.md` |
| 데이터셋 구축 · 생성 프롬프트 | `src/gen/*`, `src/vlm/build_pool.py` | `data/generated/*/meta.jsonl` |
| 설명 라벨 | `src/vlm/teacher_checklist.py`, `sft_data.py` | `docs/results_teacher.md`, `outputs/report_v6/fig_teacher.png` |
| 모델과 학습 | `src/vlm/qwen.py`, `train_qlora.py` | `outputs/train/v8/args.json`, `log.jsonl` |
| v1 → v8 | `scripts/phase_c~j.sh`, `report_compare.py` | `outputs/report_compare/`, `outputs/report_compare_v7/`, `outputs/report_compare_v8/` |
| 최종 결과 · 보정앱 · 진짜 같은 AI 사진 | `evaluate.py`, `eval_beauty.py`, `compare_ops.py` | `outputs/eval/v8/`, `outputs/eval_beauty/`, `outputs/eval/compare_v7b_v8b.md`, `docs/results_vlm.md` 9절(v7)·10절(v8) |
| 부분 편집 시험 (처음 보는 편집 모델) | `generate_h2.py --model qwen`, `bake_lora.py`, `eval_h2_extra.py` | `outputs/eval_h2_extra/*_qwen/`, `*_kontext/`, `docs/results_vlm.md` 10.4절 |
| 외부·최신·동영상 | `eval_external.py`, `eval_video.py`, `eval_video_native.py`, `eval_filters.py` | `outputs/eval_external/`, `outputs/eval_video/`, `outputs/eval_video_native/`, `outputs/eval_filters/`, `docs/results_vlm.md` 11절 |
| 판정 근거 분석 | `cue_analysis.py` | `outputs/cue/`, `docs/results_vlm.md` 10.6절 |
| 데모 | `explain.py`, `pick_demo.py`, `scripts/demo_sheet.py` | `outputs/demo/` (공개본 `outputs/demo_vetted/`) |

## 6. 다시 돌려 보기

```powershell
cd E:\Cv_project
copy .env.example .env            # HF_TOKEN= 에 본인 토큰 (Treasure 는 접근 신청 필요)
docker compose build
docker compose up -d comfyui      # 생성할 때만
docker compose run --rm cv bash   # 이후 3절 명령
# 데모만: (데이터셋의 어댑터를 outputs/train/v8/adapter 에 두고)
docker compose run --rm cv python -m src.vlm.explain --images 내사진.jpg 영상.mp4 --render outputs/demo_my
# 웹 데모: 브라우저에서 http://127.0.0.1:7860 (GPU 약 9GB → 학습·평가와 동시에 띄우지 않는다)
docker compose up app
```
