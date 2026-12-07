# 결과 표 (자동 생성: src/vlm/report.py)

## 1. 세트별 AI 판정률 (%, JPEG 90) — fake 세트는 높을수록, real 세트는 낮을수록 좋음

| 세트                  |   기존 ViT |   Qwen3-VL zero-shot |   Qwen3-VL QLoRA (본 연구) |
|:----------------------|-----------:|---------------------:|---------------------------:|
| H1 Z-Image            |     48.000 |                0.500 |                     77.800 |
| 이전 프로젝트 Z-Image |     55.000 |                6.000 |                     99.500 |
| 캡션 Z-Image          |     20.000 |              nan     |                     43.800 |
| 캡션 klein            |     13.900 |              nan     |                    100.000 |
| 상용 생성기           |     24.100 |               32.200 |                     74.600 |
| 최신 오픈 생성기      |     22.400 |               72.000 |                     93.500 |
| julien 혼합           |     19.800 |               63.500 |                     78.800 |
| H2 부분 편집          |      0.000 |                9.000 |                     63.400 |
| 아카이브 real         |      0.000 |                1.000 |                      4.000 |
| 웹 사진 real          |     12.800 |                4.000 |                      4.200 |
| julien real           |     37.800 |               18.300 |                     12.200 |

## 2. 세탁 조건별 (그룹 평균 %)

| 모델                     | 조건           |   탐지율 |   오판율 |
|:-------------------------|:---------------|---------:|---------:|
| 기존 ViT                 | 원본 PNG       |   22.300 |   15.000 |
| 기존 ViT                 | JPEG 90        |   25.400 |   16.900 |
| 기존 ViT                 | 인스타풍       |   24.100 |   15.500 |
| 기존 ViT                 | 메신저풍       |   21.600 |   13.400 |
| 기존 ViT                 | 화면 캡처      |   26.800 |   17.400 |
| 기존 ViT                 | 캡처 후 메신저 |   21.900 |   15.800 |
| 기존 ViT                 | 보정앱 편집    |   25.100 |   17.200 |
| Qwen3-VL zero-shot       | JPEG 90        |   30.500 |    7.800 |
| Qwen3-VL zero-shot       | 인스타풍       |   27.500 |    4.800 |
| Qwen3-VL zero-shot       | 캡처 후 메신저 |   21.900 |    4.500 |
| Qwen3-VL zero-shot       | 보정앱 편집    |   47.700 |   37.700 |
| Qwen3-VL QLoRA (본 연구) | 원본 PNG       |   74.900 |    3.800 |
| Qwen3-VL QLoRA (본 연구) | JPEG 90        |   78.900 |    6.800 |
| Qwen3-VL QLoRA (본 연구) | 인스타풍       |   82.200 |    6.600 |
| Qwen3-VL QLoRA (본 연구) | 메신저풍       |   77.700 |    5.100 |
| Qwen3-VL QLoRA (본 연구) | 화면 캡처      |   81.200 |    9.000 |
| Qwen3-VL QLoRA (본 연구) | 캡처 후 메신저 |   77.000 |    5.900 |
| Qwen3-VL QLoRA (본 연구) | 보정앱 편집    |   71.600 |   13.500 |

## 3. 생성기별 AUC (JPEG 90)

| view   | generator                               |   Qwen3-VL QLoRA (본 연구) |   Qwen3-VL zero-shot |   기존 ViT |
|:-------|:----------------------------------------|---------------------------:|---------------------:|-----------:|
| crop   | FLUX.2                                  |                      0.987 |                0.972 |      0.522 |
| crop   | FLUX.2-klein 부분편집                   |                      0.881 |                0.428 |      0.423 |
| crop   | FLUX.2-klein-4B (캡션)                  |                      0.996 |              nan     |      0.477 |
| crop   | HunyuanImage-3.0                        |                      0.999 |                0.961 |      0.448 |
| crop   | Imagen4                                 |                      0.991 |                0.859 |      0.586 |
| crop   | Midjourney V7                           |                      0.953 |                0.732 |      0.538 |
| crop   | Nano Banana                             |                      0.995 |                0.864 |      0.493 |
| crop   | Nano-Banana-Pro                         |                      0.742 |                0.474 |      0.684 |
| crop   | Qwen-Image                              |                      0.999 |                0.980 |      0.691 |
| crop   | Z-Image                                 |                      0.998 |                0.313 |      0.610 |
| crop   | Z-Image (H1)                            |                      0.960 |                0.206 |      0.455 |
| crop   | Z-Image (캡션)                          |                      0.723 |              nan     |      0.502 |
| crop   | Z-Image-Turbo                           |                      0.855 |                0.591 |      0.443 |
| crop   | doubao-seedream-4.0                     |                      0.709 |                0.534 |      0.733 |
| crop   | gpt-image-1.5                           |                      0.949 |                0.810 |      0.598 |
| crop   | julien 혼합(MJ·DALL-E·SD·NanoBananaPro) |                      0.915 |                0.885 |      0.611 |
| full   | FLUX.2                                  |                      0.993 |                0.871 |      0.507 |
| full   | FLUX.2-klein-4B (캡션)                  |                      0.997 |              nan     |      0.386 |
| full   | HunyuanImage-3.0                        |                      1.000 |                0.971 |      0.456 |
| full   | Imagen4                                 |                      0.997 |                0.866 |      0.541 |
| full   | Midjourney V7                           |                      0.884 |                0.590 |      0.531 |
| full   | Nano Banana                             |                      0.989 |                0.817 |      0.505 |
| full   | Nano-Banana-Pro                         |                      0.920 |                0.447 |      0.607 |
| full   | Qwen-Image                              |                      1.000 |                0.986 |      0.634 |
| full   | Z-Image                                 |                      0.998 |                0.350 |      0.953 |
| full   | Z-Image (H1)                            |                      0.947 |                0.152 |      0.888 |
| full   | Z-Image (캡션)                          |                      0.786 |              nan     |      0.447 |
| full   | Z-Image-Turbo                           |                      0.918 |                0.596 |      0.556 |
| full   | doubao-seedream-4.0                     |                      0.915 |                0.571 |      0.593 |
| full   | gpt-image-1.5                           |                      0.987 |                0.642 |      0.566 |
| full   | julien 혼합(MJ·DALL-E·SD·NanoBananaPro) |                      0.939 |                0.857 |      0.581 |

## 4. 판단 보류 (test, JPEG 90)

```json
{
 "legacy": {
  "acc_all": 0.39759036144578314
 },
 "zeroshot": {
  "acc_all": 0.483160621761658
 },
 "qlora": {
  "band": [
   0.5,
   0.5
  ],
  "coverage": 0.994249726177437,
  "selective_acc": 0.8537592949600661,
  "acc_all": 0.854052573932092
 }
}
```

## 5. 설명 품질

| 모델                     |   json_ok |   real_evidence_hallucination |   real_false_accusation_with_evidence |   h2_partial_type |   h2_region_ok |   h2_iou_mean |   h2_iou@0.5 |   full_synth_type |
|:-------------------------|----------:|------------------------------:|--------------------------------------:|------------------:|---------------:|--------------:|-------------:|------------------:|
| Qwen3-VL zero-shot       |     0.919 |                         0.000 |                                 0.000 |             0.053 |          0.039 |         0.020 |        0.000 |             0.417 |
| Qwen3-VL QLoRA (본 연구) |     1.000 |                         0.013 |                                 0.013 |             0.621 |          0.607 |         0.541 |        0.607 |             0.750 |

## 6. 전체 AUC

```json
{
 "qlora": {
  "val_auc": 0.9772375000000001,
  "auc_crop_jpeg90_vlm": 0.9276107273466071,
  "auc_crop_jpeg90_legacy": 0.5420967086550182,
  "auc_full_jpeg90_vlm": 0.9589545297222463,
  "auc_full_jpeg90_legacy": 0.6145193389287879
 },
 "zeroshot": {
  "val_auc": 0.2742,
  "auc_crop_jpeg90_vlm": 0.6060109565100491,
  "auc_full_jpeg90_vlm": 0.6635872815282025
 }
}
```

## 7. teacher 항목 신뢰도

```json
{
 "n_fake": 2076,
 "n_real": 900,
 "parse_ok": 1.0,
 "categories": {
  "hands": {
   "fake_yes": 0.0,
   "real_yes": 0.0011,
   "likelihood_ratio": 0.0,
   "keep": false
  },
  "text": {
   "fake_yes": 0.0328,
   "real_yes": 0.0067,
   "likelihood_ratio": 4.91,
   "keep": true
  },
  "accessories": {
   "fake_yes": 0.0385,
   "real_yes": 0.08,
   "likelihood_ratio": 0.48,
   "keep": false
  },
  "eyes_teeth": {
   "fake_yes": 0.001,
   "real_yes": 0.0344,
   "likelihood_ratio": 0.03,
   "keep": false
  },
  "hair_edges": {
   "fake_yes": 0.0005,
   "real_yes": 0.0,
   "likelihood_ratio": 0.48,
   "keep": false
  },
  "background": {
   "fake_yes": 0.001,
   "real_yes": 0.0011,
   "likelihood_ratio": 0.87,
   "keep": false
  },
  "skin": {
   "fake_yes": 0.0178,
   "real_yes": 0.0189,
   "likelihood_ratio": 0.94,
   "keep": false
  },
  "lighting": {
   "fake_yes": 0.0,
   "real_yes": 0.0,
   "likelihood_ratio": 0.0,
   "keep": false
  }
 },
 "kept": [
  "text"
 ],
 "leading_n": 300,
 "leading_paired_n": 300,
 "leading_real_yes_any": 0.3433,
 "neutral_real_yes_any_same_imgs": 0.16,
 "neutral_real_yes_any": 0.1256,
 "leading_per_item": {
  "hands": {
   "neutral": 0.0,
   "leading": 0.0033
  },
  "text": {
   "neutral": 0.0033,
   "leading": 0.01
  },
  "accessories": {
   "neutral": 0.1067,
   "leading": 0.02
  },
  "eyes_teeth": {
   "neutral": 0.0467,
   "leading": 0.0433
  },
  "hair_edges": {
   "neutral": 0.0,
   "leading": 0.03
  },
  "background": {
   "neutral": 0.0033,
   "leading": 0.0
  },
  "skin": {
   "neutral": 0.0233,
   "leading": 0.3367
  },
  "lighting": {
   "neutral": 0.0,
   "leading": 0.0
  }
 }
}
```