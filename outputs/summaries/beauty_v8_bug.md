# 뷰티앱 보정 조건 (v8, 운영 문턱 0.5/0.731)

## 실제 사진 (n=382)
- p_beauty  : AI   2.4% / 보류  5.8% / 실제  91.9%
- jpeg90    : AI   3.7% / 보류  3.4% / 실제  92.9%
- phoneedit : AI   4.5% / 보류 13.1% / 실제  82.5%
  - real | archive | crop (n=100): 뷰티 보정 AI   2.0% / 보류  8.0% / 실제  90.0%
  - real | cc12m_real | crop (n=100): 뷰티 보정 AI   2.0% / 보류  7.0% / 실제  91.0%
  - real | cc12m_real | full (n=100): 뷰티 보정 AI   3.0% / 보류  3.0% / 실제  94.0%
  - real | julien_test_real | crop (n=28): 뷰티 보정 AI   3.6% / 보류  7.1% / 실제  89.3%
  - real | julien_test_real | full (n=54): 뷰티 보정 AI   1.9% / 보류  3.7% / 실제  94.4%

## AI 사진 (n=2142)
- p_beauty  : AI  67.7% / 보류  7.8% / 실제  24.5%
- jpeg90    : AI  77.3% / 보류  4.9% / 실제  17.8%
- phoneedit : AI  65.8% / 보류  9.6% / 실제  24.6%

- AUC 뷰티 보정한 실제 vs AI(그대로 JPEG 90): 0.923
- AUC 뷰티 보정한 실제 vs 뷰티 보정한 AI: 0.885