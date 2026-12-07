# 뷰티앱 보정 조건 (v8, 운영 문턱 0.5/0.679)

## 실제 사진 (n=382)
- p_beauty  : AI   3.4% / 보류  6.3% / 실제  90.3%
- jpeg90    : AI   4.5% / 보류  1.6% / 실제  94.0%
- phoneedit : AI   3.7% / 보류 10.2% / 실제  86.1%
  - real | archive | crop (n=100): 뷰티 보정 AI   6.0% / 보류  9.0% / 실제  85.0%
  - real | cc12m_real | crop (n=100): 뷰티 보정 AI   2.0% / 보류 10.0% / 실제  88.0%
  - real | cc12m_real | full (n=100): 뷰티 보정 AI   2.0% / 보류  3.0% / 실제  95.0%
  - real | julien_test_real | crop (n=28): 뷰티 보정 AI   7.1% / 보류  7.1% / 실제  85.7%
  - real | julien_test_real | full (n=54): 뷰티 보정 AI   1.9% / 보류  0.0% / 실제  98.1%

## AI 사진 (n=2142)
- p_beauty  : AI  70.5% / 보류  5.4% / 실제  24.1%
- jpeg90    : AI  78.0% / 보류  3.7% / 실제  18.3%
- phoneedit : AI  66.1% / 보류  7.7% / 실제  26.2%

- AUC 뷰티 보정한 실제 vs AI(그대로 JPEG 90): 0.916
- AUC 뷰티 보정한 실제 vs 뷰티 보정한 AI: 0.884