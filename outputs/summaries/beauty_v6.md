# 뷰티앱 보정 조건 (v6, 운영 문턱 0.5/0.68)

## 실제 사진 (n=382)
- p_beauty  : AI   1.8% / 보류  4.5% / 실제  93.7%
- jpeg90    : AI   2.6% / 보류  0.3% / 실제  97.1%
- phoneedit : AI   4.2% / 보류 11.3% / 실제  84.6%
  - real | archive | crop (n=100): 뷰티 보정 AI   4.0% / 보류 11.0% / 실제  85.0%
  - real | cc12m_real | crop (n=100): 뷰티 보정 AI   3.0% / 보류  4.0% / 실제  93.0%
  - real | cc12m_real | full (n=100): 뷰티 보정 AI   0.0% / 보류  0.0% / 실제 100.0%
  - real | julien_test_real | crop (n=28): 뷰티 보정 AI   0.0% / 보류  7.1% / 실제  92.9%
  - real | julien_test_real | full (n=54): 뷰티 보정 AI   0.0% / 보류  0.0% / 실제 100.0%

## AI 사진 (n=2142)
- p_beauty  : AI  63.1% / 보류  6.6% / 실제  30.3%
- jpeg90    : AI  76.2% / 보류  4.7% / 실제  19.1%
- phoneedit : AI  66.4% / 보류  8.1% / 실제  25.4%

- AUC 뷰티 보정한 실제 vs AI(그대로 JPEG 90): 0.925
- AUC 뷰티 보정한 실제 vs 뷰티 보정한 AI: 0.878