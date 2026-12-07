# 뷰티앱 보정 조건 (v7, 운영 문턱 0.5/0.818)

## 실제 사진 (n=382)
- p_beauty  : AI   1.8% / 보류  6.0% / 실제  92.1%
- jpeg90    : AI   2.4% / 보류  2.1% / 실제  95.5%
- phoneedit : AI   3.4% / 보류 13.1% / 실제  83.5%
  - real | archive | crop (n=100): 뷰티 보정 AI   1.0% / 보류  8.0% / 실제  91.0%
  - real | cc12m_real | crop (n=100): 뷰티 보정 AI   2.0% / 보류  7.0% / 실제  91.0%
  - real | cc12m_real | full (n=100): 뷰티 보정 AI   2.0% / 보류  5.0% / 실제  93.0%
  - real | julien_test_real | crop (n=28): 뷰티 보정 AI   7.1% / 보류  3.6% / 실제  89.3%
  - real | julien_test_real | full (n=54): 뷰티 보정 AI   0.0% / 보류  3.7% / 실제  96.3%

## AI 사진 (n=2142)
- p_beauty  : AI  69.3% / 보류  9.3% / 실제  21.4%
- jpeg90    : AI  74.9% / 보류  8.5% / 실제  16.6%
- phoneedit : AI  67.3% / 보류 12.2% / 실제  20.4%

- AUC 뷰티 보정한 실제 vs AI(그대로 JPEG 90): 0.927
- AUC 뷰티 보정한 실제 vs 뷰티 보정한 AI: 0.908