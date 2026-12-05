#!/usr/bin/env bash
# phase F — v4: v3 에서 VAE 정렬 쌍만 뺀 것 (#45).
#   v3 검증에서 VAE 쌍 fake 탐지 0% (P 중앙값 0.17 ≈ 아카이브 real 0.18): JPEG 증강·32px 토큰 설정에선 디코더 흔적이 안 남아
#   '같은 그림에 다른 정답'인 잡음이 됐고 real 점수를 끌어올려 보정앱 편집 real 오판 3% -> 20%.
#   나머지(Treasure 7종·캡션 klein·보류 보정 방식·테스트 이미지)는 v3 와 같음.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) VAE 쌍을 뺀 풀 (학습 끝 val·보류 보정용 val 에도 안 들어가게) + 테스트 표본이 v1~v3 와 같은지 확인
python - <<'EOF'
import sys
import pandas as pd
from src.data.common import sample_per_group
from src.vlm.evaluate import NEW_GROUPS, set_name, stable_key

def test_ids(path, n=200):
    pool = pd.read_csv(path, low_memory=False)
    t = pool[pool.split == "test"].copy()
    t["set"] = t.apply(set_name, axis=1)
    is_new = t.group.isin(NEW_GROUPS)
    new = t[is_new].assign(_h=t[is_new].id.map(stable_key)).sort_values("_h")
    s = pd.concat([sample_per_group(t[~is_new], "set", n), new.groupby("set", sort=False).head(n)])
    return list(s.id)

p = pd.read_csv("data/manifests/pool.csv", low_memory=False)
q = p[p.source != "aligned_vae"]
q.to_csv("data/manifests/pool_v4.csv", index=False, encoding="utf-8-sig")
print(f"pool_v4: {len(p)} -> {len(q)} rows (aligned_vae {len(p) - len(q)} 제외)")
a, b = test_ids("data/manifests/pool.csv"), test_ids("data/manifests/pool_v4.csv")
print(f"[check] 테스트 표본 {len(a)}장, pool_v4 와 순서까지 동일: {a == b}")
sys.exit(0 if a == b else 4)
EOF

python -m src.vlm.train_qlora --tag v4 --quota-set v4 --pool data/manifests/pool_v4.csv
python -m src.vlm.evaluate --adapter outputs/train/v4/adapter --tag v4 --calib-split calib --pool data/manifests/pool_v4.csv
python -m src.vlm.report --ft outputs/eval/v4 --zs outputs/eval/zeroshot8b --out outputs/report_v4
python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 v4=outputs/eval/v4 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare
echo PHASE_F_DONE
