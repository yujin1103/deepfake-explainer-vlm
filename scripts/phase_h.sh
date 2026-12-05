#!/usr/bin/env bash
# phase H — v6: v4 + 구세대 상용 3종 (Midjourney V6.1, Seedream 3.0, sora-image) (#50)
#   질문: 같은 회사의 이전 버전을 학습하면 최신 버전(MJ V7·Seedream 4.0·gpt-image-1.5) 탐지가 오르나?
#         다른 계열(Google 3종: Imagen4·Nano Banana·Nano Banana Pro / 오픈 4종)에도 번지나?
#   '상용은 테스트 전용' 설계의 유일한 예외 — 테스트 이미지 자체는 그대로 미학습. '처음 보는 상용' 결론은 v5 까지로.
#   전제: pool_v6.csv 를 미리 만듦 (CPU, v5 학습과 병행):
#         python -m src.vlm.build_pool --include-v3 --include-v6 --skip-prefix aligned_vae --out data/manifests/pool_v6.csv
#   P_EDIT: 기본 0 (v4 기반). v5 의 보정 필터 증강은 장단이 있어(편집 조건 AUC +0.07, JPEG 90 같은 문턱 탐지 -1.9%p)
#           넣지 않음 — v4 와 데이터만 다르게 해서 원인을 하나로 유지 (#50)
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P_EDIT=${P_EDIT:-0}

# 1) pool_v6 = pool_v4 와 같은 행(순서까지) + treasure_prev 만 추가인지, 테스트 표본이 같은지 확인
python - <<'PY'
import sys
import pandas as pd
from src.data.common import sample_per_group
from src.vlm.evaluate import NEW_GROUPS, set_name, stable_key

def test_ids(pool, n=200):
    t = pool[pool.split == "test"].copy()
    t["set"] = t.apply(set_name, axis=1)
    is_new = t.group.isin(NEW_GROUPS)
    new = t[is_new].assign(_h=t[is_new].id.map(stable_key)).sort_values("_h")
    s = pd.concat([sample_per_group(t[~is_new], "set", n), new.groupby("set", sort=False).head(n)])
    return list(s.id)

a = pd.read_csv("data/manifests/pool_v4.csv", low_memory=False)
b = pd.read_csv("data/manifests/pool_v6.csv", low_memory=False)
extra = b[b.source.str.startswith("treasure_prev_")]
same_rows = list(b[~b.source.str.startswith("treasure_prev_")].id) == list(a.id)
print(f"pool_v6 {len(b)} = pool_v4 {len(a)} + 구세대 상용 {len(extra)} | 기존 행 순서까지 동일: {same_rows}")
print(extra.groupby(["source", "split", "view"]).size().to_string())
ta, tb = test_ids(a), test_ids(b)
print(f"[check] 테스트 표본 {len(ta)}장 동일: {ta == tb}, 구세대 상용의 split: {sorted(extra.split.unique())}")
sys.exit(0 if (same_rows and ta == tb and set(extra.split) == {"train"}) else 4)
PY

python -m src.vlm.train_qlora --tag v6 --quota-set v6 --p-edit "$P_EDIT" --pool data/manifests/pool_v6.csv
python -m src.vlm.evaluate --adapter outputs/train/v6/adapter --tag v6 --calib-split calib --pool data/manifests/pool_v6.csv
python -m src.vlm.report --ft outputs/eval/v6 --zs outputs/eval/zeroshot8b --out outputs/report_v6
python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 v4=outputs/eval/v4 v5=outputs/eval/v5 v6=outputs/eval/v6 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare
echo PHASE_H_DONE
