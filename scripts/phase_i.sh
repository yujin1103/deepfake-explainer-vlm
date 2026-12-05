#!/usr/bin/env bash
# phase I — v7: v6 + OpenFake core/train (새 생성기 + LAION·Pexels 실제 사진), 생성기 등급별 비율 + 어려운 예제 우선.
#   질문: 최신 사진풍 생성기(2026 테스트: Ideogram 4 19%, Krea 2 60%)와 처음 보는 상용 생성기 탐지가 오르는가,
#         실제 사진·보정 사진 오판은 그대로인가.
#   전제: pool_v7.csv (build_pool --include-v3 --include-v6 --include-v7 --skip-prefix aligned_vae)
#   판정 문턱은 v7 의 val 로 새로 정해 configs/operating_point_v7.json 에 저장 (최종 모델은 v6 와 비교 후 결정)
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OP7=configs/operating_point_v7.json

# 1) pool_v7 = pool_v6 와 같은 행(순서까지) + OpenFake 학습 행만 추가인지, 테스트 표본이 같은지 확인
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

a = pd.read_csv("data/manifests/pool_v6.csv", low_memory=False)
b = pd.read_csv("data/manifests/pool_v7.csv", low_memory=False)
extra = b[b.source.str.startswith("oftrain_")]
same_rows = list(b[~b.source.str.startswith("oftrain_")].id) == list(a.id)
print(f"pool_v7 {len(b)} = pool_v6 {len(a)} + OpenFake 학습 {len(extra)} | 기존 행 순서까지 동일: {same_rows}")
print(extra.groupby(["label", "view"]).size().to_string())
ta, tb = test_ids(a), test_ids(b)
print(f"[check] 테스트 표본 {len(ta)}장 동일: {ta == tb}, OpenFake 행의 split: {sorted(extra.split.unique())}")
sys.exit(0 if (same_rows and ta == tb and set(extra.split) == {"train"}) else 4)
PY

# 2) 어려운 예제 점수 (학습 전 모델 P(AI)) -> 3) 학습
python -m src.vlm.score_hardness --pool data/manifests/pool_v7.csv --prefix oftrain_ --out outputs/hardness/oftrain_zs.csv
python -m src.vlm.train_qlora --tag v7 --quota-set v7 --pool data/manifests/pool_v7.csv --hardness outputs/hardness/oftrain_zs.csv

# 4) 기존 테스트 평가 (v1~v6 와 같은 이미지·조건) -> 판정 문턱 -> 그림·버전 비교
python -m src.vlm.evaluate --adapter outputs/train/v7/adapter --tag v7 --calib-split calib --pool data/manifests/pool_v7.csv
python -m src.vlm.operating_point --eval outputs/eval/v7 --adapter outputs/train/v7/adapter --out $OP7
python -m src.vlm.report --ft outputs/eval/v7 --zs outputs/eval/zeroshot8b --out outputs/report_v7
python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 v4=outputs/eval/v4 v5=outputs/eval/v5 v6=outputs/eval/v6 v7=outputs/eval/v7 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare_v7

# 5) 외부·조건 재평가 (v6 와 같은 데이터, v7 문턱)
python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --op $OP7 --tag v7 --no-aux --out outputs/eval_external/v7_openfake
python -m src.vlm.eval_external --meta data/external/openfake_latest/meta.csv --op $OP7 --tag v7 --no-aux --out outputs/eval_external/v7_latest
python -m src.vlm.eval_beauty --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP7 \
    --examples 0 --out outputs/eval_beauty/v7
python -m src.vlm.eval_filters --pred outputs/eval/v7/predictions.csv --pool data/manifests/pool_v7.csv --op $OP7 \
    --out outputs/eval_filters/v7
python -m src.vlm.eval_video --op $OP7 --out outputs/eval_video/v7
echo PHASE_I_DONE
