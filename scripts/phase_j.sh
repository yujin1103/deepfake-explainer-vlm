#!/usr/bin/env bash
# phase J — v8: v7 + 부분 편집 보강 (FLUX.2-klein 400 + FLUX.1 Kontext 400, 학습 분할 원본만) + 아카이브 실제 crop 1,200 -> 2,000
#   질문: v7 에서 떨어진 부분 편집 탐지(44 -> 35%)가 돌아오는가, 다른 편집 모델(Kontext)로 만든 부분 편집도 잡는가,
#         v7 이 얻은 외부 사진풍 생성기·동영상 탐지와 실제 사진 오판은 그대로인가
#   전제: scripts/phase_j_gen.sh (data/generated/h2b, h2k, h2k_test)
#   학습·평가·문턱은 실패하면 멈추고(must), 그 뒤의 서로 독립인 평가는 하나가 실패해도 계속(step) (#66)
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OP8=configs/operating_point_v8b.json
FAILED=()
step() { local name=$1; shift; echo "[phase_j] $(date +%H:%M) $name 시작"; "$@" || FAILED+=("$name"); }
must() { local name=$1; shift; echo "[phase_j] $(date +%H:%M) $name 시작"; "$@" || { echo "PHASE_J_FAILED: $name"; exit 1; }; }

must pool python -m src.vlm.build_pool --include-v3 --include-v6 --include-v7 --include-v8 --skip-prefix aligned_vae \
    --out data/manifests/pool_v8.csv
# pool_v8 = pool_v7 과 같은 행(순서까지) + 부분 편집 보강 행(전부 train)인지, 테스트 표본이 같은지 확인
must check python - <<'PY'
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

a = pd.read_csv("data/manifests/pool_v7.csv", low_memory=False)
b = pd.read_csv("data/manifests/pool_v8.csv", low_memory=False)
extra = b[b.source.isin(["h2b", "h2k"])]
same_rows = list(b[~b.source.isin(["h2b", "h2k"])].id) == list(a.id)
print(f"pool_v8 {len(b)} = pool_v7 {len(a)} + 부분 편집 보강 {len(extra)} | 기존 행 순서까지 동일: {same_rows}")
print(extra.groupby(["source", "generator", "split"]).size().to_string())
ta, tb = test_ids(a), test_ids(b)
print(f"[check] 테스트 표본 {len(ta)}장 동일: {ta == tb}")
sys.exit(0 if (same_rows and ta == tb and set(extra.split) == {"train"} and len(extra) > 0) else 4)
PY
must train python -m src.vlm.train_qlora --tag v8 --quota-set v8 --pool data/manifests/pool_v8.csv \
    --hardness outputs/hardness/oftrain_zs.csv
must evaluate python -m src.vlm.evaluate --adapter outputs/train/v8/adapter --tag v8 --calib-split calib \
    --pool data/manifests/pool_v8.csv
# 판정 문턱: v6·v7 과 같은 규칙 (#68, val 실제를 출처 묶음별로 고르게 × 그대로·보정앱·뷰티 보정, test 미사용)
must val_real python -m src.vlm.score_val_real --adapter outputs/train/v8/adapter --out outputs/eval/v8/val_real_scores.csv
must op python -m src.vlm.operating_point --eval outputs/eval/v8 --adapter outputs/train/v8/adapter \
    --val-real outputs/eval/v8/val_real_scores.csv --out $OP8

step report python -m src.vlm.report --ft outputs/eval/v8 --zs outputs/eval/zeroshot8b --out outputs/report_v8
step report_compare python -m src.vlm.report_compare \
    --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
           v2=outputs/eval/v2 v3=outputs/eval/v3 v4=outputs/eval/v4 v5=outputs/eval/v5 v6=outputs/eval/v6 v7=outputs/eval/v7 \
           v8=outputs/eval/v8 \
    --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare_v8
# 다른 편집 모델(Kontext)로 만든 부분 편집 — 세 버전 모두 같은 규칙의 문턱으로. 새 평가라 배치 8 (세 버전 동일)
#   기존 평가(evaluate·외부·동영상)는 v7 과 점수를 그대로 비교하려고 배치 4 유지 (배치가 바뀌면 bf16 패딩 차이로 점수가 0.01~0.02 흔들림)
step h2k_v8 python -m src.vlm.eval_h2_extra --bs 8 --gen-bs 8 --meta data/generated/h2k_test/meta.jsonl --op $OP8 \
    --pred outputs/eval/v8/predictions.csv --out outputs/eval_h2_extra/v8_kontext
# v7·v6 결과는 v8 과 무관 -> 이미 끝난 결과(summary.md)가 있으면 건너뜀 (#71 재학습 때 15분 절약)
[ -f outputs/eval_h2_extra/v7_kontext/summary.md ] || \
step h2k_v7 python -m src.vlm.eval_h2_extra --bs 8 --gen-bs 8 --meta data/generated/h2k_test/meta.jsonl --op configs/operating_point_v7b.json \
    --pred outputs/eval/v7/predictions.csv --out outputs/eval_h2_extra/v7_kontext
[ -f outputs/eval_h2_extra/v6_kontext/summary.md ] || \
step h2k_v6 python -m src.vlm.eval_h2_extra --bs 8 --gen-bs 8 --meta data/generated/h2k_test/meta.jsonl --op configs/operating_point_v6b.json \
    --pred outputs/eval/v6/predictions.csv --out outputs/eval_h2_extra/v6_kontext
# 외부·조건·동영상 (v7 과 같은 데이터)
step openfake python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --op $OP8 --tag v8 --no-aux \
    --out outputs/eval_external/v8_openfake
step latest python -m src.vlm.eval_external --meta data/external/openfake_latest/meta.csv --op $OP8 --tag v8 --no-aux \
    --out outputs/eval_external/v8_latest
step beauty python -m src.vlm.eval_beauty --pred outputs/eval/v8/predictions.csv --pool data/manifests/pool_v8.csv --op $OP8 \
    --examples 0 --out outputs/eval_beauty/v8
step filters python -m src.vlm.eval_filters --pred outputs/eval/v8/predictions.csv --pool data/manifests/pool_v8.csv --op $OP8 \
    --out outputs/eval_filters/v8
step video python -m src.vlm.eval_video --op $OP8 --out outputs/eval_video/v8
step df26 python -m src.vlm.eval_video --df26 data/external/df26 --op $OP8 --out outputs/eval_video/v8_df26
step compare python -m src.vlm.compare_ops --a v7=configs/operating_point_v7b.json --b v8=$OP8 --out outputs/eval/compare_v7b_v8b.md

if [ ${#FAILED[@]} -eq 0 ]; then echo PHASE_J_DONE; else echo "PHASE_J_PARTIAL: ${FAILED[*]}"; fi
