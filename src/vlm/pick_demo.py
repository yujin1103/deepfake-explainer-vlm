"""데모 이미지 고르기 — 전부 test split (어느 버전에서도 학습에 없음).

두 묶음:
  main   : 기능별 대표 예시 (상용·오픈 생성기 탐지, 부분 편집 bbox, 실제 사진, SNS 세탁, 보정앱 편집 보류, 실패 사례).
           맞힌 것 위주로 고르므로 성능 수치로 쓰면 안 된다 -> 영상에서는 random 묶음과 전체 수치를 같이 보여 준다.
  random : test(JPEG 90)에서 seed 고정 무작위 (real 6 + fake 6) -> 평소 성능 그대로 (틀린 것 포함).

실제 인물(real 전체, H2 부분 편집 원본)은 blur=1 -> 렌더 그림만 블러 (모델은 원본으로 판정).
출력 csv 는 explain.py --manifest 로 그대로 넣는다.

    python -m src.vlm.pick_demo --eval outputs/eval/v6 --pool data/manifests/pool_v6.csv --out outputs/demo/picks.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

COMMERCIAL = ["gpt-image-1.5", "Imagen4", "Nano Banana", "Midjourney V7", "doubao-seedream-4.0", "Nano-Banana-Pro"]
OPEN = ["FLUX.2", "Qwen-Image", "HunyuanImage-3.0", "Z-Image-Turbo"]
SNS = ["kakao", "screenshot", "multihop"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=Path("outputs/eval/v6"))
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool_v6.csv"))
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-random", type=int, default=6, help="real·fake 각각")
    ap.add_argument("--min-face-frac", type=float, default=0.2,
                    help="main 묶음 전체 장면 fake: 얼굴 상자 비율 하한 (MTCNN 이 로고·무늬를 얼굴로 잡은 사람 없는 사진 배제)")
    ap.add_argument("--exclude", nargs="*", default=[], help="발표에 쓰지 않을 id (예: 아동으로 보이는 합성 이미지)")
    ap.add_argument("--zs", nargs="*", type=Path,
                    default=[Path("outputs/eval/zeroshot8b/predictions.csv"), Path("outputs/eval/zeroshot8b_caption/predictions.csv")],
                    help="학습 전(zero-shot) Qwen3-VL 점수 -> '겉보기엔 진짜 같은' AI 사진 고르기")
    ap.add_argument("--no-hard", action="store_true", help="main AI 예시를 '학습 전 모델이 진짜라고 본 것'으로 제한하지 않음")
    ap.add_argument("--prefer", nargs="*", default=[],
                    help="조건을 만족하면 먼저 고를 id (눈으로 확인한 '일반 인물' 예시: 실존 유명인 닮음·실명 문구·아동 제외)")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo/picks.csv"))
    args = ap.parse_args()

    op = json.loads(args.op.read_text(encoding="utf-8"))
    hi, lo = op["ai_from"], op["real_below"]
    pred = pd.read_csv(args.eval / "predictions.csv", low_memory=False)
    pool = pd.read_csv(args.pool, low_memory=False).set_index("id")
    assert set(pred.id) <= set(pool[pool.split == "test"].index), "test split 밖의 이미지가 섞임"
    wide = pred.pivot_table(index="id", columns="cond", values="p_vlm")
    meta = pred.drop_duplicates("id").set_index("id")[["label", "generator", "group", "view", "source"]]
    zs = pd.concat([pd.read_csv(f, low_memory=False) for f in args.zs if f.exists()])
    zs = zs[zs.cond == "jpeg90"].drop_duplicates("id").set_index("id").p_vlm.rename("p_zs")
    d_all = meta.join(wide).join(pool[["face_prob", "face_frac"]]).join(zs)
    d = d_all[~d_all.index.isin(args.exclude)]          # 제외 목록은 main 묶음에만 (random 은 그대로 무작위)
    big_face = (d.face_frac >= args.min_face_frac) & (d.face_prob >= 0.99)
    # 사람이 봐도 구분하기 어려운 사진만 (대리 지표: 같은 Qwen3-VL 을 학습 없이 물었을 때 '실제 사진' 이라고 답한 것)
    look_real = (d.p_zs < 0.5) if not args.no_hard else pd.Series(True, index=d.index)
    rows = []

    def add(bundle: str, role: str, ids, cond: str = "jpeg90", blur: bool | None = None):
        for i in ids:
            r = d_all.loc[i]
            b = (r.label == "real" or r.group == "h2") if blur is None else blur
            rows.append({"bundle": bundle, "role": role, "id": i, "file": pool.loc[i, "file"], "label": r.label,
                         "generator": r.generator, "view": r.view, "cond": cond,
                         "p_eval": round(float(r[cond]), 4), "blur": int(b),
                         "p_zs": "" if pd.isna(r.p_zs) else round(float(r.p_zs), 4)})

    def pick(mask, n: int = 1, by: str | None = None, frame=None):
        c = (d if frame is None else frame)
        c = c[mask.reindex(c.index, fill_value=False)]
        if len(c) == 0:
            return []
        return list(c.sample(min(n, len(c)), random_state=args.seed).index) if by is None else list(c.nlargest(n, by).index)

    j90 = d.jpeg90.notna()
    # 1) 처음 보는 상용·오픈 생성기 (전체 장면, 사람이 잘 보이는 것 중 자신 있게 맞힌 것)
    prefer = pd.Series(d.index.isin(args.prefer), index=d.index)

    def pick_hard(mask, n: int = 1):
        """눈으로 확인한 prefer -> 겉보기엔 진짜 같은(look_real) 것 -> 조건 없이, 순서로."""
        return (pick(mask & look_real & prefer, n) or pick(mask & look_real, n) or pick(mask, n))

    for g in COMMERCIAL[:-1]:
        add("main", f"상용 {g}", pick_hard(j90 & big_face & (d.generator == g) & (d.view == "full") & (d.jpeg90 >= hi)))
    for g in OPEN:
        add("main", f"오픈 {g}", pick_hard(j90 & big_face & (d.generator == g) & (d.view == "full") & (d.jpeg90 >= hi)))
    add("main", "우리 Z-Image (가상 인물, 일상 사진)",
        pick_hard(j90 & big_face & (d.generator == "Z-Image (H1)") & (d.view == "full") & (d.jpeg90 >= hi), n=2))
    add("main", "Z-Image (웹 사진 캡션으로 생성)",
        pick_hard(j90 & big_face & (d.generator == "Z-Image (캡션)") & (d.jpeg90 >= hi)))
    # 2) 부분 편집: 부위·bbox 를 맞힌 것 (explanations.jsonl 의 region_ok)
    ex = pd.DataFrame([json.loads(x) for x in (args.eval / "explanations.jsonl").read_text(encoding="utf-8").splitlines()])
    ok = set(ex[(ex.kind == "h2") & (ex.region_ok == True)].id)  # noqa: E712
    add("main", "부분 편집 (bbox)", pick(j90 & d.index.isin(ok) & (d.jpeg90 >= hi), n=2))
    # 3) 실제 사진 (출처별)
    for src, view in (("cc12m_real", "full"), ("julien_test_real", "full"), ("archive", "crop")):
        add("main", f"실제 사진 {src}", pick(j90 & (d.label == "real") & (d.source == src) & (d.view == view) & (d.jpeg90 < 0.1)))
    # 4) SNS 세탁: 모든 세탁 조건에서 AI 로 잡힌 상용 이미지 1장 -> 원본(JPEG 90)과 세탁본을 나란히
    full_sns = j90 & big_face & d[SNS].notna().all(axis=1) & (d.group == "treasure_commercial") & (d.view == "full")
    s = pick_hard(full_sns & (d[SNS + ["jpeg90"]] >= hi).all(axis=1))
    for cond in ["jpeg90"] + SNS:
        add("main", f"세탁 {cond}", s, cond=cond)
    # 5) 보정앱 편집한 실제 사진: 점수가 올라도 문턱 덕분에 '고발' 대신 보류 / 실제
    pe = d.phoneedit.notna() & (d.label == "real")
    add("main", "보정앱 편집 real (보류)", pick(pe & (d.jpeg90 < lo) & (d.phoneedit >= lo) & (d.phoneedit < hi)), cond="phoneedit")
    add("main", "보정앱 편집 real (실제)", pick(pe & (d.phoneedit < 0.2) & (d.view == "full")), cond="phoneedit")
    # 6) 실패 사례 (정직하게): 가장 어려운 Nano Banana Pro 를 확신하며 놓친 것
    add("main", "실패: Nano Banana Pro 놓침",
        pick(j90 & big_face & (d.generator == "Nano-Banana-Pro") & (d.view == "full") & (d.jpeg90 < 0.1)))
    # 7) 무작위 (real 6 + fake 6) — 성능을 있는 그대로
    a90 = d_all.jpeg90.notna()
    add("random", "무작위 real", pick(a90 & (d_all.label == "real"), n=args.n_random, frame=d_all))
    add("random", "무작위 fake", pick(a90 & (d_all.label == "fake"), n=args.n_random, frame=d_all))

    out = pd.DataFrame(rows)
    out["name"] = [f"{b}_{k:02d}_{i}" for k, (b, i) in enumerate(zip(out.bundle, out.id))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(out[["bundle", "role", "id", "cond", "p_eval", "p_zs", "blur"]].to_string())


if __name__ == "__main__":
    main()
