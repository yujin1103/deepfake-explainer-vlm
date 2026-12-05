"""평가: 기존 ViT vs Qwen3-VL zero-shot vs QLoRA 미세조정 — 미학습 생성기, SNS 세탁, 설명 품질.

조건(condition): raw(PNG 그대로) / jpeg90(기본: 대부분의 공유 이미지는 JPEG) / insta / kakao / screenshot / multihop
지표
  - 세트별 AI 판정률 (fake 세트 = 탐지율 TPR, real 세트 = 오판율 FPR), 평균 p_fake
  - 뷰별 AUC (테스트 fake 전체 vs 테스트 real 전체), 생성기별 AUC
  - 판단 보류(selective): val 에서 '답한 것 중 정확도 >= 목표'가 되는 보류 구간을 정하고 test 에 적용
  - 설명: JSON 형식 준수율, real 에서 근거를 지어내는 비율(환각률), H2 부위 일치율 / bbox IoU

    python -m src.vlm.evaluate --adapter outputs/train/main8b/adapter --tag main8b
    python -m src.vlm.evaluate --zero-shot --tag zeroshot8b --conditions jpeg90 --n-per-set 100 --no-explain
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.data import sns
from src.data.common import sample_per_group
from src.vlm.sft_data import PROMPT, VERDICT_PREFIX, split_train_val

# phoneedit: 사람의 보정앱 편집(AI 아님) — 학습 증강에는 없는 평가 전용 조건 (기존 ViT 의 오탐 문제 재검증)
CONDITIONS = ["raw", "jpeg90", "insta", "kakao", "screenshot", "multihop", "phoneedit"]
NEW_GROUPS = {"h1c"}   # v1 평가 뒤에 추가된 테스트 그룹 (real 캡션 프롬프트로 만든 fake)


def stable_key(s: str) -> str:
    import hashlib
    return hashlib.md5(f"eval:{s}".encode()).hexdigest()


# ---------------------------------------------------------------- 공통
def condition_image(path: str, cond: str, view: str, key: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if cond == "raw":
        return im
    if cond == "jpeg90":
        return sns.snap32(sns.jpeg(im, 90))
    if cond == "phoneedit":
        return sns.snap32(sns.op_phoneedit(im))
    rng = random.Random(f"{cond}:{key}")                 # 이미지별 고정 seed -> 모델 간 같은 세탁본
    return sns.snap32(sns.apply_view(cond, im, rng, bars=(view == "full")))


def norm_evidence(ev) -> list:
    """모델 출력의 '근거'를 리스트로 정규화 (zero-shot 은 문자열/객체로 답하기도 함)."""
    if isinstance(ev, dict):
        return [ev]
    if isinstance(ev, list):
        return ev
    if isinstance(ev, str) and ev.strip() and ev.strip().lower() not in ("없음", "-", "n/a", "none", "null"):
        return [{"관찰": ev}]
    return []


def valid_box(b) -> bool:
    return isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)


def _verdict_token_ids(proc) -> tuple[int, int]:
    tok = proc.tokenizer
    n0 = len(tok(VERDICT_PREFIX, add_special_tokens=False).input_ids)
    a = tok(VERDICT_PREFIX + "AI 생성", add_special_tokens=False).input_ids[n0]
    r = tok(VERDICT_PREFIX + "실제 사진", add_special_tokens=False).input_ids[n0]
    return a, r


@torch.no_grad()
def score_pfake(model, proc, images, bs: int = 4) -> list[float]:
    """'{"판정": "' 다음 토큰에서 P(AI) / (P(AI)+P(실)). images: 경로 또는 PIL 리스트."""
    from src.vlm.qwen import encode
    a, r = _verdict_token_ids(proc)
    out = []
    for i in range(0, len(images), bs):
        chunk = [Image.open(x).convert("RGB") if isinstance(x, str) else x for x in images[i:i + bs]]
        inp = encode(proc, chunk, PROMPT, VERDICT_PREFIX).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**inp).logits[:, -1, :].float()
        two = torch.stack([lg[:, a], lg[:, r]], -1).softmax(-1)[:, 0]
        out += two.cpu().tolist()
    return out


def parse_json(text: str) -> dict | None:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        return json.loads(text[s:e + 1])
    except Exception:
        return None


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    u = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / u if u > 0 else 0.0


def set_name(r) -> str:
    if r["label"] == "real":
        return f"real | {r['source']} | {r['view']}"
    return f"fake | {r['generator']} | {r['view']}"


# ---------------------------------------------------------------- 기존 ViT
class Legacy:
    def __init__(self, ckpt: str):
        from facenet_pytorch import MTCNN
        from src.legacy.vit_detector import LegacyDetector
        self.det = LegacyDetector(ckpt, "cuda")
        self.mtcnn = MTCNN(keep_all=False, device="cuda")

    def score(self, ims: list[Image.Image], views: list[str]) -> list[float]:
        from src.legacy.vit_detector import legacy_face_crop
        prep = [im if v == "crop" else legacy_face_crop(im, self.mtcnn)[0] for im, v in zip(ims, views)]
        return self.det.fake_prob(prep).tolist()


# ---------------------------------------------------------------- 판단 보류 구간
def abstain_band(p: np.ndarray, y: np.ndarray, target_acc: float, w: np.ndarray | None = None) -> tuple[float, float]:
    """0.5 를 중심으로 대칭 구간 [0.5-d, 0.5+d] 를 넓혀 가며, 밖(답한 것)의 (가중) 정확도 >= target_acc 인 최소 d."""
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    for d in np.linspace(0, 0.5, 51):
        ans = np.abs(p - 0.5) > d
        if ans.sum() == 0:
            return 0.0, 1.0
        if np.average((p[ans] >= 0.5) == y[ans], weights=w[ans]) >= target_acc:
            return 0.5 - d, 0.5 + d
    return 0.0, 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool.csv"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--n-per-set", type=int, default=200)
    ap.add_argument("--n-robust", type=int, default=100, help="세탁 조건은 세트당 이 수만")
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--target-acc", type=float, default=0.95)
    ap.add_argument("--legacy-ckpt", default="/src_capstone/best_vit_deepfake_model.pth")
    ap.add_argument("--no-legacy", action="store_true")
    ap.add_argument("--no-explain", action="store_true")
    ap.add_argument("--n-explain", type=int, default=80)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--sets-regex", default=None, help="이 정규식에 맞는 세트만 평가 (예: '캡션|^real')")
    ap.add_argument("--calib-split", default=None, help="보류 구간 보정에 섞을 풀 split (예: calib = 학습·테스트에 없는 생성기)")
    ap.add_argument("--n-calib", type=int, default=200)
    args = ap.parse_args()

    from src.vlm.qwen import generate, load
    out = Path("outputs/eval") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(args.pool)
    test = pool[pool.split == "test"].copy()
    test["set"] = test.apply(set_name, axis=1)
    # v1 이후 추가된 그룹은 따로 뽑아 뒤에 붙인다 -> 기존 세트의 표본(이미지)이 v1 평가와 완전히 같게 유지됨.
    # 새 그룹은 id 해시 순서로 세트마다 독립적으로 뽑는다 -> 다른 세트가 늘거나(Z-Image 캡션 추가) n 이 달라도
    # 앞쪽 표본이 같음 (진단 평가 n=300 과 v2/v3 평가 n=200 이 같은 이미지로 비교됨)
    is_new = test.group.isin(NEW_GROUPS)
    new = test[is_new].assign(_h=test[is_new].id.map(lambda s: stable_key(s))).sort_values("_h")
    test = pd.concat([sample_per_group(test[~is_new], "set", args.n_per_set),
                      new.groupby("set", sort=False).head(args.n_per_set).drop(columns="_h")])
    if args.sets_regex:
        test = test[test.set.str.contains(args.sets_regex, regex=True)]
    _, val = split_train_val(pool)
    val = sample_per_group(val, "label", args.n_val // 2)
    print(test.groupby("set").size().to_string())

    model, proc = load(args.model, quant4=True, adapter=None if args.zero_shot else args.adapter)
    legacy = None if args.no_legacy else Legacy(args.legacy_ckpt)

    # ---- 1) 점수
    rows = []
    for cond in args.conditions:
        sub = test if cond in ("raw", "jpeg90") else test.groupby("set", sort=False).head(args.n_robust)
        recs = sub.to_dict("records")
        for i in tqdm(range(0, len(recs), 16), desc=f"score {cond}", mininterval=10):
            chunk = recs[i:i + 16]
            ims = [condition_image(r["file"], cond, r["view"], r["id"]) for r in chunk]
            pv = score_pfake(model, proc, ims, bs=args.bs)
            pl = legacy.score(ims, [r["view"] for r in chunk]) if legacy else [np.nan] * len(chunk)
            for r, a, b in zip(chunk, pv, pl):
                rows.append({"id": r["id"], "set": r["set"], "label": r["label"], "view": r["view"],
                             "generator": r["generator"], "source": r["source"], "group": r["group"],
                             "cond": cond, "p_vlm": a, "p_legacy": b})
    pred = pd.DataFrame(rows)
    pred.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")

    # ---- 2) val 로 판단 보류 구간
    pval = np.array(score_pfake(model, proc, [condition_image(f, "jpeg90", v, i) for f, v, i in
                                              zip(val.file, val.view, val.id)], bs=args.bs))
    yval = (val.label == "fake").values
    lo, hi = abstain_band(pval, yval, args.target_acc)
    calib_info = {}
    if args.calib_split:
        # v1 에서 학습 출처 val 로 정한 구간은 폭 0 이 됐다(#38): 분포 안에서는 거의 완벽히 맞히기 때문.
        # -> 학습·테스트 어디에도 없는 생성기의 fake 를 섞어 '처음 보는 생성기'에서도 정확도 목표를 맞추도록 구간을 정한다
        cal = pool[pool.split == args.calib_split]
        cal = sample_per_group(cal, "view", args.n_calib // 2)
        pcal = np.array(score_pfake(model, proc, [condition_image(f, "jpeg90", v, i) for f, v, i in
                                                  zip(cal.file, cal.view, cal.id)], bs=args.bs))
        pmix, ymix = np.concatenate([pval, pcal]), np.concatenate([yval, (cal.label == "fake").values])
        # 가정한 배포 비율: real 50% / fake 50% (그중 절반은 학습 출처 생성기, 절반은 처음 보는 생성기).
        # 보정셋은 fake 뿐이라 그냥 섞으면 fake 가 2/3 가 되므로 가중치로 비율을 맞춘다
        n_real, n_vfake, n_cal = int((~yval).sum()), int(yval.sum()), len(cal)
        wmix = np.concatenate([np.where(yval, n_real / 2 / max(1, n_vfake), 1.0), np.full(n_cal, n_real / 2 / max(1, n_cal))])
        calib_info = {"band_val_only": [lo, hi], "n_calib": int(n_cal),
                      "calib_sources": sorted(cal.source.unique().tolist()),
                      "calib_fake_rate@0.5": float((pcal >= 0.5).mean()),
                      "mix": "real 50% / 학습 출처 fake 25% / 보정셋 fake 25% (가중)"}
        lo, hi = abstain_band(pmix, ymix, args.target_acc, wmix)
        print(f"보류 구간: val 만 {calib_info['band_val_only']} -> 보정셋 포함 [{lo:.2f}, {hi:.2f}]")
    # 보류 구간을 다른 방식(목표 정확도·보정셋 비율)으로 사후 분석할 수 있게 점수를 남긴다
    band_scores = [pd.DataFrame({"id": val.id.values, "split": "val", "source": val.source.values,
                                 "label": val.label.values, "p": pval})]
    if args.calib_split:
        band_scores.append(pd.DataFrame({"id": cal.id.values, "split": args.calib_split, "source": cal.source.values,
                                         "label": cal.label.values, "p": pcal}))
    pd.concat(band_scores, ignore_index=True).to_csv(out / "band_scores.csv", index=False, encoding="utf-8-sig")

    # ---- 3) 집계
    from sklearn.metrics import roc_auc_score
    summ = []
    for (cond, s), g in pred.groupby(["cond", "set"]):
        y = g.label.iloc[0]
        for m in ("p_vlm", "p_legacy"):
            p = g[m].values.astype(float)
            if np.isnan(p).all():
                continue
            ans = (p < lo) | (p > hi)
            summ.append({"cond": cond, "set": s, "label": y, "model": "vlm" if m == "p_vlm" else "legacy",
                         "n": len(g), "fake_rate": float((p >= 0.5).mean()), "mean_p": float(p.mean()),
                         "coverage": float(ans.mean()),
                         "sel_acc": float((((p >= 0.5) == (y == "fake"))[ans]).mean()) if ans.any() else np.nan})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary_sets.csv", index=False, encoding="utf-8-sig")
    aucs = []
    for (cond, view), g in pred.groupby(["cond", "view"]):
        reals = g[g.label == "real"]
        for gen, gf in g[g.label == "fake"].groupby("generator"):
            for m in ("p_vlm", "p_legacy"):
                d = pd.concat([gf, reals])
                if d[m].isna().any() or d.label.nunique() < 2:
                    continue
                aucs.append({"cond": cond, "view": view, "generator": gen, "model": m,
                             "auc": roc_auc_score((d.label == "fake").astype(int), d[m])})
    aucs = pd.DataFrame(aucs)
    aucs.to_csv(out / "auc.csv", index=False, encoding="utf-8-sig")

    # ---- 4) 설명 품질 (생성)
    expl = {}
    if not args.no_explain:
        h2 = test[test.source == "h2"].head(args.n_explain * 2)
        reals = test[test.label == "real"].sample(min(args.n_explain, (test.label == "real").sum()), random_state=1)
        old = ~test.group.isin(NEW_GROUPS)               # 설명 표본도 v1 과 같은 이미지로 (비교 가능하게)
        cand = test[(test.label == "fake") & (test.source != "h2") & old]
        fakes = cand.sample(min(args.n_explain, len(cand)), random_state=1)
        gens = []
        for name, df in (("h2", h2), ("real", reals), ("fake_full_synthesis", fakes)):
            recs = df.to_dict("records")
            for i in tqdm(range(0, len(recs), 4), desc=f"explain {name}"):
                chunk = recs[i:i + 4]
                ims = [condition_image(r["file"], "jpeg90", r["view"], r["id"]) for r in chunk]
                for r, o in zip(chunk, generate(model, proc, ims, PROMPT, max_new_tokens=320)):
                    j = parse_json(o)
                    rec = {"kind": name, "id": r["id"], "label": r["label"], "file": r["file"], "raw": o, "parsed": j is not None}
                    if j:
                        ev = norm_evidence(j.get("근거"))
                        rec.update(verdict=str(j.get("판정")), mtype=str(j.get("조작 유형")), n_evidence=len(ev),
                                   regions=[str(e.get("부위")) for e in ev if isinstance(e, dict)])
                        if name == "h2" and isinstance(r.get("bbox"), str):
                            gt = json.loads(r["bbox"])
                            boxes = [e.get("위치") for e in ev if isinstance(e, dict) and valid_box(e.get("위치"))]
                            rec["iou"] = max([iou(b, gt) for b in boxes], default=0.0)
                            rec["region_ok"] = r["region_kr"] in rec["regions"]
                    gens.append(rec)
        g = pd.DataFrame(gens)
        g.to_json(out / "explanations.jsonl", orient="records", lines=True, force_ascii=False)
        expl = {"json_ok": float(g.parsed.mean())}
        if "n_evidence" in g:
            rr = g[(g.kind == "real") & g.parsed]
            if len(rr):
                # 형식상 근거(결함 주장)를 하나라도 단 비율 / 'AI'라고 판정하면서 결함 근거까지 지어낸 비율
                expl["real_evidence_hallucination"] = float((rr.n_evidence > 0).mean())
                expl["real_false_accusation_with_evidence"] = float(
                    ((rr.n_evidence > 0) & rr.verdict.str.contains("AI", na=False)).mean())
            hh = g[(g.kind == "h2") & g.parsed]
            if len(hh):
                expl["h2_partial_type"] = float((hh.mtype == "부분 편집").mean())
                expl["h2_region_ok"] = float(hh.region_ok.fillna(False).astype(bool).mean())
                expl["h2_iou_mean"] = float(hh.iou.fillna(0).mean())
                expl["h2_iou@0.5"] = float((hh.iou.fillna(0) >= 0.5).mean())
            ff = g[(g.kind == "fake_full_synthesis") & g.parsed]
            if len(ff):
                expl["full_synth_type"] = float((ff.mtype == "전체 생성").mean())

    res = {"tag": args.tag, "abstain_band": [lo, hi], "val_auc": float(roc_auc_score(yval, pval)),
           "explain": expl, **({"calib": calib_info} if calib_info else {})}
    for view in ("crop", "full"):
        g = pred[(pred.cond == "jpeg90") & (pred.view == view)]
        if g.label.nunique() == 2:
            res[f"auc_{view}_jpeg90_vlm"] = float(roc_auc_score((g.label == "fake").astype(int), g.p_vlm))
            if g.p_legacy.notna().all():
                res[f"auc_{view}_jpeg90_legacy"] = float(roc_auc_score((g.label == "fake").astype(int), g.p_legacy))
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(summ[(summ.cond == "jpeg90")].pivot_table(index="set", columns="model", values="fake_rate").round(3).to_string())


if __name__ == "__main__":
    main()
