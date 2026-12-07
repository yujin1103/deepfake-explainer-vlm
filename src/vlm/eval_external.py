"""외부 테스트셋 평가 (학습·기존 테스트 어디에도 없는 데이터) — 예: OpenFake core/test, reddit/test.

절차는 기존 테스트와 같다 (공정 비교):
  1) 뷰 만들기: build_pool.process_source 그대로 (MTCNN 얼굴 >= 0.95, 얼굴 크롭 384 / 전체 장면 768, 확대 금지)
     -> 얼굴이 없거나 너무 작은 이미지는 '범위 밖'으로 빠진다 (본 모델은 인물 이미지용). 몇 장이 빠졌는지 같이 보고
  2) 조건: JPEG 90 (evaluate.condition_image), 3) 점수: 판정 토큰 확률 P(AI), 4) 판정: 운영 문턱 (configs/operating_point.json)
생성기마다 '우리 학습에서 본 계열인지'를 표시한다 (같은 회사·같은 모델 계열이면 '처음 보는 생성기' 결론에서 뺀다).

    python -m src.vlm.eval_external --meta data/external/openfake/meta.csv --tag v6 --out outputs/eval_external/v6
    python -m src.vlm.eval_external --meta ... --zero-shot --tag zeroshot8b --out outputs/eval_external/zeroshot8b
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# OpenFake 생성기 이름 -> 우리 학습과의 관계. 'seen' = 같은 모델(계열)을 학습, 'same_company' = 같은 회사의 다른 버전을 학습(v6),
# 'our_test' = 우리 기존 테스트 생성기(학습엔 없음), 나머지는 'unseen'
FAMILY = [   # 위에서부터 먼저 맞는 것 (OpenFake core 이름 + supplement_civitai 이름 둘 다)
    (r"flux\.?2[- ]?klein", "seen", "FLUX.2-klein-4B 를 학습 (같은 계열)"),
    (r"^(sdxl|sd-1\.|sd-2\.|realistic-vision|juggernaut|illustrious|pony|noob)", "seen", "이전 프로젝트의 SDXL 계열을 학습"),
    (r"(sd-3|stable-diffusion-3)", "seen", "SD3-Medium 을 학습"),
    (r"(playground|kolors|sana|hunyuan-?dit|cogview)", "seen", "Treasure 오픈 생성기로 학습"),
    (r"midjourney[- ]?v?6", "seen", "Midjourney V6.1 을 학습 (v6)"),
    (r"seedream[- ]?v?3", "seen", "Seedream 3.0 을 학습 (v6)"),
    (r"(gpt-image-1(?![.\d])|sora-image|gpt-4o)", "seen", "sora-image(OpenAI) 를 학습 (v6)"),
    (r"(z[- ]?image|gpt-image-1\.5|midjourney[- ]?v?7|nano[- ]?banana|imagen[- ]?4|seedream[- ]?v?4|qwen[- ]?image"
     r"|^flux\.2$|flux\.2[- ]d|hunyuanimage-3)", "our_test", "우리 기존 테스트 생성기 계열 (학습에 없음)"),
    (r"(seedream[- ]?v?5|^seedream$|gpt-image-2|chatgpt images|midjourney[- ]?v?8|sora[- ]?2)", "same_company_new",
     "학습한 회사의 더 새 버전 (학습에 없음)"),
]


PHOTO_Q = ("Is this image a realistic photograph (not an illustration, anime, painting, cartoon or 3D render)? "
           "Answer yes or no.")


def family(model: str) -> tuple[str, str]:
    m = str(model).lower()
    for pat, k, note in FAMILY:
        if re.search(pat, m):
            return k, note
    return "unseen", "처음 보는 생성기"


def build_views(meta: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    from facenet_pytorch import MTCNN
    from src.vlm.build_pool import process_source, sid
    mtcnn = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for (config, label, model), g in meta.groupby(["config", "label", "model"], sort=True):
        # 실제 묶음은 이름에 label 을 넣는다 (#74: reddit 은 AI·실제 모두 model 'reddit' 이라 같은 캐시를 써서
        # 실제 400장 대신 AI 뷰가 한 번 더 들어갔음). AI 묶음 이름은 예전 결과와 id 를 맞추려고 그대로 둔다
        name = sid(f"ext_{config}_{model}" if label == "fake" else f"ext_{config}_{label}_{model}")
        cache = Path("data/views/_meta") / f"{name}.csv"
        if cache.exists():
            df = pd.read_csv(cache)
        else:
            files = {Path(f): t for f, t in zip(g.file, g.type)}
            df = process_source(name, list(files), label, lambda p, m=model: m, lambda p: "external", f"ext_{config}",
                                ("crop", "full"), len(files), mtcnn, seed)
            if df.empty:                 # 얼굴이 있는 이미지가 하나도 없는 생성기 (만화·풍경 위주 등) -> 범위 밖
                print(f"{name}: {len(files)}장 중 얼굴 뷰 0장 -> 제외", flush=True)
                continue
            df["type"] = df.orig.map(lambda o: files.get(Path(o), ""))
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False, encoding="utf-8-sig")
        df["config"], df["model"], df["n_input"] = config, model, len(g)
        out.append(df)
    views = pd.concat(out, ignore_index=True)
    assert not views.id.duplicated().any(), f"뷰 id 중복 {views.id.duplicated().sum()}개 (#74)"
    return views


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True, help="download_openfake.py 의 meta.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--adapter", default=None, help="기본: 운영 문턱 파일의 adapter")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None, help="meta.csv 의 config 중 일부만 (예: core reddit)")
    ap.add_argument("--no-aux", action="store_true", help="fake 의 보조 점수(사진 스타일·zero-shot P(AI)) 생략")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from src.vlm.evaluate import condition_image, score_pfake
    from src.vlm.qwen import load, next_token_probs
    op = json.loads(args.op.read_text(encoding="utf-8"))
    meta = pd.read_csv(args.meta)
    if args.configs:
        meta = meta[meta.config.isin(args.configs)]
    views = build_views(meta)
    print(views.groupby(["config", "label", "view"]).size().to_string())

    adapter = None if args.zero_shot else (args.adapter or op["adapter"])
    model, proc = load(args.model, quant4=True, adapter=adapter)

    def base_model():
        """보조 점수는 어댑터를 끈 원래 모델로 (같은 가중치를 한 번만 올림)."""
        import contextlib
        return model.disable_adapter() if adapter else contextlib.nullcontext()

    ps, pzs, pph = [], [], []
    for s in range(0, len(views), 32):                 # 32 장씩만 메모리에 올림 (뷰 수천 장을 한 번에 올리면 RAM 부족)
        c = views.iloc[s:s + 32]
        ims = [condition_image(f, "jpeg90", v, i) for f, v, i in zip(c.file, c.view, c.id)]
        ps += score_pfake(model, proc, ims, bs=args.bs)
        fk = [k for k, lab in enumerate(c.label) if lab == "fake"]
        zz, pp = [np.nan] * len(c), [np.nan] * len(c)
        if fk and not args.no_aux:
            sub = [ims[k] for k in fk]
            with base_model():
                z = score_pfake(model, proc, sub, bs=args.bs)                      # '겉모습으로 진짜 같은가' 대리 지표
                ph = [r["yes"] for r in next_token_probs(model, proc, sub, PHOTO_Q, {"yes": ["yes", "Yes"], "no": ["no", "No"]})]
            for k, a, b in zip(fk, z, ph):
                zz[k], pp[k] = a, b
        pzs += zz
        pph += pp
        if s % 320 == 0:
            print(f"scored {len(ps)}/{len(views)}", flush=True)
    views["p"], views["p_zs"], views["p_photo"] = ps, pzs, pph
    views["verdict"] = np.where(views.p >= op["ai_from"], "AI", np.where(views.p < op["real_below"], "실제", "보류"))
    fam = views.model.map(family)
    views["family"] = [f[0] if lab == "fake" else "real" for f, lab in zip(fam, views.label)]
    views["family_note"] = [f[1] if lab == "fake" else "" for f, lab in zip(fam, views.label)]
    # 사진처럼 보이는 AI 이미지 / 그중 원래 모델도 진짜라고 본 것 ('사람이 봐도 구분 어려운' 대리 지표)
    views["photoreal"] = (views.label == "real") | (views.p_photo >= 0.5)
    views["hard"] = (views.label == "fake") & views.photoreal & (views.p_zs < 0.5)
    args.out.mkdir(parents=True, exist_ok=True)
    views.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")

    # ---- 요약: 생성기(출처)별 판정 비율 + 같은 config 의 real 과 비교한 AUC
    def stat(h, real, extra):
        r = {**extra, "n_view": len(h), "AI%": round(100 * (h.verdict == "AI").mean(), 1),
             "보류%": round(100 * (h.verdict == "보류").mean(), 1), "실제%": round(100 * (h.verdict == "실제").mean(), 1),
             "P중앙값": round(float(h.p.median()), 3)}
        if (h.label == "fake").all() and len(real):
            r["AUC(vs real)"] = round(auc([0] * len(real) + [1] * len(h), list(real.p) + list(h.p)), 3)
        return r

    rows = []
    for (config, view), g in views.groupby(["config", "view"]):
        real = g[g.label == "real"]
        for (label, mdl, fam_k, typ), h in g.groupby(["label", "model", "family", "type"], dropna=False):
            rows.append(stat(h, real, {"config": config, "view": view, "label": label, "model": mdl, "family": fam_k,
                                       "type": typ, "n_input": int(h.n_input.iloc[0]),
                                       "사진같음%": round(100 * h.photoreal.mean(), 1) if label == "fake" else None,
                                       "진짜같음%": round(100 * h.hard.mean(), 1) if label == "fake" else None}))
        fakes = g[g.label == "fake"]
        for subset, f0 in [("전체", fakes), ("사진같음", fakes[fakes.photoreal]), ("진짜같음", fakes[fakes.hard])]:
            for fam_k in ["all", "unseen", "same_company_new", "our_test", "seen"]:
                f = f0 if fam_k == "all" else f0[f0.family == fam_k]
                if len(f):
                    rows.append(stat(f, real, {"config": config, "view": view, "label": "fake",
                                               "model": f"[합계:{subset}:{fam_k}]", "family": fam_k}))
    summ = pd.DataFrame(rows)
    summ.to_csv(args.out / "summary.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_rows", 800):
        print(summ.to_string())
    (args.out / "summary.md").write_text(summ.to_markdown(index=False), encoding="utf-8")
    (args.out / "run.json").write_text(json.dumps({"tag": args.tag, "adapter": adapter, "op": op, "meta": str(args.meta),
                                                   "configs": args.configs, "photo_q": PHOTO_Q},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
