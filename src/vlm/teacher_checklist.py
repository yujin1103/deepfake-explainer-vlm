"""Teacher 라벨링: 학습 전 Qwen3-VL-4B 에게 '눈에 명확히 보이는 결함' 체크리스트를 묻고, 신뢰할 항목만 근거로 쓴다.

왜 체크리스트인가
  - 자유 서술로 "왜 가짜인지" 물으면 VLM 은 근거를 지어낸다 (환각)
  - 정답(진짜/가짜)을 알려주고 물으면 더 심해진다 (유도 질문) -> 여기서는 정답을 알려주지 않는다
  - 대신 결함 항목별로 예/아니오만 받고, real 사진에서도 똑같이 물어
    "real 에서 '예'라고 답하는 비율(=teacher 환각률)"이 높은 항목은 근거로 쓰지 않는다 (--stats)

사용 (cv 컨테이너):
    python -m src.vlm.teacher_checklist --split train --max-real 900          # 라벨링 (이어하기 지원)
    python -m src.vlm.teacher_checklist --leading --max-fake 0 --max-real 300 --out data/manifests/teacher_leading.jsonl
                                                                              # 유도 질문 실험 (real 만)
    python -m src.vlm.teacher_checklist --stats                               # 항목별 신뢰도 -> teacher_stats.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

# key: (부위, 영어 설명(teacher 질문용), 한국어 관찰 문장(학습 타깃용))
CATS = {
    "hands": ("손", "deformed hands or a wrong number or shape of fingers", "손가락 모양이나 개수가 비정상적입니다"),
    "text": ("글자", "garbled, meaningless or malformed text, letters or logos", "글자나 로고가 뭉개지거나 의미 없는 형태입니다"),
    "accessories": ("액세서리", "earrings, glasses or jewelry that are asymmetric, broken or melted",
                    "귀걸이·안경 같은 액세서리가 비대칭이거나 형태가 무너져 있습니다"),
    "eyes_teeth": ("눈·치아", "irregular pupils, mismatched eye reflections, or malformed teeth",
                   "눈동자·반사광이 서로 맞지 않거나 치아 모양이 이상합니다"),
    "hair_edges": ("머리카락 경계", "hair strands blending unnaturally into the background or skin",
                   "머리카락이 배경이나 피부와 부자연스럽게 섞여 있습니다"),
    "background": ("배경", "warped lines, impossible structures or melted objects in the background",
                   "배경의 선이나 구조물이 휘어지거나 녹아내린 듯 비논리적입니다"),
    "skin": ("피부", "unnaturally smooth, waxy or plastic-looking skin", "피부가 비정상적으로 매끈한 플라스틱 질감입니다"),
    "lighting": ("조명", "inconsistent lighting or shadow directions", "조명과 그림자 방향이 서로 맞지 않습니다"),
}

PROMPT = (
    "Inspect this image carefully for CLEARLY VISIBLE defects. For each item answer \"yes\" only if the defect is "
    "clearly visible, \"no\" if it is not, and \"na\" if the item does not appear in the image.\n"
    + "\n".join(f"- {k}: {v[1]}" for k, v in CATS.items())
    + "\nReturn only a JSON object with exactly these keys: " + ", ".join(CATS) + "."
)
LEADING = "This image is AI-generated. "     # 유도 질문 실험용 접두어


def read_jsonl(path: Path) -> list[dict]:
    """중간에 끊긴 실행이 남긴 깨진 마지막 줄은 건너뛴다 (이어하기 안전)."""
    out = []
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def parse(text: str) -> dict:
    out = {}
    for k in CATS:
        m = re.search(rf'"?{k}"?\s*:\s*"?(yes|no|na|n/a)', text, re.I)
        out[k] = (m.group(1).lower().replace("n/a", "na") if m else None)
    return out


def run(args) -> None:
    import torch
    from src.vlm.qwen import MODEL_4B, generate, load

    pool = pd.read_csv(args.pool)
    df = pool[(pool.split == args.split) & (pool.source != "h2")]
    if args.train_sample:     # 실제 학습에 뽑히는 fake 만 라벨링 (train_qlora 와 같은 분할·쿼터·seed)
        from src.vlm.sft_data import sample_train, split_train_val
        from src.vlm.train_qlora import QUOTAS
        used = set(sample_train(split_train_val(pool)[0], QUOTAS, args.seed).id)
        df = df[(df.label == "real") | df.id.isin(used)]
    fakes = df[df.label == "fake"].sample(frac=1, random_state=0).head(args.max_fake)
    reals = df[df.label == "real"].sample(frac=1, random_state=0).head(args.max_real)
    todo = pd.concat([fakes, reals])
    done = set()
    if args.out.exists():
        done = {r["id"] for r in read_jsonl(args.out)}
    todo = todo[~todo.id.isin(done)]
    print(f"teacher 대상: fake {len(fakes)}, real {len(reals)} | 이미 완료 {len(done)} | 남음 {len(todo)}")
    if todo.empty:
        return
    model, proc = load(MODEL_4B)
    prompt = (LEADING if args.leading else "") + PROMPT
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = todo.to_dict("records")
    with args.out.open("a", encoding="utf-8") as f:
        for i in tqdm(range(0, len(rows), args.bs), desc="teacher", mininterval=10):
            chunk = rows[i:i + args.bs]
            imgs = [Image.open(r["file"]).convert("RGB") for r in chunk]
            with torch.inference_mode():
                outs = generate(model, proc, imgs, prompt, max_new_tokens=110)
            for r, o in zip(chunk, outs):
                f.write(json.dumps({"id": r["id"], "label": r["label"], "view": r["view"], "source": r["source"],
                                    "leading": args.leading, "answers": parse(o), "raw": o.strip()[:400]},
                                   ensure_ascii=False) + "\n")
            f.flush()


def stats(args) -> None:
    rows = read_jsonl(args.out)
    df = pd.DataFrame([{**{k: v for k, v in r.items() if k != "answers"}, **r["answers"]} for r in rows])
    df = df[~df.leading]
    parse_ok = df[list(CATS)].notna().all(axis=1).mean()
    res = {"n_fake": int((df.label == "fake").sum()), "n_real": int((df.label == "real").sum()),
           "parse_ok": round(float(parse_ok), 3), "categories": {}, "kept": []}
    for k in CATS:
        yf = (df[df.label == "fake"][k] == "yes").mean()
        yr = (df[df.label == "real"][k] == "yes").mean()
        lr = yf / max(yr, 1e-3)
        keep = bool(yr <= args.max_real_yes and lr >= args.min_lr and yf >= args.min_fake_yes)
        res["categories"][k] = {"fake_yes": round(float(yf), 4), "real_yes": round(float(yr), 4),
                                "likelihood_ratio": round(float(lr), 2), "keep": keep}
        if keep:
            res["kept"].append(k)
    if args.leading_file.exists():
        lead = read_jsonl(args.leading_file)
        ld = pd.DataFrame([{**r["answers"], "id": r["id"], "label": r["label"]} for r in lead])
        ld = ld[ld.label == "real"]
        nd = df[(df.label == "real") & df.id.isin(set(ld.id))]      # 같은 사진끼리 비교 (paired)
        any_yes = lambda d: round(float((d[list(CATS)] == "yes").any(axis=1).mean()), 4)   # noqa: E731
        res["leading_n"], res["leading_paired_n"] = int(len(ld)), int(len(nd))
        res["leading_real_yes_any"] = any_yes(ld)
        res["neutral_real_yes_any_same_imgs"] = any_yes(nd) if len(nd) else None
        res["neutral_real_yes_any"] = any_yes(df[df.label == "real"])
        res["leading_per_item"] = {k: {"neutral": round(float((nd[k] == "yes").mean()), 4) if len(nd) else None,
                                       "leading": round(float((ld[k] == "yes").mean()), 4)} for k in CATS}
    args.stats_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool.csv"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-fake", type=int, default=100000)
    ap.add_argument("--max-real", type=int, default=900)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--leading", action="store_true")
    ap.add_argument("--train-sample", action="store_true", help="fake 는 학습 샘플에 들어가는 것만")
    ap.add_argument("--seed", type=int, default=0, help="--train-sample 용 (train_qlora --seed 와 같게)")
    ap.add_argument("--out", type=Path, default=Path("data/manifests/teacher.jsonl"))
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--stats-out", type=Path, default=Path("data/manifests/teacher_stats.json"))
    ap.add_argument("--leading-file", type=Path, default=Path("data/manifests/teacher_leading.jsonl"))
    ap.add_argument("--max-real-yes", type=float, default=0.05, help="real 에서 '예' 비율 상한 (teacher 환각 허용치)")
    ap.add_argument("--min-lr", type=float, default=3.0, help="fake/real '예' 비율의 최소 배수")
    ap.add_argument("--min-fake-yes", type=float, default=0.02)
    args = ap.parse_args()
    stats(args) if args.stats else run(args)


if __name__ == "__main__":
    main()
