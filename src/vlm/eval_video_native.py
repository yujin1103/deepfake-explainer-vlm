"""동영상을 '그대로' 넣어 판정 — 프레임을 한 장씩 따로 매기는 eval_video.py 와 비교 (추가 학습 없음).

Qwen3-VL 은 동영상 입력(프레임 묶음 + 시간 표시)을 직접 받는다. 우리 LoRA 는 사진으로만 학습했으므로,
같은 어댑터·같은 질문으로 동영상 모드에서도 판정이 되는지, 시간 정보를 써서 더 나아지는지를 본다.
  - 클립 목록·프레임 위치는 eval_video.py 와 같다 (같은 seed, 앞뒤 5% 제외 균등 추출). 프레임 수만 기본 16 (짝수, 2장이 시간 패치 1개)
  - 프레임마다 학습 뷰 모양(explain.make_view) -> JPEG 90 -> 첫 프레임 크기로 맞춰 하나의 동영상으로
  - P(AI) = '{"판정": "' 다음 토큰의 AI / 실제 확률 (score_pfake 와 같은 방식)
  - 같은 클립의 프레임 평균 점수(--frame-clips: eval_video 의 clips.csv)와 AUC 를 나란히 비교 (전체 / test 절반)

    python -m src.vlm.eval_video_native --op configs/operating_point.json --frame-clips outputs/eval_video/v7/clips.csv \
        --out outputs/eval_video_native/v7
    python -m src.vlm.eval_video_native --df26 data/external/df26 --op ... --frame-clips outputs/eval_video/v7_df26/clips.csv --out ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def video_inputs(proc, frames, fps: float, prompt: str, prefix: str):
    """프레임(PIL, 같은 크기) 묶음 -> Qwen3-VL 동영상 입력. 모델 카드의 qwen_vl_utils 사용법을 따른다."""
    from qwen_vl_utils import process_vision_info
    msgs = [{"role": "user", "content": [{"type": "video", "video": frames, "sample_fps": fps},
                                         {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
    images, videos, kw = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    metas = None
    if videos is not None:
        videos, metas = map(list, zip(*videos))
    return proc(text=[text], images=images, videos=videos, video_metadata=metas, return_tensors="pt", do_resize=False, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ivy", type=Path, default=Path("data/external/ivyfake"))
    ap.add_argument("--veo", type=Path, default=Path("data/external/shareveo3"))
    ap.add_argument("--df26", type=Path, default=None)
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--frame-clips", type=Path, required=True, help="같은 어댑터의 eval_video clips.csv (프레임 평균 점수)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-fake-per-src", type=int, default=25)
    ap.add_argument("--n-veo", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--explain", type=int, default=12, help="설명 JSON 을 생성해 볼 클립 수 (실제·AI 반반)")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞의 N 클립만")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    from src.vlm.eval_video import list_clips, list_df26, split_half
    from src.vlm.evaluate import VERDICT_PREFIX, _verdict_token_ids
    from src.vlm.explain import make_view, sample_frames, to_view
    from src.vlm.qwen import load
    from src.vlm.sft_data import PROMPT

    op = json.loads(args.op.read_text(encoding="utf-8"))
    clips = (list_df26(args.df26) if args.df26 else
             list_clips(args.ivy, args.veo, args.n_real, args.n_fake_per_src, args.n_veo, args.seed))
    if args.limit:
        clips = clips.groupby("label", group_keys=False).head(args.limit // 2)
    model, proc = load(args.model, quant4=True, adapter=op["adapter"])
    a, r_ = _verdict_token_ids(proc)
    args.out.mkdir(parents=True, exist_ok=True)
    recs, expl = [], []
    want = {"real": args.explain // 2, "fake": args.explain - args.explain // 2}
    for k, c in enumerate(clips.itertuples()):
        try:
            frames, times = sample_frames(c.file, args.frames)
        except Exception as e:
            recs.append({"file": c.file, "label": c.label, "source": c.source, "error": str(e)[:200]})
            continue
        views = [to_view(make_view(f)[0], "jpeg90", f"{Path(c.file).stem}:{t:.2f}") for f, t in zip(frames, times)]
        size = views[0].size
        views = [v if v.size == size else v.resize(size) for v in views]
        fps = (len(times) - 1) / max(times[-1] - times[0], 1e-3)
        inp = video_inputs(proc, views, fps, PROMPT, VERDICT_PREFIX).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**inp).logits[:, -1, :].float()
        p = float(torch.stack([lg[:, a], lg[:, r_]], -1).softmax(-1)[0, 0])
        recs.append({"file": c.file, "label": c.label, "source": c.source, "p_video": p, "view_wh": f"{size[0]}x{size[1]}",
                     "n_tokens": int(inp["input_ids"].shape[1]), "split": split_half(c.file)})
        if want.get(c.label, 0) > 0:                               # 동영상 모드 설명 몇 개
            want[c.label] -= 1
            inp2 = video_inputs(proc, views, fps, PROMPT, "").to(model.device)
            with torch.no_grad():
                out = model.generate(**inp2, max_new_tokens=320, do_sample=False)
            expl.append({"file": c.file, "label": c.label, "source": c.source, "p_video": p,
                         "raw": proc.batch_decode(out[:, inp2["input_ids"].shape[1]:], skip_special_tokens=True)[0]})
        if k % 50 == 0:
            print(f"{k}/{len(clips)} clips p={p:.3f} tokens={recs[-1]['n_tokens']}", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(args.out / "clips.csv", index=False, encoding="utf-8-sig")
    with open(args.out / "explanations.jsonl", "w", encoding="utf-8") as f:
        for e in expl:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    fr = pd.read_csv(args.frame_clips)[["file", "p_mean"]]
    m = df[df.p_video.notna()].merge(fr, on="file", how="inner") if "p_video" in df else pd.DataFrame()
    lo, hi = op["real_below"], op["ai_from"]
    tag = Path(op["adapter"]).parent.name
    lines = [f"# 동영상 그대로 넣기 vs 프레임 따로 매기기 ({tag}, {'DF26' if args.df26 else 'Ivy·ShareVeo'}, 프레임 {args.frames}장)", "",
             f"- 같은 클립 {len(m)}개 (실제 {int((m.label == 'real').sum())} / AI {int((m.label == 'fake').sum())}), 추가 학습 없음", ""]
    if len(m) and m.label.nunique() == 2:
        y = (m.label == "fake").astype(int)
        t = m.split == "test"
        lines += ["| 방식 | AUC (전체) | AUC (test 절반) |", "|---|---:|---:|",
                  f"| 프레임 8장 따로 매겨 평균 (eval_video) | {roc_auc_score(y, m.p_mean):.3f} | {roc_auc_score(y[t], m.p_mean[t]):.3f} |",
                  f"| 동영상 그대로 ({args.frames}프레임, 시간 정보 포함) | {roc_auc_score(y, m.p_video):.3f} | {roc_auc_score(y[t], m.p_video[t]):.3f} |",
                  "", "| 출처 | 라벨 | 클립 | 프레임 평균 AI% | 동영상 그대로 AI% | P 중앙값 (평균 → 동영상) |", "|---|---|---:|---:|---:|---|"]
        for (src, lab), d in m.groupby(["source", "label"]):
            lines.append(f"| {src} | {lab} | {len(d)} | {(d.p_mean >= hi).mean() * 100:.1f} | {(d.p_video >= hi).mean() * 100:.1f} | "
                         f"{d.p_mean.median():.3f} → {d.p_video.median():.3f} |")
        lines += ["", f"(AI% 는 이미지용 문턱 {hi} 기준. 동영상 모드는 그 문턱에 맞춰 보정하지 않았으므로 AUC 로 비교한다)"]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
