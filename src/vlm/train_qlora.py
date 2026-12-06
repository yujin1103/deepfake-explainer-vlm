"""Qwen3-VL QLoRA 미세조정 — 딥페이크 판정 + 근거 + 설명 JSON.

구성
  - 4-bit NF4 (LLM) + bf16 비전 인코더 (미세 흔적 보존: 비전은 양자화하지 않음)
  - LoRA: LLM(q,k,v,o,gate,up,down) + 비전 블록(qkv, proj, fc1, fc2) + merger
  - 손실: 응답 토큰만, '판정' 토큰은 가중치 w_verdict (긴 JSON 속에서 판정 신호가 묻히지 않게)
  - 증강: 모든 샘플 JPEG(80~95) / p_sns 확률로 SNS 세탁 (처리 흔적 필드는 실제 적용한 것으로 기록)
          / v5: p_edit 확률로 보정 필터(평가용 phoneedit 과 다른 알고리즘, 별도 난수열)
  - 배치 1 + gradient accumulation (이미지 크기가 제각각), gradient checkpointing
  - 중간 체크포인트/이어하기 지원, 매 log_every 스텝 loss·판정 정확도 기록, 끝나면 val AUC

    python -m src.vlm.train_qlora --model Qwen/Qwen3-VL-4B-Instruct --max-steps 6 --tag smoke4b   # smoke
    python -m src.vlm.train_qlora --tag main8b                                                    # 본 학습
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from src.vlm.qwen import MODEL_8B, load
from src.vlm.sft_data import (VERDICT, augment, build_target, encode_train, load_evidence, sample_train,
                              split_train_val)

LORA_TARGET = (r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
               r"|visual.*\.(qkv|attn\.proj|linear_fc1|linear_fc2))$")

QUOTAS = {  # (source:view) -> 최대 샘플 수. real/fake, crop/full 균형을 맞춘 값
    "archive:crop": 1300, "capstone:crop": 650, "h1_klein:crop": 350, "h2:crop": 600,
    "cc12m_real:crop": 200, "julien_train_real:crop": 200,
    "capstone:full": 350, "h1_klein:full": 650,
    "cc12m_real:full": 600, "julien_train_real:full": 500,
    "h1c_klein:crop": 0, "h1c_klein:full": 0,     # v1 재현성: 나중에 풀에 추가된 소스는 v1 에 안 들어가게
    "default": 0,                                 # (v1 소스는 전부 위에 명시돼 있어 결과 동일)
}
# v2: v1 이 '우리 템플릿 프롬프트의 내용'을 fake 단서로 외운 문제 대응 — real 캡션으로 만든 fake(h1c_klein)를 넣고
#     같은 내용 분포의 real(CC12M)도 늘린다. 템플릿 fake 비중은 줄인다. 테스트 세트는 v1 과 동일 + 캡션 세트.
QUOTAS_V2 = {
    "archive:crop": 1000, "cc12m_real:crop": 450, "cc12m_real:full": 800,   # 캡션 klein 크롭이 ~155 뿐 -> crop real:fake ≈ 1,650:1,415
    "julien_train_real:crop": 200, "julien_train_real:full": 700,   # full 뷰 real:fake ≈ 1,500:1,450 (#43)
    "capstone:crop": 500, "capstone:full": 300, "h1_klein:crop": 250, "h1_klein:full": 400, "h2:crop": 600,
    "h1c_klein:crop": 700, "h1c_klein:full": 900,
    "default": 0,                                 # 명시 안 한 소스(나중에 추가될 v3 소스)는 v2 에 안 들어가게
}
# v3: v2 + ① 생성기 다양성 — Treasure 의 '다른' 오픈 생성기 7종(테스트 생성기와 겹치지 않음, Z-Image 계열 VAE 를 쓰는
#     생성기도 제외) ② 정렬 쌍(aligned pair) — 학습 real 뷰를 생성기 VAE 로 인코딩·디코딩만 한 fake: 내용은 완전히 같고
#     디코더의 업샘플링 흔적만 다름 -> 내용 지름길을 원천 차단 (Rajan et al., ICLR 2025). real 도 늘려 균형.
QUOTAS_V3 = {
    "archive:crop": 1500, "cc12m_real:crop": 480, "cc12m_real:full": 850,
    "julien_train_real:crop": 450, "julien_train_real:full": 1000,
    "capstone:crop": 400, "capstone:full": 200, "h1_klein:crop": 200, "h1_klein:full": 250, "h2:crop": 600,
    "h1c_klein:crop": 550, "h1c_klein:full": 550,
    "aligned_vae:crop": 450, "aligned_vae:full": 400,
    # Treasure 는 얼굴이 작아 크롭 뷰(확대 금지 -> 얼굴 박스 ≥ 384px)가 생성기당 50장 안팎뿐 -> 대부분 full 뷰.
    # full 뷰 real 은 출처 한계로 ~1,850 이 최대라, fake full 합계를 ~2,100 으로 맞춤 (뷰별 real:fake ≈ 50:50, #43)
    "treasure_train_*:crop": 100, "treasure_train_*:full": 100,
    "default": 0,
}
# v4: v3 - VAE 정렬 쌍. v3 검증에서 VAE 쌍 fake 탐지 0% (P 중앙값 0.17 ≈ 아카이브 real 0.18) -> JPEG 증강·32px 토큰
#     설정에서는 디코더 흔적이 남지 않아 '같은 그림에 다른 정답'인 잡음이 됐고, real 점수를 전반적으로 끌어올려
#     보정앱 편집 real 오판 3% -> 20% (#45). 쌍만 빼고 나머지는 v3 그대로 (crop 균형용으로 아카이브 1500 -> 1050).
QUOTAS_V4 = {**QUOTAS_V3, "aligned_vae:crop": 0, "aligned_vae:full": 0, "archive:crop": 1050}
# v6: v4 + 구세대 상용 3종 (Midjourney V6.1 / Seedream 3.0 / sora-image; 가용 crop 53~87, full 206~290 -> crop 은 전부).
#     full real 은 출처 한계로 거의 최대라 fake 비율 crop 48% / full 53% (v3 수준) 로 맞춤: 아카이브 crop +150, julien full +60.
QUOTAS_V6 = {**QUOTAS_V4, "treasure_prev_*:crop": 150, "treasure_prev_*:full": 150,
             "archive:crop": 1200, "julien_train_real:full": 1060}
# v7: v6 + OpenFake core/train (scripts/dl_v7.sh). 최신 사진풍 생성기에 약한 문제(2026 테스트: Ideogram 4 19%, Krea 2 60%) 대응.
#   ① 티 나는 예전 생성기(SD 1.x/2.x, SDXL 기본·Turbo 등)는 적게, 최신 사진풍 생성기·실사풍 파인튜닝은 많이 (아래 위에서부터 먼저 맞는 키)
#   ② 새 실제 사진 출처(LAION·Pexels)로 실제 쪽도 늘림  ③ 어려운 예제 우선 (HARD_SETS, score_hardness.py)
QUOTAS_V7 = {
    **QUOTAS_V6,
    # 장면(full) 뷰는 실제 사진 출처가 한정적(OpenFake 실제 full 340장 추가가 최대) -> AI full 을 늘리면 뷰별 클래스 비율이
    # 63% 까지 치우침 (#43 의 '이 뷰면 AI 쪽' 사전확률). 우리 데이터의 예전 생성기(klein·SDXL) full 을 줄여 자리를 만들고
    # OpenFake full 상한도 낮춰 AI full ≈ 52~53% 로 맞춤 (dry-run 으로 확인). 얼굴(crop) 뷰는 그대로도 균형.
    "capstone:full": 120, "h1_klein:full": 150, "h1c_klein:full": 350,
    "treasure_train_*:full": 80, "treasure_prev_*:full": 120,
    # 예전·티 나는 생성기: 소수만 (다양성 유지용)
    "oftrain_fake_sd-1*:full": 12, "oftrain_fake_sd-1*:crop": 15,
    "oftrain_fake_sd-2*:full": 12, "oftrain_fake_sd-2*:crop": 15,
    "oftrain_fake_stable-diffusion-*:full": 8, "oftrain_fake_stable-diffusion-*:crop": 10,
    "oftrain_fake_sdxl:full": 12, "oftrain_fake_sdxl:crop": 15,
    "oftrain_fake_sdxl-turbo*:full": 5, "oftrain_fake_sdxl-turbo*:crop": 5,
    "oftrain_fake_sd-turbo*:full": 5, "oftrain_fake_sd-turbo*:crop": 5,
    "oftrain_fake_sd-xl-*:full": 5, "oftrain_fake_sd-xl-*:crop": 5,
    "oftrain_fake_tiny-*:full": 0, "oftrain_fake_tiny-*:crop": 0,
    "oftrain_fake_playground*:full": 12, "oftrain_fake_playground*:crop": 10,
    "oftrain_fake_kolors*:full": 12, "oftrain_fake_kolors*:crop": 10,
    # 실사풍 파인튜닝 (예전 구조지만 사진처럼 보이게 학습된 것)
    "oftrain_fake_sdxl-*:full": 30, "oftrain_fake_sdxl-*:crop": 35,
    "oftrain_fake_realvis*:full": 30, "oftrain_fake_realvis*:crop": 35,
    "oftrain_fake_realistic*:full": 30, "oftrain_fake_realistic*:crop": 35,
    "oftrain_fake_amateur*:full": 30, "oftrain_fake_amateur*:crop": 35,
    # 최신·사진풍 생성기: 많이
    "oftrain_fake_flux*:full": 60, "oftrain_fake_flux*:crop": 50,
    "oftrain_fake_gpt-image*:full": 60, "oftrain_fake_gpt-image*:crop": 50,
    "oftrain_fake_dalle*:full": 60, "oftrain_fake_dalle*:crop": 50,
    "oftrain_fake_ideogram*:full": 60, "oftrain_fake_ideogram*:crop": 50,
    "oftrain_fake_hidream*:full": 60, "oftrain_fake_hidream*:crop": 50,
    "oftrain_fake_imagen*:full": 60, "oftrain_fake_imagen*:crop": 50,
    "oftrain_fake_grok*:full": 60, "oftrain_fake_grok*:crop": 50,
    "oftrain_fake_mystic*:full": 60, "oftrain_fake_mystic*:crop": 50,
    "oftrain_fake_chroma*:full": 60, "oftrain_fake_chroma*:crop": 50,
    "oftrain_fake_sd-3*:full": 60, "oftrain_fake_sd-3*:crop": 50,
    "oftrain_fake_midjourney*:full": 60, "oftrain_fake_midjourney*:crop": 50,
    "oftrain_fake_*:full": 20, "oftrain_fake_*:crop": 25,          # 그 밖의 생성기
    # 새 실제 사진 출처 (가용분 전부)
    "oftrain_real_*:full": 700, "oftrain_real_*:crop": 350,
}
# v8: v7 + 부분 편집 보강 — v7 에서 부분 편집 비중이 6.2 -> 5.2% 로 줄며 탐지가 44 -> 35% 로 떨어졌다 (results 9.2절).
#   학습 분할 원본만 써서 새로 만든 FLUX.2-klein 400 (h2b) + FLUX.1 Kontext [dev] 400 (h2k, 다른 계열의 편집 모델).
#   얼굴(crop) 뷰 AI 가 800 늘어 클래스 비율이 58% 로 치우치지 않게 아카이브 실제 crop 을 1,200 -> 2,000 으로 (#43·#65). 나머지는 v7 과 같음
QUOTAS_V8 = {**QUOTAS_V7, "h2b:crop": 400, "h2k:crop": 400, "archive:crop": 2000}
QUOTA_SETS = {"v1": QUOTAS, "v2": QUOTAS_V2, "v3": QUOTAS_V3, "v4": QUOTAS_V4, "v6": QUOTAS_V6, "v7": QUOTAS_V7,
              "v8": QUOTAS_V8}
# 어려운 예제 우선 비율 (--hardness 를 줄 때만): AI 사진은 학습 전 모델이 '실제'라고 본 것, 실제 사진은 'AI'라고 본 것
HARD_SETS = {"v7": {"oftrain_fake_*:*": 0.7, "oftrain_real_*:*": 0.5}}
HARD_SETS["v8"] = HARD_SETS["v7"]


def forward_loss(model, e, device, w_verdict_on: bool):
    T = e.labels.shape[1]
    P = int((e.labels[0] == -100).sum())
    keep = T - P + 1                                  # 타깃 길이 + 1 개 위치의 logits 만 (메모리 절약)
    out = model(input_ids=e.input_ids.to(device), attention_mask=e.attention_mask.to(device),
                pixel_values=e.pixel_values.to(device), image_grid_thw=e.image_grid_thw.to(device),
                logits_to_keep=keep)
    logits = out.logits[0, :-1].float()               # 위치 P-1 .. T-2 -> 토큰 P .. T-1 예측
    tgt = e.labels[0, P:].to(device)
    w = e.weights[0, P:].to(device) if w_verdict_on else torch.ones_like(tgt, dtype=torch.float)
    ce = F.cross_entropy(logits, tgt, reduction="none")
    loss = (ce * w).sum() / w.sum()
    vi = e.verdict_pos - P
    vacc = float(logits[vi].argmax() == tgt[vi]) if 0 <= vi < len(tgt) else float("nan")
    return loss, vacc


@torch.no_grad()
def val_auc(model, proc, val: pd.DataFrame, device, n: int = 300) -> dict:
    from sklearn.metrics import roc_auc_score
    from src.vlm.evaluate import condition_image, score_pfake
    from src.data.common import sample_per_group
    v = sample_per_group(val, "label", n // 2)
    # 학습 입력은 항상 JPEG 이력이 있으므로 검증도 같은 조건(jpeg90)으로 — PNG 원본 그대로 넣으면 분포가 다름
    p = score_pfake(model, proc, [condition_image(f, "jpeg90", vw, i) for f, vw, i in zip(v.file, v.view, v.id)], bs=4)
    y = (v.label == "fake").astype(int).values
    return {"val_auc": float(roc_auc_score(y, p)), "val_acc@0.5": float(((np.array(p) >= 0.5) == y).mean()), "n": len(v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_8B)
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool.csv"))
    ap.add_argument("--teacher", type=Path, default=Path("data/manifests/teacher.jsonl"))
    ap.add_argument("--teacher-stats", type=Path, default=Path("data/manifests/teacher_stats.json"))
    ap.add_argument("--tag", default="main8b")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer step 상한 (smoke 용)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--w-verdict", type=float, default=5.0)
    ap.add_argument("--p-sns", type=float, default=0.35)
    ap.add_argument("--p-edit", type=float, default=0.0, help="v5 보정 필터 증강 확률 (0 이면 v1~v4 와 동일)")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--save-every", type=int, default=100, help="optimizer step 단위")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--quota-set", choices=list(QUOTA_SETS), default="v1")
    ap.add_argument("--hardness", type=Path, default=None,
                    help="score_hardness.py 출력 csv (id, p_zs) -> HARD_SETS[quota-set] 비율로 어려운 예제 우선 (v7)")
    args = ap.parse_args()

    out = Path("outputs/train") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    (out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2, ensure_ascii=False), encoding="utf-8")

    pool = pd.read_csv(args.pool)
    tr_all, val = split_train_val(pool)
    hardness = pd.read_csv(args.hardness).set_index("id").p_zs if args.hardness else None
    tr = sample_train(tr_all, QUOTA_SETS[args.quota_set], args.seed, hardness, HARD_SETS.get(args.quota_set))
    evidence = load_evidence(args.teacher, args.teacher_stats)
    print("train (source x view x label):")
    print(tr.groupby(["source", "view", "label"]).size().to_string())
    print(f"train={len(tr)} (real {int((tr.label == 'real').sum())} / fake {int((tr.label == 'fake').sum())}) "
          f"| val={len(val)} | teacher 근거 보유 fake={sum(1 for i in tr.id if evidence.get(i))}")
    tr.to_csv(out / "train_rows.csv", index=False, encoding="utf-8-sig")

    model, proc = load(args.model, quant4=True, device="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    # bf16 비전 층에 붙은 LoRA 는 bf16 으로 생성됨 -> bf16 AdamW 는 작은 업데이트가 소실되므로 fp32 로 (forward 는 autocast)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"

    rows = tr.to_dict("records")
    total_micro = int(len(rows) * args.epochs)
    total_steps = math.ceil(total_micro / args.accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
        total_micro = total_steps * args.accum
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warm = max(1, int(total_steps * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))

    start_micro = 0
    ck = out / "last"
    if (ck / "state.pt").exists():                        # 이어하기
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        st = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start_micro = st["micro"]
        print(f"resume from micro-step {start_micro}")

    log = (out / "log.jsonl").open("a", encoding="utf-8")
    model.train()
    t0, run_loss, run_acc, n_acc, n_loss = time.time(), 0.0, 0.0, 0, 0
    order = [rows[i % len(rows)] for i in range(total_micro)]
    for micro in range(start_micro, total_micro):
        r = order[micro]
        rng = random.Random(args.seed * 1_000_003 + micro)
        erng = random.Random(f"edit:{args.seed}:{micro}") if args.p_edit > 0 else None
        im, op = augment(r, rng, args.p_sns, args.p_edit, erng)
        target = build_target(r, evidence.get(r["id"], []), op)
        e = encode_train(proc, im, target, VERDICT[r["label"]], args.w_verdict)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, vacc = forward_loss(model, e, device, True)
        (loss / args.accum).backward()
        run_loss += loss.item(); n_loss += 1
        if not math.isnan(vacc):
            run_acc += vacc; n_acc += 1
        if (micro + 1) % args.accum == 0 or micro + 1 == total_micro:   # 마지막 자투리 누적분도 반영
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step = math.ceil((micro + 1) / args.accum)
            if step % args.log_every == 0 or step == total_steps:
                el = time.time() - t0
                rec = {"step": step, "of": total_steps, "loss": run_loss / max(1, n_loss),
                       "verdict_acc": run_acc / max(1, n_acc), "lr": sched.get_last_lr()[0],
                       "sec_per_sample": el / ((micro + 1 - start_micro) or 1),
                       "vram_gb": torch.cuda.max_memory_allocated() / 1e9}
                log.write(json.dumps(rec) + "\n"); log.flush()
                eta = rec["sec_per_sample"] * (total_micro - micro - 1) / 60
                print(f"step {step}/{total_steps} loss {rec['loss']:.4f} vacc {rec['verdict_acc']:.3f} "
                      f"lr {rec['lr']:.2e} {rec['sec_per_sample']:.2f}s/sample vram {rec['vram_gb']:.1f}GB eta {eta:.0f}min",
                      flush=True)
                run_loss, run_acc, n_acc, n_loss = 0.0, 0.0, 0, 0
            if step % args.save_every == 0 or step == total_steps:
                ck.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ck)
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "micro": micro + 1}, ck / "state.pt")
    model.save_pretrained(out / "adapter")
    print(f"saved adapter -> {out / 'adapter'} ({(time.time() - t0) / 60:.1f} min)")
    if not args.no_val and len(val):
        model.eval()
        res = val_auc(model, proc, val, device)
        print("val:", res)
        (out / "val.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
