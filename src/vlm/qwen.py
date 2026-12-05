"""Qwen3-VL 공통 유틸: 로딩, 배치 추론, 다음 토큰 확률 기반 점수.

- 모델 카드: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct , https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- 이미지 패치 16, 2x2 merge -> 32px 당 시각 토큰 1개. 뷰 이미지는 미리 32 배수로 만들어 프로세서가 재리사이즈하지 않게 한다.
"""
from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

MODEL_4B = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_8B = "Qwen/Qwen3-VL-8B-Instruct"


def load(model_id: str, quant4: bool = False, adapter: str | None = None, device: str = "cuda"):
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device)
    if quant4:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"])   # 비전 인코더는 bf16 유지 (미세 흔적 보존)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    return model, proc


def messages(img: Image.Image, prompt: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]


def encode(proc, imgs: list[Image.Image], prompt: str | list[str], assistant_prefix: str = ""):
    """배치 인코딩. assistant_prefix: 생성 프롬프트 뒤에 강제로 붙일 응답 앞부분 (예: '{"판정": "')."""
    prompts = prompt if isinstance(prompt, list) else [prompt] * len(imgs)
    texts = [proc.apply_chat_template(messages(im, p), tokenize=False, add_generation_prompt=True) + assistant_prefix
             for im, p in zip(imgs, prompts)]
    return proc(text=texts, images=imgs, return_tensors="pt", padding=True)


def token_ids(proc, words: list[str]) -> list[int]:
    """각 단어의 '첫 토큰' id (앞 공백 유무 변형 포함, 중복 제거)."""
    ids = set()
    for w in words:
        for v in (w, " " + w):
            t = proc.tokenizer.encode(v, add_special_tokens=False)
            if t:
                ids.add(t[0])
    return sorted(ids)


@torch.no_grad()
def next_token_probs(model, proc, imgs, prompt, groups: dict[str, list[str]], assistant_prefix: str = "") -> list[dict]:
    """다음 토큰 분포에서 그룹별(예: yes/no) 확률 질량을 뽑아 그룹끼리 정규화."""
    inp = encode(proc, imgs, prompt, assistant_prefix).to(model.device)
    logits = model(**inp).logits[:, -1, :].float()
    probs = logits.softmax(-1)
    gid = {g: token_ids(proc, ws) for g, ws in groups.items()}
    out = []
    for i in range(len(imgs)):
        mass = {g: float(probs[i, ids].sum()) for g, ids in gid.items()}
        z = sum(mass.values()) or 1e-12
        out.append({**{g: m / z for g, m in mass.items()}, "_coverage": z})
    return out


@torch.no_grad()
def generate(model, proc, imgs, prompt, max_new_tokens: int = 256, assistant_prefix: str = "") -> list[str]:
    inp = encode(proc, imgs, prompt, assistant_prefix).to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
