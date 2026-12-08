"""딥페이크 설명 VLM — 사진이 AI로 생성·편집됐는지 판정하고 근거를 설명한다 (최종 모델 v8).

Qwen3-VL-8B-Instruct (4-bit) 위에 v8 LoRA 어댑터를 얹어 쓴다.
  P(AI) : 답의 첫머리 '{"판정": "' 다음에 'AI 생성'이 나올 확률 ('실제 사진'과 둘만 놓고 정규화)
  판정  : P(AI) < 0.5 실제 사진 / 0.5 ~ 0.679 판단 보류 / 0.679 이상 AI 생성
          (0.679 = 검증용 실제 사진의 오판이 약 2%가 되는 임계값. 테스트 데이터는 쓰지 않고 정함)
  설명  : 모델이 만든 JSON (조작 유형, 근거 부위·위치, 처리 흔적, 설명)
전처리는 학습·평가 때와 같다: 얼굴 중심 세로/정사각 크롭 -> 긴 변 768 이하 -> JPEG 90 -> 32 배수.

    python predict.py --adapter v8_adapter 사진1.jpg 사진2.png
"""
from __future__ import annotations

import argparse
import io
import json

import torch
from PIL import Image, ImageOps

BASE = "Qwen/Qwen3-VL-8B-Instruct"
REAL_BELOW, AI_FROM = 0.5, 0.679
PROMPT = (
    "이 이미지가 AI로 생성되었거나 일부가 AI로 편집되었는지 분석하세요. "
    "다음 JSON 형식으로만 답하세요: "
    '{"판정": "AI 생성" 또는 "실제 사진", "조작 유형": "전체 생성", "부분 편집", "없음" 중 하나, '
    '"근거": [{"부위": ..., "위치": [x1, y1, x2, y2] (0~1000 좌표, 부분 편집일 때만), "관찰": ...}], '
    '"처리 흔적": ..., "설명": ...}'
)
PREFIX = '{"판정": "'
BUCKETS = [(768, 768), (608, 768), (576, 768)]   # 학습 때 쓴 이미지 모양 (가로, 세로): 1:1, 4:5, 3:4
VIEW_SIZES = {(384, 384), *BUCKETS}               # 이미 이 크기면 크롭하지 않음 (평가용 이미지)
_mtcnn = None


def load(base: str, adapter: str):
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            llm_int8_skip_modules=["visual", "lm_head"])   # 비전 인코더는 4-bit 로 줄이지 않음
    model = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            device_map="cuda", quantization_config=q4)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    proc = AutoProcessor.from_pretrained(base)
    proc.tokenizer.padding_side = "left"
    return model, proc


def find_face(mtcnn, im: Image.Image):
    """가장 큰 얼굴 상자 (신뢰도 0.95 이상). 큰 사진은 줄여서 찾고 좌표만 되돌린다."""
    W, H = im.size
    s = min(1.0, 1280 / max(W, H))
    small = im.resize((round(W * s), round(H * s)), Image.BILINEAR) if s < 1 else im
    boxes, probs = mtcnn.detect(small)
    if boxes is None:
        return None
    cand = [b / s for b, p in zip(boxes, probs) if p is not None and p >= 0.95]
    return max(cand, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if cand else None


def make_view(im: Image.Image) -> Image.Image:
    """얼굴을 가운데에 두고 학습 때와 같은 모양으로 자른 뒤 세로 768 로 줄인다 (확대는 하지 않음)."""
    global _mtcnn
    if im.size in VIEW_SIZES:
        return im
    if _mtcnn is None:
        from facenet_pytorch import MTCNN
        _mtcnn = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    face = find_face(_mtcnn, im)
    W, H = im.size
    cx, cy = ((face[0] + face[2]) / 2, (face[1] + face[3]) / 2) if face is not None else (W / 2, H / 2)
    tw, th = min(BUCKETS, key=lambda b: abs(b[0] / b[1] - W / H))   # 가로 사진은 1:1
    ar = tw / th
    cw, ch = (H * ar, H) if W / H > ar else (W, W / ar)
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - ch / 2, 0), H - ch)
    crop = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
    if ch >= th:
        return crop.resize((tw, th), Image.LANCZOS)
    return crop.resize((max(32, int(cw) // 32 * 32), max(32, int(ch) // 32 * 32)), Image.LANCZOS)


def jpeg90(v: Image.Image) -> Image.Image:
    """긴 변 768 이하로 줄이고 JPEG 90 으로 한 번 저장한 뒤 32 배수로 맞춘다 (평가 기본 조건과 같음)."""
    w, h = v.size
    s = 768 / max(w, h)
    if s < 1:
        v = v.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC, reducing_gap=2.0)
    buf = io.BytesIO()
    v.convert("RGB").save(buf, format="JPEG", quality=90, subsampling=2, optimize=False)
    buf.seek(0)
    v = Image.open(buf)
    v.load()
    v = v.convert("RGB")
    w, h = v.size
    w2, h2 = max(32, w // 32 * 32), max(32, h // 32 * 32)
    return v if (w2, h2) == (w, h) else v.resize((w2, h2), Image.BICUBIC)


def encode(proc, im: Image.Image, prefix: str = ""):
    msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
    return proc(text=[text], images=[im], return_tensors="pt", padding=True)


@torch.no_grad()
def p_ai(model, proc, im: Image.Image) -> float:
    tok = proc.tokenizer
    n0 = len(tok(PREFIX, add_special_tokens=False).input_ids)
    a = tok(PREFIX + "AI 생성", add_special_tokens=False).input_ids[n0]
    r = tok(PREFIX + "실제 사진", add_special_tokens=False).input_ids[n0]
    inp = encode(proc, im, PREFIX).to(model.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(**inp).logits[:, -1, :].float()
    return float(torch.stack([lg[0, a], lg[0, r]]).softmax(-1)[0])


@torch.no_grad()
def explain(model, proc, im: Image.Image) -> dict:
    inp = encode(proc, im).to(model.device)
    out = model.generate(**inp, max_new_tokens=320, do_sample=False)
    text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    s, e = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[s:e + 1]) if 0 <= s < e else {"raw": text}
    except json.JSONDecodeError:
        return {"raw": text}


def verdict(p: float) -> str:
    if p >= AI_FROM:
        return "AI 생성"
    return "실제 사진" if p < REAL_BELOW else "판단 보류"


def main() -> None:
    ap = argparse.ArgumentParser(description="딥페이크 설명 VLM (v8): 사진 판정 + 근거 설명")
    ap.add_argument("images", nargs="+", help="사진 파일 (jpg, png 등)")
    ap.add_argument("--adapter", default="v8_adapter", help="v8 LoRA 어댑터 폴더")
    ap.add_argument("--base", default=BASE, help="기반 모델 (Hugging Face 이름)")
    ap.add_argument("--no-explain", action="store_true", help="판정만 (설명 생성을 건너뛰어 빠름)")
    args = ap.parse_args()

    model, proc = load(args.base, args.adapter)
    for path in args.images:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")   # 폰 사진의 회전 정보 반영
        v = jpeg90(make_view(im))
        p = p_ai(model, proc, v)
        res = {"image": path, "P(AI)": round(p, 4), "판정": verdict(p)}
        if res["판정"] == "판단 보류":
            res["주의"] = "확신이 낮아 판정을 보류함. 아래 설명은 참고용"
        if not args.no_explain:
            res["설명"] = explain(model, proc, v)
            said = res["설명"].get("판정")
            if res["판정"] != "판단 보류" and said and said != res["판정"]:   # 0.5 근처에서 드물게 엇갈림
                res["주의"] = f"설명 속 판정('{said}')이 점수 판정과 달라 설명은 참고용"
        print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
