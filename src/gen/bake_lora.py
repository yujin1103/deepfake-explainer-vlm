"""fp8 확산 모델 + kohya 형식 LoRA(lora_down / lora_up / alpha) -> LoRA 를 미리 합친 fp8 파일 (평가용 생성 전용, 12/7)

왜: Qwen-Image-Edit-2509(fp8 20GB)는 16GB VRAM 에 다 안 들어가 ComfyUI 가 일부를 RAM 에 두고(lowvram) 단계마다 GPU 로 옮긴다.
    이때 RAM 쪽 가중치에 걸린 LoRA(4단계 Lightning)를 매 단계 float32 로 다시 합치고 fp8 로 반올림해서, 그 임시 메모리로
    VRAM 이 넘쳐 공유 메모리로 새고 장당 9분 넘게 걸렸다 (Kontext 는 LoRA 가 없어 장당 20초).
    미리 합쳐 두면 Kontext 와 같은 조건(가중치 전송만)이 된다.
무엇: 출력은 입력과 텐서 이름·dtype·모양·순서·헤더가 같고, LoRA 가 걸린 가중치 값만 W + strength * alpha/rank * (up @ down)
      (float32 로 계산 -> fp8 로 '확률적 반올림'). 텐서 하나씩 읽고 써서 메모리는 거의 안 씀.
반올림 주의: LoRA 변화량은 가중치의 0.1% 수준인데 fp8(e4m3) 값 간격은 수 % 라서, 가장 가까운 값으로 반올림하면
      변화가 전부 원래 값으로 되돌아간다 (처음 시도에서 바뀐 원소 0%). ComfyUI 가 fp8 가중치에 LoRA 를 합칠 때처럼
      (comfy/float.py stochastic_rounding) 간격 안의 위치에 비례한 확률로 올리거나 내려 기댓값을 보존한다 (키마다 고정 시드).

    python -m src.gen.bake_lora BASE.safetensors LORA.safetensors OUT.safetensors
"""
from __future__ import annotations

import argparse
import json
import struct
import zlib

import torch
from safetensors import safe_open

DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
FP8_MAX = 448.0


def stochastic_round_e4m3(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """float32 -> float8_e4m3fn 확률적 반올림 (지수 편향 7, 가수 3비트, 최대 448, 부정규수 간격 2^-9)."""
    MB, BIAS = 3, 7
    sign, a = torch.sign(x), x.abs()
    exp = torch.clamp(torch.floor(torch.log2(a)) + BIAS, 0, 15)          # 0 이면 부정규수 (log2(0) = -inf -> 0)
    normal = exp > 0
    unit = torch.where(normal, 2.0 ** (exp - BIAS), torch.full_like(a, 2.0 ** (1 - BIAS)))
    m = torch.where(normal, (a / unit - 1.0) * 2 ** MB, a / 2.0 ** (1 - BIAS - MB))   # 간격 단위의 가수
    mf = torch.floor(m)                                                  # 소수 부분만큼의 확률로 한 칸 올림
    m = mf + (torch.rand(m.shape, generator=gen) < (m - mf)).to(m.dtype)  # (floor(m + rand) 는 float32 덧셈 반올림으로 정수도 가끔 올라감)
    v = torch.where(normal, unit * (1.0 + m / 2 ** MB), m * 2.0 ** (1 - BIAS - MB))
    return (sign * v).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)   # 표현 가능한 값이라 이 변환은 정확


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("lora")
    ap.add_argument("out")
    ap.add_argument("--prefix", default="model.diffusion_model.", help="LoRA 키 앞에 붙여야 base 키가 되는 접두어")
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()

    with safe_open(a.lora, "pt") as f:
        lora = {k: f.get_tensor(k) for k in f.keys()}
    mods = sorted(k[:-len(".lora_down.weight")] for k in lora if k.endswith(".lora_down.weight"))
    targets = {f"{a.prefix}{m}.weight": m for m in mods}

    with open(a.base, "rb") as fb, open(a.out, "wb") as fo:
        n = struct.unpack("<Q", fb.read(8))[0]
        raw = fb.read(n)
        header = json.loads(raw)
        missing = [t for t in targets if t not in header]
        assert not missing, f"base 에 없는 LoRA 대상 {len(missing)}개: {missing[:3]}"
        fo.write(struct.pack("<Q", n) + raw)            # 헤더 그대로 (dtype·모양이 같아 오프셋도 같음)
        start0 = 8 + n
        items = sorted(((k, v) for k, v in header.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])
        pos, done, rel = 0, 0, []
        for k, v in items:
            s, e = v["data_offsets"]
            assert s == pos, f"텐서 사이 빈 곳: {k} {s} != {pos}"
            fb.seek(start0 + s)
            buf = fb.read(e - s)
            if k in targets:
                m = targets[k]
                dt = DTYPES[v["dtype"]]
                w = torch.frombuffer(bytearray(buf), dtype=dt).reshape(v["shape"]).to(torch.float32)
                up, down = lora[f"{m}.lora_up.weight"].float(), lora[f"{m}.lora_down.weight"].float()
                alpha = lora.get(f"{m}.alpha")
                scale = (float(alpha) / down.shape[0]) if alpha is not None else 1.0
                delta = a.strength * scale * (up @ down)
                assert delta.shape == w.shape, f"{k}: delta {tuple(delta.shape)} != base {tuple(w.shape)}"
                rel.append((delta.norm() / w.norm().clamp_min(1e-12)).item())
                w = w + delta
                assert not torch.isnan(w).any(), k
                if dt == torch.float8_e4m3fn:
                    q = stochastic_round_e4m3(w, torch.Generator().manual_seed(zlib.crc32(k.encode())))
                else:
                    q = w.to(dt)
                out = q.contiguous().view(torch.uint8).numpy().tobytes()
                assert len(out) == e - s
                buf = out
                done += 1
            fo.write(buf)
            pos = e
    rel_t = torch.tensor(rel)
    print(f"합친 가중치 {done}/{len(targets)} | LoRA 변화량 / 원래 가중치 (노름 비): 평균 {rel_t.mean():.4f}, "
          f"최대 {rel_t.max():.4f} -> {a.out}")


if __name__ == "__main__":
    main()
