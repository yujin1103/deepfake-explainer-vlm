"""H1: 고품질 '일상 사진' fake 생성 — ComfyUI API 로 Z-Image / FLUX.2-klein-4B 구동.

예전 생성 설정(15 step, Euler, cfg 4.5, SDXL Lightning 위주, 전신 구도)과 달리
모델별 권장 설정 + 1MP 해상도 + 얼굴 중심 구도로 만든다.

사용 (cv 컨테이너 안, comfyui 서비스가 떠 있어야 함):
    python -m src.gen.generate_h1 --model zimage --n 4 --tag smoke     # smoke
    python -m src.gen.generate_h1 --model zimage --n 600                # 본 생성 (이어하기 지원)
    python -m src.gen.generate_h1 --model klein  --n 600
    python -m src.gen.generate_h1 --model klein  --n 1650 --tag h1c --prompt-source cc12m   # real 캡션 프롬프트 (v2)
결과: data/generated/<tag>/<model>/*.png  +  meta.jsonl (프롬프트·seed·설정)
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path

import requests

from src.gen.prompts import NEGATIVE, caption_prompt, load_captions, make_prompt

COMFY = "http://comfyui:8188"

MODELS = {
    # Z-Image (base, 비증류): 공식 템플릿 계열 설정 — AuraFlow shift + res_multistep, CFG 사용
    "zimage": dict(unet="z_image_bf16.safetensors", clip="qwen_3_4b_fp8_mixed.safetensors", clip_type="lumina2",
                   vae="ae.safetensors", steps=30, cfg=4.0, shift=3.0, sampler="res_multistep", scheduler="simple"),
    # FLUX.2-klein-4B (증류): 4 step, CFG 1 (negative 무시됨)
    "klein": dict(unet="flux-2-klein-4b.safetensors", clip="qwen_3_4b_fp8_mixed.safetensors", clip_type="flux2",
                  vae="flux2-vae.safetensors", steps=4, cfg=1.0, sampler="euler"),
}


def wf_zimage(c: dict, pos: str, neg: str, seed: int, w: int, h: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": c["unet"], "weight_dtype": c.get("weight_dtype", "default")}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": c["shift"]}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": c["clip"], "type": c["clip_type"], "device": c.get("te_device", "default")}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": pos}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": neg}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": seed, "steps": c["steps"], "cfg": c["cfg"], "sampler_name": c["sampler"],
            "scheduler": c["scheduler"], "denoise": 1.0}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": c["vae"]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["8", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }


def wf_klein(c: dict, pos: str, neg: str, seed: int, w: int, h: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": c["unet"], "weight_dtype": c.get("weight_dtype", "default")}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": c["clip"], "type": c["clip_type"], "device": c.get("te_device", "default")}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": pos}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": neg}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": c["sampler"]}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": c["steps"], "width": w, "height": h}},
        "14": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0],
                                                     "negative": ["5", 0], "cfg": c["cfg"]}},
        "7": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0], "sigmas": ["13", 0],
            "latent_image": ["6", 0]}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": c["vae"]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["8", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }


BUILDERS = {"zimage": wf_zimage, "klein": wf_klein}


def submit(wf: dict, client_id: str) -> str:
    r = requests.post(f"{COMFY}/prompt", json={"prompt": wf, "client_id": client_id}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"/prompt {r.status_code}: {r.text[:800]}")
    return r.json()["prompt_id"]


def wait(pid: str, timeout: float = 900) -> list[str]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = requests.get(f"{COMFY}/history/{pid}", timeout=30).json()
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"comfy error: {json.dumps(st.get('messages', []))[:1500]}")
            files = [f"{im.get('subfolder', '')}/{im['filename']}".lstrip("/")
                     for out in h[pid].get("outputs", {}).values() for im in out.get("images", [])]
            if files:
                return files
        time.sleep(1.0)
    raise TimeoutError(pid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--height", type=int, default=1152)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="h1")
    ap.add_argument("--steps", type=int, default=None, help="모델 기본값 덮어쓰기")
    # Z-Image bf16(11.7GB)+텍스트인코더(5.4GB)는 16GB 에 같이 안 들어가 매 장 스와핑 -> fp8 로 본체를 줄이면 상주 가능
    # 텍스트 인코더를 CPU 에 두면 GPU 에는 본체만 상주 -> 매 장 스와핑 제거 (인코딩은 프롬프트당 1회라 CPU 로 충분)
    ap.add_argument("--te-cpu", action="store_true")
    ap.add_argument("--weight-dtype", default=None, choices=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"])
    # template: 기존 조합형 프롬프트 / cc12m: real 웹 사진 캡션(내용 분포 일치, 해상도도 여러 종)
    ap.add_argument("--prompt-source", choices=["template", "cc12m"], default="template")
    ap.add_argument("--caption-offset", type=int, default=0, help="캡션 목록 시작 위치 (생성기별로 다른 캡션을 쓰려면)")
    args = ap.parse_args()

    cfg = dict(MODELS[args.model])
    if args.steps:
        cfg["steps"] = args.steps
    if args.weight_dtype:
        cfg["weight_dtype"] = args.weight_dtype
    if args.te_cpu:
        cfg["te_device"] = "cpu"
    out_dir = Path("data/generated") / args.tag / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.jsonl"
    done = set()
    if meta_path.exists():
        done = {json.loads(l)["idx"] for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"model={args.model} cfg={cfg} | 이미 완료 {len(done)}장")
    captions = None
    if args.prompt_source == "cc12m":
        gz = next(Path("hf_cache/hub").glob("datasets--opendiffusionai--cc12m-2mp-realistic/snapshots/*/cleaned+moon+wd.jsonl.gz"))
        mine = Path("data/real_web/cc12m/meta.jsonl")      # 우리가 real 로 내려받은 사진의 캡션은 제외
        excl = {json.loads(l)["url"] for l in mine.read_text(encoding="utf-8").splitlines() if l.strip()}
        captions = load_captions(gz, excl, seed=args.seed)
        print(f"캡션 후보 {len(captions)}개 (내려받은 real {len(excl)}장 제외, 미성년·인명 캡션 제외)")

    client_id = str(uuid.uuid4())
    t_all = time.time()
    with meta_path.open("a", encoding="utf-8") as mf:
        for idx in range(args.n):
            if idx in done:
                continue
            rng = random.Random(args.seed * 100003 + idx)       # idx 별로 재현 가능
            if captions is not None:
                p = caption_prompt(captions[(args.caption_offset + idx) % len(captions)], rng)
                w, h = p.pop("width"), p.pop("height")
            else:
                p, (w, h) = make_prompt(rng), (args.width, args.height)
            seed = rng.randrange(2**31)
            prefix = f"{args.tag}/{args.model}/{args.model}_{idx:05d}"
            wf = BUILDERS[args.model](cfg, p["prompt"], NEGATIVE, seed, w, h, prefix)
            t0 = time.time()
            files = wait(submit(wf, client_id))
            dt = time.time() - t0
            rec = {"idx": idx, "file": files[0], "seed": seed, "model": args.model, "width": w,
                   "height": h, "sec": round(dt, 2), **{k: v for k, v in cfg.items()}, **p}
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            print(f"[{idx + 1}/{args.n}] {dt:5.1f}s  {files[0]}")
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
