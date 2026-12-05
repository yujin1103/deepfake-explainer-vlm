"""CPU smoke: 타깃 JSON / 증강 / 토큰화·라벨 마스킹 확인 (GPU 불필요)."""
import json, random
import pandas as pd
from transformers import AutoProcessor
from src.vlm.sft_data import augment, build_target, encode_train, VERDICT
from src.data.common import list_images
from pathlib import Path

proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
h2 = [json.loads(l) for l in Path("data/generated/h2_smoke/meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [
    {"id": "a", "label": "real", "source": "archive", "view": "crop", "file": str(list_images(Path("data/processed/v1/real"))[0])},
    {"id": "b", "label": "fake", "source": "capstone", "view": "crop", "file": str(list_images(Path("data/processed/v1/fake"))[0])},
    {"id": "c", "label": "fake", "source": "h2", "view": "crop", "file": h2[0]["crop_file"], "bbox": json.dumps(h2[0]["bbox"]), "region_kr": h2[0]["region_kr"]},
    {"id": "d", "label": "fake", "source": "h1_klein", "view": "full", "file": str(list_images(Path("data/generated/h1/klein"))[0])},
]
for i, r in enumerate(rows):
    rng = random.Random(i)
    im, op = augment(r, rng, p_sns=0.5 if i % 2 else 0.0)
    if r["view"] == "full":   # smoke: full 뷰는 원본(896x1152)이라 768 기준으로 축소해서 확인
        im = im.resize((608, 768))
    tgt = build_target(r, ["hands"] if r["source"] == "capstone" else [], op)
    e = encode_train(proc, im, tgt, VERDICT[r["label"]], 5.0)
    P = int((e.labels[0] == -100).sum())
    print(f"--- {r['source']}/{r['view']} img={im.size} op={op} tokens={e.input_ids.shape[1]} prompt={P} target={e.input_ids.shape[1]-P} grid={e.image_grid_thw.tolist()}")
    print("  target:", tgt[:200])
    print("  verdict tok:", proc.tokenizer.decode([e.verdict_tok]), "| weight>1 at:", (e.weights[0] > 1).nonzero().flatten().tolist()[:3], "| verdict_pos:", e.verdict_pos)
    print("  label decode head:", repr(proc.tokenizer.decode(e.labels[0, P:P+12])))
