"""H1(고품질 전체 생성)용 '일상 스마트폰 사진' 프롬프트 생성기.

예전 생성(prompts.json)은 전신·스튜디오 구도가 많아 얼굴이 작고 티가 났다.
여기서는 real 아카이브(얼굴 중심 인물 사진)와 비슷하게 '상반신 이상, 얼굴이 잘 보이는' 일상 사진을 노린다.
조합은 seed 로 재현 가능하고, 각 항목은 메타데이터로 남겨 나중에 분석(장면/조명별 탐지율)에 쓴다.
"""
from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path

AGES = ["in their early 20s", "in their late 20s", "in their 30s", "in their 40s", "in their 50s", "in their 60s", "in their 70s"]
GENDERS = ["man", "woman"]
# real 아카이브가 다양한 인종이라 맞추되, 한국인 비중을 높인다
ETHNICITIES = (["Korean"] * 4 + ["Japanese", "Chinese", "Southeast Asian", "South Asian",
                                   "Black", "White", "Hispanic", "Middle Eastern"])
HAIR = ["short black hair", "long straight hair", "wavy shoulder-length hair", "a messy bun", "a buzz cut",
        "gray hair", "dyed brown hair", "curly hair", "a ponytail", "bangs"]
EXTRAS = ["", "", "", "wearing glasses", "wearing round glasses", "wearing a cap", "with light stubble",
          "wearing earrings", "with freckles", "wearing a hoodie", "wearing a suit jacket", "wearing a knit sweater"]
EXPRESSIONS = ["neutral expression", "a slight smile", "laughing naturally", "mid-sentence, talking",
               "a serious look", "looking tired", "a surprised look", "squinting a little in the light"]
SCENES = ["in a busy cafe", "on a subway train", "at an office desk", "on a city street at night",
          "in a park", "in a university classroom", "in a home kitchen", "at a restaurant table",
          "in the passenger seat of a car", "at a bus stop on a rainy day", "in a convenience store",
          "at a family gathering in a living room", "on a hiking trail", "in an elevator"]
LIGHTING = ["natural window light", "overcast daylight", "warm indoor lamp light", "fluorescent office lighting",
            "golden hour sunlight", "mixed neon light at night", "harsh midday sun", "dim indoor light"]
CAMERA = ["candid smartphone photo", "selfie taken with a phone front camera",
          "photo taken by a friend with an iPhone", "casual snapshot, slightly off-center",
          "grainy low-light phone photo", "phone photo with the background slightly blurred"]
GAZE = ["looking at the camera", "looking slightly off camera", "glancing to the side"]

NEGATIVE = ("cartoon, anime, illustration, 3d render, painting, cgi, plastic skin, airbrushed skin, "
            "overly smooth skin, oversaturated, studio backdrop, watermark, text, logo, deformed, extra fingers")


# ---------------------------------------------------------------- 캡션 프롬프트 (내용 분포를 real 에 맞춤)
# v1 평가에서 모델이 '생성기 흔적'이 아니라 '우리 템플릿 프롬프트의 내용'(구도·장면·조명 조합)을 외운 정황이 나왔다
# (같은 Z-Image 라도 우리 프롬프트면 92~100% 탐지, 웹 캡션으로 만든 Treasure Z-Image-Turbo 는 1~12%).
# -> real 웹 사진(CC12M)의 캡션을 그대로 프롬프트로 써서 fake 의 내용 분포를 real 과 같게 만든다.
#    우리가 내려받은 real 사진의 캡션은 쓰지 않는다(같은 내용의 쌍이 학습/테스트에 걸치지 않게).
PERSON_TAGS = {"portrait", "upper body", "close-up", "solo", "1girl", "1boy", "smile", "looking at viewer",
               "multiple boys", "multiple girls", "2girls", "2boys"}
FACE_HINT = {"portrait", "upper body", "close-up", "looking at viewer", "smile"}
# 미성년자로 읽힐 수 있는 캡션은 생성하지 않는다 (H2 의 미성년자 제외 원칙과 같은 취지)
_MINOR = re.compile(r"\b(child|children|kid|kids|baby|babies|toddler|infant|boy|boys|girl|girls|teen|teens|"
                    r"teenager|teenagers|teenage|schoolgirl|schoolboy|student|students|youth|young boy|young girl|"
                    r"son|daughter|newborn|minor|kindergarten|school)\b", re.I)
# 실존 인물 이름(대문자 단어 2개 연속)이 들어간 캡션은 제외 — 특정인 합성 방지
_NAME = re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b")
CAPTION_SIZES = [(1024, 1024), (896, 1152), (1152, 896), (832, 1216), (1216, 832)]   # 약 1MP, 64 배수


def load_captions(gz_path: Path, exclude_urls: set[str], seed: int = 0) -> list[str]:
    caps = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            tags = {t.strip() for t in str(r.get("wd-eva02-large-v3", "")).split(",")}
            if "no humans" in tags or not (tags & PERSON_TAGS) or not (tags & FACE_HINT):
                continue
            if r.get("url") in exclude_urls:
                continue
            c = " ".join(str(r.get("caption_llava_short", "")).split())
            if not (40 <= len(c) <= 300) or _MINOR.search(c) or _NAME.search(c):
                continue
            caps.append(c)
    random.Random(seed).shuffle(caps)
    return caps


def caption_prompt(caption: str, rng: random.Random) -> dict:
    w, h = rng.choice(CAPTION_SIZES)
    return {"caption": caption, "width": w, "height": h, "prompt": f"A real photograph. {caption}"}


def make_prompt(rng: random.Random) -> dict:
    d = {
        "age": rng.choice(AGES), "gender": rng.choice(GENDERS), "ethnicity": rng.choice(ETHNICITIES),
        "hair": rng.choice(HAIR), "extra": rng.choice(EXTRAS), "expression": rng.choice(EXPRESSIONS),
        "scene": rng.choice(SCENES), "lighting": rng.choice(LIGHTING), "camera": rng.choice(CAMERA),
        "gaze": rng.choice(GAZE),
    }
    extra = f", {d['extra']}" if d["extra"] else ""
    d["prompt"] = (
        f"{d['camera']} of a {d['ethnicity']} {d['gender']} {d['age']} with {d['hair']}{extra}, "
        f"{d['expression']}, {d['gaze']}, {d['scene']}, {d['lighting']}. "
        "Head and shoulders framing, face clearly visible and in focus, realistic skin texture with pores, "
        "natural imperfections, everyday unedited photo."
    )
    return d
