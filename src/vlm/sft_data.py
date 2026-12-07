"""SFT 데이터: 프롬프트, 정답 JSON 타깃 구성, 학습 시 증강(공통 JPEG + SNS 세탁), 토큰화.

출력 형식 (모든 답변 공통)
  {"판정": "AI 생성"|"실제 사진", "조작 유형": "전체 생성"|"부분 편집"|"없음",
   "근거": [{"부위": .., "위치": [x1,y1,x2,y2](0~1000, 부분 편집만), "관찰": ..}],
   "처리 흔적": .., "설명": ..}

근거를 '지어내지 않게' 하는 규칙
  - real            : 근거는 항상 빈 목록
  - H2(부분 편집)   : 생성 과정에서 아는 정답 마스크 bbox 와 부위 (100% 사실)
  - 전체 생성 fake  : teacher 체크리스트 '예' 중 검증 통과 항목만 (teacher_stats.json 의 kept)
                      없으면 빈 목록 + "국소 결함은 없고 전반적 특징에 근거" (사실대로)
  - 처리 흔적       : 학습 중 실제로 적용한 세탁 종류 (100% 사실)
판정 확률(확신도)은 생성 텍스트가 아니라 '판정 첫 토큰 확률'로 계산한다 (evaluate.py).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.data import sns
from src.data.common import stable_split
from src.vlm.teacher_checklist import CATS

PROMPT = (
    "이 이미지가 AI로 생성되었거나 일부가 AI로 편집되었는지 분석하세요. "
    "다음 JSON 형식으로만 답하세요: "
    '{"판정": "AI 생성" 또는 "실제 사진", "조작 유형": "전체 생성", "부분 편집", "없음" 중 하나, '
    '"근거": [{"부위": ..., "위치": [x1, y1, x2, y2] (0~1000 좌표, 부분 편집일 때만), "관찰": ...}], '
    '"처리 흔적": ..., "설명": ...}'
)
VERDICT_PREFIX = '{"판정": "'
VERDICT = {"fake": "AI 생성", "real": "실제 사진"}
SNS_OPS = ["insta", "kakao", "screenshot", "multihop"]


def build_target(row: dict, evidence: list[str], op: str | None) -> str:
    if row["label"] == "real":
        d = {"판정": VERDICT["real"], "조작 유형": "없음", "근거": []}
        expl = "생성이나 편집의 흔적이 관찰되지 않아 실제 사진으로 판단됩니다."
    # 부분 편집은 출처(source)가 아니라 group 으로 판별: v8 의 h2b·h2k 도 group 'h2' (#71: source == 'h2' 로 비교해서
    # 새 부분 편집 733장이 '전체 생성·근거 없음' 정답으로 학습됐음)
    elif row.get("group") == "h2" and isinstance(row.get("bbox"), str):
        region = row["region_kr"]
        d = {"판정": VERDICT["fake"], "조작 유형": "부분 편집",
             "근거": [{"부위": region, "위치": json.loads(row["bbox"]), "관찰": f"{region} 영역이 AI로 다시 그려졌습니다"}]}
        expl = f"실제 사진에서 {region} 부분만 AI로 편집된 것으로 판단됩니다. 나머지 영역은 원본으로 보입니다."
    else:
        ev = [{"부위": CATS[c][0], "관찰": CATS[c][2]} for c in evidence]
        d = {"판정": VERDICT["fake"], "조작 유형": "전체 생성", "근거": ev}
        expl = "이미지 전체가 AI로 생성된 것으로 판단됩니다. " + (
            " ".join(f"{e['관찰']}." for e in ev) if ev else
            "눈에 띄는 국소 결함은 없으며, 질감과 노이즈 등 이미지 전반의 특징에 근거한 판단입니다.")
    ops = op.split("+") if op else []
    d["처리 흔적"] = (", ".join(sns.OP_KR[o] for o in ops) + " 흔적이 있습니다") if ops else "뚜렷한 재처리 흔적이 없습니다"
    if "edit" in ops:   # v5: 사람의 보정은 AI 근거가 아님을 설명에 명시
        expl += (" 보정 필터(사람의 편집) 흔적은 AI 생성의 근거가 아닙니다." if row["label"] == "real"
                 else " 보정 필터로 질감이 바뀌어 미세한 흔적이 약해졌을 수 있습니다.")
    if any(o != "edit" for o in ops):
        expl += " 재압축이나 축소로 미세한 흔적이 약해져 판단의 확실성이 낮아질 수 있습니다."
    d["설명"] = expl
    return json.dumps(d, ensure_ascii=False)


def load_evidence(teacher: Path, stats: Path) -> dict[str, list[str]]:
    """id -> 근거로 쓸 teacher '예' 항목 (검증 통과 항목만)."""
    if not teacher.exists() or not stats.exists():
        return {}
    kept = json.loads(stats.read_text(encoding="utf-8"))["kept"]
    from src.vlm.teacher_checklist import read_jsonl
    ev = {}
    for r in read_jsonl(teacher):
        if r.get("leading") or r["label"] != "fake":
            continue
        ev[r["id"]] = [k for k in kept if r["answers"].get(k) == "yes"]
    return ev


def split_train_val(pool: pd.DataFrame, val_frac: float = 0.08) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pool[pool.split == "train"].copy()
    is_val = tr.id.map(lambda s: stable_split(s, val_frac, salt="val") == "test")
    return tr[~is_val], tr[is_val]


def sample_train(tr: pd.DataFrame, quotas: dict, seed: int, hardness: pd.Series | None = None,
                 hard_frac: dict | None = None) -> pd.DataFrame:
    """(source, view) 별 상한으로 샘플링 -> 한 출처가 학습을 지배하지 않게.
    키 우선순위: 정확한 'source:view' > 와일드카드('treasure_train_*:crop', 먼저 적힌 것) > 'default'. 상한 0 이면 제외.
    어려운 예제 선별 (v7): hardness = id -> 학습 전 모델 P(AI), hard_frac = {'패턴:view': 비율}.
      해당 그룹은 상한의 '비율'만큼을 어려운 예제(AI 사진은 P < 0.5, 실제 사진은 P >= 0.5)에서 먼저 뽑고 나머지는 무작위.
      hardness 가 없으면 이전 버전과 똑같이 뽑힌다 (v1~v6 재현성)."""
    import fnmatch
    parts = []
    for (src, view), g in tr.groupby(["source", "view"]):
        key = f"{src}:{view}"
        q = quotas.get(key)
        if q is None:
            q = next((v for k, v in quotas.items() if "*" in k and fnmatch.fnmatch(key, k)), quotas.get("default", 400))
        if q <= 0:
            continue
        n = min(len(g), q)
        frac = None
        if hardness is not None and hard_frac:
            frac = next((v for k, v in hard_frac.items() if fnmatch.fnmatch(key, k)), None)
        if not frac:
            parts.append(g.sample(n=n, random_state=seed))
            continue
        p = g.id.map(hardness)
        hard = ((p < 0.5) if g.label.iloc[0] == "fake" else (p >= 0.5)).fillna(False).astype(bool)
        h, e = g[hard], g[~hard]
        nh = min(len(h), int(round(n * frac)))
        part = pd.concat([h.sample(n=nh, random_state=seed), e.sample(n=min(len(e), n - nh), random_state=seed)])
        if len(part) < n:                                   # 쉬운 예제가 모자라면 남은 어려운 예제로 채움
            rest = h.drop(part.index, errors="ignore")
            part = pd.concat([part, rest.sample(n=min(len(rest), n - len(part)), random_state=seed)])
        parts.append(part)
    return pd.concat(parts).sample(frac=1, random_state=seed)


def augment(row: dict, rng: random.Random, p_sns: float, p_edit: float = 0.0,
            erng: random.Random | None = None) -> tuple[Image.Image, str | None]:
    """반환 op: None | SNS 세탁 이름 | 'edit' | 'edit+<SNS>' (처리 흔적 필드에 그대로 기록).
    p_edit(v5): 보정 필터를 '먼저'(편집 후 공유 순서) 적용. 별도 난수열 erng 를 써서
    SNS 세탁 선택·파라미터는 같은 micro-step 의 v4 와 똑같다 -> v4 와의 차이는 보정 필터뿐."""
    im = Image.open(row["file"]).convert("RGB")
    edit = p_edit > 0 and erng is not None and erng.random() < p_edit
    if edit:
        im = sns.op_edit_train(im, erng)
    op = rng.choice(SNS_OPS) if rng.random() < p_sns else None
    if op:
        im = sns.apply_view(op, im, rng, bars=(row["view"] == "full"))
    else:
        # 모든 이미지에 기본 JPEG: real 웹 사진만 JPEG 이력이 있는 편향(Grommelt et al. 2024 'Fake or JPEG?') 차단
        im = sns.jpeg(im, rng.randint(80, 95))
    return sns.snap32(im), "+".join(t for t in ("edit" if edit else None, op) if t) or None


@dataclass
class Encoded:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    verdict_pos: int            # 타깃 안에서 판정 첫 토큰 위치 (절대 인덱스)
    verdict_tok: int


def encode_train(proc, im: Image.Image, target: str, verdict: str, w_verdict: float) -> Encoded:
    from src.vlm.qwen import messages
    tok = proc.tokenizer
    prompt = proc.apply_chat_template(messages(im, PROMPT), tokenize=False, add_generation_prompt=True)
    enc = proc(text=[prompt], images=[im], return_tensors="pt")
    tgt = tok(target + "<|im_end|>", add_special_tokens=False).input_ids
    pre = tok(VERDICT_PREFIX, add_special_tokens=False).input_ids
    n0 = len(pre)
    head = tok(VERDICT_PREFIX + verdict, add_special_tokens=False).input_ids
    P = enc["input_ids"].shape[1]
    ids = torch.cat([enc["input_ids"][0], torch.tensor(tgt)])
    labels = torch.cat([torch.full((P,), -100), torch.tensor(tgt)])
    w = torch.cat([torch.zeros(P), torch.ones(len(tgt))])
    # BPE 경계 확인 (Qwen 토크나이저: ' "' | 'AI' / '실' 로 깔끔히 끊김을 확인함) 후 판정 토큰 가중
    if tgt[:n0] == pre and tgt[:len(head)] == head:
        w[P + n0:P + len(head)] = w_verdict
    return Encoded(ids[None], torch.ones(1, len(ids), dtype=torch.long), enc["pixel_values"], enc["image_grid_thw"],
                   labels[None], w[None], P + n0, tgt[n0] if len(tgt) > n0 else -1)
