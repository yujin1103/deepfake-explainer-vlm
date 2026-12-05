"""이미지·동영상 분석 데모 (발표 영상용).

  - P(AI): '판정' 첫 토큰 확률 (생성한 글자가 아니라 모델 확률, evaluate.score_pfake 와 같음)
  - 최종 판정: 운영 문턱 파일(configs/operating_point.json, src/vlm/operating_point.py 가 val 로 정함)
        P < real_below 실제 사진 / real_below <= P < ai_from 판단 보류 / P >= ai_from AI 생성
  - 근거·설명: 모델이 생성한 JSON. 부분 편집이면 bbox 를 그림. 보류면 모델 설명은 '참고'로만 표시
  - 전처리는 학습·평가와 똑같다: 얼굴 중심 세로/정사각 뷰(768, 확대 금지) -> 조건별 처리(JPEG 90 등) -> 32 배수.
    테스트 뷰 파일(이미 뷰 크기)을 넣으면 평가 점수가 그대로 재현됨
  - 동영상: 이미지로 학습한 모델을 프레임 단위로 적용 (균등 샘플 K장 -> 프레임 P 평균). 동영상용으로 따로 보정한 문턱이 아님

    python -m src.vlm.explain --images a.jpg b.png clip.mp4 --render outputs/demo
    python -m src.vlm.explain --images a.jpg --cond kakao --render outputs/demo      # 세탁 후 결과
    python -m src.vlm.explain --images real.jpg --blur --render outputs/demo        # 실제 인물: 그림만 블러
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from src.data import sns
from src.vlm.evaluate import norm_evidence, parse_json, score_pfake, valid_box
from src.vlm.sft_data import PROMPT

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif"}
CONDS = ["raw", "jpeg90", "insta", "kakao", "screenshot", "multihop", "phoneedit"]
COND_KR = {"raw": "원본", "jpeg90": "JPEG 90", "insta": "인스타풍", "kakao": "메신저풍", "screenshot": "화면 캡처",
           "multihop": "캡처 후 메신저", "phoneedit": "보정앱 편집"}
COLOR = {"AI 생성": (235, 80, 80), "실제 사진": (90, 200, 120), "판단 보류": (230, 190, 60)}
FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
FONT_B = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"


def font(size: int, bold: bool = False):
    for f in ((FONT_B, FONT) if bold else (FONT,)):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------- 전처리 (build_pool 뷰 + evaluate.condition_image 와 같은 규칙)
VIEW_SIZES = {(384, 384), (768, 768), (608, 768), (576, 768)}     # 학습·평가 뷰 크기 (이미 뷰면 그대로)
_MTCNN = None


def make_view(im: Image.Image) -> tuple[Image.Image, str]:
    """임의 입력(폰 사진·동영상 프레임) -> 학습 뷰와 같은 모양. build_pool.full_view 와 같은 규칙:
    얼굴 중심으로 세로/정사각 버킷(1:1, 4:5, 3:4) 크롭 -> 768 높이로 축소, 확대 금지.
    학습에는 가로 격자가 없었으므로 가로 사진을 그대로 넣지 않는다 (Qwen-VL 은 격자 모양을 안다).
    768 보다 작은 입력(예: 720p 프레임)은 확대하지 않고 32 배수로만 맞춘다 (격자가 조금 작아짐 -> note 에 표시)."""
    global _MTCNN
    im = im.convert("RGB")
    if im.size in VIEW_SIZES:
        return im, "view"
    from src.vlm.build_pool import FULL_BUCKETS, detect
    if _MTCNN is None:
        import torch
        from facenet_pytorch import MTCNN
        _MTCNN = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    det = detect(_MTCNN, im)
    W, H = im.size
    center = ((det[0][0] + det[0][2]) / 2, (det[0][1] + det[0][3]) / 2) if det else (W / 2, H / 2)
    tw, th = min(FULL_BUCKETS, key=lambda b: abs(b[0] / b[1] - W / H))      # 가로 사진은 1:1
    ar = tw / th
    cw, ch = (H * ar, H) if W / H > ar else (W, W / ar)
    x0 = min(max(center[0] - cw / 2, 0), W - cw)
    y0 = min(max(center[1] - ch / 2, 0), H - ch)
    crop = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
    note = "face" if det else "noface"
    if ch >= th:
        return crop.resize((tw, th), Image.LANCZOS), note
    w2, h2 = max(32, int(cw) // 32 * 32), max(32, int(ch) // 32 * 32)
    return crop.resize((w2, h2), Image.LANCZOS), f"{note},small{w2}x{h2}"


def to_view(im: Image.Image, cond: str, key: str, crop_view: bool = False) -> Image.Image:
    """뷰 -> 조건 처리 (evaluate.condition_image 와 같음). 테스트 뷰 파일을 넣으면 평가 점수가 그대로 재현된다.
    key: 세탁 난수 seed (평가는 이미지 id = 파일 이름). crop_view: 얼굴 크롭 뷰면 캡처 상태바를 안 붙임 (평가와 동일)."""
    v = sns.cap_long_side(im.convert("RGB"), 768)
    if cond == "raw":
        return sns.snap32(v)
    if cond == "jpeg90":
        return sns.snap32(sns.jpeg(v, 90))
    if cond == "phoneedit":
        return sns.snap32(sns.op_phoneedit(v))
    return sns.snap32(sns.apply_view(cond, v, random.Random(f"{cond}:{key}"), bars=not crop_view))


def verdict_of(p: float, op: dict) -> str:
    if p >= op["ai_from"]:
        return "AI 생성"
    return "실제 사진" if p < op["real_below"] else "판단 보류"


def wrap(text: str, fnt, width: int, max_lines: int) -> list[str]:
    """한글은 띄어쓰기 단위로 줄바꿈하고, 한 단어가 너무 길면 글자 단위로 자른다."""
    lines, cur = [], ""
    for word in text.split():
        cand = (cur + " " + word).strip()
        if fnt.getlength(cand) <= width:
            cur = cand
            continue
        if cur:
            lines.append(cur)
        cur = word
        while fnt.getlength(cur) > width:
            k = max(1, int(len(cur) * width / fnt.getlength(cur)))
            lines.append(cur[:k])
            cur = cur[k:]
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:-2] + "..."
    return lines


def explanation_lines(verdict: str, j: dict | None) -> tuple[str, list[str]]:
    """패널에 쓸 (머리말, 본문). 보류면 모델의 1순위 설명은 '참고'로 낮춰 보여 준다."""
    j = j or {}
    body = []
    for e in norm_evidence(j.get("근거")):
        if isinstance(e, dict) and (e.get("부위") or e.get("관찰")):
            body.append(f"근거: {e.get('부위', '')} - {e.get('관찰', '')}")
    if j.get("처리 흔적"):
        body.append(f"처리 흔적: {j['처리 흔적']}")
    if verdict == "판단 보류":
        head = "확신이 낮아 판정을 보류합니다. (참고: 모델의 1순위 답은 " + str(j.get("판정", "?")) + ")"
        return head, body
    return str(j.get("설명", "")), body


# ---------------------------------------------------------------- 그림
def render_image(im: Image.Image, p: float, verdict: str, j: dict | None, op: dict, out: Path,
                 blur: bool = False, title: str = "", extra: list[str] | None = None) -> None:
    """blur: 실제 인물 사진을 발표에 쓸 때 — 모델은 원본으로 판정하고, 보여 주는 그림만 블러."""
    shown = im.filter(ImageFilter.GaussianBlur(max(4, im.size[0] // 40))) if blur else im
    W, H = shown.size
    W2 = max(W, 640)
    f_big, f_mid, f_small = font(24, True), font(16), font(14)
    head, body = explanation_lines(verdict, j)
    head_l = wrap(head, f_mid, W2 - 24, 3)
    body_l = ([ln for b in (extra or []) for ln in wrap(b, f_small, W2 - 24, 1)]
              + [ln for b in body for ln in wrap(b, f_small, W2 - 24, 2)])[:5]
    panel = 56 + 22 * len(head_l) + 20 * len(body_l) + 34
    canvas = Image.new("RGB", (W2, H + panel), (20, 20, 24))
    canvas.paste(shown, ((W2 - W) // 2, 0))
    d = ImageDraw.Draw(canvas)
    if verdict != "실제 사진":
        box_col = (255, 60, 60) if verdict == "AI 생성" else COLOR["판단 보류"]
        for e in norm_evidence((j or {}).get("근거")):
            b = e.get("위치") if isinstance(e, dict) else None
            if valid_box(b):
                x0, y0, x1, y1 = [v / 1000 * s for v, s in zip(b, (W, H, W, H))]
                x0, x1 = x0 + (W2 - W) // 2, x1 + (W2 - W) // 2
                d.rectangle([x0, y0, x1, y1], outline=box_col, width=3)
                d.text((x0 + 4, max(0, y0 - 20)), str(e.get("부위", "")), fill=box_col, font=f_small)
    y = H + 12
    d.text((12, y), f"{verdict}", fill=COLOR.get(verdict, (200, 200, 200)), font=f_big)
    d.text((12 + f_big.getlength(verdict) + 16, y + 6), f"P(AI) = {p:.2f}", fill=(235, 235, 235), font=f_mid)
    if title:
        d.text((W2 - 12 - f_small.getlength(title), y + 8), title, fill=(150, 150, 160), font=f_small)
    y += 44
    for ln in head_l:
        d.text((12, y), ln, fill=(230, 230, 230), font=f_mid)
        y += 22
    for ln in body_l:
        d.text((12, y), ln, fill=(170, 170, 180), font=f_small)
        y += 20
    rule = (f"판정 규칙 (val 로 정함): P(AI) {op['real_below']:.2f} 미만 실제 · {op['real_below']:.2f}~{op['ai_from']:.2f} 보류"
            f" · {op['ai_from']:.2f} 이상 AI")
    d.text((12, H + panel - 24), rule, fill=(120, 120, 130), font=font(12))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)


def render_video(frames: list[Image.Image], ps: list[float], times: list[float], p: float, verdict: str,
                 j: dict | None, op: dict, out: Path, blur: bool = False, title: str = "") -> None:
    """프레임 띠(최대 8장) + 프레임별 P(AI) 그래프 + 판정."""
    n = len(frames)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    tw = 220
    th = int(tw * frames[0].size[1] / frames[0].size[0])
    W = cols * tw + (cols + 1) * 8
    f_big, f_mid, f_small = font(24, True), font(16), font(13)
    chart_h = 150
    head, body = explanation_lines(verdict, j)
    head_l = wrap(head, f_mid, W - 24, 3)
    H = rows * (th + 26) + 8 + chart_h + 60 + 22 * len(head_l) + 34
    canvas = Image.new("RGB", (W, H), (20, 20, 24))
    d = ImageDraw.Draw(canvas)
    for k, (fr, pk, t) in enumerate(zip(frames, ps, times)):
        r, c = divmod(k, cols)
        x, y = 8 + c * (tw + 8), 8 + r * (th + 26)
        im = fr.resize((tw, th), Image.BICUBIC)
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(6))
        canvas.paste(im, (x, y))
        d.text((x + 2, y + th + 4), f"{t:5.1f}s  P={pk:.2f}", fill=COLOR[verdict_of(pk, op)], font=f_small)
    # 그래프
    gx0, gy0 = 50, rows * (th + 26) + 16
    gw, gh = W - gx0 - 16, chart_h - 30
    d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], outline=(80, 80, 90))
    for thr, col in ((op["real_below"], (90, 200, 120)), (op["ai_from"], (235, 80, 80))):
        yy = gy0 + gh * (1 - thr)
        d.line([gx0, yy, gx0 + gw, yy], fill=col, width=1)
        d.text((gx0 - 40, yy - 8), f"{thr:.2f}", fill=col, font=f_small)
    pts = [(gx0 + gw * (k + 0.5) / n, gy0 + gh * (1 - pk)) for k, pk in enumerate(ps)]
    if len(pts) > 1:
        d.line(pts, fill=(230, 230, 230), width=2)
    for (x, y), pk in zip(pts, ps):
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COLOR[verdict_of(pk, op)])
    d.text((gx0, gy0 + gh + 4), "프레임별 P(AI)  (위: AI 쪽, 아래: 실제 쪽)", fill=(150, 150, 160), font=f_small)
    y = gy0 + chart_h
    d.text((12, y), verdict, fill=COLOR.get(verdict, (200, 200, 200)), font=f_big)
    d.text((12 + f_big.getlength(verdict) + 16, y + 6), f"프레임 평균 P(AI) = {p:.2f}  ({n}프레임)",
           fill=(235, 235, 235), font=f_mid)
    if title:
        d.text((W - 12 - f_small.getlength(title), y + 8), title, fill=(150, 150, 160), font=f_small)
    y += 44
    for ln in head_l:
        d.text((12, y), ln, fill=(230, 230, 230), font=f_mid)
        y += 22
    d.text((12, H - 24), "이미지로 학습한 모델을 프레임 단위로 적용 (동영상용 문턱은 따로 보정하지 않음)",
           fill=(120, 120, 130), font=font(12))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)


# ---------------------------------------------------------------- 동영상
def sample_frames(path: str, k: int) -> tuple[list[Image.Image], list[float]]:
    """앞뒤 5% 를 빼고 균등하게 k 장 (페이드 인/아웃 검은 화면 회피)."""
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if n <= 0:
        raise RuntimeError(f"프레임을 읽을 수 없음: {path}")
    idx = sorted({min(n - 1, int(n * (0.05 + 0.9 * (i + 0.5) / k))) for i in range(k)})
    frames, times = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            times.append(i / fps)
    cap.release()
    if not frames:
        raise RuntimeError(f"프레임을 읽을 수 없음: {path}")
    return frames, times


def jobs_from_args(args) -> list[dict]:
    """--images (모두 같은 조건) 또는 --manifest csv (행마다 file, cond, blur, name)."""
    if args.manifest:
        import csv
        with args.manifest.open(encoding="utf-8-sig") as fh:
            return [{"path": r["file"], "cond": r.get("cond") or args.cond, "blur": str(r.get("blur", "0")) in ("1", "True"),
                     "name": r.get("name") or Path(r["file"]).stem, "meta": r} for r in csv.DictReader(fh)]
    suffix = "" if args.cond == "jpeg90" else f"_{args.cond}"
    return [{"path": p, "cond": args.cond, "blur": args.blur, "name": Path(p).stem + suffix, "meta": {}}
            for p in args.images]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=[], help="이미지 또는 동영상 경로")
    ap.add_argument("--manifest", type=Path, default=None, help="pick_demo.py 출력 csv (행마다 조건·블러 지정)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"), help="운영 문턱 + 어댑터 경로")
    ap.add_argument("--adapter", default=None, help="기본: 운영 문턱 파일의 adapter")
    ap.add_argument("--cond", choices=CONDS, default="jpeg90", help="입력에 적용할 처리 (평가 조건과 같음)")
    ap.add_argument("--frames", type=int, default=8, help="동영상에서 뽑을 프레임 수")
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--blur", action="store_true", help="렌더 그림만 블러 (실제 인물 사진 발표용)")
    ap.add_argument("--no-explain", action="store_true", help="P(AI)·판정만 (설명 생성 생략, 빠름)")
    ap.add_argument("--log", type=Path, default=None, help="결과 jsonl (기본: render 폴더/results.jsonl)")
    args = ap.parse_args()

    from src.vlm.qwen import generate, load
    op = json.loads(args.op.read_text(encoding="utf-8"))
    adapter = args.adapter or op["adapter"]
    model, proc = load(args.model, quant4=True, adapter=adapter)
    log = args.log or (args.render / "results.jsonl" if args.render else None)
    jobs = jobs_from_args(args)
    if not jobs:
        ap.error("--images 또는 --manifest 가 필요함")

    for job in jobs:
        path, cond, blur, name = job["path"], job["cond"], job["blur"], job["name"]
        pth = Path(path)
        stem = pth.stem
        crop_view = stem.endswith("__crop")
        rec = {"path": path, "name": name, "cond": cond, "adapter": adapter, **{f"meta_{k}": v for k, v in job["meta"].items()}}
        title = f"{job['meta'].get('role', '')}  ·  {COND_KR[cond]}".strip(" ·") if job["meta"] else COND_KR[cond]
        if pth.suffix.lower() in VIDEO_EXT:
            frames, times = sample_frames(path, args.frames)
            mv = [make_view(f) for f in frames]
            frames = [m[0] for m in mv]                                  # 그림에도 모델이 본 뷰를 그대로
            views = [to_view(f, cond, f"{stem}:{t:.2f}") for f, t in zip(frames, times)]
            rec["view_note"] = sorted({m[1] for m in mv})
            ps = score_pfake(model, proc, views)
            p = sum(ps) / len(ps)
            verdict = verdict_of(p, op)
            rep = min(range(len(ps)), key=lambda i: abs(ps[i] - p))      # 평균에 가장 가까운 프레임으로 설명
            raw = "" if args.no_explain else generate(model, proc, [views[rep]], PROMPT, max_new_tokens=320)[0]
            j = parse_json(raw) if raw else None
            rec.update(kind="video", p=p, verdict=verdict, frame_p=ps, frame_t=times, explain_frame=rep, json=j)
            print(f"\n=== {path} [동영상 {len(ps)}프레임, {COND_KR[cond]}]\n프레임 P(AI): "
                  + " ".join(f"{x:.2f}" for x in ps) + f"\n평균 {p:.3f} -> {verdict}")
            if args.render:
                render_video(frames, ps, times, p, verdict, j, op, args.render / f"{name}.jpg", blur, title=title)
        else:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")       # 폰 사진의 회전 정보 반영
            im, rec["view_note"] = make_view(im)
            v = to_view(im, cond, stem, crop_view)
            p = score_pfake(model, proc, [v])[0]
            verdict = verdict_of(p, op)
            raw = "" if args.no_explain else generate(model, proc, [v], PROMPT, max_new_tokens=320)[0]
            j = parse_json(raw) if raw else None
            rec.update(kind="image", p=p, verdict=verdict, json=j, raw=None if j else raw)
            print(f"\n=== {path} [{COND_KR[cond]}]\nP(AI)={p:.3f} -> {verdict}")
            print(json.dumps(j, ensure_ascii=False, indent=1) if j else raw)
            extra = []
            pz = str(job["meta"].get("p_zs", "")).strip()
            if pz:                                   # 같은 모델의 학습 전 판정 (겉보기엔 진짜 같은지)
                extra.append(f"비교: 학습 전 Qwen3-VL 은 '{'AI 생성' if float(pz) >= 0.5 else '실제 사진'}' (P(AI) {float(pz):.2f})")
            if args.render:
                render_image(v, p, verdict, j, op, args.render / f"{name}.jpg", blur, title=title, extra=extra)
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
