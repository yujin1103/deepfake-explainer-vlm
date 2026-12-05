"""SNS 공유 '세탁(laundering)' 시뮬레이션 + 실제 왕복 파일 분석.

플랫폼에 올리고 내려받는 과정에서 이미지가 겪는 처리(축소·JPEG 재압축·캡처)를 흉내 낸다.
  - 학습: 두 클래스에 똑같이 랜덤 적용 (증강) -> 처리 흔적이 class 단서가 되지 않게
  - 평가: 같은 이미지의 세탁 전/후 탐지율 비교 -> "SNS 에 올라가면 얼마나 못 잡나"

플랫폼 파라미터(긴 변, JPEG 품질)는 공개 정보 + 추정치다. 실제 왕복 파일(카톡 '나와의 채팅',
인스타 비공개 계정)이 생기면 `--inspect` 로 크기·JPEG 품질을 측정해 PRESETS 를 보정한다.

CLI:
    python -m src.data.sns --inspect data/roundtrip/kakao          # 실제 왕복 파일 분석
    python -m src.data.sns --make IN_DIR OUT_DIR --op insta          # 세탁본 만들기
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- 기본 연산
def jpeg(im: Image.Image, q: int, subsampling: int = 2) -> Image.Image:
    """JPEG 재압축. subsampling=2 -> 4:2:0 (SNS 대부분)."""
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=int(q), subsampling=subsampling, optimize=False)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def cap_long_side(im: Image.Image, long_side: int) -> Image.Image:
    """긴 변이 long_side 보다 크면 축소 (확대는 안 함)."""
    w, h = im.size
    s = long_side / max(w, h)
    if s >= 1:
        return im
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC, reducing_gap=2.0)


def rescale(im: Image.Image, s: float, method=Image.BILINEAR) -> Image.Image:
    w, h = im.size
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), method)


# ---------------------------------------------------------------- 플랫폼 프리셋
def op_insta(im: Image.Image, rng: random.Random, view_scale: float = 1.0) -> Image.Image:
    """인스타 피드풍: 긴 변 1080 제한 + JPEG q72~85 (4:2:0).
    view_scale: 이미 축소된 '뷰' 이미지(384/768)에 적용할 때 원본 기준 1080 을 환산하기 위한 비율."""
    im = cap_long_side(im, int(1080 * view_scale))
    return jpeg(im, rng.randint(72, 85))


def op_kakao(im: Image.Image, rng: random.Random, view_scale: float = 1.0) -> Image.Image:
    """메신저 '일반 화질'풍(추정): 긴 변 960~1280 제한 + JPEG q60~80. 실제 왕복으로 보정 예정."""
    im = cap_long_side(im, int(rng.choice([960, 1280]) * view_scale))
    return jpeg(im, rng.randint(60, 80))


def op_screenshot(im: Image.Image, rng: random.Random, bars: bool = True) -> Image.Image:
    """화면 캡처풍: 화면 배율로 리샘플(0.7~1.3, 확대/축소 모두) + (전체 이미지면) 상태바/내비바 + 전송 JPEG."""
    im = rescale(im.convert("RGB"), rng.uniform(0.7, 1.3), Image.BILINEAR)
    if bars:
        w, h = im.size
        top, bot = int(h * rng.uniform(0.03, 0.05)), int(h * rng.uniform(0.05, 0.08))
        color = (0, 0, 0) if rng.random() < 0.6 else (250, 250, 250)
        canvas = Image.new("RGB", (w, h + top + bot), color)
        canvas.paste(im, (0, top))
        d = ImageDraw.Draw(canvas)
        fg = (240, 240, 240) if color == (0, 0, 0) else (30, 30, 30)
        d.text((int(w * 0.04), max(1, top // 4)), f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d}", fill=fg)
        d.rectangle([int(w * 0.35), h + top + bot // 2 - 2, int(w * 0.65), h + top + bot // 2 + 2], fill=fg)
        im = canvas
    return jpeg(im, rng.randint(80, 92))


def op_multihop(im: Image.Image, rng: random.Random, view_scale: float = 1.0, bars: bool = True) -> Image.Image:
    """캡처 -> 메신저 재전송 (가장 심한 세탁)."""
    return op_kakao(op_screenshot(im, rng, bars=bars), rng, view_scale)


def op_phoneedit(im: Image.Image, rng: random.Random | None = None) -> Image.Image:
    """사람의 '보정앱 편집' 근사 (AI 아님): 피부 보정(엣지 보존 스무딩) + 샤픈 + JPEG85.
    평가 전용 — 기존 ViT 가 이런 실제 사진을 AI 로 판정하던 문제의 재검증용 (학습 증강에는 넣지 않음).
    src/eval/vit_failure_repro.py 의 '보정앱 편집' 섭동과 같은 파라미터."""
    import cv2
    from PIL import ImageFilter
    a = cv2.bilateralFilter(np.array(im.convert("RGB")), d=9, sigmaColor=60, sigmaSpace=60)
    return jpeg(Image.fromarray(a).filter(ImageFilter.UnsharpMask(radius=2, percent=100, threshold=2)), 85)


_BEAUTY_MTCNN = None


def _warp_field(h: int, w: int):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return xs, ys


def op_beauty(im: Image.Image, rng: random.Random) -> Image.Image:
    """'뷰티 셀카앱' 근사 (사람의 편집, 생성 AI 아님) — 평가 전용, 학습에 안 씀.
    op_phoneedit(스무딩+샤픈)보다 실제 앱(SNOW·B612·갤러리 얼굴 보정 등)에 가깝게 얼굴 모양까지 바꾼다:
      1) 얼굴형: 턱선 양쪽을 얼굴 중심 쪽으로 미는 액체화 워프 (턱 깎기)
      2) 눈 키우기: 눈 중심 방사형 확대
      3) 피부: 얼굴 상자 안 피부색 마스크에 강한 엣지 보존 스무딩
      4) 톤: 밝게·채도 낮춤·살짝 분홍 (화이트닝 필터)
      5) 저장 JPEG 90
    MTCNN 5점 랜드마크(두 눈·코·두 입꼬리) 사용. 얼굴이 없으면 3~5만 적용. 강도는 rng 로 이미지마다 다르게(고정 seed)."""
    global _BEAUTY_MTCNN
    import cv2
    a = np.ascontiguousarray(np.asarray(im.convert("RGB"))).copy()
    h, w = a.shape[:2]
    if _BEAUTY_MTCNN is None:
        import torch
        from facenet_pytorch import MTCNN
        _BEAUTY_MTCNN = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    boxes, probs, pts = _BEAUTY_MTCNN.detect(Image.fromarray(a), landmarks=True)
    face = None
    if boxes is not None:
        k = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) if p and p >= 0.9 else -1 for b, p in zip(boxes, probs)]))
        if probs[k] and probs[k] >= 0.9:
            face = (boxes[k], pts[k])
    if face is not None:
        (x1, y1, x2, y2), lm = face
        le, re_, nose, ml, mr = [np.asarray(p, dtype=np.float32) for p in lm]
        d = float(np.linalg.norm(re_ - le))                        # 눈 사이 거리 = 얼굴 크기 기준
        xs, ys = _warp_field(h, w)
        mx, my = xs.copy(), ys.copy()
        # 1) 턱 깎기: 입꼬리 바깥 아래쪽 두 점을 얼굴 중심 쪽으로 (forward warp 의 역사상)
        cx = float((le[0] + re_[0] + ml[0] + mr[0]) / 4)
        s_slim = rng.uniform(0.06, 0.12) * d
        for m, sign in ((ml, -1), (mr, 1)):
            c = np.array([m[0] + sign * 0.55 * d, m[1] + 0.35 * d], dtype=np.float32)
            R = 0.75 * d
            r2 = (xs - c[0]) ** 2 + (ys - c[1]) ** 2
            wgt = np.clip(1 - r2 / R ** 2, 0, 1) ** 2
            dirx = np.sign(cx - c[0])
            mx -= dirx * s_slim * wgt
        # 2) 눈 키우기: 출력 픽셀이 중심 쪽 원본을 보게 (확대)
        s_eye = rng.uniform(0.08, 0.18)
        for c in (le, re_):
            R = 0.42 * d
            dx, dy = mx - c[0], my - c[1]
            r = np.sqrt(dx ** 2 + dy ** 2)
            f = np.where(r < R, 1 - s_eye * (1 - (r / R) ** 2), 1.0)
            mx, my = c[0] + dx * f, c[1] + dy * f
        a = cv2.remap(a, mx.astype(np.float32), my.astype(np.float32), interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)
        # 3) 피부 보정: 얼굴 상자(1.3배) 안 피부색(YCrCb) 마스크
        bw, bh = x2 - x1, y2 - y1
        X1, Y1 = int(max(0, x1 - 0.15 * bw)), int(max(0, y1 - 0.15 * bh))
        X2, Y2 = int(min(w, x2 + 0.15 * bw)), int(min(h, y2 + 0.15 * bh))
        ycc = cv2.cvtColor(a, cv2.COLOR_RGB2YCrCb)
        skin = ((ycc[..., 1] >= 133) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 127)).astype(np.float32)
        box = np.zeros_like(skin)
        box[Y1:Y2, X1:X2] = 1
        mask = cv2.GaussianBlur(skin * box, (0, 0), max(1.0, 0.04 * d))[..., None]
        sm = cv2.bilateralFilter(a, d=0, sigmaColor=rng.uniform(30, 50), sigmaSpace=max(2.0, 0.06 * d))
        sm = cv2.bilateralFilter(sm, d=0, sigmaColor=30, sigmaSpace=max(2.0, 0.04 * d))
        alpha = rng.uniform(0.6, 0.9)
        a = (a * (1 - alpha * mask) + sm * (alpha * mask)).clip(0, 255).astype(np.uint8)
    # 4) 톤: 밝기 +, 채도 -, 분홍 살짝
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.82, 0.95)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(1.04, 1.10) + 4, 0, 255)
    a = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    a = a * 0.95 + np.array([255, 228, 232], dtype=np.float32) * 0.05
    return jpeg(Image.fromarray(a.clip(0, 255).astype(np.uint8)), 90)


FILTER_PRESETS = ["clarendon", "juno", "gingham", "lark", "valencia", "inkwell", "grain"]


def op_filter(im: Image.Image, preset: str) -> Image.Image:
    """인스타그램식 색감 필터 근사 (사람의 편집, 생성 AI 아님) — 평가 전용, 학습에 안 씀.
    색 곡선(대비·채도·색온도·페이드) + 비네팅 + JPEG 85. 'grain' 은 필름 그레인(가우시안 노이즈)만 얹음.
    이름은 실제 인스타 필터의 대략적인 느낌을 딴 것이고, 정확한 복제는 아니다."""
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0

    def sat(x, f):
        g = x.mean(axis=2, keepdims=True)
        return g + (x - g) * f

    def con(x, f):
        return 0.5 + (x - 0.5) * f

    if preset == "clarendon":        # 대비·채도 up, 그림자 푸르게, 밝은 곳 따뜻하게
        a = sat(con(a, 1.2), 1.15)
        lum = a.mean(axis=2, keepdims=True)
        a = a + np.concatenate([0.03 * lum, 0 * lum, 0.06 * (1 - lum)], axis=2)
    elif preset == "juno":           # 채도 up, 따뜻한 톤
        a = con(sat(a, 1.25), 1.08) + np.array([0.04, 0.0, -0.03], dtype=np.float32)
    elif preset == "gingham":        # 페이드(검은색 들뜸), 채도 down
        a = sat(0.85 * a + 0.10, 0.85) + np.array([0.02, 0.0, 0.0], dtype=np.float32)
    elif preset == "lark":           # 밝게, 채도 살짝 down, 시원하게
        a = sat(a * 1.08, 0.9) + np.array([0.0, 0.0, 0.02], dtype=np.float32)
    elif preset == "valencia":       # 따뜻한 페이드 + 약한 세피아
        a = 0.9 * a + 0.06
        sep = a @ np.array([[0.393, 0.349, 0.272], [0.769, 0.686, 0.534], [0.189, 0.168, 0.131]], dtype=np.float32)
        a = 0.85 * a + 0.15 * sep
    elif preset == "inkwell":        # 흑백
        g = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        a = np.repeat(con(g, 1.1)[..., None], 3, axis=2)
    elif preset == "grain":          # 필름 그레인만 (노이즈를 '더하는' 편집)
        a = a + np.random.default_rng(0).normal(0, 0.03, a.shape[:2])[..., None].astype(np.float32)
    else:
        raise KeyError(preset)
    if preset != "grain":            # 비네팅
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
        a = a * (1 - 0.25 * r2)[..., None]
    return jpeg(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)), 85)


def op_edit_train(im: Image.Image, rng: random.Random) -> Image.Image:
    """학습 증강 전용 '보정 필터' (사람의 편집, AI 아님) — v5.
    평가 조건 phoneedit(양방향 필터 d9 + 언샤프 r2 + JPEG85)은 학습에 안 보이게 남기려고 다른 알고리즘만 쓴다:
      스무딩(70%)  가우시안 혼합 / 미디언 / 도메인 변환 엣지 보존 필터 중 하나
      선명도(60%)  PIL Sharpness (3x3 커널 혼합, 언샤프 마스크 아님)
      색·톤(70%)   밝기·대비·채도
      로컬 대비(25%) CLAHE (L 채널)
    하나도 안 뽑히면 스무딩을 강제 (라벨 '보정 필터 편집'이 사실이 되도록). JPEG 은 여기서 안 함 (뒤의 공통 JPEG/SNS 가 담당).
    두 클래스에 같은 확률로 적용 -> '매끈함·샤픈 = AI' 지름길을 끊는다 (#47)."""
    import cv2
    from PIL import ImageEnhance
    do_smooth, do_sharp, do_color, do_clahe = (rng.random() < p for p in (0.7, 0.6, 0.7, 0.25))
    if not (do_smooth or do_sharp or do_color or do_clahe):
        do_smooth = True
    a = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    if do_smooth:
        k = rng.choice(("gauss", "median", "domain"))
        if k == "gauss":
            al = rng.uniform(0.3, 0.7)
            a = cv2.addWeighted(cv2.GaussianBlur(a, (0, 0), rng.uniform(1.0, 2.5)), al, a, 1.0 - al, 0)
        elif k == "median":
            a = cv2.medianBlur(a, rng.choice((3, 5)))
        else:
            a = cv2.edgePreservingFilter(a, flags=rng.choice((1, 2)), sigma_s=rng.uniform(10, 40),
                                         sigma_r=rng.uniform(0.1, 0.3))
    out = Image.fromarray(np.ascontiguousarray(a))
    if do_sharp:
        out = ImageEnhance.Sharpness(out).enhance(rng.uniform(1.3, 2.5))
    if do_color:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.92, 1.08))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.9, 1.15))
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.85, 1.3))
    if do_clahe:
        lab = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=rng.uniform(1.2, 2.5), tileGridSize=(8, 8)).apply(
            np.ascontiguousarray(lab[..., 0]))
        out = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    return out


OPS = {"insta": op_insta, "kakao": op_kakao, "screenshot": op_screenshot, "multihop": op_multihop,
       "phoneedit": op_phoneedit}
OP_KR = {"insta": "인스타그램풍 재압축", "kakao": "메신저 일반화질풍 재압축",
         "screenshot": "화면 캡처", "multihop": "캡처 후 메신저 재전송", "phoneedit": "보정앱 편집",
         "edit": "보정 필터 편집"}


def apply(op: str, im: Image.Image, rng: random.Random, view_scale: float = 1.0, bars: bool = True) -> Image.Image:
    if op == "insta":
        return op_insta(im, rng, view_scale)
    if op == "kakao":
        return op_kakao(im, rng, view_scale)
    if op == "screenshot":
        return op_screenshot(im, rng, bars=bars)
    if op == "multihop":
        return op_multihop(im, rng, view_scale, bars=bars)
    if op == "phoneedit":
        return op_phoneedit(im)
    raise KeyError(op)


def apply_view(op: str, im: Image.Image, rng: random.Random, bars: bool) -> Image.Image:
    """학습/평가용: '뷰 이미지'(384 크롭 / 768 전체)에 세탁을 적용.
    원본 해상도 기준 상한(1080 등)을 쓰면 원본이 큰 real(2~4MP)만 더 많이 축소돼 크기가 class 단서가 된다.
    그래서 축소 비율을 원본과 무관한 랜덤 값으로 둔다 (두 클래스 동일 분포)."""
    if op == "insta":
        return jpeg(rescale(im, rng.uniform(0.70, 0.95), Image.BICUBIC), rng.randint(72, 85))
    if op == "kakao":
        return jpeg(rescale(im, rng.uniform(0.55, 0.85), Image.BICUBIC), rng.randint(60, 80))
    if op == "screenshot":
        return op_screenshot(im, rng, bars=bars)
    if op == "multihop":
        im = op_screenshot(im, rng, bars=bars)
        return jpeg(rescale(im, rng.uniform(0.55, 0.85), Image.BICUBIC), rng.randint(60, 80))
    raise KeyError(op)


def snap32(im: Image.Image) -> Image.Image:
    """Qwen-VL 은 32px 단위 격자 -> 32 배수로 '내림' 축소 (프로세서의 반올림 확대를 피함)."""
    w, h = im.size
    w2, h2 = max(32, (w // 32) * 32), max(32, (h // 32) * 32)
    return im if (w2, h2) == (w, h) else im.resize((w2, h2), Image.BICUBIC)


# ---------------------------------------------------------------- 실제 왕복 파일 분석
# IJG(libjpeg) 표준 휘도 양자화 테이블 (quality 50 기준)
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def _ijg_table(q: int) -> np.ndarray:
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((_STD_LUMA * s + 50) / 100), 1, 255)


def estimate_jpeg_quality(im: Image.Image) -> int | None:
    """양자화 테이블을 IJG 표준 스케일과 비교해 품질(1~100) 추정. JPEG 가 아니면 None.
    (지그재그/자연순서 차이는 정렬 비교로 무시 — 근사치)"""
    qt = getattr(im, "quantization", None)
    if not qt:
        return None
    luma = np.sort(np.array(qt[0], dtype=np.float64))
    best, best_err = None, 1e18
    for q in range(1, 101):
        err = np.abs(np.sort(_ijg_table(q)) - luma).sum()
        if err < best_err:
            best, best_err = q, err
    return best


def inspect_dir(d: Path) -> None:
    import pandas as pd
    rows = []
    for p in sorted(d.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".heic"}:
            continue
        try:
            im = Image.open(p)
        except Exception as e:
            rows.append({"file": p.name, "error": repr(e)})
            continue
        exif = im.getexif() if hasattr(im, "getexif") else {}
        rows.append({"file": p.name, "format": im.format, "w": im.size[0], "h": im.size[1],
                     "long": max(im.size), "jpeg_q": estimate_jpeg_quality(im),
                     "subsampling": getattr(im, "layers", None), "exif_tags": len(exif), "kb": p.stat().st_size // 1024})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if "jpeg_q" in df and df["jpeg_q"].notna().any():
        print(f"\n긴 변 최빈값: {df['long'].mode().tolist()} / JPEG 품질 추정 중앙값: {df['jpeg_q'].median():.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", type=Path)
    ap.add_argument("--make", nargs=2, type=Path, metavar=("IN_DIR", "OUT_DIR"))
    ap.add_argument("--op", choices=list(OPS), default="insta")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.inspect:
        inspect_dir(args.inspect)
    if args.make:
        src, dst = args.make
        dst.mkdir(parents=True, exist_ok=True)
        rng = random.Random(args.seed)
        n = 0
        for p in sorted(src.rglob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                # 세탁 결과(이미 JPEG 를 거침)를 그대로 보존하려고 PNG 로 저장 (재압축 방지)
                apply(args.op, Image.open(p).convert("RGB"), rng).save(dst / f"{p.stem}_{args.op}.png")
                n += 1
        print(f"{n} files -> {dst}")


if __name__ == "__main__":
    main()
