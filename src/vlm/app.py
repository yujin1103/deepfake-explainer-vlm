"""로컬 웹 데모 (발표 영상 녹화용): 이미지·동영상을 끌어다 놓으면 판정·P(AI)·근거 상자·설명을 보여 준다.

    docker compose up app          -> 브라우저에서 http://127.0.0.1:7860
보안: 컨테이너 안에서는 0.0.0.0 으로 열지만 호스트에는 127.0.0.1 로만 연결 (docker-compose.yml app 서비스).
      이 PC 는 공인 IP 직결이라 포트를 모든 인터페이스에 열면 인터넷에 노출된다 (troubleshooting #52).
판정·전처리·그림은 explain.py 와 같은 함수를 쓴다 (평가·데모와 같은 결과).
두 단계 (사진): 1단계 서명·AI 표시 확인 (src/vlm/provenance.py: C2PA 전자서명·IPTC) -> 2단계 탐지기(VLM) 판정·근거·보류.
  서명은 남아 있으면 가장 확실하지만 다시 저장·캡처하면 사라지므로, 없을 때 2단계가 판단한다. 원본 바이트가 필요해 파일로 받는다.
GPU 메모리를 약 9GB 쓰므로 학습·평가와 동시에 띄우지 않는다.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from src.vlm import provenance
from src.vlm.evaluate import parse_json, score_pfake
from src.vlm.explain import (COND_KR, make_view, render_image, render_video, sample_frames, to_view, verdict_of)
from src.vlm.sft_data import PROMPT

COND_CHOICES = {"그대로 (JPEG 90)": "jpeg90", "메신저로 보낸 것처럼": "kakao", "화면 캡처처럼": "screenshot",
                "캡처 후 메신저 재전송": "multihop", "보정앱 편집 (스무딩+샤픈)": "phoneedit"}


def build(model, proc, op: dict, generate):
    import gradio as gr

    def analyze_image(path, cond_label, blur):
        if not path:
            return None, "", "", ""
        try:
            prov = provenance.describe(provenance.check(path))
        except Exception as e:                                 # 서명 확인이 실패해도 탐지기는 그대로
            prov = f"### 1단계 서명·표시 확인: 읽기 실패 ({str(e)[:120]})"
        cond = COND_CHOICES[cond_label]
        if cond != "jpeg90":
            prov += "\n- (2단계는 고른 공유 상황을 흉내 낸 사진으로 판단합니다. 실제로 캡처·재전송하면 1단계 서명도 사라집니다)"
        img = Image.open(path)
        view, note = make_view(ImageOps.exif_transpose(img).convert("RGB"))
        v = to_view(view, cond, "upload")
        p = score_pfake(model, proc, [v])[0]
        verdict = verdict_of(p, op)
        j = parse_json(generate(model, proc, [v], PROMPT, max_new_tokens=320)[0])
        out = Path(tempfile.mkdtemp()) / "result.jpg"
        render_image(v, p, verdict, j, op, out, blur, title=COND_KR[cond])
        head = f"### 2단계 탐지기(VLM): {verdict}  ·  P(AI) = {p:.3f}\n판정 규칙: {op['rule']}"
        return str(out), prov, head, json.dumps(j, ensure_ascii=False, indent=1) if j else "(설명 생성 실패)"

    def analyze_video(path, n_frames, blur):
        if not path:
            return None, "", ""
        frames, times = sample_frames(path, int(n_frames))
        mv = [make_view(f) for f in frames]
        frames = [m[0] for m in mv]
        views = [to_view(f, "jpeg90", f"upload:{t:.2f}") for f, t in zip(frames, times)]
        ps = score_pfake(model, proc, views)
        p = sum(ps) / len(ps)
        verdict = verdict_of(p, op)
        rep = min(range(len(ps)), key=lambda i: abs(ps[i] - p))
        j = parse_json(generate(model, proc, [views[rep]], PROMPT, max_new_tokens=320)[0])
        out = Path(tempfile.mkdtemp()) / "result.jpg"
        render_video(frames, ps, times, p, verdict, j, op, out, blur, title="동영상")
        head = (f"## {verdict}  ·  프레임 평균 P(AI) = {p:.3f}\n"
                + " · ".join(f"{t:.1f}s {x:.2f}" for t, x in zip(times, ps))
                + "\n\n이미지로 학습한 모델을 프레임마다 적용한 결과 (시간 정보는 쓰지 않음)")
        return str(out), head, json.dumps(j, ensure_ascii=False, indent=1) if j else "(설명 생성 실패)"

    with gr.Blocks(title="딥페이크 설명 VLM") as demo:
        gr.Markdown("# 딥페이크 설명 VLM\nQwen3-VL-8B + QLoRA · AI 생성 여부, 근거 위치, 설명을 답하고 애매하면 판단을 보류합니다.")
        with gr.Tab("이미지"):
            with gr.Row():
                with gr.Column():
                    img = gr.File(file_types=["image"], type="filepath", label="사진 파일 (끌어다 놓기 · 원본 그대로 받아 서명도 확인)")
                    preview = gr.Image(label="올린 사진", interactive=False, height=320)
                    img.change(lambda f: f, img, preview)
                    cond = gr.Radio(list(COND_CHOICES), value="그대로 (JPEG 90)", label="공유 상황 흉내 (선택)")
                    blur = gr.Checkbox(False, label="결과 그림 블러 (실제 인물 사진을 화면에 보일 때)")
                    btn = gr.Button("분석", variant="primary")
                with gr.Column():
                    out_img = gr.Image(label="결과")
                    out_prov = gr.Markdown()
                    out_head = gr.Markdown()
                    out_json = gr.Code(label="모델 출력 (JSON)", language="json")
            btn.click(analyze_image, [img, cond, blur], [out_img, out_prov, out_head, out_json])
        with gr.Tab("동영상"):
            with gr.Row():
                with gr.Column():
                    vid = gr.Video(label="동영상 (끌어다 놓기)")
                    nf = gr.Slider(4, 16, value=8, step=1, label="뽑을 프레임 수")
                    vblur = gr.Checkbox(False, label="결과 그림 블러")
                    vbtn = gr.Button("분석", variant="primary")
                with gr.Column():
                    vout_img = gr.Image(label="결과")
                    vout_head = gr.Markdown()
                    vout_json = gr.Code(label="대표 프레임의 모델 출력 (JSON)", language="json")
            vbtn.click(analyze_video, [vid, nf, vblur], [vout_img, vout_head, vout_json])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--op", type=Path, default=Path("configs/operating_point.json"))
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    from src.vlm.qwen import generate, load
    op = json.loads(args.op.read_text(encoding="utf-8"))
    model, proc = load(args.model, quant4=True, adapter=op["adapter"])
    demo = build(model, proc, op, generate)
    demo.queue(max_size=4).launch(server_name="0.0.0.0", server_port=args.port, share=False, show_api=False)


if __name__ == "__main__":
    main()
