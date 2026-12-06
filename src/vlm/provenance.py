"""1단계: 서명·AI 표시 확인 — C2PA 콘텐츠 자격증명(전자서명) + IPTC 디지털 출처 표시. 있으면 탐지기보다 먼저 보여 준다.

왜: 탐지기(2단계, 우리 VLM)는 생성 실력이 좋아질수록 어려워진다. 반면 생성 회사·카메라가 넣은 서명은 남아 있기만 하면
가장 확실한 증거다. 하지만 다시 저장·업로드·캡처하면 대부분 사라진다 (OpenFake 원본: GPT-image 54~68% 만 남음,
오픈 생성기는 1~5%). 그래서 '서명 확인 → 없으면 탐지기 + 보류' 의 두 단계로 판단한다.

  - C2PA: 파일 안의 서명된 기록(JUMBF). 서명자(인증서 발급자), 생성 도구, 출처 종류(AI 생성 / 카메라 촬영 …), 검증 결과
  - IPTC DigitalSourceType: 서명 없는 메타데이터 표시 (XMP). 누구나 넣고 지울 수 있어 '참고'로만
라이브러리: c2pa-python (웹 데모 이미지에만 설치, docker/app/Dockerfile)

    python -m src.vlm.provenance --scan data/external/openfake/core/fake --out outputs/provenance     # 폴더별 집계
    python -m src.vlm.provenance --file 사진.png                                                     # 한 장
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SOURCE_KR = {
    "trainedAlgorithmicMedia": "AI 생성", "compositeWithTrainedAlgorithmicMedia": "AI 로 일부 합성",
    "algorithmicMedia": "알고리즘 생성", "compositeSynthetic": "합성", "algorithmicallyEnhanced": "알고리즘 보정",
    "digitalCapture": "카메라 촬영", "computationalCapture": "카메라 촬영(연산)", "negativeFilm": "필름 스캔",
    "positiveFilm": "필름 스캔", "print": "인쇄물 스캔", "minorHumanEdits": "사람이 약간 편집",
    "compositeCapture": "촬영 합성", "screenCapture": "화면 캡처", "dataDrivenMedia": "데이터 기반 생성",
}
AI_SOURCES = {"trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia"}
CAPTURE_SOURCES = {"digitalCapture", "computationalCapture", "negativeFilm", "positiveFilm"}


def read_c2pa(path: str | Path) -> dict | None:
    """C2PA 기록이 없으면 None. 있으면 서명자·도구·출처 종류·검증 상태."""
    try:
        import c2pa
    except ImportError:
        return {"error": "c2pa-python 없음"}
    try:
        with c2pa.Reader(str(path)) as r:
            store = json.loads(r.json())
    except Exception as e:                                   # 기록이 없으면 ManifestNotFound 류 예외
        msg = str(e)
        if any(k in msg for k in ("NotFound", "not found", "No manifest", "JumbfNotFound", "no JUMBF")):
            return None
        return {"error": msg[:200]}
    active = store.get("active_manifest")
    mans = store.get("manifests") or {}
    m = mans.get(active, {})
    sig = m.get("signature_info") or {}
    sources = []                                              # 출처 종류는 바깥 기록(열기·저장)이 아니라 안쪽 원본 기록에 있을 수 있다
    for mm in mans.values():
        for a in mm.get("assertions") or []:
            if str(a.get("label", "")).startswith("c2pa.actions"):
                for act in (a.get("data") or {}).get("actions") or []:
                    d = act.get("digitalSourceType")
                    if d:
                        sources.append(str(d).rstrip("/").rsplit("/", 1)[-1])
    gen = m.get("claim_generator") or ", ".join(str(g.get("name", "")) for g in (m.get("claim_generator_info") or []))
    am = ((store.get("validation_results") or {}).get("activeManifest") or {})
    fails = [x.get("code", "") for x in am.get("failure", [])] or             [e.get("code", str(e)) if isinstance(e, dict) else str(e) for e in (store.get("validation_status") or [])]
    # 인증서 신뢰·만료(신뢰 목록을 설정하지 않았거나 서명 인증서가 지금은 만료) 와 내용 변조(해시 불일치)를 구분
    trust_only = [c for c in fails if c.startswith(("signingCredential.", "timeStamp."))]
    integrity_ok = len(fails) == len(trust_only)
    state = store.get("validation_state") or ("Invalid" if fails else "Valid")
    return {"issuer": sig.get("issuer") or sig.get("common_name"), "time": sig.get("time"), "generator": gen,
            "sources": sorted(set(sources)), "state": state, "integrity_ok": integrity_ok,
            "trust_issues": sorted(set(trust_only)), "errors": sorted(set(fails) - set(trust_only))[:5]}


def read_iptc(path: str | Path) -> list[str]:
    """XMP 의 Iptc4xmpExt:DigitalSourceType (서명 없음). 파일 바이트에서 newscodes URI 를 찾는다."""
    b = Path(path).read_bytes()
    return sorted({m.decode() for m in re.findall(rb"digitalsourcetype/([A-Za-z]+)", b)})


def check(path: str | Path) -> dict:
    c, ip = read_c2pa(path), read_iptc(path)
    signed_ok = bool(c) and "error" not in c and (c.get("state") in ("Valid", "Trusted") or c.get("integrity_ok"))
    srcs = set(c.get("sources", [])) if c and "error" not in c else set()
    if signed_ok and srcs & AI_SOURCES:
        verdict = f"AI 생성 (서명 확인: {c.get('issuer') or '?'})"
    elif signed_ok and srcs & CAPTURE_SOURCES:
        verdict = f"카메라 촬영 (서명 확인: {c.get('issuer') or '?'})"
    elif signed_ok:
        verdict = f"서명 있음: {c.get('issuer') or '?'} (출처 종류 표시 없음)"
    elif c and "error" not in c:
        verdict = "서명이 있으나 내용이 서명 뒤에 바뀜 (변조 또는 재편집)"
    elif set(ip) & AI_SOURCES:
        verdict = "AI 생성 표시 (서명 없음, 참고용)"
    elif set(ip) & CAPTURE_SOURCES:
        verdict = "카메라 촬영 표시 (서명 없음, 참고용)"
    else:
        verdict = "서명·표시 없음 → 2단계 탐지기로 판단"
    return {"verdict": verdict, "c2pa": c, "iptc": ip}


def describe(r: dict) -> str:
    """웹 데모에 보일 한국어 요약 (Markdown)."""
    lines = [f"### 1단계 서명·표시 확인: {r['verdict']}"]
    c = r["c2pa"]
    if c and "error" not in c:
        src = ", ".join(SOURCE_KR.get(s, s) for s in c["sources"]) or "-"
        lines.append(f"- C2PA 서명: 서명자 **{c.get('issuer') or '-'}** · 도구 {c.get('generator') or '-'} · 출처 종류 {src}"
                     + (f" · 서명 시각 {c['time']}" if c.get("time") else ""))
        lines.append("- 내용 무결성: " + ("서명 이후 바뀌지 않음 (해시 일치)" if c.get("integrity_ok") else f"**바뀜** ({', '.join(c['errors'])})"))
        if c.get("trust_issues"):
            lines.append(f"- 인증서 확인: {', '.join(c['trust_issues'])} (C2PA 신뢰 목록을 설정하지 않았거나 인증서가 지금은 만료 — 내용 변조와는 별개)")
    elif c and "error" in c:
        lines.append(f"- C2PA 읽기 오류: {c['error']}")
    else:
        lines.append("- C2PA 서명: 없음 (원래 없었거나, 다시 저장·업로드·캡처하면서 사라짐)")
    lines.append(f"- IPTC 출처 표시: {', '.join(SOURCE_KR.get(s, s) for s in r['iptc']) or '없음'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path)
    ap.add_argument("--scan", type=Path, nargs="*", default=[], help="하위 폴더(생성기)별로 집계할 폴더")
    ap.add_argument("--out", type=Path, default=Path("outputs/provenance"))
    args = ap.parse_args()
    if args.file:
        r = check(args.file)
        print(describe(r))
        print(json.dumps(r, ensure_ascii=False, indent=1))
    rows = []
    for root in args.scan:
        for d in sorted(x for x in root.iterdir() if x.is_dir()):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    r = check(f)
                    c = r["c2pa"] if r["c2pa"] and "error" not in r["c2pa"] else {}
                    rows.append({"root": root.name, "generator": d.name, "file": str(f), "verdict": r["verdict"],
                                 "c2pa_state": c.get("state"), "integrity_ok": c.get("integrity_ok"), "issuer": c.get("issuer"),
                                 "c2pa_ai": bool(set(c.get("sources", [])) & AI_SOURCES),
                                 "iptc_ai": bool(set(r["iptc"]) & AI_SOURCES)})
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out / "files.csv", index=False, encoding="utf-8-sig")
        g = df.groupby(["root", "generator"])
        t = pd.DataFrame({"파일": g.size(),
                          "C2PA 서명 있음 %": g.c2pa_state.apply(lambda s: s.notna().mean() * 100).round(0),
                          "그중 내용 무결 %": g.integrity_ok.apply(lambda s: (s[s.notna()] == True).mean() * 100 if s.notna().any() else float("nan")).round(0),
                          "서명에 AI 생성 표시 %": g.c2pa_ai.mean().mul(100).round(0),
                          "IPTC AI 표시 %": g.iptc_ai.mean().mul(100).round(0),
                          "서명·표시 없음 %": g.verdict.apply(lambda s: s.str.startswith("서명·표시 없음").mean() * 100).round(0),
                          "서명자 (가장 많은)": g.issuer.agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "-")})
        t = t[t["서명·표시 없음 %"] < 100]
        md = ["# AI 원본 파일에 남은 서명·AI 표시 (src/vlm/provenance.py)", "",
              "C2PA = 생성 회사의 전자서명(검증 가능), IPTC = 서명 없는 메타데이터 표시. 폴더 안 모든 파일 기준, 하나도 없는 생성기는 생략.", "",
              t.reset_index().to_markdown(index=False)]
        (args.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
        print("\n".join(md))


if __name__ == "__main__":
    main()
