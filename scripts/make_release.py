"""제출물 묶기 (호스트에서 실행).

    python scripts/make_release.py                      # 최종 모델 v6 기준
    python scripts/make_release.py --final v7           # v7 을 최종으로 정한 뒤 (v6 어댑터도 같이 넣으려면 --extra-adapters v6)
    python scripts/make_release.py --final v8 --extra-adapters v7 --keep-generated   # 최종 v8 (12/7), 비교용 v7 어댑터 포함

만드는 것
  release/cv_deepfake_vlm_code.zip   소스코드 = git 에 커밋된 파일 그대로 (git archive HEAD)
  release/dataset/                   구글 드라이브에 올릴 zip 들 + README_DATASET.md (최종 모델·학습 데이터 구성을 자동으로 적음)
  outputs/summaries/                 평가 요약(작은 파일)을 git 에 올리려고 한곳에 모음
  README.md 의 <!-- FINAL_MODEL --> 구간      최종 모델 수치를 같은 계산으로 갱신

순서: 결과가 바뀌면  make_release.py --final vN --summaries  ->  git commit  ->  make_release.py --final vN
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release"
DS = REL / "dataset"

# 학습 데이터 그룹 -> (클래스, 설명, 어디서 구하나)
GROUP_DESC = {
    "archive": ("실제", "인물 사진 아카이브 (얼굴)", "재배포 안 함 (라이선스 불명)"),
    "cc12m_real": ("실제", "CC12M 웹 인물 사진", "URL 목록 → src/data/crawl_cc12m.py"),
    "julien": ("실제", "julienlucas 공개셋 (MIT)", "Hugging Face 링크"),
    "openfake_train_real": ("실제", "OpenFake core/train 실제 사진 (LAION · Pexels)", "Hugging Face 링크 → scripts/dl_v7.sh"),
    "capstone": ("AI", "이전 프로젝트에서 생성 (SDXL 계열 · FLUX.2-klein, 재사용)", "직접 생성 (미포함)"),
    "h1": ("AI", "일상 인물 사진, 템플릿 프롬프트 (FLUX.2-klein)", "01 zip"),
    "h1c": ("AI", "실제 웹 사진 캡션으로 생성 (FLUX.2-klein)", "02 zip"),
    "h2": ("AI", "부분 편집 (실제 사진의 눈·입·머리·배경; v8 은 FLUX.2-klein + FLUX.1 Kontext 보강 포함)", "메타데이터만 (03 zip)"),
    "treasure_train": ("AI", "Treasure 오픈 생성기 7종", "Hugging Face (게이트) → src/data/download_treasure.py"),
    "treasure_prev": ("AI", "구세대 상용 3종 (MJ V6.1 · Seedream 3.0 · sora-image)", "Hugging Face → scripts/dl_v6.sh"),
    "openfake_train_fake": ("AI", "OpenFake core/train 생성기 (테스트와 안 겹치는 것만)", "Hugging Face → scripts/dl_v7.sh"),
}
NOT_INCLUDED = [
    ("상용·오픈 생성기 (Treasure, 게이트)", "https://huggingface.co/datasets/ThreeLiu/Treasure", "src/data/download_treasure.py"),
    ("실제 웹 인물 사진 (CC12M)", "https://huggingface.co/datasets/opendiffusionai/cc12m-2mp-realistic", "src/data/crawl_cc12m.py"),
    ("julienlucas 공개셋 (MIT)", "https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset",
     "src/data/download_heldout.py"),
    ("OpenFake (CC-BY-NC-4.0): v7 학습용 core/train, 외부 테스트용 core/test · reddit · 2026 추가분",
     "https://huggingface.co/datasets/ComplexDataLab/OpenFake", "scripts/dl_v7.sh, dl_external.sh, dl_latest.sh"),
    ("ShareVeo3 (Veo 3 동영상, CC-BY-NC-4.0)", "https://huggingface.co/datasets/WenhaoWang/ShareVeo3", "scripts/dl_external.sh"),
    ("Ivy-Fake 동영상 (Apache-2.0)", "https://huggingface.co/datasets/AI-Safeguard/Ivy-Fake", "scripts/dl_video_real.sh"),
    ("DF26 (2026 딥페이크 동영상, 평가 전용·재배포 금지 → 06 zip 에는 집계 summary.md 만)", "https://huggingface.co/datasets/DF26/DF26",
     "scripts/dl_df26.sh"),
    ("실제 인물 사진 아카이브", "라이선스 불명 → 재배포하지 않음", ""),
]


def final_metrics(tag: str, op: dict) -> dict:
    """최종 모델 요약 수치 (판정 문턱 기준) — README 두 곳에 같은 숫자를 쓴다."""
    from sklearn.metrics import roc_auc_score
    lo, hi = op["real_below"], op["ai_from"]
    p = pd.read_csv(ROOT / f"outputs/eval/{tag}/predictions.csv", low_memory=False)
    j = p[p.cond == "jpeg90"]
    f, r = j[j.label == "fake"].p_vlm, j[j.label == "real"].p_vlm
    pe = p[(p.cond == "phoneedit") & (p.label == "real")].p_vlm
    m = {"n_test": j.id.nunique(), "auc": roc_auc_score(j.label == "fake", j.p_vlm),
         "det": (f >= hi).mean(), "fp": (r >= hi).mean(),
         "pe_fp": (pe >= hi).mean(), "pe_hold": ((pe >= lo) & (pe < hi)).mean()}
    b = ROOT / f"outputs/eval_beauty/{tag}/predictions.csv"
    if b.exists():
        bb = pd.read_csv(b)
        br = bb[bb.label == "real"].p_beauty
        m.update(b_fp=(br >= hi).mean(), b_hold=((br >= lo) & (br < hi)).mean())
    return m


def final_block(tag: str, op: dict, m: dict) -> str:
    beauty = (f", 뷰티앱식 보정 {100 * m['b_fp']:.1f}% (보류 {100 * m['b_hold']:.1f}%)" if "b_fp" in m else "")
    return (f"- **{tag}** (`outputs/train/{tag}/adapter`, LoRA 가중치는 데이터셋 링크에 포함).\n"
            f"- 판정 규칙 `configs/operating_point.json`: P(AI) {op['real_below']} 미만 실제 / "
            f"{op['real_below']}~{op['ai_from']} 판단 보류 / {op['ai_from']} 이상 AI. {op['basis']}.\n"
            f"- 테스트 {m['n_test']:,}장 (처음 보는 상용 6종·오픈 4종 포함) JPEG 90: AUC {m['auc']:.3f}, "
            f"AI 탐지 {100 * m['det']:.1f}% / 실제 오판 {100 * m['fp']:.1f}%.\n"
            f"  보정앱 편집 실제 사진 오판 {100 * m['pe_fp']:.1f}% (보류 {100 * m['pe_hold']:.1f}%){beauty}.")


def train_table(tag: str) -> tuple[str, set]:
    t = pd.read_csv(ROOT / f"outputs/train/{tag}/train_rows.csv", low_memory=False)
    t["g"] = t.group.where(t.group != "julien", "julien")
    t.loc[t.group.str.startswith("openfake_train"), "g"] = "openfake_train_" + t.label
    rows = ["| 클래스 | 출처 | 학습 샘플 | 구하는 곳 |", "|---|---|---:|---|"]
    for g, n in t.groupby("g").size().sort_values(ascending=False).items():
        cls, desc, where = GROUP_DESC.get(g, ("?", g, ""))
        rows.append(f"| {cls} | {desc} | {n:,} | {where} |")
    rows.append(f"| | **합계** (실제 {int((t.label == 'real').sum()):,} / AI {int((t.label == 'fake').sum()):,}) | "
                f"**{len(t):,}** | |")
    return "\n".join(rows), set(t.g)


def dataset_readme(tag: str, op: dict, m: dict, extra: list[str]) -> str:
    table, groups = train_table(tag)
    extra_txt = "".join(f", {e} 어댑터도 함께 (비교용)" for e in extra)
    ni = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in NOT_INCLUDED)
    return f"""# 데이터셋 (딥페이크 설명 VLM, 컴퓨터비전 기말 프로젝트)

코드: https://github.com/yujin1103/deepfake-explainer-vlm (README.md, docs/CODE_GUIDE.md)

## 최종 모델
{final_block(tag, op, m)}

## 들어 있는 것
| 파일 | 내용 | 비고 |
|---|---|---|
| 01_generated_h1_template.zip | 일상 인물 사진 (템플릿 프롬프트). klein/ 800장(학습), zimage/ 250장(테스트) + meta.jsonl | 전부 AI 로 만든 가상 인물. 프롬프트·seed·설정이 meta.jsonl 에 |
| 02_generated_h1c_caption.zip | 실제 웹 사진 캡션으로 만든 fake. klein/ 1,800장, zimage/ 150장 + meta.jsonl | 가상 인물 |
| 03_h2_partial_edit_meta.zip | 부분 편집 메타데이터 (부위, 편집 지시문, 정답 bbox, seed): h2 700 · h2b 400 · h2k 400 (학습용) + 시험 h2k_test 150 · h2q_test 150 (Kontext · Qwen-Image-Edit, 학습 X) | 원본이 실존 인물 사진이라 이미지는 공개하지 않음 |
| 04_manifests_labels.zip | 학습·테스트 분할 (pool_{tag}.csv), teacher 체크리스트 라벨·통계, {tag} 학습 표본, 판정 규칙 | |
| 05_model_{tag}_adapter.zip | 최종 모델 {tag} 의 LoRA 어댑터 + 학습 설정·로그{extra_txt} | Qwen/Qwen3-VL-8B-Instruct 위에 얹어 사용 |
| 06_eval_results.zip | {tag} 평가 예측값(조건별 P(AI)), AUC, 뷰티앱·필터·외부·동영상 평가 결과 | 슬라이드 수치의 원자료 |

## {tag} 학습 데이터 구성 (실제로 학습에 쓴 샘플, outputs/train/{tag}/train_rows.csv)
{table}

테스트에 쓴 생성기(상용 6종·오픈 4종·Z-Image)는 어느 버전에서도 학습에 넣지 않았다.
OpenFake 학습 데이터는 우리 테스트 생성기·2026 최신 테스트 생성기·OpenFake core/test 생성기를 다운로드 단계에서 뺐다 (scripts/dl_v7.sh).
부분 편집 시험 세트(h2k_test · h2q_test)는 테스트 분할 원본으로만 만들었고 학습에 넣지 않았다. Qwen-Image-Edit 는 시험 전용이다.

## 들어 있지 않은 것 (출처에서 직접 받기, 코드에 다운로드 스크립트 있음)
| 데이터 | 받는 곳 | 스크립트 |
|---|---|---|
{ni}

## 윤리
- 부분 편집은 미성년자로 보이는 사진(Qwen3-VL-4B 판정 P <= 0.15 만 허용)과 연예인 사진을 제외하고 만들었고, 편집본 이미지는 공개하지 않는다.
- 발표·저장소의 예시 그림에서 실제 인물은 블러 처리하고, 실존 유명인을 닮은 합성 이미지는 쓰지 않는다.
- 연구·교육 목적 (비상업). 각 원본 데이터의 라이선스를 따른다.
"""


def zip_dir(dst: Path, items: list[tuple[Path, str]], store_ext=(".png", ".jpg", ".jpeg", ".webp", ".safetensors")) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w") as z:
        for src, arc in items:
            comp = zipfile.ZIP_STORED if src.suffix.lower() in store_ext else zipfile.ZIP_DEFLATED
            z.write(src, arc, compress_type=comp)
    print(f"{dst.relative_to(ROOT)}: {len(items)} files, {dst.stat().st_size / 1e6:.0f} MB")


def tree(base: str, arc_root: str) -> list[tuple[Path, str]]:
    b = ROOT / base
    return [(f, f"{arc_root}/{f.relative_to(b).as_posix()}") for f in sorted(b.rglob("*")) if f.is_file()]


def files(pairs: list[tuple[str, str]]) -> list[tuple[Path, str]]:
    return [(ROOT / s, a) for s, a in pairs if (ROOT / s).exists()]


# 평가 요약을 모으는 폴더 (eval_h2_extra: 부분 편집 시험, eval_video_native: 동영상 그대로, cue: 판정 근거 분석)
SUMMARY_DIRS = ("eval_beauty", "eval_filters", "eval_external", "eval_video", "eval_h2_extra", "eval_video_native", "cue")


def summaries(tag: str) -> None:
    out = ROOT / "outputs" / "summaries"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pairs = [(f"outputs/eval/{tag}/metrics.json", f"{tag}_metrics.json"),
             (f"outputs/eval/{tag}/summary_sets.csv", f"{tag}_summary_sets.csv"),
             (f"outputs/eval/{tag}/auc.csv", f"{tag}_auc.csv"),
             ("configs/operating_point.json", "operating_point.json"),
             (f"outputs/train/{tag}/args.json", f"train_{tag}_args.json"),
             (f"outputs/train/{tag}/log.jsonl", f"train_{tag}_log.jsonl"),
             (f"outputs/train/{tag}/val.json", f"train_{tag}_val.json"),
             ("outputs/eval/compare_v6b_v7b.md", "compare_v6b_v7b.md"),        # #68: 같은 규칙의 문턱으로 v6·v7 비교
             ("outputs/eval/compare_v7b_v8b.md", "compare_v7b_v8b.md"),        # v7·v8 각자 문턱 비교
             ("configs/operating_point_v6.json", "operating_point_v6.json"),
             ("configs/operating_point_v6b.json", "operating_point_v6b.json"),
             ("configs/operating_point_v7.json", "operating_point_v7.json"),
             ("configs/operating_point_v7b.json", "operating_point_v7b.json"),
             ("configs/operating_point_v8b.json", "operating_point_v8b.json"),
             ("configs/operating_point_v8_bug.json", "operating_point_v8_bug.json")]   # #71 버그판 (비교용)
    for d in SUMMARY_DIRS:
        for f in sorted((ROOT / "outputs" / d).glob("*/summary.md")):
            pairs.append((str(f.relative_to(ROOT)), f"{d.replace('eval_', '')}_{f.parent.name}.md"))
    for f in ("outputs/eval_beauty/v6/beauty_before_after_virtual.jpg", "outputs/eval_filters/v6/filters_virtual.jpg"):
        pairs.append((f, Path(f).name))
    n = 0
    for s, name in pairs:
        if (ROOT / s).exists():
            shutil.copy2(ROOT / s, out / name)
            n += 1
    print(f"outputs/summaries: {n} files")


def update_readme(tag: str, op: dict, m: dict) -> None:
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    block = f"<!-- FINAL_MODEL -->\n{final_block(tag, op, m)}\n<!-- /FINAL_MODEL -->"
    s2 = re.sub(r"<!-- FINAL_MODEL -->.*?<!-- /FINAL_MODEL -->", lambda _: block, s, flags=re.S)
    if s2 != s:
        p.write_text(s2, encoding="utf-8")
        print("README.md: 최종 모델 구간 갱신")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="v6", help="최종 모델 태그 (outputs/train/<tag>, outputs/eval/<tag>)")
    ap.add_argument("--extra-adapters", nargs="*", default=[], help="비교용으로 같이 넣을 다른 버전 어댑터 (예: v6)")
    ap.add_argument("--summaries", action="store_true", help="outputs/summaries 와 README 구간만 갱신 (커밋 전에)")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--keep-generated", action="store_true",
                    help="01~03 zip(생성 이미지, 버전과 무관)이 이미 있으면 다시 만들지 않음 (올리는 중인 파일을 지우지 않게)")
    args = ap.parse_args()
    tag = args.final

    op = json.loads((ROOT / "configs/operating_point.json").read_text(encoding="utf-8"))
    if f"/{tag}/" not in op["adapter"]:
        raise SystemExit(f"configs/operating_point.json 의 adapter({op['adapter']})가 --final {tag} 와 다름 -> "
                         f"먼저 python -m src.vlm.operating_point --eval outputs/eval/{tag} --adapter outputs/train/{tag}/adapter")
    m = final_metrics(tag, op)
    summaries(tag)
    update_readme(tag, op, m)
    if args.summaries:
        return

    REL.mkdir(exist_ok=True)
    code = REL / "cv_deepfake_vlm_code.zip"
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "--prefix=cv_deepfake_vlm/", "-o", str(code), "HEAD"],
                   check=True)
    print(f"{code.relative_to(ROOT)}: {code.stat().st_size / 1e6:.1f} MB (git HEAD)")
    if args.skip_dataset:
        return

    GEN = ("01_generated_h1_template.zip", "02_generated_h1c_caption.zip", "03_h2_partial_edit_meta.zip")
    if DS.exists() and args.keep_generated:
        for f in DS.iterdir():                       # 큰 01~02 는 남기고 나머지(README·03~06·이전 버전 05)만 지움
            if f.name not in GEN[:2]:
                f.unlink()
    elif DS.exists():
        shutil.rmtree(DS)
    DS.mkdir(parents=True, exist_ok=True)
    (DS / "README_DATASET.md").write_text(dataset_readme(tag, op, m, args.extra_adapters), encoding="utf-8")
    for name, items in ((GEN[0], lambda: tree("data/generated/h1", "h1")), (GEN[1], lambda: tree("data/generated/h1c", "h1c")),
                        (GEN[2], lambda: files([(f"data/generated/{d}/meta.jsonl", f"{d}/meta.jsonl")      # 메타만 (작음, 매번 다시)
                                                for d in ("h2", "h2b", "h2k", "h2k_test", "h2q_test")]))):
        if args.keep_generated and (DS / name).exists():
            print(f"{name}: 그대로 둠 (--keep-generated)")
            continue
        zip_dir(DS / name, items())
    zip_dir(DS / "04_manifests_labels.zip", files([
        (f"data/manifests/pool_{tag}.csv", f"manifests/pool_{tag}.csv"),
        ("data/manifests/teacher.jsonl", "manifests/teacher.jsonl"),
        ("data/manifests/teacher_leading.jsonl", "manifests/teacher_leading.jsonl"),
        ("data/manifests/teacher_stats.json", "manifests/teacher_stats.json"),
        (f"outputs/train/{tag}/train_rows.csv", f"manifests/train_rows_{tag}.csv"),
        ("configs/operating_point.json", "manifests/operating_point.json"),
    ]))
    model = tree(f"outputs/train/{tag}/adapter", f"{tag}/adapter") + files(
        [(f"outputs/train/{tag}/{n}", f"{tag}/{n}") for n in ("args.json", "log.jsonl", "val.json")])
    for e in args.extra_adapters:
        model += tree(f"outputs/train/{e}/adapter", f"{e}/adapter")
    zip_dir(DS / f"05_model_{tag}_adapter.zip", model)
    ev = files([(f"outputs/eval/{tag}/{n}", f"eval/{tag}/{n}") for n in
                ("predictions.csv", "auc.csv", "band_scores.csv", "metrics.json", "summary_sets.csv", "explanations.jsonl")])
    for d in SUMMARY_DIRS:
        if (ROOT / "outputs" / d).exists():
            ev += [(f, f.relative_to(ROOT / "outputs").as_posix()) for f in sorted((ROOT / "outputs" / d).rglob("*"))
                   if f.is_file() and f.suffix in (".csv", ".md", ".json", ".jpg")
                   and not ("df26" in f.as_posix().lower() and f.name != "summary.md")   # DF26 라이선스: 재배포 금지 -> 집계만
                   and not (d in ("cue", "eval_h2_extra") and f.suffix == ".jpg")]     # 실존 인물 원본의 편집본 그림은 공개 안 함
    zip_dir(DS / "06_eval_results.zip", ev)


if __name__ == "__main__":
    main()
