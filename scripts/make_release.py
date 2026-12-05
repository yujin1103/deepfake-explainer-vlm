"""제출물 묶기 (호스트에서 실행: python scripts/make_release.py).

  release/cv_deepfake_vlm_code.zip   소스코드 = git 에 커밋된 파일 그대로 (git archive HEAD)
                                     -> .env·데이터·가중치·실존 인물 사진은 .gitignore 로 이미 빠져 있음
  release/dataset/                   구글 드라이브에 올릴 폴더 (README_DATASET.md 포함)
  outputs/summaries/                 평가 요약(작은 파일)을 git 에 올리려고 한곳에 모음

순서: 결과가 바뀌면 python scripts/make_release.py --summaries -> git commit -> python scripts/make_release.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release"
DS = REL / "dataset"

SUMMARY_FILES = [  # (원본, outputs/summaries 안의 이름)
    ("outputs/eval/v6/metrics.json", "v6_metrics.json"),
    ("outputs/eval/v6/summary_sets.csv", "v6_summary_sets.csv"),
    ("outputs/eval/v6/auc.csv", "v6_auc.csv"),
    ("configs/operating_point.json", "operating_point.json"),
    ("outputs/eval_beauty/v6/summary.md", "beauty_v6.md"),
    ("outputs/eval_beauty/zeroshot8b/summary.md", "beauty_zeroshot.md"),
    ("outputs/eval_beauty/v6/beauty_before_after_virtual.jpg", "beauty_before_after_virtual.jpg"),
    ("outputs/eval_external/v6_openfake/summary.md", "external_openfake_v6.md"),
    ("outputs/eval_external/v6_latest/summary.md", "external_latest_v6.md"),
    ("outputs/eval_video/v6/summary.md", "video_v6.md"),
    ("outputs/train/v6/args.json", "train_v6_args.json"),
    ("outputs/train/v6/log.jsonl", "train_v6_log.jsonl"),
    ("outputs/train/v6/val.json", "train_v6_val.json"),
]

DATASET_README = """# 데이터셋 (딥페이크 설명 VLM, 컴퓨터비전 기말 프로젝트)

코드: GitHub 저장소 / 소스코드 zip 의 README.md, docs/CODE_GUIDE.md 참고.

## 들어 있는 것
| 파일 | 내용 | 비고 |
|---|---|---|
| 01_generated_h1_template.zip | 일상 인물 사진 (템플릿 프롬프트). klein/ 800장(학습), zimage/ 250장(테스트) + meta.jsonl | 전부 AI 로 만든 가상 인물. 프롬프트·seed·설정이 meta.jsonl 에 |
| 02_generated_h1c_caption.zip | 실제 웹 사진 캡션으로 만든 fake. klein/ 1,800장, zimage/ 150장 + meta.jsonl | 가상 인물 |
| 03_h2_partial_edit_meta.zip | 부분 편집 700건의 메타데이터 (부위, 편집 지시문, 정답 bbox, seed) | 원본이 실존 인물 사진이라 이미지는 공개하지 않음 |
| 04_manifests_labels.zip | 학습·테스트 분할 (pool_v6.csv), teacher 체크리스트 라벨·통계, v6 학습 표본, 판정 규칙 | |
| 05_model_v6_adapter.zip | 최종 모델 v6 의 LoRA 어댑터 + 학습 설정·로그 | Qwen/Qwen3-VL-8B-Instruct 위에 얹어 사용 |
| 06_eval_results.zip | v6 평가 예측값(조건별 P(AI)), AUC, 뷰티앱·외부·동영상 평가 결과 | 슬라이드 수치의 원자료 |

## 들어 있지 않은 것 (출처에서 직접 받기, 코드에 다운로드 스크립트 있음)
| 데이터 | 받는 곳 | 스크립트 |
|---|---|---|
| 상용·오픈 생성기 (Treasure, 게이트) | https://huggingface.co/datasets/ThreeLiu/Treasure | src/data/download_treasure.py |
| 실제 웹 인물 사진 (CC12M) | https://huggingface.co/datasets/opendiffusionai/cc12m-2mp-realistic | src/data/crawl_cc12m.py |
| julienlucas 공개셋 (MIT) | https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset | src/data/download_heldout.py |
| OpenFake (CC-BY-NC-4.0) | https://huggingface.co/datasets/ComplexDataLab/OpenFake | src/data/download_openfake.py |
| ShareVeo3 (CC-BY-NC-4.0) | https://huggingface.co/datasets/WenhaoWang/ShareVeo3 | scripts/dl_external.sh |
| Ivy-Fake 동영상 (Apache-2.0) | https://huggingface.co/datasets/AI-Safeguard/Ivy-Fake | scripts/dl_video_real.sh |
| 실제 인물 사진 아카이브 | 라이선스 불명 -> 재배포하지 않음 | |

## 윤리
- 부분 편집은 미성년자로 보이는 사진(Qwen3-VL-4B 판정 P <= 0.15 만 허용)과 연예인 사진을 제외하고 만들었고, 편집본 이미지는 공개하지 않는다.
- 연구·교육 목적 (비상업). 각 원본 데이터의 라이선스를 따른다.
"""


def zip_dir(dst: Path, items: list[tuple[Path, str]], store_ext=(".png", ".jpg", ".jpeg", ".safetensors")) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w") as z:
        for src, arc in items:
            comp = zipfile.ZIP_STORED if src.suffix.lower() in store_ext else zipfile.ZIP_DEFLATED
            z.write(src, arc, compress_type=comp)
    print(f"{dst.relative_to(ROOT)}: {len(items)} files, {dst.stat().st_size / 1e6:.0f} MB")


def tree(base: str, arc_root: str, pattern: str = "*") -> list[tuple[Path, str]]:
    b = ROOT / base
    return [(f, f"{arc_root}/{f.relative_to(b).as_posix()}") for f in sorted(b.rglob(pattern)) if f.is_file()]


def files(pairs: list[tuple[str, str]]) -> list[tuple[Path, str]]:
    return [(ROOT / s, a) for s, a in pairs if (ROOT / s).exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", action="store_true", help="outputs/summaries 만 갱신 (커밋 전에)")
    ap.add_argument("--skip-dataset", action="store_true")
    args = ap.parse_args()

    out = ROOT / "outputs" / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    for s, name in SUMMARY_FILES:
        if (ROOT / s).exists():
            shutil.copy2(ROOT / s, out / name)
    print(f"outputs/summaries: {len(list(out.iterdir()))} files")
    if args.summaries:
        return

    REL.mkdir(exist_ok=True)
    code = REL / "cv_deepfake_vlm_code.zip"
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "--prefix=cv_deepfake_vlm/", "-o", str(code), "HEAD"],
                   check=True)
    print(f"{code.relative_to(ROOT)}: {code.stat().st_size / 1e6:.1f} MB (git HEAD)")
    if args.skip_dataset:
        return

    DS.mkdir(parents=True, exist_ok=True)
    (DS / "README_DATASET.md").write_text(DATASET_README, encoding="utf-8")
    zip_dir(DS / "01_generated_h1_template.zip", tree("data/generated/h1", "h1"))
    zip_dir(DS / "02_generated_h1c_caption.zip", tree("data/generated/h1c", "h1c"))
    zip_dir(DS / "03_h2_partial_edit_meta.zip", files([("data/generated/h2/meta.jsonl", "h2/meta.jsonl")]))
    zip_dir(DS / "04_manifests_labels.zip", files([
        ("data/manifests/pool_v6.csv", "manifests/pool_v6.csv"),
        ("data/manifests/teacher.jsonl", "manifests/teacher.jsonl"),
        ("data/manifests/teacher_leading.jsonl", "manifests/teacher_leading.jsonl"),
        ("data/manifests/teacher_stats.json", "manifests/teacher_stats.json"),
        ("outputs/train/v6/train_rows.csv", "manifests/train_rows_v6.csv"),
        ("configs/operating_point.json", "manifests/operating_point.json"),
    ]))
    zip_dir(DS / "05_model_v6_adapter.zip", tree("outputs/train/v6/adapter", "v6/adapter") + files([
        ("outputs/train/v6/args.json", "v6/args.json"), ("outputs/train/v6/log.jsonl", "v6/log.jsonl"),
        ("outputs/train/v6/val.json", "v6/val.json")]))
    ev = files([(f"outputs/eval/v6/{n}", f"eval/v6/{n}") for n in
                ("predictions.csv", "auc.csv", "band_scores.csv", "metrics.json", "summary_sets.csv", "explanations.jsonl")])
    for d in ("outputs/eval_beauty", "outputs/eval_external", "outputs/eval_video"):
        if (ROOT / d).exists():
            ev += [(f, f.relative_to(ROOT / "outputs").as_posix()) for f in sorted((ROOT / d).rglob("*"))
                   if f.is_file() and f.suffix in (".csv", ".md", ".json", ".jpg")]
    zip_dir(DS / "06_eval_results.zip", ev)


if __name__ == "__main__":
    main()
