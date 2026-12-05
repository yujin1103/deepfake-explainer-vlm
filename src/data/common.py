"""공통 유틸: 경로, 생성기 이름 파싱."""
from __future__ import annotations

import re
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# 이전 프로젝트(폴더 Deepfake_Capstone)에서 만든 이미지의 파일명 접두어 -> 생성기 이름 정리
_GEN_ALIASES = {
    "juggernautXL_ragnarokBy": "SDXL-Juggernaut",
    "realvisxl_v50": "SDXL-RealVis",
    "cyberrealisticXL_v90": "SDXL-CyberRealistic",
    "flux-2-klein-4b": "FLUX.2-klein-4B",
    "z_image_bf16": "Z-Image",
    "fake_v4": "Forge-v4(SDXL계열)",
    "fake_v5": "Forge-v5(SDXL계열)",
}


def stable_split(key: str, test_frac: float, salt: str = "cv2026") -> str:
    """파일명 해시로 train/test 고정 분할 (실행마다 같은 결과, 시드 없는 random_split 문제 재발 방지)."""
    import hashlib
    h = int(hashlib.md5(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"


def sample_per_group(df, col, n: int, seed: int = 0):
    """그룹별 최대 n 개 무작위 추출. (pandas 3 에서는 groupby.apply 결과에서 그룹 열이 빠져
    `KeyError: 'set'` 이 났음 -> 섞은 뒤 groupby.head 로 모든 열을 유지)"""
    return df.sample(frac=1, random_state=seed).groupby(col, sort=False).head(n)


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def parse_generator(path: Path, label: str) -> str:
    """파일명에서 생성기 이름을 뽑는다. real 은 'real'."""
    if label == "real":
        return "real"
    stem = re.sub(r"_\d+$", "", path.stem)          # 끝의 _번호 제거
    stem = stem.replace("safetensors", "")
    stem = re.sub(r"_fake.*$", "", stem)
    for key, name in _GEN_ALIASES.items():
        if stem.startswith(key):
            return name
    return "unknown"
