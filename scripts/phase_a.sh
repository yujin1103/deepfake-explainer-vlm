#!/usr/bin/env bash
# klein H1 직후: ComfyUI VRAM 반환 -> H2 원본 성인 필터(4B)
set -euo pipefail
echo "[$(date +%T)] comfy free"; python -m src.gen.comfy_free
echo "[$(date +%T)] adult filter"; python -m src.vlm.filter_adults --n 1600
echo "[$(date +%T)] PHASE_A_DONE"
