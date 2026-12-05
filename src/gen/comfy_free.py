"""ComfyUI 가 잡고 있는 VRAM 반환 (다음 GPU 작업 전에 호출).

    python -m src.gen.comfy_free
"""
import requests

try:
    r = requests.post("http://comfyui:8188/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    print("comfy free:", r.status_code)
except Exception as e:  # ComfyUI 가 꺼져 있으면 그냥 통과
    print("comfy free skipped:", repr(e)[:120])
