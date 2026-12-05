"""Deepfake_Capstone(2026-03) 의 ViT+SRM+FFT 3-stream 탐지기를 '그대로' 재현.

원본: E:/Deepfake_Capstone/trainv2.py, predict.py
- 구조·전처리는 원본과 동일하게 유지한다 (실패 재현이 목적이므로 고치지 않는다)
- 차이점은 vit_b_16(weights=None) 뿐: 체크포인트에서 전부 덮어쓰므로 결과 동일
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


class SRMFilter(nn.Module):
    def __init__(self):
        super().__init__()
        k1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 4.0
        k2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12.0
        k3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 2.0
        kernels = torch.stack([k1, k2, k3]).unsqueeze(1).repeat(1, 3, 1, 1)
        self.filter = nn.Conv2d(3, 3, kernel_size=5, padding=2, bias=False)
        self.filter.weight = nn.Parameter(kernels, requires_grad=False)
        self.srm_cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.fc = nn.Linear(128 * 4 * 4, 256)

    def forward(self, x):
        return self.fc(self.srm_cnn(torch.clamp(self.filter(x), -3, 3)).flatten(1))


class FFTModule(nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.fc = nn.Linear(128 * 4 * 4, output_dim)

    def forward(self, x):
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        mag = torch.log(torch.abs(torch.fft.fftshift(torch.fft.fft2(gray))) + 1e-8).unsqueeze(1)
        mn = mag.flatten(1).min(dim=1)[0].view(-1, 1, 1, 1)
        mx = mag.flatten(1).max(dim=1)[0].view(-1, 1, 1, 1)
        return self.fc(self.cnn((mag - mn) / (mx - mn + 1e-8)).flatten(1))


class DeepfakeDetectorV2(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        vit = models.vit_b_16(weights=None)
        vit.heads = nn.Identity()
        self.vit, self.srm, self.fft = vit, SRMFilter(), FFTModule(256)
        self.classifier = nn.Sequential(
            nn.Linear(768 + 256 + 256, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(torch.cat([self.vit(x), self.srm(x), self.fft(x)], dim=1))


# 원본 val_transform / predict.py 와 동일
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class LegacyDetector:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.classes: list[str] = list(ck["classes"])
        self.fake_idx = self.classes.index("fake")
        self.meta = {"epoch": ck.get("epoch"), "val_acc": ck.get("val_acc"), "classes": self.classes}
        self.model = DeepfakeDetectorV2(len(self.classes)).to(device).eval()
        self.model.load_state_dict(ck["model_state_dict"])
        self.device = device

    @torch.no_grad()
    def fake_prob(self, images: list[Image.Image]) -> np.ndarray:
        x = torch.stack([VAL_TRANSFORM(im.convert("RGB")) for im in images]).to(self.device)
        return F.softmax(self.model(x), dim=1)[:, self.fake_idx].float().cpu().numpy()


# ---- predict.py 의 원본 이미지 전처리 (얼굴이 크롭되지 않은 사진용) ----
def remove_black_border(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    mask = arr.sum(axis=2) > 30
    if not np.any(mask):
        return img
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return img.crop((cmin, rmin, cmax, rmax))


def legacy_face_crop(img: Image.Image, mtcnn) -> tuple[Image.Image, bool]:
    """predict.py 와 동일: 테두리 제거 -> MTCNN 최고 신뢰 얼굴 -> 30px 여백 크롭. 얼굴 없으면 전체."""
    img = remove_black_border(img.convert("RGB"))
    boxes, _ = mtcnn.detect(img)
    if boxes is None:
        return img, False
    x1, y1, x2, y2 = [int(b) for b in boxes[0]]
    m = 30
    return img.crop((max(0, x1 - m), max(0, y1 - m), min(img.width, x2 + m), min(img.height, y2 + m))), True
