"""Privacy-preserving Learned-Slot Cross-Attention Neural Map for compact VPS.

Architecture:
  - Frozen Apache-2.0 visual backbone (DINOv2-ViT-S/14 by default, or torchvision ResNet34-FPN).
  - Compact per-block map (~1.7 MB in fp16): stores ZERO raw photos and ZERO raw image descriptors—
    only M learned latent 3D map slots + a lightweight 2-layer cross-attention coordinate decoder.
  - At query time, query image patch tokens cross-attend into the M learned map slots to predict
    dense 3D ENU scene coordinates and aleatoric confidence logits for PnP-RANSAC 6-DoF localization.
"""
from __future__ import annotations

import math
import random
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FeatureBackbone(nn.Module):
    """Frozen dense patch feature extractor (Apache-2.0 DINOv2-ViT-S/14 or ResNet34-FPN)."""

    def __init__(self, kind: str = "dinov2"):
        super().__init__()
        self.kind = kind
        if kind == "dinov2":
            self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
            self.out_dim = 384
            self.stride = 14
        elif kind == "resnet34":
            from torchvision.models import ResNet34_Weights, resnet34

            m = resnet34(weights=ResNet34_Weights.DEFAULT)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
            self.l1, self.l2, self.l3 = m.layer1, m.layer2, m.layer3
            self.out_dim = 384  # concat l2 (128) + upsampled l3 (256) at stride 8
            self.stride = 8
        else:
            raise ValueError(f"Unknown backbone: {kind}")

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] normalized RGB -> [B, C, Hf, Wf] L2-normalized features."""
        if self.kind == "dinov2":
            B, _, H, W = x.shape
            hf, wf = H // self.stride, W // self.stride
            x = x[:, :, : hf * self.stride, : wf * self.stride]
            out = self.net.forward_features(x)["x_norm_patchtokens"]  # [B, hf*wf, 384]
            feat = out.transpose(1, 2).reshape(B, self.out_dim, hf, wf)
        else:
            h = self.stem(x)
            f1 = self.l1(h)
            f2 = self.l2(f1)
            f3 = self.l3(f2)
            f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            feat = torch.cat([f2, f3_up], dim=1)
        return F.normalize(feat, dim=1)


class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention (query image patches -> learned map slots) + FFN."""

    def __init__(self, dim: int = 256, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q


class SlotCrossAttnMap(nn.Module):
    """Compact privacy-preserving neural map for a ~100 m geo-block (~1.7 MB in fp16).

    Stores M learned latent 3D map slots (NOT raw image patches) + a 2-layer cross-attention
    decoder that maps query patch features -> 3D block-local ENU coordinates + confidence.
    """

    def __init__(
        self,
        in_dim: int = 384,
        dim: int = 256,
        num_slots: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.num_slots = num_slots
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Learned abstract scene slots (the compact private map representation)
        self.map_tokens = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim))
        self.blocks = nn.ModuleList([CrossAttnBlock(dim, num_heads) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(dim)
        self.coord_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 4),  # [x, y, z, log_sigma]
        )

    def forward(self, feat_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """feat_tokens: [B, N, in_dim] -> (xyz [B, N, 3], log_sigma [B, N])."""
        B = feat_tokens.shape[0]
        q = self.in_proj(feat_tokens)
        kv = self.map_tokens.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv)
        out = self.coord_head(self.out_norm(q))
        xyz = out[..., :3]
        log_sigma = out[..., 3].clamp(-4.0, 4.0)
        return xyz, log_sigma

    def config(self) -> dict:
        return dict(
            in_dim=self.in_dim,
            dim=self.dim,
            num_slots=self.num_slots,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
        )


def preprocess_bgr(
    bgr: np.ndarray,
    long_side: int = 518,
    stride: int = 14,
) -> Tuple[torch.Tensor, float, float]:
    """Resize BGR image to multiple of stride and normalize for ImageNet/DINOv2.

    Returns (tensor [1, 3, H_new, W_new], sx, sy) where x_orig = x_new / sx, y_orig = y_new / sy.
    """
    h0, w0 = bgr.shape[:2]
    scale = long_side / max(h0, w0)
    wn = max(stride, int(round(w0 * scale / stride)) * stride)
    hn = max(stride, int(round(h0 * scale / stride)) * stride)
    rgb = cv2.resize(bgr, (wn, hn), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    rgb = (rgb - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    t = torch.from_numpy(rgb.transpose(2, 0, 1))[None]
    return t, wn / w0, hn / h0


def augment_bgr(bgr: np.ndarray, strong: bool = True) -> np.ndarray:
    """Photometric / night / rain / blur augmentation for domain-robust VPS training."""
    img = bgr.astype(np.float32) / 255.0

    # Random dusk / night / exposure gamma shift
    if random.random() < (0.75 if strong else 0.4):
        if random.random() < 0.35:  # synthetic dusk / night
            gamma = random.uniform(1.6, 3.0)
            gain = random.uniform(0.35, 0.75)
            img = np.power(np.clip(img, 1e-4, 1.0), gamma) * gain
            # Cool blue or warm sodium streetlight tint
            tint = np.array([1.15, 1.0, 0.85] if random.random() < 0.5 else [0.82, 0.96, 1.12], np.float32)
            img = img * tint
        else:
            alpha = random.uniform(0.65, 1.35)
            beta = random.uniform(-0.12, 0.12)
            img = img * alpha + beta

    # Random channel color jitter
    if random.random() < 0.6:
        img = img * np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)

    # Synthetic rain streaks
    if strong and random.random() < 0.25:
        h, w = img.shape[:2]
        rain = np.zeros((h, w), np.float32)
        n_drops = random.randint(120, 350)
        xs = np.random.randint(0, w, n_drops)
        ys = np.random.randint(0, h, n_drops)
        dx = random.randint(-4, 4)
        dy = random.randint(12, 28)
        for x, y in zip(xs, ys):
            cv2.line(rain, (int(x), int(y)), (int(x + dx), int(y + dy)), random.uniform(0.15, 0.35), 1)
        rain = cv2.GaussianBlur(rain, (3, 3), 0)
        img = img * (1.0 - 0.3 * rain[..., None]) + rain[..., None]

    # Mild Gaussian / motion blur
    if random.random() < 0.3:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Mild sensor noise (common at night)
    if random.random() < 0.35:
        sigma = random.uniform(0.005, 0.03)
        img = img + np.random.normal(0.0, sigma, img.shape).astype(np.float32)

    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def patch_grid_centers(hf: int, wf: int, stride: int, sx: float, sy: float) -> np.ndarray:
    """Return original-image pixel coordinates (u, v) of each feature patch center: [hf*wf, 2]."""
    ys = (np.arange(hf, dtype=np.float32) + 0.5) * stride / sy
    xs = (np.arange(wf, dtype=np.float32) + 0.5) * stride / sx
    u, v = np.meshgrid(xs, ys)
    return np.stack([u.reshape(-1), v.reshape(-1)], axis=1)


def enu_projection_scales(lat0: float) -> Tuple[float, float]:
    """Metres per degree (east_per_deg_lon, north_per_deg_lat) near lat0."""
    return 111320.0 * math.cos(math.radians(lat0)), 110574.0
