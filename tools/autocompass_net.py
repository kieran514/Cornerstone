"""Cornerstone-Compass: Clean-Room 100% Apache-2.0 Neural BEV-to-OSM AutoCompass Model.

Zero non-commercial dependencies (no OrienterNet / maploc code or weights):
  - Image encoder: Frozen Apache-2.0 DINOv2-ViT-S/14 + trainable 2-layer FPN neck.
  - Metric BEV lifter: Column-wise learned depth distribution + vertical attention collapse
    + exact pinhole frustum projection (using known camera fx) into a 1.0 m/px metric BEV grid
    covering 0..32 m forward and -32..+32 m laterally, followed by a lightweight residual BEV CNN.
  - OSM Map encoder: Lightweight U-Net encoding rasterized ODbL OSM semantic channels
    (areas, ways, nodes) at 0.5 m/px (128x128 = +-32 m) down to a 64x64 (1.0 m/px) feature grid.
  - Exhaustive 3-DoF (x, y, yaw) pose volume: Differentiable batched FFT cross-correlation across
    N_rot heading bins (default 48 = 7.5 deg/bin; arbitrary N_rot at inference) with learnable
    temperature, trained via 3-DoF NLL / cross-entropy + sequence-level AutoCompass filtering.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Semantic class counts matching MGL tiles.pkl (0 = empty/background + 1..K classes)
N_AREAS = 8   # building, parking, playground, grass, park, forest, water
N_WAYS = 11   # fence, wall, hedge, kerb, building_outline, cycleway, path, road, busway, tree_row
N_NODES = 34  # tree, crossing, lamp, traffic_signal, bus_stop, ...


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )
        self.skip = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class OSMMapEncoder(nn.Module):
    """Encodes a 128x128 (0.5 m/px, +-32 m) 3-channel semantic OSM raster -> 64x64 (1.0 m/px) embedding."""

    def __init__(self, out_dim: int = 16, emb_dim: int = 8):
        super().__init__()
        self.emb_area = nn.Embedding(N_AREAS + 2, emb_dim)
        self.emb_way = nn.Embedding(N_WAYS + 2, emb_dim)
        self.emb_node = nn.Embedding(N_NODES + 2, emb_dim)

        c0 = 3 * emb_dim  # 24
        self.enc1 = ConvBlock(c0, 32, stride=2)      # 128 -> 64 (1.0 m/px)
        self.enc2 = ConvBlock(32, 64, stride=2)      # 64 -> 32
        self.enc3 = ConvBlock(64, 96, stride=2)      # 32 -> 16
        self.up2 = ConvBlock(96 + 64, 64, stride=1)  # 32
        self.up1 = ConvBlock(64 + 32, 48, stride=1)  # 64
        self.head = nn.Conv2d(48, out_dim, 1)

    def forward(self, osm_idx: torch.Tensor) -> torch.Tensor:
        """osm_idx: (B, 3, 128, 128) long tensor of [areas, ways, nodes] class IDs."""
        a = self.emb_area(osm_idx[:, 0].clamp(0, N_AREAS + 1)).permute(0, 3, 1, 2)
        w = self.emb_way(osm_idx[:, 1].clamp(0, N_WAYS + 1)).permute(0, 3, 1, 2)
        n = self.emb_node(osm_idx[:, 2].clamp(0, N_NODES + 1)).permute(0, 3, 1, 2)
        x0 = torch.cat([a, w, n], dim=1)

        f1 = self.enc1(x0)                                                         # (B, 32, 64, 64)
        f2 = self.enc2(f1)                                                         # (B, 64, 32, 32)
        f3 = self.enc3(f2)                                                         # (B, 96, 16, 16)
        u2 = self.up2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        return F.normalize(self.head(u1), dim=1, eps=1e-5)                         # (B, C, 64, 64)


class PolarToMetricBEV(nn.Module):
    """Lifts frozen DINOv2-ViT-S/14 patch tokens (B, 384, Hp, Wp) into a centered 64x64 (1.0 m/px) metric BEV."""

    def __init__(self, in_dim: int = 384, bev_dim: int = 16, z_bins: int = 24, bev_size: int = 64, max_range: float = 32.0):
        super().__init__()
        self.bev_dim = bev_dim
        self.z_bins = z_bins
        self.bev_size = bev_size
        self.max_range = max_range

        # Project DINOv2 tokens to compact semantic features + depth logits + vertical attention
        self.neck = nn.Sequential(
            nn.Conv2d(in_dim, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            ConvBlock(128, 96),
        )
        self.feat_head = nn.Conv2d(96, 48, 1)
        self.depth_head = nn.Conv2d(96, z_bins, 1)
        self.vert_head = nn.Conv2d(96, z_bins, 1)  # per-depth vertical row attention (ignores sky/hood!)

        self.bev_refine = nn.Sequential(
            ConvBlock(48 + 1, 48),  # +1 for frustum validity mask
            ConvBlock(48, 32),
            nn.Conv2d(32, bev_dim, 1),
        )
        # Depth bin centers linearly spaced from 1.5 m to 31.5 m
        self.register_buffer("z_centers", torch.linspace(1.5, max_range - 0.5, z_bins))

        # Precompute BEV grid world coordinates (x_right in [-31.5, 31.5], z_fwd = -row in [31.5, -31.5])
        coords = torch.linspace(-max_range + 0.5, max_range - 0.5, bev_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")  # gy: -31.5 (North/front) -> +31.5 (South/behind)
        self.register_buffer("bev_x", gx)         # +X right (East when yaw=0)
        self.register_buffer("bev_z", -gy)        # +Z forward (North when yaw=0)

    def forward(self, dino_feat: torch.Tensor, hfov_rad: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        dino_feat: (B, 384, Hp, Wp)
        hfov_rad:  (B,) horizontal field of view in radians
        Returns: (bev_feat (B, C, 64, 64), frustum_mask (B, 1, 64, 64))
        """
        B, _, Hp, Wp = dino_feat.shape
        x = self.neck(dino_feat)                                # (B, 96, Hp, Wp)
        f = self.feat_head(x)                                   # (B, 48, Hp, Wp)
        d_prob = F.softmax(self.depth_head(x), dim=1)           # (B, Z, Hp, Wp)
        v_attn = F.softmax(self.vert_head(x), dim=2)            # (B, Z, Hp, Wp) softmax over Hp rows!

        # Collapse height Hp into polar BEV (B, 48, Z, Wp): weighted sum over rows weighted by depth*vert_attn
        w_zh = d_prob * v_attn                                  # (B, Z, Hp, Wp)
        polar = torch.einsum("bchw,bzhw->bczw", f, w_zh)        # (B, 48, Z, Wp)

        # Sample polar BEV into canonical centered Cartesian BEV (64x64 at 1.0 m/px) using exact camera FOV
        # For each BEV cell (x_right, z_fwd): u_norm = (x_right / z_fwd) / tan(hfov / 2) in [-1, 1]
        tan_half = torch.tan(0.5 * hfov_rad).view(B, 1, 1).clamp(min=0.2, max=2.5)
        z = self.bev_z.unsqueeze(0).expand(B, -1, -1)           # (B, 64, 64)
        bx = self.bev_x.unsqueeze(0).expand(B, -1, -1)          # (B, 64, 64)

        u_norm = (bx / z.clamp(min=0.5)) / tan_half
        z_min, z_max = float(self.z_centers[0]), float(self.z_centers[-1])
        v_norm = 2.0 * (z - z_min) / (z_max - z_min) - 1.0
        valid = ((z >= 1.0) & (z <= self.max_range) & (u_norm.abs() <= 1.0)).float().unsqueeze(1)  # (B, 1, 64, 64)

        grid = torch.stack([u_norm.clamp(-2.0, 2.0), v_norm.clamp(-2.0, 2.0)], dim=-1)  # (B, 64, 64, 2)
        cart = F.grid_sample(polar, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        cart = cart * valid

        bev = self.bev_refine(torch.cat([cart, valid], dim=1))
        bev = F.normalize(bev, dim=1, eps=1e-5) * valid
        return bev, valid


def fft_correlate_3dof(
    map_feat: torch.Tensor,
    bev_feat: torch.Tensor,
    bev_mask: torch.Tensor,
    n_rot: int = 48,
) -> torch.Tensor:
    """Exhaustive differentiable 3-DoF (yaw, y, x) cross-correlation via batched 2D FFT.

    Convention:
      - map_feat: (B, C, H, W) North-up (row = -North, col = +East)
      - bev_feat: (B, C, H, W) centered at camera (row < H/2 is forward/North when yaw=0)
      - yaw_k = k * (360 / n_rot) degrees CLOCKWISE from North (0=N, 90=E, 180=S, 270=W)
    Returns:
      - scores: (B, n_rot, H, W) matching map pixel (row, col) and heading yaw_k.
    """
    B, C, H, W = map_feat.shape
    device, dtype = map_feat.device, map_feat.dtype
    angles = torch.arange(n_rot, device=device, dtype=torch.float32) * (2.0 * math.pi / n_rot)

    # Rotate canonical BEV clockwise by yaw_k around its center:
    # Sampling grid mapping world (dx, dy) -> canonical BEV (x_r, y_r) where dy = -dN:
    #   x_r =  dx * cos(yaw) + dy * sin(yaw)
    #   y_r = -dx * sin(yaw) + dy * cos(yaw)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    theta = torch.zeros((n_rot, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = sin_a
    theta[:, 1, 0] = -sin_a
    theta[:, 1, 1] = cos_a
    grid = F.affine_grid(theta, size=(n_rot, 1, H, W), align_corners=False)  # (R, H, W, 2)

    # Rotate BEV for every batch element: (B*R, C, H, W)
    # Compute in float32 for FFT numerical precision under AMP!
    bev_f = bev_feat.float()
    map_f = map_feat.float()
    bev_rep = bev_f.unsqueeze(1).expand(B, n_rot, C, H, W).reshape(B * n_rot, C, H, W)
    grid_rep = grid.unsqueeze(0).expand(B, n_rot, H, W, 2).reshape(B * n_rot, H, W, 2)
    bev_rot = F.grid_sample(bev_rep, grid_rep, mode="bilinear", padding_mode="zeros", align_corners=False)
    bev_rot = bev_rot.view(B, n_rot, C, H, W)

    # Normalize by active frustum area so narrow/wide FOVs produce consistent score scale
    area = bev_mask.float().sum(dim=(1, 2, 3)).clamp(min=16.0).sqrt()  # (B,)

    # Zero-padded 2D FFT cross-correlation of size (2H, 2W)
    # Place BEV center at (0, 0) via fftshift-equivalent roll so zero lag lands at (0, 0)
    H2, W2 = 2 * H, 2 * W
    map_pad = F.pad(map_f, (0, W, 0, H))       # (B, C, 2H, 2W)
    bev_pad = F.pad(bev_rot, (0, W, 0, H))     # (B, R, C, 2H, 2W)

    F_map = torch.fft.rfft2(map_pad)           # (B, C, 2H, W+1)
    F_bev = torch.fft.rfft2(bev_pad)           # (B, R, C, 2H, W+1)
    # Cross-correlation: IFFT( F_map * conj(F_bev) ), summed over channels C
    prod = (F_map.unsqueeze(1) * torch.conj(F_bev)).sum(dim=2)  # (B, R, 2H, W+1)
    corr_full = torch.fft.irfft2(prod, s=(H2, W2))              # (B, R, 2H, 2W)

    # Because BEV template is centered at (H//2, W//2) inside [0..H-1], shifting the template's
    # center to map pixel (r, c) corresponds to lag (r - H//2, c - W//2) mod (2H, 2W)!
    corr_shifted = torch.roll(corr_full, shifts=(H // 2, W // 2), dims=(-2, -1))
    scores = corr_shifted[:, :, :H, :W] / area.view(B, 1, 1, 1)
    return scores.to(dtype)


class CornerstoneCompass(nn.Module):
    """Full clean-room Apache-2.0 AutoCompass BEV-to-OSM localization network."""

    def __init__(self, feat_dim: int = 16, n_rot: int = 48, load_dino: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_rot = n_rot
        self.dino = None
        if load_dino:
            self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
            self.dino.eval()
            for p in self.dino.parameters():
                p.requires_grad_(False)

        self.bev_lifter = PolarToMetricBEV(in_dim=384, bev_dim=feat_dim, z_bins=24, bev_size=64, max_range=32.0)
        self.map_encoder = OSMMapEncoder(out_dim=feat_dim, emb_dim=8)
        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0)))

    @torch.no_grad()
    def extract_dino(self, img_norm: torch.Tensor) -> torch.Tensor:
        """img_norm: (B, 3, H, W) ImageNet-normalized, H/W divisible by 14 (e.g. 280x280 -> 20x20)."""
        assert self.dino is not None
        B, _, H, W = img_norm.shape
        out = self.dino.forward_features(img_norm)["x_norm_patchtokens"]  # (B, Hp*Wp, 384)
        return out.transpose(1, 2).reshape(B, 384, H // 14, W // 14).contiguous()

    def forward_from_features(
        self,
        dino_feat: torch.Tensor,
        hfov_rad: torch.Tensor,
        osm_idx: torch.Tensor,
        n_rot: Optional[int] = None,
    ) -> torch.Tensor:
        bev_feat, bev_mask = self.bev_lifter(dino_feat, hfov_rad)
        map_feat = self.map_encoder(osm_idx)
        raw = fft_correlate_3dof(map_feat, bev_feat, bev_mask, n_rot=n_rot or self.n_rot)
        return raw * self.log_temp.exp().clamp(1.0, 40.0)

    def forward(
        self,
        img_norm: torch.Tensor,
        hfov_rad: torch.Tensor,
        osm_idx: torch.Tensor,
        n_rot: Optional[int] = None,
    ) -> torch.Tensor:
        dino_feat = self.extract_dino(img_norm)
        return self.forward_from_features(dino_feat, hfov_rad, osm_idx, n_rot=n_rot)


def decode_pose_from_volume(logits: torch.Tensor, ppm_out: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode (dx_m, dy_north_m, yaw_deg) relative to crop center from (B, R, H, W) logits."""
    B, R, H, W = logits.shape
    flat = logits.view(B, -1)
    idx = flat.argmax(dim=1)
    r_idx = idx // (H * W)
    rem = idx % (H * W)
    row = rem // W
    col = rem % W
    # Pixel (H/2, W/2) is crop center (dx=0, dy_north=0)
    dx_m = (col.float() - (W / 2.0 - 0.5)) / ppm_out
    dy_north_m = ((H / 2.0 - 0.5) - row.float()) / ppm_out
    yaw_deg = r_idx.float() * (360.0 / R)
    return dx_m, dy_north_m, yaw_deg


def _self_test_geometry():
    """Verify exact sign & rotation alignment of fft_correlate_3dof across arbitrary (dx, dy, yaw)."""
    H = W = 64
    C = 4
    R = 72  # 5 deg bins
    for true_dx, true_dn, true_yaw in [(0.0, 0.0, 0.0), (12.0, -7.0, 90.0), (-9.0, 11.0, 135.0), (6.0, 8.0, 245.0)]:
        # Place 3 distinct landmarks in canonical BEV (x_right, z_fwd)
        lms = [(0.0, 12.0, 0), (8.0, 15.0, 1), (-6.0, 10.0, 2), (4.0, 22.0, 3)]
        bev = torch.zeros(1, C, H, W)
        mask = torch.ones(1, 1, H, W)
        m = torch.zeros(1, C, H, W)
        psi = math.radians(true_yaw)
        cx = cy = H / 2.0 - 0.5
        for xr, zf, ch in lms:
            # Canonical BEV pixel: col = cx + xr, row = cy - zf
            bc, br = int(round(cx + xr)), int(round(cy - zf))
            bev[0, ch, br - 1 : br + 2, bc - 1 : bc + 2] = 1.0
            # World position of landmark relative to map center:
            de = true_dx + xr * math.cos(psi) + zf * math.sin(psi)
            dn = true_dn - xr * math.sin(psi) + zf * math.cos(psi)
            mc, mr = int(round(cx + de)), int(round(cy - dn))
            m[0, ch, mr - 1 : mr + 2, mc - 1 : mc + 2] = 1.0
        vol = fft_correlate_3dof(m, bev, mask, n_rot=R)
        px, pn, pyaw = decode_pose_from_volume(vol, ppm_out=1.0)
        ex = abs(float(px[0]) - true_dx)
        en = abs(float(pn[0]) - true_dn)
        ey = abs(((float(pyaw[0]) - true_yaw + 180) % 360) - 180)
        assert ex <= 1.5 and en <= 1.5 and ey <= 6.0, f"Failed for {(true_dx, true_dn, true_yaw)}: got {(px[0], pn[0], pyaw[0])}"
    print("CornerstoneCompass FFT 3-DoF geometry self-test PASSED (0 deg, 90 deg, 135 deg, 245 deg)!")


if __name__ == "__main__":
    _self_test_geometry()
