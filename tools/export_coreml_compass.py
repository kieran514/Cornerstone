"""Export the Apache-2.0 Cornerstone Compass (camera view to OpenStreetMap) to CoreML (.mlpackage, fp16 ANE)
for on-device positioning on streets nobody has mapped yet.

Exports two lightweight CoreML bundles (iOS 17+, Apple Neural Engine):
  1. CompassBEV.mlpackage (~45 MB fp16):
       Inputs : image (1, 3, 280, 280) float32 ImageNet-normalized, hfov_rad (1,) float32
       Outputs: bev (1, 24, 64, 64) float32, valid (1, 1, 64, 64) float32
  2. CompassOSM.mlpackage (~2.8 MB fp16):
       Inputs : osm_idx (1, 3, 128, 128) int32 [area, way, node] at 0.5 m/px (+-32 m)
       Outputs: map_feat (1, 24, 64, 64) float32, temp (1,) float32

Usage:
  curl -fLO https://github.com/kieran514/Cornerstone/releases/latest/download/cornerstone_compass_v3.pt
  python tools/export_coreml_compass.py --out ios/Models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from autocompass_v2 import CornerstoneCompassV2, N_AREAS, N_NODES, N_WAYS


WEIGHTS_URL = "https://github.com/kieran514/Cornerstone/releases/latest/download/cornerstone_compass_v3.pt"


class CompassBEVCoreML(nn.Module):
    """Static-shape CoreML wrapper for DINOv2-ViT-S/14-reg4 + PolarToMetricBEVV2 (0 unsupported ops)."""

    def __init__(self, compass: CornerstoneCompassV2, img_size: int = 280):
        super().__init__()
        assert compass.dino is not None
        self.dino = compass.dino.eval()
        self.bev_lifter = compass.bev_lifter.eval()
        self.img_size = int(img_size)
        self.grid_hw = self.img_size // 14
        self.n_reg = int(getattr(self.dino, "num_register_tokens", 0))

        # Freeze interpolated positional encoding for static 280x280 input (avoids dynamic trace ops)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.img_size, self.img_size)
            x = self.dino.patch_embed(dummy)
            x = torch.cat((self.dino.cls_token.expand(1, -1, -1), x), dim=1)
            pos = self.dino.interpolate_pos_encoding(x, self.img_size, self.img_size)
        self.register_buffer("pos_embed_fixed", pos)
        self.register_buffer("z_min_t", torch.tensor(float(self.bev_lifter.z_centers[0]), dtype=torch.float32))
        self.register_buffer("z_span_t", torch.tensor(float(self.bev_lifter.z_centers[-1] - self.bev_lifter.z_centers[0]), dtype=torch.float32))

    def _extract_dino_static(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dino.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.dino.cls_token, x), dim=1)
        x = x + self.pos_embed_fixed
        if self.n_reg > 0:
            x = torch.cat((x[:, :1], self.dino.register_tokens, x[:, 1:]), dim=1)
        for blk in self.dino.blocks:
            x = blk(x)
        x = self.dino.norm(x)
        patch_tokens = x[:, 1 + self.n_reg :]  # (1, 400, 384)
        return patch_tokens.transpose(1, 2).reshape(1, -1, self.grid_hw, self.grid_hw).contiguous()

    def forward(self, image: torch.Tensor, hfov_rad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dino_feat = self._extract_dino_static(image)
        bl = self.bev_lifter
        x = bl.neck(dino_feat)
        f = bl.feat_head(x)                        # (1, 64, H, W)
        d_prob = F.softmax(bl.depth_head(x), dim=1)  # (1, Z, H, W)
        v_attn = F.softmax(bl.vert_head(x), dim=2)   # (1, Z, H, W)
        w_zhw = d_prob * v_attn                      # (1, Z, H, W)

        # CoreML-friendly exact equivalent of torch.einsum("bchw,bzhw->bczw", f, w_zhw)
        # f: (1, W, 64, H) @ w: (1, W, H, Z) -> (1, W, 64, Z) -> permute -> (1, 64, Z, W)
        f_wch = f.permute(0, 3, 1, 2)
        w_whz = w_zhw.permute(0, 3, 2, 1)
        polar = torch.matmul(f_wch, w_whz).permute(0, 2, 3, 1).contiguous()

        tan_half = torch.tan(0.5 * hfov_rad).view(1, 1, 1).clamp(min=0.2, max=2.8)
        z = bl.bev_z.unsqueeze(0)
        bx = bl.bev_x.unsqueeze(0)
        u_norm = (bx / z.clamp(min=0.5)) / tan_half
        v_norm = 2.0 * (z - self.z_min_t) / self.z_span_t - 1.0
        valid = (
            (z >= 1.0).to(torch.float32)
            * (z <= bl.max_range).to(torch.float32)
            * (u_norm.abs() <= 1.0).to(torch.float32)
        ).unsqueeze(1)

        grid = torch.stack([u_norm.clamp(-2.0, 2.0), v_norm.clamp(-2.0, 2.0)], dim=-1)
        cart = F.grid_sample(polar, grid, mode="bilinear", padding_mode="zeros", align_corners=True) * valid

        h = bl.bev_trunk(torch.cat([cart, valid], dim=1))
        bev = F.normalize(bl.bev_out(h), dim=1, eps=1e-5) * valid
        return bev, valid


class CompassOSMCoreML(nn.Module):
    """Static-shape CoreML wrapper for OSMMapEncoderV2 (128x128x3 int32 -> 64x64x24 float32 + temp)."""

    def __init__(self, compass: CornerstoneCompassV2):
        super().__init__()
        self.enc = compass.map_encoder.eval()
        temp_val = float(compass.log_temp.exp().clamp(1.0, 50.0).item())
        self.register_buffer("temp_t", torch.tensor([temp_val], dtype=torch.float32))

    def forward(self, osm_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = osm_idx.to(torch.long)
        a = self.enc.emb_area(idx[:, 0].clamp(0, N_AREAS + 1)).permute(0, 3, 1, 2)
        w = self.enc.emb_way(idx[:, 1].clamp(0, N_WAYS + 1)).permute(0, 3, 1, 2)
        n = self.enc.emb_node(idx[:, 2].clamp(0, N_NODES + 1)).permute(0, 3, 1, 2)
        x0 = torch.cat([a, w, n], dim=1)

        f1 = self.enc.enc1(x0)
        f2 = self.enc.enc2(f1)
        f3 = self.enc.enc3(f2)
        f4 = self.enc.enc4(f3)
        u3 = self.enc.up3(torch.cat([F.interpolate(f4, size=(16, 16), mode="bilinear", align_corners=False), f3], dim=1))
        u2 = self.enc.up2(torch.cat([F.interpolate(u3, size=(32, 32), mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.enc.up1(torch.cat([F.interpolate(u2, size=(64, 64), mode="bilinear", align_corners=False), f1], dim=1))
        map_feat = F.normalize(self.enc.head(u1), dim=1, eps=1e-5)
        return map_feat, self.temp_t


def load_compass_v2(ckpt_path: Path) -> CornerstoneCompassV2:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    compass = CornerstoneCompassV2(
        feat_dim=int(ck.get("feat_dim", 24)),
        n_rot=int(ck.get("n_rot", 64)),
        backbone=str(ck.get("backbone", "dinov2_vits14_reg")),
        load_dino=True,
    ).eval()
    # torch.meshgrid buffers are expanded views; make contiguous clones before load_state_dict on PyTorch 2.7+
    compass.bev_lifter.bev_x = compass.bev_lifter.bev_x.contiguous().clone()
    compass.bev_lifter.bev_z = compass.bev_lifter.bev_z.contiguous().clone()
    compass.load_state_dict(ck["model"], strict=False)
    return compass


def verify_wrapper_parity(compass: CornerstoneCompassV2, bev_wrap: CompassBEVCoreML, osm_wrap: CompassOSMCoreML) -> tuple[float, float]:
    """Verify exact numerical equivalence between CoreML wrappers and original PyTorch CornerstoneCompassV2."""
    torch.manual_seed(0)
    img = torch.randn(1, 3, 280, 280)
    hfov = torch.tensor([1.22], dtype=torch.float32)
    osm = torch.stack([
        torch.randint(0, N_AREAS + 1, (1, 128, 128)),
        torch.randint(0, N_WAYS + 1, (1, 128, 128)),
        torch.randint(0, N_NODES + 1, (1, 128, 128)),
    ], dim=1).to(torch.int32)

    with torch.no_grad():
        ref_dino = compass.extract_dino(img)
        ref_bev, ref_valid, _ = compass.bev_lifter(ref_dino, hfov)
        ref_map = compass.map_encoder(osm.long())

        got_bev, got_valid = bev_wrap(img, hfov)
        got_map, got_temp = osm_wrap(osm)

    bev_diff = float((ref_bev - got_bev).abs().max().item())
    valid_diff = float((ref_valid - got_valid).abs().max().item())
    map_diff = float((ref_map - got_map).abs().max().item())
    assert bev_diff < 1e-4, f"CompassBEV wrapper mismatch: {bev_diff}"
    assert valid_diff < 1e-6, f"CompassBEV valid mask mismatch: {valid_diff}"
    assert map_diff < 1e-5, f"CompassOSM wrapper mismatch: {map_diff}"
    assert 1.0 <= float(got_temp.item()) <= 50.0
    return bev_diff, map_diff


def _export_for_coreml(mod: nn.Module, inputs: tuple[torch.Tensor, ...]):
    ep = torch.export.export(mod, inputs).run_decompositions({})
    g = ep.graph
    remap = {}
    for node in list(g.nodes):
        if node.op == "call_function" and node.target == torch.ops.aten.alias.default:
            src = node.args[0]
            remap[node.name] = remap.get(src.name, src.name)
            node.replace_all_uses_with(src)
            g.erase_node(node)
    for spec in ep.graph_signature.output_specs:
        if hasattr(spec.arg, "name") and spec.arg.name in remap:
            spec.arg.name = remap[spec.arg.name]
    g.lint()
    return ep


def export_models(ckpt_path: Path, out_dir: Path) -> None:
    import coremltools as ct
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    compass = load_compass_v2(ckpt_path)
    bev_wrap = CompassBEVCoreML(compass, img_size=280).eval()
    osm_wrap = CompassOSMCoreML(compass).eval()

    bev_diff, map_diff = verify_wrapper_parity(compass, bev_wrap, osm_wrap)
    print(f"PyTorch wrapper parity PASSED: bev_max_diff={bev_diff:.2e}, map_max_diff={map_diff:.2e}", flush=True)

    # 1. Export CompassBEV.mlpackage
    ex_img = torch.randn(1, 3, 280, 280)
    ex_fov = torch.tensor([1.22], dtype=torch.float32)
    ep_bev = _export_for_coreml(bev_wrap, (ex_img, ex_fov))
    ml_bev = ct.convert(
        ep_bev,
        inputs=[
            ct.TensorType(name="image", shape=(1, 3, 280, 280), dtype=np.float32),
            ct.TensorType(name="hfov_rad", shape=(1,), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="bev", dtype=np.float32),
            ct.TensorType(name="valid", dtype=np.float32),
        ],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
    )
    ml_bev.short_description = "Cornerstone Compass (Apache-2.0): DINOv2-ViT-S/14-reg4 + PolarToMetricBEVV2"
    bev_path = out_dir / "CompassBEV.mlpackage"
    ml_bev.save(str(bev_path))
    bev_mb = sum(p.stat().st_size for p in bev_path.rglob("*") if p.is_file()) / 1e6
    print(f"Saved {bev_path} ({bev_mb:.2f} MB fp16)", flush=True)

    # 2. Export CompassOSM.mlpackage
    ex_osm = torch.zeros(1, 3, 128, 128, dtype=torch.int32)
    ep_osm = _export_for_coreml(osm_wrap, (ex_osm,))
    ml_osm = ct.convert(
        ep_osm,
        inputs=[ct.TensorType(name="osm_idx", shape=(1, 3, 128, 128), dtype=np.int32)],
        outputs=[
            ct.TensorType(name="map_feat", dtype=np.float32),
            ct.TensorType(name="temp", dtype=np.float32),
        ],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
    )
    ml_osm.short_description = "Cornerstone Compass (Apache-2.0): OSMMapEncoderV2 (128x128 semantic OSM -> 64x64x24)"
    osm_path = out_dir / "CompassOSM.mlpackage"
    ml_osm.save(str(osm_path))
    osm_mb = sum(p.stat().st_size for p in osm_path.rglob("*") if p.is_file()) / 1e6
    print(f"Saved {osm_path} ({osm_mb:.2f} MB fp16)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the Cornerstone Compass to CoreML .mlpackage bundles")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "cornerstone_compass_v3.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "ios/Models")
    args = ap.parse_args()
    if not args.ckpt.exists():
        raise SystemExit(f"{args.ckpt} not found. Download it from {WEIGHTS_URL}")
    export_models(args.ckpt, args.out)


if __name__ == "__main__":
    main()
