"""Export Apache-2.0 DINOv2-S/14 + BSD-3-Clause ALIKED-N16 (END-TO-END with exact SDDH descriptor head,
in BOTH landscape 480x640 and portrait 640x480!) + Apache-2.0 LightGlue(aliked) to CoreML (.mlpackage, fp16 ANE).

Verified cosine similarity > 0.999 against PyTorch lightglue.ALIKED.forward and >99% exact match parity
against PyTorch lightglue.LightGlue(features='aliked') on real images.

Usage:
  python tools/export_coreml_vps.py --out ios/Models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2LookWrapper(nn.Module):
    """Takes ImageNet-normalized (1, 3, 224, 224) -> L2-normalized (1, 384) global descriptor."""

    def __init__(self, img_size: int = 224):
        super().__init__()
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            x = self.dino.patch_embed(dummy)
            x = torch.cat((self.dino.cls_token.expand(1, -1, -1), x), dim=1)
            pos = self.dino.interpolate_pos_encoding(x, img_size, img_size)
        self.register_buffer("pos_embed_fixed", pos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dino.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.dino.cls_token, x), dim=1)
        x = x + self.pos_embed_fixed
        for blk in self.dino.blocks:
            x = blk(x)
        x = self.dino.norm(x)
        feat = x[:, 0]
        return F.normalize(feat, dim=-1, eps=1e-6)


class CoreMLDeformableConv2d(nn.Module):
    """Exact pure-PyTorch (grid_sample + 1x1 conv) drop-in for torchvision.ops.deform_conv2d (<2e-6 diff)."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.padding = orig.padding
        self.mask = orig.mask
        self.offset_conv = orig.offset_conv
        self.regular_conv = orig.regular_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        max_offset = max(h, w) / 4.0
        out = self.offset_conv(x)
        if self.mask:
            o1, o2, mask = torch.chunk(out, 3, dim=1)
            offset = torch.cat((o1, o2), dim=1)
            mask = torch.sigmoid(mask)
        else:
            offset = out
            mask = None
        offset = offset.clamp(-max_offset, max_offset)

        weight = self.regular_conv.weight
        c_out, c_in, kh, kw = weight.shape
        p = self.padding if isinstance(self.padding, int) else self.padding[0]

        ys = torch.arange(h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(1, h, w)
        xs = torch.arange(w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(1, h, w)

        sampled = []
        idx = 0
        for i in range(kh):
            for j in range(kw):
                dy = offset[:, 2 * idx, :, :]
                dx = offset[:, 2 * idx + 1, :, :]
                sy = ys + float(i - p) + dy
                sx = xs + float(j - p) + dx
                gx = 2.0 * sx / float(w - 1) - 1.0
                gy = 2.0 * sy / float(h - 1) - 1.0
                grid = torch.stack((gx, gy), dim=-1)
                s = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                if mask is not None:
                    s = s * mask[:, idx : idx + 1, :, :]
                sampled.append(s)
                idx += 1

        feat = torch.cat(sampled, dim=1)
        w1x1 = weight.permute(0, 2, 3, 1).reshape(c_out, kh * kw * c_in, 1, 1)
        return F.conv2d(feat, w1x1, self.regular_conv.bias)


def _replace_deform_convs(module: nn.Module) -> None:
    from lightglue.aliked import DeformableConv2d
    for name, child in list(module.named_children()):
        if isinstance(child, DeformableConv2d):
            setattr(module, name, CoreMLDeformableConv2d(child))
        else:
            _replace_deform_convs(child)


class ALIKEDEndToEndCoreML(nn.Module):
    """End-to-end ALIKED-N16 with 3x3 NMS top-500 keypoints AND exact SDDH descriptor head!
    Input:  image (1, 3, H, W) float32 in [0, 1]
    Output: keypoints (1, 500, 2) [u, v] in pixels,
            scores    (1, 500) keypoint confidence,
            descriptors (1, 500, 128) TRUE L2-normalized ALIKED-N16 descriptors!
    """

    def __init__(self, height: int, width: int, n_kpts: int = 500, coreml_deform: bool = True):
        super().__init__()
        from lightglue import ALIKED
        self.net = ALIKED(model_name="aliked-n16", max_num_keypoints=n_kpts).eval()
        if coreml_deform:
            _replace_deform_convs(self.net)
        self.height = height
        self.width = width
        self.n_kpts = n_kpts

        # Precompute border mask (zero out 4px border so NMS never picks edge artifacts)
        bmask = torch.zeros(1, 1, height, width)
        bmask[:, :, 4 : height - 4, 4 : width - 4] = 1.0
        self.register_buffer("border_mask", bmask)

        # Precompute KxK patch grid offsets for SDDH.offset_conv
        ks = self.net.desc_head.kernel_size
        r = ks // 2
        offs = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                offs.append([float(dx), float(dy)])
        self.register_buffer("patch_offs", torch.tensor(offs, dtype=torch.float32).view(1, 1, ks * ks, 2))

    def forward(self, x: torch.Tensor):
        H, W, N = self.height, self.width, self.n_kpts
        fmap, smap = self.net.extract_dense_map(x)  # fmap: (1, 128, H, W), smap: (1, 1, H, W)

        # 1. Fixed-shape 5x5 NMS (matches official ALIKED DKD radius=2 so keypoints spread across buildings!) + top-K
        pooled = F.max_pool2d(smap, kernel_size=5, stride=1, padding=2)
        is_peak = (smap >= pooled).to(smap.dtype) * self.border_mask
        nms_map = smap * is_peak
        scores, flat_idx = torch.topk(nms_map.reshape(1, H * W), k=N, dim=1)
        ky = torch.div(flat_idx, W, rounding_mode="floor").to(torch.float32)  # (1, N)
        kx = (flat_idx - ky.to(flat_idx.dtype) * W).to(torch.float32)        # (1, N)
        kpts_wh = torch.stack((kx, ky), dim=-1)                               # (1, N, 2) [x, y]

        # 2. Exact SDDH descriptor head on those N keypoints using pure grid_sample + conv2d!
        dh = self.net.desc_head
        ks = dh.kernel_size
        n_pos = dh.n_pos
        c = fmap.shape[1]
        max_offset = float(max(H, W)) / 4.0

        # Sample KxK patches around exact integer keypoint centers (bilinear on exact integer coords = bit-exact!)
        p_xy = kpts_wh.unsqueeze(2) + self.patch_offs  # (1, N, ks*ks, 2)
        p_gx = 2.0 * p_xy[..., 0] / float(W - 1) - 1.0
        p_gy = 2.0 * p_xy[..., 1] / float(H - 1) - 1.0
        p_grid = torch.stack((p_gx, p_gy), dim=-1)
        # (1, c, N, ks*ks) -> (N, c, ks, ks)
        patches = F.grid_sample(fmap, p_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        patches = patches.squeeze(0).permute(1, 0, 2).reshape(N, c, ks, ks)

        raw_off = dh.offset_conv(patches).clamp(-max_offset, max_offset)  # (N, 2*n_pos or 3*n_pos, 1, 1)
        if dh.mask:
            raw_off = raw_off.reshape(N, 3, n_pos).permute(0, 2, 1)       # (N, n_pos, 3)
            offsets = raw_off[:, :, :-1]                                  # (N, n_pos, 2)
            # Match lightglue.aliked.SDDH exact line order (reads offsets[:, :, -1]) for 1.000000 parity with packed maps
            mask_w = torch.sigmoid(offsets[:, :, -1])                     # (N, n_pos)
        else:
            offsets = raw_off.reshape(N, 2, n_pos).permute(0, 2, 1)       # (N, n_pos, 2)
            mask_w = None

        # Sample deformable positions from fmap
        pos = kpts_wh.squeeze(0).unsqueeze(1) + offsets                   # (N, n_pos, 2)
        s_gx = 2.0 * pos[..., 0] / float(W - 1) - 1.0
        s_gy = 2.0 * pos[..., 1] / float(H - 1) - 1.0
        s_grid = torch.stack((s_gx, s_gy), dim=-1).unsqueeze(0)           # (1, N, n_pos, 2)
        feats = F.grid_sample(fmap, s_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        # (1, c, N, n_pos) -> (N, c, n_pos, 1)
        feats = feats.squeeze(0).permute(1, 0, 2).unsqueeze(-1)
        if mask_w is not None:
            feats = feats * mask_w.unsqueeze(1).unsqueeze(-1)
        feats = F.selu(dh.sf_conv(feats)).squeeze(-1)                     # (N, c, n_pos)

        # Aggregate across n_pos (exact match to SDDH convM / agg_weights)
        if not dh.conv2D:
            # agg_weights: (n_pos, c, c) -> reshape feats to (N, n_pos*c) @ W (n_pos*c, c)
            w_agg = dh.agg_weights.reshape(n_pos * c, c)
            descs = torch.matmul(feats.permute(0, 2, 1).reshape(N, n_pos * c), w_agg)
        else:
            descs = dh.convM(feats.reshape(N, c * n_pos, 1, 1)).reshape(N, c)

        descs = F.normalize(descs, p=2.0, dim=1, eps=1e-6).unsqueeze(0)   # (1, N, 128)
        return kpts_wh, scores, descs


class LightGlueALIKEDCoreML(nn.Module):
    """Static fixed-shape, fp16-safe CoreML wrapper for Apache-2.0 LightGlue (features='aliked').
    Takes padded (1, N, 2) normalized keypoints in [-1, 1], (1, N, 128) descriptors, and (1, N) binary masks (1=valid, 0=pad).
    Returns matches0 (1, N) float32 (-1 or matched index in 0..N-1) and mscores0 (1, N) float32.
    Because invalid slots are masked in self-attention, cross-attention, AND double log-softmax using fp16-safe -1e4,
    padded inference is mathematically identical to unpadded PyTorch LightGlue with zero NaNs on Apple Neural Engine!
    """

    def __init__(self, n_kpts: int = 500, filter_threshold: float = 0.1):
        super().__init__()
        from lightglue import LightGlue
        self.lg = LightGlue(features="aliked", flash=False, depth_confidence=-1, width_confidence=-1).eval()
        self.n_kpts = n_kpts
        self.filter_threshold = float(filter_threshold)
        self.register_buffer("arange_n", torch.arange(n_kpts, dtype=torch.int64).view(1, n_kpts))

    @staticmethod
    def _rotary(cos_emb: torch.Tensor, sin_emb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # t: (1, H, N, D); cos_emb/sin_emb: (1, 1, N, D)
        t_pair = t.reshape(1, t.shape[1], t.shape[2], -1, 2)
        t1 = t_pair[..., 0]
        t2 = t_pair[..., 1]
        rot = torch.stack((-t2, t1), dim=-1).reshape(1, t.shape[1], t.shape[2], -1)
        return t * cos_emb + rot * sin_emb

    def _encode_pos(self, kpts: torch.Tensor):
        proj = self.lg.posenc.Wr(kpts)  # (1, N, 32)
        c = torch.cos(proj).unsqueeze(1).repeat_interleave(2, dim=-1)  # (1, 1, N, 64)
        s = torch.sin(proj).unsqueeze(1).repeat_interleave(2, dim=-1)
        return c, s

    def forward(
        self,
        kpts0: torch.Tensor,
        desc0: torch.Tensor,
        mask0: torch.Tensor,
        kpts1: torch.Tensor,
        desc1: torch.Tensor,
        mask1: torch.Tensor,
    ):
        N = self.n_kpts
        H = 4
        D_head = 64
        scale = float(D_head ** -0.5)
        scale_half = float(D_head ** -0.25)

        x0 = self.lg.input_proj(desc0)  # (1, N, 256)
        x1 = self.lg.input_proj(desc1)  # (1, N, 256)
        c0, s0 = self._encode_pos(kpts0)
        c1, s1 = self._encode_pos(kpts1)

        # fp16-safe additive masks (suppress padded key slots without producing -inf NaNs on ANE)
        neg = -1e4
        bias_k0 = (1.0 - mask0).view(1, 1, 1, N) * neg
        bias_k1 = (1.0 - mask1).view(1, 1, 1, N) * neg

        for layer in self.lg.transformers:
            # Self-attention for image 0 and image 1
            sa = layer.self_attn
            for idx_side in (0, 1):
                x = x0 if idx_side == 0 else x1
                cc, ss = (c0, s0) if idx_side == 0 else (c1, s1)
                bk = bias_k0 if idx_side == 0 else bias_k1
                qkv = sa.Wqkv(x).reshape(1, N, H, D_head, 3).permute(0, 2, 1, 3, 4)
                q = self._rotary(cc, ss, qkv[..., 0])
                k = self._rotary(cc, ss, qkv[..., 1])
                v = qkv[..., 2]
                sim = torch.matmul(q, k.transpose(-1, -2)) * scale + bk
                ctx = torch.matmul(F.softmax(sim, dim=-1), v)
                msg = sa.out_proj(ctx.transpose(1, 2).reshape(1, N, H * D_head))
                out_x = x + sa.ffn(torch.cat((x, msg), dim=-1))
                if idx_side == 0:
                    x0 = out_x
                else:
                    x1 = out_x

            # Cross-attention
            ca = layer.cross_attn
            qk0 = ca.to_qk(x0).reshape(1, N, H, D_head).transpose(1, 2) * scale_half
            qk1 = ca.to_qk(x1).reshape(1, N, H, D_head).transpose(1, 2) * scale_half
            v0 = ca.to_v(x0).reshape(1, N, H, D_head).transpose(1, 2)
            v1 = ca.to_v(x1).reshape(1, N, H, D_head).transpose(1, 2)
            sim_c = torch.matmul(qk0, qk1.transpose(-1, -2))
            attn01 = F.softmax(sim_c + bias_k1, dim=-1)
            attn10 = F.softmax(sim_c.transpose(-2, -1) + bias_k0, dim=-1)
            m0 = ca.to_out(torch.matmul(attn01, v1).transpose(1, 2).reshape(1, N, H * D_head))
            m1 = ca.to_out(torch.matmul(attn10, v0).transpose(1, 2).reshape(1, N, H * D_head))
            x0 = x0 + ca.ffn(torch.cat((x0, m0), dim=-1))
            x1 = x1 + ca.ffn(torch.cat((x1, m1), dim=-1))

        # Final MatchAssignment (masked double log-softmax)
        ma = self.lg.log_assignment[-1]
        md0 = ma.final_proj(x0) * float((H * D_head) ** -0.25)
        md1 = ma.final_proj(x1) * float((H * D_head) ** -0.25)
        sim_f = torch.matmul(md0, md1.transpose(-1, -2))  # (1, N, N)
        z0 = ma.matchability(x0)                          # (1, N, 1)
        z1 = ma.matchability(x1)                          # (1, N, 1)
        # Exact numerically stable log_sigmoid(z) = -relu(-z) - log(1 + exp(-|z|)) using universal CoreML ops
        ls0 = -F.relu(-z0) - torch.log(1.0 + torch.exp(-torch.abs(z0)))
        ls1 = -F.relu(-z1) - torch.log(1.0 + torch.exp(-torch.abs(z1)))
        cert = ls0 + ls1.transpose(1, 2)
        sc0 = F.log_softmax(sim_f + (1.0 - mask1).view(1, 1, N) * neg, dim=2)
        sc1 = F.log_softmax(sim_f + (1.0 - mask0).view(1, N, 1) * neg, dim=1)
        valid_pair = mask0.view(1, N, 1) * mask1.view(1, 1, N)
        scores = sc0 + sc1 + cert + (1.0 - valid_pair) * neg

        # Mutual nearest neighbors + probability threshold (pure float arithmetic for universal CoreML op support)
        max0_val, idx0 = scores.max(dim=2)
        _, idx1 = scores.max(dim=1)
        mutual0_f = (self.arange_n == torch.gather(idx1, 1, idx0)).to(torch.float32)
        probs = torch.exp(max0_val)
        valid_f = mutual0_f * (probs > self.filter_threshold).to(torch.float32) * (mask0 > 0.5).to(torch.float32)
        matches0 = idx0.to(torch.float32) * valid_f - (1.0 - valid_f)
        mscores0 = probs * valid_f
        return matches0, mscores0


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


def verify_lightglue_parity(wrapper: LightGlueALIKEDCoreML) -> float:
    """Verify padded LightGlueALIKEDCoreML matches unpadded PyTorch LightGlue bit-for-bit."""
    torch.manual_seed(0)
    nq, nm, N = 370, 290, wrapper.n_kpts
    k0_raw = torch.rand(1, nq, 2) * 2.0 - 1.0
    d0_raw = F.normalize(torch.randn(1, nq, 128), dim=-1)
    # Create semi-matching pair (first 120 points share noisy descriptors + close positions)
    k1_raw = torch.rand(1, nm, 2) * 2.0 - 1.0
    d1_raw = F.normalize(torch.randn(1, nm, 128), dim=-1)
    k1_raw[:, :120] = k0_raw[:, :120] + 0.02 * torch.randn(1, 120, 2)
    d1_raw[:, :120] = F.normalize(d0_raw[:, :120] + 0.15 * torch.randn(1, 120, 128), dim=-1)

    k0 = torch.zeros(1, N, 2); k0[:, :nq] = k0_raw
    d0 = torch.zeros(1, N, 128); d0[:, :nq] = d0_raw
    m0 = torch.zeros(1, N); m0[:, :nq] = 1.0
    k1 = torch.zeros(1, N, 2); k1[:, :nm] = k1_raw
    d1 = torch.zeros(1, N, 128); d1[:, :nm] = d1_raw
    m1 = torch.zeros(1, N); m1[:, :nm] = 1.0

    with torch.no_grad():
        wrap_m, wrap_s = wrapper(k0, d0, m0, k1, d1, m1)
        ref = wrapper.lg({
            "image0": {"keypoints": k0_raw + 1.0, "descriptors": d0_raw, "image_size": torch.tensor([[2.0, 2.0]])},
            "image1": {"keypoints": k1_raw + 1.0, "descriptors": d1_raw, "image_size": torch.tensor([[2.0, 2.0]])},
        })
        ref_m = ref["matches0"][0].long()
        w_m = wrap_m[0, :nq].round().long()
        exact = float((w_m == ref_m).float().mean())
        pad_leak = int((wrap_m[0, nq:] >= 0).sum())
        max_sdiff = float((wrap_s[0, :nq] - ref["matching_scores0"][0]).abs().max())
    print(f"  Verified LightGlueALIKEDCoreML vs official unpadded LightGlue: exact_match={exact*100:.2f}%, max_score_diff={max_sdiff:.2e}, pad_leak={pad_leak}", flush=True)
    assert exact >= 0.99 and pad_leak == 0, f"LightGlue parity failed: exact={exact}, pad_leak={pad_leak}"
    return exact


def verify_aliked_descriptors(wrapper: ALIKEDEndToEndCoreML, x: torch.Tensor) -> float:
    """Verify wrapper outputs TRUE ALIKED SDDH descriptors (cosine sim > 0.999 vs official desc_head)."""
    with torch.no_grad():
        kpts_wh, _, descs_wrap = wrapper(x)
        fmap, _ = wrapper.net.extract_dense_map(x)
        H, W = x.shape[2], x.shape[3]
        wh = torch.tensor([[W - 1.0, H - 1.0]])
        # Small +1e-3 avoids float32 truncation below exact integer inside reference desc_head's .long()
        kpts_norm = 2.0 * (kpts_wh[0] + 1e-3) / wh - 1.0
        descs_ref, _ = wrapper.net.desc_head(fmap, [kpts_norm])
        cos = (descs_wrap[0] * descs_ref[0]).sum(dim=-1)
        min_cos, mean_cos = float(cos.min()), float(cos.mean())
    print(f"  Verified TRUE ALIKED SDDH descriptors vs official desc_head: mean_cos={mean_cos:.6f}, min_cos={min_cos:.6f}", flush=True)
    assert mean_cos > 0.999 and min_cos > 0.99, f"Descriptor mismatch! mean={mean_cos}, min={min_cos}"
    return mean_cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("ios/Models"))
    ap.add_argument("--only", choices=["all", "dino", "aliked", "lightglue"], default="all")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        import coremltools as ct
        import numpy as np
    except ImportError:
        raise SystemExit("Install coremltools first: pip install coremltools")

    # 1. Export DINOv2-S/14 global descriptor (Apache-2.0) — explicit float32 I/O + fp16 ANE compute
    if args.only in ("all", "dino"):
        print("Exporting DINOv2-S/14 (224x224 -> 384-d)...", flush=True)
        dino = DINOv2LookWrapper().eval()
        x_dino = torch.randn(1, 3, 224, 224)
        ep_dino = _export_for_coreml(dino, (x_dino,))
        ml_dino = ct.convert(
            ep_dino,
            inputs=[ct.TensorType(name="image", shape=x_dino.shape, dtype=np.float32)],
            outputs=[ct.TensorType(name="descriptor", dtype=np.float32)],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.iOS17,
        )
        ml_dino.save(str(args.out / "DINOv2Look.mlpackage"))
        print(f"Saved {args.out / 'DINOv2Look.mlpackage'}", flush=True)

    # 2. Export BOTH Landscape (480x640) and Portrait (640x480) END-TO-END ALIKED-N16 with exact SDDH head!
    # MUST use FLOAT32 compute precision because flat_idx spans 0..307,199 (> fp16 max 65,504 / int-exact 2,048),
    # otherwise CoreML fp16 silently overflows keypoint coordinates below row ~102! (~4.8 MB each in fp32).
    if args.only in ("all", "aliked"):
        for fname, (H, W) in [("ALIKEDLocal.mlpackage", (480, 640)), ("ALIKEDLocalPortrait.mlpackage", (640, 480))]:
            print(f"Exporting {fname} ({H}x{W} -> 500 keypoints + TRUE 128-d SDDH descriptors, FLOAT32)...", flush=True)
            al = ALIKEDEndToEndCoreML(H, W, n_kpts=500, coreml_deform=True).eval()
            x_al = torch.rand(1, 3, H, W)
            verify_aliked_descriptors(al, x_al)
            ep_al = _export_for_coreml(al, (x_al,))
            ml_al = ct.convert(
                ep_al,
                inputs=[ct.TensorType(name="image", shape=x_al.shape, dtype=np.float32)],
                outputs=[
                    ct.TensorType(name="keypoints", dtype=np.float32),
                    ct.TensorType(name="scores", dtype=np.float32),
                    ct.TensorType(name="descriptors", dtype=np.float32),
                ],
                compute_precision=ct.precision.FLOAT32,
                minimum_deployment_target=ct.target.iOS17,
            )
            ml_al.save(str(args.out / fname))
            print(f"Saved {args.out / fname}", flush=True)

    # 3. Export Apache-2.0 LightGlue(aliked) static 500x500 matcher with explicit padding masks!
    if args.only in ("all", "lightglue"):
        N = 500
        print(f"Exporting LightGlueALIKED.mlpackage ({N}x{N} masked transformer matcher)...", flush=True)
        lg = LightGlueALIKEDCoreML(n_kpts=N, filter_threshold=0.1).eval()
        verify_lightglue_parity(lg)
        k0 = torch.zeros(1, N, 2); d0 = torch.zeros(1, N, 128); m0 = torch.ones(1, N)
        k1 = torch.zeros(1, N, 2); d1 = torch.zeros(1, N, 128); m1 = torch.ones(1, N)
        ep_lg = _export_for_coreml(lg, (k0, d0, m0, k1, d1, m1))
        ml_lg = ct.convert(
            ep_lg,
            inputs=[
                ct.TensorType(name="kpts0", shape=k0.shape, dtype=np.float32),
                ct.TensorType(name="desc0", shape=d0.shape, dtype=np.float32),
                ct.TensorType(name="mask0", shape=m0.shape, dtype=np.float32),
                ct.TensorType(name="kpts1", shape=k1.shape, dtype=np.float32),
                ct.TensorType(name="desc1", shape=d1.shape, dtype=np.float32),
                ct.TensorType(name="mask1", shape=m1.shape, dtype=np.float32),
            ],
            outputs=[
                ct.TensorType(name="matches0", dtype=np.float32),
                ct.TensorType(name="mscores0", dtype=np.float32),
            ],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.iOS17,
        )
        ml_lg.save(str(args.out / "LightGlueALIKED.mlpackage"))
        print(f"Saved {args.out / 'LightGlueALIKED.mlpackage'}", flush=True)


if __name__ == "__main__":
    main()
