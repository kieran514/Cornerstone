"""LoopMap with only K random patches of each photo (new photo + 9 mapped ones), 2 passes, 676 patches a photo before sampling.
python vps/joint_sample.py BLOCK...  -> pt_{easy,far}_{keys|only}{K}; photos as in joint_fast.py
keys: every patch stays, but looks across photos only at K random patches of each. only: after LoopMap's image encoder all other patches are
thrown away, so both kinds of attention see K a photo (no depth, the camera head needs only the special tokens). only676 = nothing thrown away."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from loopmap import load_images
from dmap.matcher.backends import loopmap as backend, numerics, vggt_omega
from vps.kitti_revisit import OUT, mean_rot, result
STEP, KINDS, PASSES = int(os.environ.get("STEP", 8)), (("only", 676), ("only", 338), ("only", 150), ("only", 50), ("keys", 50)), 2
net = backend.LoopMap(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "splat/weights/loopmap.safetensors"), numerics=("lean",)); assert net.fused; m, S = net.m, net.n_special; full = numerics.lean_global; keys = {}


def some_keys(blk, x, chunk, *a, **k):
    """A global block in place; keys and values from the chosen tokens. A kept patch counts P/K times, so the camera tokens gain no weight."""
    f, attn, bf = blk.trunk_fused, blk.attn, torch.bfloat16; L, C = x.shape; h = attn.num_heads; D = C // h
    r = f.linear_bf16(f.layer_norm_to_bf16(x, blk.norm1, bf), attn.qkv); q, key, val = [torch.empty((1, h, L, D), dtype=bf, device="cuda") for _ in range(3)]; f.normalize_heads(r, attn, [q, key, val], (0, L * D, D))
    key, val = key[:, :, keys["ids"]], val[:, :, keys["ids"]]; more = key.new_zeros(1, h, key.shape[2], 8); more[..., 0] = (keys["weigh"] * D**0.5).to(bf); one = q.new_zeros(1, h, L, 8); one[..., 0] = 1
    y = F.scaled_dot_product_attention(torch.cat([q, one], 3), torch.cat([key, more], 3), torch.cat([val, torch.zeros_like(more)], 3), scale=D**-0.5)[..., :D]; f.finish_block_inplace(blk, x, y.transpose(1, 2).reshape(L, C), bf)


@torch.inference_mode()
def run(im, kind, K, seed):
    dev = torch.device("cuda"); n, _, h, w = im.shape; grid = h // 16, w // 16; P = grid[0] * grid[1]; K = min(K, P); torch.cuda.synchronize(); s = time.time(); g = torch.Generator(device="cuda").manual_seed(seed)
    pick = torch.rand(n, P, device=dev, generator=g).topk(K, 1).indices.sort(1).values; rope = m.aggregator.patch_rope(grid, dev)
    with torch.autocast("cuda", torch.bfloat16): special = m.special_tokens(1, n, has_first_view=True); patches = net.fused.encode_vit_images_fused(m.image_encoder, im.to(dev)[None])
    x = torch.cat((special, patches), 1).float()
    if kind == "only" and K < P:
        x = torch.cat((x[:, :S], x[:, S:].gather(1, pick[..., None].expand(-1, -1, x.shape[-1]))), 1); ropes = [tuple(r[..., pick[i], :] for r in rope) for i in range(n)]; views = [(i, i + 1) for i in range(n)]
    else: ropes, views = [rope], [(0, n)]
    if kind == "keys":
        ids = torch.cat([torch.arange(S, device=dev).expand(n, -1), pick + S], 1); keys.update(ids=(ids + (S + P) * torch.arange(n, device=dev)[:, None]).reshape(-1), weigh=torch.where(ids >= S, float(np.log(P / K)), 0.0).reshape(-1))
    across = some_keys if kind == "keys" else full; first = x.clone(); agg = m.aggregator; N, T, C = x.shape
    for step in range(PASSES):
        if step: x = m._fuse_tokens(first, x)
        x = x.contiguous()
        with torch.autocast("cuda", torch.bfloat16):
            for i in range(agg.depth):
                for (a, b), r in zip(views, ropes): numerics.frame_step(agg.frame_blocks[i], x, a, b, r)
                if i == agg.depth - 1: frame = x[:, :S].clone()
                if agg.inter_frame_attention_types[i] == "global": across(agg.inter_frame_blocks[i], x.view(N * T, C), vggt_omega.LEAN_TOKENS)
                else: x[:, :S] = agg.inter_frame_blocks[i](x[:, :S].reshape(1, N * S, C), None).view(N, S, C)
    enc = m.camera_head([torch.cat([frame, x[:, :S]], -1)[None]], patch_token_start=S)
    torch.cuda.synchronize(); return enc, 1000 * (time.time() - s), (h, w)


def cameras(enc, hw):
    """Pose encoding -> camera to world, as geo_preds does it."""
    g = backend.geo_preds(enc, torch.ones(1, enc.shape[1], *hw, device=enc.device), hw)
    return g.world_from_cam.float().cpu().numpy().astype(float)


def place(P, C):
    B = np.eye(4)[None].repeat(len(P), 0); B[:, :3] = P[:, :3]; A = B[1:]; R = mean_rot(C[:, :3, :3] @ A[:, :3, :3].transpose(0, 2, 1)); a = A[:, :3, 3] @ R.T; a0, b0 = a.mean(0), C[:, :3, 3].mean(0); k = ((a - a0) * (C[:, :3, 3] - b0)).sum() / ((a - a0) ** 2).sum()
    T = np.eye(4); T[:3, :3] = R @ B[0, :3, :3]; T[:3, 3] = k * (R @ B[0, :3, 3] - a0) + b0; return T


def photos(files): W, H = Image.open(files[0]).size; return load_images(files, long_side=int(round(16 * (676 * W / H) ** 0.5 / 16) * 16))


warm = False
for b in sys.argv[1:]:
    D = OUT / b; t, C = np.load(D / "truth.npz"), np.load(D / "map.npz")["c2w"]; rng = np.random.default_rng(int(b[-4:])); P, T, Q = {}, {}, {}; s0 = time.time()
    for q, n in enumerate(t["query_names"]):
        shift = rng.normal(0, 7, 2); true = np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1)
        if q % STEP or true.min() > 5: continue
        for cond in ("easy", "far"):
            far = np.linalg.norm(C[:, :2, 3] - t["query"][q, :2, 3] - shift, axis=1); usable = true > 10 if cond == "far" else true > -1; near = np.flatnonzero(usable & (far < 25)); near = near if len(near) > 8 else np.sort(np.flatnonzero(usable)[np.argsort(far[usable])[:20]]); I = np.unique(near[np.linspace(0, len(near) - 1, 11).round().astype(int)[1:-1]])
            im = photos([D / "query/rgb" / str(n)] + [D / "map/rgb" / str(t["map_names"][i]) for i in I])
            if not warm:
                for kind, K in KINDS: ms = [run(im, kind, K, 0)[1] for _ in range(5)]; print(f"alone: {kind}{K} {np.median(ms[1:]):.0f} ms, {torch.cuda.max_memory_reserved()/2**30:.1f} GiB", flush=True)
                backend.PASSES = PASSES; W = net.run(im)[1].world_from_cam.float().cpu().numpy(); e = run(im, "only", 676, 0); print("same as the usual code: largest camera difference", abs(cameras(e[0], e[2])[:, :3, 3] - W[:, :3, 3]).max().round(5), "of", abs(W[:, :3, 3]).max().round(3), flush=True); warm = True
                if "TIME" in os.environ: sys.exit()
            for kind, K in KINDS: e, ms, hw = run(im, kind, K, q); k = f"pt_{cond}_{kind}{K}"; P.setdefault(k, []).append(place(cameras(e, hw), C[I])); T.setdefault(k, []).append(ms); Q.setdefault(k, []).append(str(n))
    for k in P: result(b, k, Q[k], P[k], T[k], dict(mb=0, build=0))
    print(b, len(Q[k]), "photos", round(time.time() - s0), "s", flush=True)
