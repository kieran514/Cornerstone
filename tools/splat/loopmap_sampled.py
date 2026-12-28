"""All photos in one LoopMap run, with cheaper global attention. No training.
loopmap_sampled.py IMAGES OUT.npz METHOD [SHARE] [SEED]
exact       every token looks at every token
asap        DMap's sampled attention (ASAP-3R): keys chosen by importance, per head and group of queries
asap_light  the same with fewer keys
fixed       every token looks at one random SHARE of each photo's patches, the same in all passes
fresh       the same, but a new random share in every pass
Per-photo attention stays full; camera and register tokens are always kept. fixed/fresh: a kept patch counts 1/SHARE
times (CORRECT=0 turns this off). Runs on DMap's low-memory LoopMap wrapper; 4 passes, about 676 patches a photo."""
import os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from loopmap import load_images
from dmap.matcher.backends import loopmap as backend, numerics

images, out, method = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
share, seed = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0, int(sys.argv[5]) if len(sys.argv) > 5 else 0
CORRECT = os.environ.get("CORRECT", "1") == "1"
WEIGHTS = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[3])), "splat/weights/loopmap.safetensors")
files = sorted(images.glob("*.jpg"))
W, H = Image.open(files[0]).size
side = int(round(16 * (676 * max(W, H) / min(W, H)) ** 0.5 / 16) * 16)
switches = ("lean", "offload") if os.environ.get("OFFLOAD") else ("lean",)
t0 = time.time()
net = backend.LoopMap(WEIGHTS, numerics=switches + {"asap": ("asap3r",), "asap_light": ("asap3r_light",)}.get(method, ()))
assert net.fused, "slow code"
im = load_images(files, long_side=side)
n, T = len(im), net.n_special + im.shape[-2] * im.shape[-1] // 256
state = dict(calls=0, chosen=-1)
layers = sum(k == "global" for k in net.m.aggregator.inter_frame_attention_types)


def choose(which):
    g = torch.Generator(device="cuda").manual_seed(1000 * seed + which)
    P = T - net.n_special; m = round(share * P)
    pick = torch.rand(n, P, device="cuda", generator=g).topk(m, 1).indices.sort(1).values + net.n_special
    ids = torch.cat([torch.arange(net.n_special, device="cuda").expand(n, -1), pick], 1)
    state["ids"] = (ids + T * torch.arange(n, device="cuda")[:, None]).reshape(-1)
    state["weigh"] = torch.where(ids >= net.n_special, float(np.log(P / m)) if CORRECT else 0.0, 0.0).reshape(-1)
    state["chosen"] = which


def sampled_global(blk, x, chunk, *a, **k):
    """One global block in place: keys and values from the chosen tokens only, queries by chunks."""
    f, attn, bf = blk.trunk_fused, blk.attn, torch.bfloat16
    which = state["calls"] // layers if method == "fresh" else 0
    state["calls"] += 1
    if state["chosen"] != which:
        choose(which)
    L, C = x.shape; heads = attn.num_heads; D = C // heads

    def project(rows):
        r = f.linear_bf16(f.layer_norm_to_bf16(rows, blk.norm1, bf), attn.qkv)
        part = [torch.empty((1, heads, len(rows), D), dtype=bf, device="cuda") for _ in range(3)]
        f.normalize_heads(r, attn, part, (0, len(rows) * D, D))
        return part

    ids = state["ids"]
    got = [project(x[ids[s:s + chunk].to(x.device)].to("cuda"))[1:] for s in range(0, len(ids), chunk)]
    key, val = (torch.cat([g[i] for g in got], 2) for i in (0, 1)); del got
    # log(1/share) added to a patch's score, as 8 extra channels so the fast attention code still applies
    more = key.new_zeros(1, heads, key.shape[2], 8); more[..., 0] = (state["weigh"] * D**0.5).to(bf)
    key, val = torch.cat([key, more], 3), torch.cat([val, torch.zeros_like(more)], 3)
    for s in range(0, L, chunk):
        xs = x[s:s + chunk].to("cuda"); q = project(xs)[0]
        one = q.new_zeros(1, heads, len(xs), 8); one[..., 0] = 1
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            y = F.scaled_dot_product_attention(torch.cat([q, one], 3), key, val, scale=D**-0.5)[..., :D]
        f.finish_block_inplace(blk, xs, y.transpose(1, 2).reshape(len(xs), C), bf)
        if x.device.type != "cuda":
            x[s:s + chunk] = xs


if method in ("fixed", "fresh"):
    numerics.lean_global = sampled_global
torch.cuda.reset_peak_memory_stats(); t1 = time.time()
_, geo = net.run(im)
torch.cuda.synchronize(); took = time.time() - t1
if method in ("fixed", "fresh"):
    assert state["calls"] == 4 * layers
c2w, depth, K = (g.float().cpu().numpy() for g in (geo.world_from_cam, geo.depth, geo.K))
assert np.isfinite(c2w).all() and np.isfinite(depth).all()
f = np.median(K[:, 0, 0]) / depth.shape[2] * W
np.savez(out, names=[p.name for p in files], w2c=np.linalg.inv(c2w.astype(float)), K=np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), depth=depth.astype(np.float16))
print(f"{n} photos, {n * T} tokens, {method} {share if method in ('fixed', 'fresh') else ''} seed {seed}: LoopMap {took:.0f} s (+{t1 - t0:.0f} s loading), peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB, focal {f:.0f}")
