"""LoopMap with and without its fused Triton code: speed, and whether the cameras and depth agree.
Compares with the windows saved before Triton worked (KITTI 06 = drive 0020).  Needs an environment where Triton works (splat/dmapenv)."""
import os
import time, numpy as np, torch
from pathlib import Path
from loopmap import LoopMapper, load_images
from loopmap.models.accelerated.config import triton_is_usable

assert triton_is_usable(torch.device("cuda:0")), "Triton does not run on this GPU"
files = sorted(Path("datasets/kitti").glob("*/*_drive_0020_sync/image_02/data/*.png"))
out = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "loopmap/out")
mapper = LoopMapper.from_checkpoint(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "model.safetensors"), device="cuda", accelerate="low_vram")


def run(k, steps, backend):
    torch.cuda.synchronize(); t = time.time()
    r = mapper.loop(load_images([files[i] for i in k]), max_steps=steps, adaptive_stopping=False, accelerate=dict(preset="low_vram", backend=backend)).primary
    p = r.camera_to_world.double().cpu().numpy().reshape(-1, 4, 4); d = r.depth.float().cpu().numpy().reshape(len(k), *r.depth.shape[-2:])[:, 4::8, 4::8]
    return p, d, time.time() - t


def differ(a, b):
    """Path in % of its length after a similarity fit, turning in degrees, depth in %."""
    x, y = a[0][:, :3, 3], b[0][:, :3, 3]; A, B = x - x.mean(0), y - y.mean(0)
    U, s, V = np.linalg.svd(A.T @ B); D = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    e = np.sqrt((np.linalg.norm(A - (s * D).sum() / (B**2).sum() * B @ (U * D @ V).T, axis=1) ** 2).mean()) / np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
    rel = lambda p: np.linalg.inv(p[0]) @ p
    R = rel(a[0])[:, :3, :3].transpose(0, 2, 1) @ rel(b[0])[:, :3, :3]
    return f"path {100 * e:.3f}%, turning max {np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))).max():.3f} deg, depth median {100 * np.median(np.abs(np.log(a[1] / b[1]))):.2f}%, overall scale {np.exp(np.median(np.log(a[1] / b[1]))):.4f}"


for label, folder, steps, windows in (("live, 16 photos", "0020live", 2, (0, 5, 10)), ("full, 90 photos", "0020", 6, (0, 2))):
    z = [np.load(out / folder / f"chunk_{c:03}.npz") for c in windows]
    run(z[0]["frames"], steps, "triton"); run(z[0]["frames"], steps, "pytorch")  # warm up
    took = {"triton": [], "pytorch": []}
    for c, q in zip(windows, z):
        saved = (q["poses"].astype(float), q["depth"]); r = {b: run(q["frames"], steps, b) for b in ("pytorch", "triton")}
        for b in r: took[b].append(r[b][2])
        print(f"{label}, window {c}\n   slow code again vs saved: {differ(saved, r['pytorch'])}\n   fast code vs saved:       {differ(saved, r['triton'])}", flush=True)
    print(f"{label}: slow {np.median(took['pytorch']):.2f} s, fast {np.median(took['triton']):.2f} s a window, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)
print("SPEEDDONE")
