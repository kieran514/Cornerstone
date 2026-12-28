"""Private street map: ~100 m blocks as network weights or codes (Niantic's ACE / ACE-G, non-commercial licence), no photos and no descriptors.
ace_map.py export SCENE BA WORK [BLOCK...]   photos and cameras per block, for training only. SCENE: run_video.py output, BA: folder of vps/refine.py
tools/run_ace.sh trains them (ROOT=WORK)
ace_map.py pack SCENE WORK NAME OUT          keep the weights or codes and index.json
ace_map.py locate OUT PHOTOS --lat --lon [--fov 63] [--blocks 3]     in the ACE environment; rough GPS picks the blocks
The cameras of refine.py (made on an earlier route) are moved as one rigid piece per block onto SCENE's own route."""
import os
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]


def export(scene, ba, work, only):
    import cv2
    from scipy.spatial.transform import Rotation
    from vps.build_map import load_scene_frames
    frames, origin = load_scene_frames(scene); by = {f["frame"]: f for f in frames}; index = []
    for file in sorted(ba.glob("block_*.npz")):
        i = int(file.stem[-3:])
        if only and i not in only: continue
        z = np.load(file); keep = [k for k, n in enumerate(z["frame"]) if int(n) in by]; C = z["c2w"][keep]; F = [by[int(z["frame"][k])] for k in keep]
        W = np.stack([f["t_c2w"] for f in F]); R = Rotation.from_matrix(np.stack([f["R_c2w"] for f in F]) @ C[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
        c = C[:, :3, 3] @ R.T; c0, w0 = c.mean(0), W.mean(0); s = ((c - c0) * (W - w0)).sum() / ((c - c0) ** 2).sum(); D = work / f"block_{i:03d}"
        for sub in ("rgb", "poses", "calibration"): (D / "map" / sub).mkdir(parents=True, exist_ok=True)
        moved = s * (c - c0); K = z["K"].copy(); K[0, 0] = K[1, 1] = (K[0, 0] + K[1, 1]) / 2
        for f, T, p in zip(F, C, moved):
            M = np.eye(4); M[:3, :3], M[:3, 3] = R @ T[:3, :3], p; n = f"{f['frame']:06d}"; np.savetxt(D / f"map/poses/{n}.txt", M); np.savetxt(D / f"map/calibration/{n}.txt", K); shutil.copy(f["path"], D / f"map/rgb/{n}.jpg")
        w = cv2.imread(str(F[0]["path"])).shape[1]; index.append(dict(id=i, center=w0.tolist(), path=(moved + w0)[:: max(1, len(moved) // 25), :2].round(1).tolist(), photos=len(F), fov=float(2 * np.degrees(np.arctan(w / 2 / K[0, 0])))))
        print(f"block {i}: {len(F)} photos, {np.linalg.norm(np.diff(W, axis=0), axis=1).sum():.0f} m, size changed {100*(s-1):+.1f}%, cameras moved within the block {np.median(np.linalg.norm(moved + w0 - W, axis=1)):.2f} m typically, fov {index[-1]['fov']:.1f}", flush=True)
    (work / "index.json").write_text(json.dumps(dict(origin=origin, blocks=index)))


def pack(work, name, out):
    I = json.loads((work / "index.json").read_text()); out.mkdir(parents=True, exist_ok=True); kept = []
    for b in I["blocks"]:
        g = work / f"ace_out/{name}-block_{b['id']:03d}"; files = [k for k in ("head", "map") if Path(f"{g}_{k}.pt").exists()]
        if not files: print("block", b["id"], "NOT TRAINED"); continue
        for k in files: shutil.copy(f"{g}_{k}.pt", out / f"block_{b['id']:03d}_{k}.pt")
        kept.append(dict(b, files=files))
    (out / "index.json").write_text(json.dumps(dict(origin=I["origin"], kind=name, blocks=kept))); print(len(kept), "blocks,", round(sum(f.stat().st_size for f in out.iterdir()) / 1e6, 1), "MB in", out, "- file types:", sorted({f.suffix for f in out.iterdir()}))


class Localiser:
    """Loads the shared network once; every block is a small file."""
    def __init__(self, folder, weights=os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "vps_ace/weights")):
        import torch, dsacstar
        from ace_g import encoders, regressors, scr_heads
        self.t, self.d, self.dir = torch, dsacstar, Path(folder); self.I = json.loads((self.dir / "index.json").read_text()); self.g = "map" in self.I["blocks"][0]["files"]; self.W = Path(weights)
        import yaml
        c = yaml.safe_load((self.W / ("ace_g_5min.yaml" if self.g else "ace.yaml")).read_text()); c = c.get("sst", c); c = c.get("encoder") or c["sst"]["encoder"]
        if c.get("path"): c["path"] = self.W / Path(c["path"]).name
        self.enc = encoders.create_encoder(c).cuda().eval(); self.S, self.R, self.heads = scr_heads, regressors, {}
        if self.g: self.shared = scr_heads.create_head(self.W / "ace_g_pretrained.pt").cuda().eval()

    def block(self, b):
        if b["id"] not in self.heads:
            f = self.dir / f"block_{b['id']:03d}"
            if self.g: m = self.t.load(f"{f}_map.pt", map_location="cuda", weights_only=False); self.heads[b["id"]] = (self.shared, m["map_embeddings"], m["mean"])
            else: self.heads[b["id"]] = (self.S.create_head(Path(f"{f}_head.pt")).cuda().eval(), None, None)
        h, e, m = self.heads[b["id"]]; return self.R.Regressor(self.enc, h).cuda().eval(), e, m

    def near(self, lat, lon, n):
        o = self.I["origin"]; p = np.array([(lon - o["lon0"]) * o["kx"], (lat - o["lat0"]) * o["ky"]]); d = [min(np.linalg.norm(np.array(b["path"]) - p, axis=1)) for b in self.I["blocks"]]
        return [self.I["blocks"][i] for i in np.argsort(d)[:n]]

    def locate(self, file, blocks, fov):
        """Best pose over the blocks: (inliers, block, camera-to-world in metres)."""
        from ace_g import datasets
        from PIL import Image
        W, H = Image.open(file).size; f = W / 2 / np.tan(np.radians(fov / 2)); C = datasets.CamLocDataset.Config(rgb_files=str(file), use_color=self.enc.supports_rgb, calibration_source="external")
        ds = datasets.CamLocDataset(C); ds.set_external_focal_length(float(f)); ds.set_subsample_factor(self.enc.subsample_factor); it = ds[0]; best = (0, None, None)
        for b in blocks:
            net, e, m = self.block(b)
            with self.t.no_grad(), self.t.autocast("cuda"): X, _ = net(images=it.image[None].cuda(), map_embeddings=e, means=m)
            T = self.t.zeros(4, 4); K = it.intrinsics; n = self.d.forward_rgb(X.float().cpu(), T, 64, 10, K[0, 0].item(), K[0, 2].item(), K[1, 2].item(), 100, 100, self.enc.subsample_factor, 1305); T = T.numpy().copy()
            if n > best[0] and np.isfinite(T).all(): T[:3, 3] += b["center"]; best = (float(n), b["id"], T)
        return best


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "export": export(Path(a[1]), Path(a[2]), Path(a[3]), [int(x) for x in a[4:]])
    if a[0] == "pack": pack(Path(a[2]), a[3], Path(a[4]))
    if a[0] == "locate":
        p = argparse.ArgumentParser(); p.add_argument("map"); p.add_argument("photos", nargs="+"); p.add_argument("--lat", type=float); p.add_argument("--lon", type=float); p.add_argument("--fov", type=float, default=63.0); p.add_argument("--blocks", type=int, default=3); q = p.parse_args(a[1:])
        L = Localiser(q.map); o = L.I["origin"]
        for f in q.photos:
            B = L.near(q.lat, q.lon, q.blocks) if q.lat is not None else L.I["blocks"]; t = time.time(); n, b, T = L.locate(Path(f).resolve(), B, q.fov); ms = 1000 * (time.time() - t)
            if T is None: print(Path(f).name, "not found"); continue
            print(f"{Path(f).name}: {o['lat0'] + T[1,3]/o['ky']:.7f}, {o['lon0'] + T[0,3]/o['kx']:.7f}, {o['alt0'] + T[2,3]:.1f} m, facing {np.degrees(np.arctan2(T[0,2], T[1,2])) % 360:.0f} deg | block {b}, score {n:.0f}, {ms:.0f} ms", flush=True)
