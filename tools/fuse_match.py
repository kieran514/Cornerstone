"""Links between dashcam drives over the same road, same direction: a photo of one drive placed in the other's 3D by matched corners.
fuse_match.py   -> fused/links_AA_BB.npz (a, b photo numbers; right, forward metres and turn of A seen from B; corners). Finished pairs are kept."""
import time
from fuse_common import *
import cv2, torch
from vps.nearby import Eyes
REACH, FACING, EVERY, BEST = 80.0, 45.0, 2, 2  # the routes can be tens of metres off, so look further and let the photos decide


def features(eyes, d):
    f = F / f"seen_{d.t:02d}.pt"
    if f.exists() and (q := torch.load(f))["key"] == (d.info["file"], len(d.pick)): return q
    G, L = [], []
    for k in d.pick:
        im = cv2.imread(str(d.photos[k])); g = eyes.points(im); o = g["keypoint_scores"][0].topk(min(1024, g["keypoint_scores"].shape[1])).indices
        G.append((g["keypoints"][0][o].cpu(), g["descriptors"][0][o].half().cpu())); L.append(eyes.look(im).cpu())
    q = dict(key=(d.info["file"], len(d.pick)), G=G, L=torch.stack(L), wh=(im.shape[1], im.shape[0])); torch.save(q, f); return q


if __name__ == "__main__":
    torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.17); cv2.setRNGSeed(0); F.mkdir(exist_ok=True); eyes = Eyes(); T = [int(f.parent.name[4:]) for f in sorted(M.glob("trip*/info.json")) if json.loads(f.read_text())["ok"]]; Ds = {t: Drive(t) for t in T}; Q = {}
    for t in T: a = time.time(); Q[t] = features(eyes, Ds[t]); print(f"trip {t}: {len(Ds[t].pick)} photos, {time.time()-a:.0f} s", flush=True)
    give = lambda q, i: dict(keypoints=q["G"][i][0][None].cuda(), descriptors=q["G"][i][1][None].float().cuda(), image_size=torch.tensor([q["wh"]]).float().cuda())
    for i, a in enumerate(T):
        for b in T[i + 1 :]:
            A, B = Ds[a], Ds[b]; out = F / f"links_{a:02d}_{b:02d}.npz"; key = f"{A.info['file']} {B.info['file']}"
            if out.exists() and str(np.load(out)["key"]) == key: continue
            R, tried, at = [], 0, time.time()
            for n in range(0, len(A.pick), EVERY):
                near = np.flatnonzero((np.linalg.norm(B.pxy - A.pxy[n], axis=1) < REACH) & (abs(wrap(B.pyaw - A.pyaw[n])) < FACING))
                if not len(near): continue
                s = (Q[b]["L"][near].float() @ Q[a]["L"][n].float()).numpy(); tried += 1
                for m in near[np.argsort(-s)[:BEST]]:
                    ga, gb = give(Q[a], n), give(Q[b], m); q = eyes.match(ga, gb)
                    if len(q) < 12: continue
                    u, v = Q[a]["G"][n][0].numpy()[q[:, 0]].astype(float), Q[b]["G"][m][0].numpy()[q[:, 1]].astype(float); x, _ = B.depth(B.pick[m], v, Q[b]["wh"]); _, K = A.depth(A.pick[n], u, Q[a]["wh"]); ok = (x[:, 2] > 1) & (x[:, 2] < 60)
                    if ok.sum() < 12: continue
                    good, r, t, inl = cv2.solvePnPRansac(x[ok], u[ok], K, None, iterationsCount=2000, reprojectionError=5.0, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
                    if not good or inl is None or len(inl) < 12: continue
                    w = inl[:, 0]; r, t = cv2.solvePnPRefineLM(x[ok][w], u[ok][w], K, None, r, t); C = cv2.Rodrigues(r)[0].T; p = B.flat(B.pick[m]) @ (-C @ t).ravel(); f = B.flat(B.pick[m]) @ C @ A.flat(A.pick[n]).T[:, 2]  # A's level forward, seen from B
                    R.append((A.pick[n], B.pick[m], p[0], p[2], np.degrees(np.arctan2(f[0], f[2])), len(w), p[1]))
            R = np.array(R).reshape(-1, 7); np.savez(out, r=R, key=key, tried=tried)
            if tried: print(f"trips {a}, {b}: {tried} places tried, {len(np.unique(R[:,0]))} linked, {np.sum(R[:,5]>=20)} links with 20+ corners, {time.time()-at:.0f} s", flush=True)
    print("LINKSDONE", flush=True)
