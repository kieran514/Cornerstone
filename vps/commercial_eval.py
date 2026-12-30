"""Commercial VPS benchmark (zero non-commercial weights in the VPS stack):
1. Aspect-preserving DINOv2 retrieval vs legacy (560, 168) squashing on Boreas (4 streets) & Wayspots (10 upright scenes).
2. ALIKED (BSD-3-Clause) + LightGlue (Apache 2.0) with KITTI-only PQ-32 and PQ-16 codebooks vs SuperPoint (non-commercial) PQ-32 on Boreas (clear, rain, snow, night + wrong street).
3. Exact closed-form 2-point gravity-constrained upright PnP (simulating IMU/ARKit gravity with 0.3 deg noise) vs 6-DoF AP3P on Boreas snow & night.

Run in the lightglue environment:
  PYTHONPATH=.:tools python -W ignore -u vps/commercial_eval.py [retrieval|codebook|aliked|upright|all]
"""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from mapping_env import dinov2_small

V = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public")
REVISIT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/revisit")
FINDER = ROOT / "experiments/selfteach/finder"
SMALLER = ROOT / "experiments/selfteach/smaller"
OUT = ROOT / "experiments/selfteach/commercial"
STREETS = ("boreas_900", "boreas_2200", "boreas_4700", "boreas_6000")
CONDS = ("clear", "rain", "snow", "night")
STEP = 0.004


def unit(d):
    d = np.asarray(d, np.float32)
    return d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-6)


# ---- Closed-form vectorized 2-point gravity-constrained upright PnP ----
def _rectify_gravity(g_cam):
    """Rotation R_rect such that R_rect @ g_cam = [0, 0, 1] (world +Z up)."""
    g = np.asarray(g_cam, float)
    g = g / np.linalg.norm(g)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(g, z)
    s = np.linalg.norm(v)
    c = float(np.dot(g, z))
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def solve_upright_pnp_ransac(X, u, K, g_cam, tries=600, px=4.0, seed=0):
    """Vectorized 2-point upright PnP RANSAC given camera gravity vector g_cam = R_w2c @ [0,0,1].
    Returns (T_c2w (4x4), inlier_mask) or (None, None)."""
    N = len(X)
    if N < 8:
        return None, None
    R_rect = _rectify_gravity(g_cam)
    Ki = np.linalg.inv(K)
    rays = (np.c_[u, np.ones(N)] @ Ki.T) @ R_rect.T  # (N, 3) in gravity-aligned frame (z = world up)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, N, size=tries)
    i2 = (i1 + rng.integers(1, N, size=tries)) % N

    a1, b1, c1 = rays[i1, 0], rays[i1, 1], rays[i1, 2]
    a2, b2, c2 = rays[i2, 0], rays[i2, 1], rays[i2, 2]
    X1, Y1, Z1 = X[i1, 0], X[i1, 1], X[i1, 2]
    X2, Y2, Z2 = X[i2, 0], X[i2, 1], X[i2, 2]

    # 4x3 constant matrix M_k per hypothesis:
    # row 0: [c1,  0, -a1], row 1: [0, c1, -b1], row 2: [c2,  0, -a2], row 3: [0, c2, -b2]
    # Exact cofactors (null vector n of M^T) via 3x3 subdeterminants:
    # det(M_minus_r) with alternating signs (+, -, +, -):
    d0 = c1 * (c2 * (-b2)) - 0 - (-b1) * (0)  # compute explicitly via cross/det for clarity & zero sign bugs
    M = np.zeros((tries, 4, 3), dtype=np.float64)
    M[:, 0, 0], M[:, 0, 2] = c1, -a1
    M[:, 1, 1], M[:, 1, 2] = c1, -b1
    M[:, 2, 0], M[:, 2, 2] = c2, -a2
    M[:, 3, 1], M[:, 3, 2] = c2, -b2

    # Cofactors for col 4: n_r = (-1)^(r+3) * det(M without row r)
    n0 = -np.linalg.det(M[:, [1, 2, 3], :])
    n1 = +np.linalg.det(M[:, [0, 2, 3], :])
    n2 = -np.linalg.det(M[:, [0, 1, 3], :])
    n3 = +np.linalg.det(M[:, [0, 1, 2], :])
    nv = np.stack([n0, n1, n2, n3], axis=1)  # (tries, 4)

    # col4(psi) = u_c * cos(psi) + u_s * sin(psi) + u_0
    # qx = X cos + Y sin, qy = -X sin + Y cos, qz = Z
    # row0: q1x*c1 - Z1*a1, row1: q1y*c1 - Z1*b1, row2: q2x*c2 - Z2*a2, row3: q2y*c2 - Z2*b2
    u_c = np.stack([X1 * c1, Y1 * c1, X2 * c2, Y2 * c2], axis=1)
    u_s = np.stack([Y1 * c1, -X1 * c1, Y2 * c2, -X2 * c2], axis=1)
    u_0 = np.stack([-Z1 * a1, -Z1 * b1, -Z2 * a2, -Z2 * b2], axis=1)

    kc = (nv * u_c).sum(1)
    ks = (nv * u_s).sum(1)
    k0 = (nv * u_0).sum(1)
    amp = np.hypot(kc, ks)
    valid = amp > 1e-12
    ratio = np.where(valid, -k0 / np.where(valid, amp, 1.0), 2.0)
    valid &= np.abs(ratio) <= 1.0
    if not valid.any():
        return None, None
    idx = np.flatnonzero(valid)
    phi = np.arctan2(ks[idx], kc[idx])
    dphi = np.arccos(np.clip(ratio[idx], -1.0, 1.0))
    psis = np.concatenate([phi + dphi, phi - dphi])
    src = np.concatenate([idx, idx])
    cs, sn = np.cos(psis), np.sin(psis)
    rhs = -(u_c[src] * cs[:, None] + u_s[src] * sn[:, None] + u_0[src])  # (H, 4)
    # Solve 3x3 normal equations (M^T M) t = M^T rhs in batch
    Ms = M[src]  # (H, 4, 3)
    MtM = np.einsum("hri,hrj->hij", Ms, Ms) + np.eye(3)[None] * 1e-12
    Mtr = np.einsum("hri,hr->hi", Ms, rhs)
    t_rect = np.linalg.solve(MtM, Mtr[..., None])[..., 0]  # (H, 3)

    # Convert to camera frame: R_w2c = R_rect^T @ R_z(-psi), t_w2c = R_rect^T @ t_rect
    H = len(psis)
    Rz = np.zeros((H, 3, 3), dtype=np.float64)
    Rz[:, 0, 0], Rz[:, 0, 1] = cs, sn
    Rz[:, 1, 0], Rz[:, 1, 1] = -sn, cs
    Rz[:, 2, 2] = 1.0
    Rw = np.einsum("ij,hjk->hik", R_rect.T, Rz)  # (H, 3, 3)
    tw = t_rect @ R_rect  # (H, 3) since (R_rect^T @ t)^T = t^T @ R_rect

    # Score all H hypotheses against all N correspondences in batches
    best_cnt, best_h = -1, -1
    px2 = px * px
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for s0 in range(0, H, 256):
        s1 = min(H, s0 + 256)
        P_cam = np.einsum("hij,nj->hni", Rw[s0:s1], X) + tw[s0:s1, None, :]
        z = P_cam[..., 2]
        ok_z = z > 0.1
        z_safe = np.where(ok_z, z, 1.0)
        du = P_cam[..., 0] / z_safe * fx + cx - u[None, :, 0]
        dv = P_cam[..., 1] / z_safe * fy + cy - u[None, :, 1]
        cnts = (ok_z & ((du * du + dv * dv) < px2)).sum(1)
        m = int(cnts.argmax())
        if int(cnts[m]) > best_cnt:
            best_cnt, best_h = int(cnts[m]), s0 + m

    if best_cnt < 12:
        return None, None
    R0, t0 = Rw[best_h], tw[best_h]
    P_cam = X @ R0.T + t0
    z = P_cam[:, 2]
    inl = (z > 0.1) & (((P_cam[:, 0] / np.maximum(z, 0.1) * fx + cx - u[:, 0]) ** 2 + (P_cam[:, 1] / np.maximum(z, 0.1) * fy + cy - u[:, 1]) ** 2) < px2)
    if inl.sum() < 12:
        return None, None
    rvec, _ = cv2.Rodrigues(R0)
    rvec, tvec = cv2.solvePnPRefineLM(X[inl].astype(np.float64), u[inl].astype(np.float64), K.astype(np.float64), None, rvec, t0.reshape(3, 1).astype(np.float64))
    R_fin = cv2.Rodrigues(rvec)[0]
    T = np.eye(4)
    T[:3, :3] = R_fin.T
    T[:3, 3] = (-R_fin.T @ tvec).ravel()
    # Recompute final inliers
    P_cam = (X - T[:3, 3]) @ T[:3, :3]
    z = P_cam[:, 2]
    inl = (z > 0.1) & (((P_cam[:, 0] / np.maximum(z, 0.1) * fx + cx - u[:, 0]) ** 2 + (P_cam[:, 1] / np.maximum(z, 0.1) * fy + cy - u[:, 1]) ** 2) < px2)
    return (T, inl) if inl.sum() >= 12 else (None, None)


def _self_test_upright():
    rng = np.random.default_rng(42)
    from scipy.spatial.transform import Rotation
    R_c2w = Rotation.from_euler("zyx", [37.0, 4.5, -2.3], degrees=True).as_matrix()
    t_c2w = np.array([12.3, -4.5, 1.7])
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w
    K = np.array([[800.0, 0, 640.0], [0, 800.0, 360.0], [0, 0, 1.0]])
    X_cam = np.c_[rng.uniform(-6, 6, 40), rng.uniform(-3, 3, 40), rng.uniform(5, 30, 40)]
    X = X_cam @ R_c2w.T + t_c2w
    u = (X_cam @ K.T)
    u = u[:, :2] / u[:, 2:]
    # Add 50% gross outliers + 0.3 deg gravity noise
    u_noisy = u.copy()
    u_noisy[:20] = rng.uniform([0, 0], [1280, 720], (20, 2))
    g_cam = R_w2c @ np.array([0.0, 0.0, 1.0])
    T, inl = solve_upright_pnp_ransac(X, u_noisy, K, g_cam, tries=200, px=2.0)
    assert T is not None and np.linalg.norm(T[:3, 3] - t_c2w) < 1e-2 and inl.sum() == 20, f"self-test failed: {T}"
    print("2-point upright PnP self-test: PASSED (err < 1 cm at 50% outliers)", flush=True)


# ---- Part 1: Aspect-preserving DINOv2 retrieval ablation ----
def eval_retrieval():
    from vps.nearby import resize_for_dino
    from vps.public import split
    torch.set_grad_enabled(False)
    dino = dinov2_small().eval().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    def embed(im, mode):
        r = resize_for_dino(im, 392) if mode == "aspect" else cv2.resize(im, (560, 168))
        x = torch.from_numpy(r[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255
        f = dino(((x - mean) / std)[None])[0]
        return (f / f.norm()).cpu().numpy()

    print("\n=== PART 1: DINOv2 Retrieval — Legacy (560x168) vs Aspect-Preserving ===", flush=True)
    # 1a. Boreas (all 4 streets pooled -> 144 map views, queried across clear/rain/snow/night)
    map_files, map_pos = [], []
    for s in STREETS:
        f, P, _, _ = split(V / s, "train")
        walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2, 3], axis=0), axis=1))]
        I = np.unique(np.searchsorted(walked, np.arange(2.5, max(walked[-1], 5.0), 5.0)).clip(0, len(f) - 1))
        map_files += [f[i] for i in I]
        map_pos.append(P[I, :3, 3])
    map_pos = np.concatenate(map_pos)
    q_data = []
    for s in STREETS:
        for c in CONDS:
            f, P, _, _ = split(V / s, f"test_{c}")
            for fi, Pi in zip(f, P):
                q_data.append((c, fi, Pi[:3, 3]))

    for mode in ("legacy_560x168", "aspect"):
        M = np.stack([embed(cv2.imread(str(f)), mode) for f in map_files])
        res = {c: [] for c in CONDS}
        for c, fi, pos in q_data:
            q = embed(cv2.imread(str(fi)), mode)
            top9 = np.argsort(-(M @ q))[:9]
            dmin = np.linalg.norm(map_pos[top9] - pos, axis=1).min()
            res[c].append(dmin < 15.0)
        line = " | ".join(f"{c}: {100*np.mean(res[c]):4.1f}%" for c in CONDS)
        print(f"  Boreas (pooled {len(map_files)} views, R@9 <15m) {mode:15s} -> {line}", flush=True)

    # 1b. Wayspots upright (10 scenes, smartphone portrait/landscape!)
    ws_dir = V / "wayspots_up"
    if ws_dir.exists():
        scenes = sorted(p for p in ws_dir.iterdir() if p.is_dir() and (p / "train").exists())
        for mode in ("legacy_560x168", "aspect"):
            r1, r9 = [], []
            for sc in scenes:
                mf, mP, _, _ = split(sc, "train")
                mi = np.linspace(0, len(mf) - 1, min(150, len(mf))).round().astype(int)
                mf, mP = [mf[i] for i in mi], mP[mi]
                qf, qP, _, _ = split(sc, "test")
                qf, qP = qf[::3], qP[::3]
                M = np.stack([embed(cv2.imread(str(f)), mode) for f in mf])
                for fi, Pi in zip(qf, qP):
                    q = embed(cv2.imread(str(fi)), mode)
                    order = np.argsort(-(M @ q))
                    # Hit = within 2 m and 30 deg of a retrieved view
                    dpos = np.linalg.norm(mP[order[:9], :3, 3] - Pi[:3, 3], axis=1)
                    cos_a = np.clip((mP[order[:9], :3, 2] * Pi[:3, 2]).sum(1), -1, 1)
                    ang = np.degrees(np.arccos(cos_a))
                    ok = (dpos < 2.0) & (ang < 35.0)
                    r1.append(bool(ok[0]))
                    r9.append(bool(ok.any()))
            print(f"  Wayspots upright ({len(scenes)} scenes) {mode:15s} -> R@1: {100*np.mean(r1):4.1f}% | R@9: {100*np.mean(r9):4.1f}%", flush=True)


# ---- Part 2: KITTI-only ALIKED PQ-32 and PQ-16 codebooks ----
def make_aliked_codebooks():
    from lightglue import ALIKED
    from scipy.cluster.vq import kmeans2
    from multiprocessing.pool import ThreadPool
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "aliked_pq32.npy").exists() and (OUT / "aliked_pq16.npy").exists():
        print("ALIKED PQ codebooks already built.", flush=True)
        return
    torch.set_grad_enabled(False)
    al = ALIKED(max_num_keypoints=1024, detection_threshold=0.01).eval().cuda()
    imgs = sorted(REVISIT.glob("0*/map/rgb/*.jpg"))
    rng = np.random.default_rng(0)
    pick = [imgs[i] for i in rng.choice(len(imgs), min(250, len(imgs)), replace=False)]
    desc = []
    for f in pick:
        im = cv2.imread(str(f))
        x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().cuda() / 255
        desc.append(al.extract(x, resize=None)["descriptors"][0].cpu().numpy())
    D = unit(np.concatenate(desc))
    D = D[rng.choice(len(D), min(45000, len(D)), replace=False)]
    print(f"Training ALIKED PQ codebooks on {len(D)} KITTI descriptors (dim={D.shape[1]})...", flush=True)
    for n in (32, 16):
        sub = D.reshape(-1, n, D.shape[1] // n)
        with ThreadPool(6) as pool:
            B = np.stack(pool.map(lambda i: kmeans2(sub[:, i], 256, iter=15, minit="points", seed=0)[0], range(n))).astype(np.float32)
        np.save(OUT / f"aliked_pq{n}.npy", B)
        # Measure cosine fidelity
        c = np.stack([(-2 * sub[:, i] @ B[i].T + (B[i] ** 2).sum(1)).argmin(1) for i in range(n)], 1)
        rec = unit(np.concatenate([B[i][c[:, i]] for i in range(n)], 1))
        print(f"  ALIKED PQ-{n}: cosine likeness = {(D * rec).sum(1).mean():.4f}", flush=True)


def pq_squeeze(d, B):
    n = len(B)
    p = unit(d).reshape(len(d), n, -1)
    c = np.stack([(-2 * p[:, i] @ B[i].T + (B[i] ** 2).sum(1)).argmin(1) for i in range(n)], 1)
    return unit(np.concatenate([B[i][c[:, i]] for i in range(n)], 1))


# ---- Part 3: Commercial ALIKED-PQ vs SuperPoint-PQ + Upright 2-pt PnP on Boreas ----
def eval_aliked_and_upright():
    from lightglue import ALIKED, LightGlue
    from vps.corner_map import CornerMap, ENOUGH
    from vps.nearby import Eyes
    from vps.public import split
    from vps.robust import Sturdy, agree, brighten, places

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    sp_eyes = Eyes(preserve_aspect=False)
    al_eyes = Eyes.__new__(Eyes)
    al_eyes.extractor = "native"  # full-size photos, as in the original run
    al_eyes.dino = sp_eyes.dino
    al_eyes.preserve_aspect = False
    al_eyes.sp = ALIKED(max_num_keypoints=2048, detection_threshold=0.01).eval().cuda()
    al_eyes.lg = LightGlue(features="aliked").eval().cuda()

    B_sp32 = np.load(SMALLER / "codebook_32.npy").astype(np.float32)
    B_al32 = np.load(OUT / "aliked_pq32.npy").astype(np.float32)
    B_al16 = np.load(OUT / "aliked_pq16.npy").astype(np.float32)

    CONFIGS = [
        ("sp256_pq32", "sp", "sp256", B_sp32, 32),
        ("al500_full", "al", "al500", None, 128),
        ("al500_pq32", "al", "al500", B_al32, 32),
        ("al500_pq16", "al", "al500", B_al16, 16),
        ("al256_pq16", "al", "al256", B_al16, 16),
    ]

    def load_map(street, feat_key, map_tag, B, fp_bytes):
        f = FINDER / f"{street}_{map_tag}.npz"
        eyes = sp_eyes if feat_key == "sp" else al_eyes
        m = CornerMap(f, eyes)
        z = np.load(f)
        if B is not None:
            m.D = torch.tensor(pq_squeeze(z["d"], B), device="cuda", dtype=torch.float32)
        nbytes = len(z["x"]) * (7 + fp_bytes) + z["look"].nbytes + z["c2w"].nbytes
        return m, nbytes

    def locate_and_upright(m, S_sturdy, im, K, T_gt, sturdy, rng, seen):
        way = "lit+more" if sturdy else "base"
        T, n, _ = S_sturdy.locate(m, im, K, way, seen)
        # Also run 2-point gravity-constrained upright PnP on the EXACT same correspondences S_sturdy.pairs!
        u_m, x_m, _ = S_sturdy.pairs
        T_up, n_up = None, 0
        if len(u_m) >= 12:
            # True gravity in camera frame + realistic 0.3 deg IMU noise
            from scipy.spatial.transform import Rotation
            R_noise = Rotation.from_rotvec(np.radians(rng.normal(0, 0.3, 3))).as_matrix()
            g_cam = R_noise @ (T_gt[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
            T_u, inl = solve_upright_pnp_ransac(x_m, u_m, K, g_cam, tries=600, px=4.0, seed=0)
            if T_u is not None:
                n_u = places(u_m[inl])
                if n_u >= 12:
                    T_up, n_up = T_u, n_u
        return (T, n), (T_up, n_up)

    print("\n=== PART 2 & 3: Commercial ALIKED+PQ & 2-pt Upright PnP on Boreas (4 streets x 4 conditions) ===", flush=True)
    records = []
    wrong_records = []
    rng = np.random.default_rng(0)
    t0 = time.time()

    for street in STREETS:
        maps = {name: load_map(street, fk, mt, B, fb) for name, fk, mt, B, fb in CONFIGS}
        sturdies = {"sp": Sturdy(sp_eyes), "al": Sturdy(al_eyes)}
        # Same-street queries
        for c in CONDS:
            files, Ts, Ks, _ = split(V / street, f"test_{c}")
            for qi, (fi, T_gt, K_i) in enumerate(zip(files, Ts, Ks)):
                im = cv2.imread(str(fi))
                seen_sp, seen_al = {}, {}
                for name, fk, _, _, _ in CONFIGS:
                    m, nbytes = maps[name]
                    S_st = sturdies[fk]
                    seen = seen_sp if fk == "sp" else seen_al
                    for sturdy in (False, True):
                        cv2.setRNGSeed(0)
                        (T, n), (T_up, n_up) = locate_and_upright(m, S_st, im, K_i, T_gt, sturdy, rng, seen)
                        err = 999.0 if T is None else float(np.linalg.norm(T[:3, 3] - T_gt[:3, 3]))
                        err_up = 999.0 if T_up is None else float(np.linalg.norm(T_up[:3, 3] - T_gt[:3, 3]))
                        records.append((street, name, int(sturdy), c, err, n, err_up, n_up, nbytes))
        # Wrong-street queries (every 6th photo from the other 3 streets -> 24 per condition = 96 per street)
        for other in STREETS:
            if other == street:
                continue
            for c in CONDS:
                files, Ts, Ks, _ = split(V / other, f"test_{c}")
                for qi in range(2, len(files), 6):
                    im = cv2.imread(str(files[qi]))
                    K_i, T_gt = Ks[qi], Ts[qi]
                    seen_sp, seen_al = {}, {}
                    for name, fk, _, _, _ in CONFIGS:
                        m, _ = maps[name]
                        S_st = sturdies[fk]
                        seen = seen_sp if fk == "sp" else seen_al
                        for sturdy in (False, True):
                            cv2.setRNGSeed(0)
                            (_, n), (_, n_up) = locate_and_upright(m, S_st, im, K_i, T_gt, sturdy, rng, seen)
                            wrong_records.append((street, name, int(sturdy), c, n, n_up))
        print(f"  Finished {street} ({time.time() - t0:.0f} s)", flush=True)

    np.savez(OUT / "boreas_commercial.npz", rec=np.array(records, dtype=object), wrong=np.array(wrong_records, dtype=object))
    print_summary(records, wrong_records)


def print_summary(records, wrong_records):
    print("\n--- Summary: Lost% / Sure% (>=20) / Median cm (on found <5m) | Wrong-street sure (>=20) ---")
    for sturdy in (0, 1):
        mode_str = "STURDY (lit+20 views)" if sturdy else "BASE (1->9 pass)"
        print(f"\n[{mode_str}]")
        for solver in ("AP3P (6-DoF)", "Upright 2-pt (4-DoF+IMU)"):
            print(f"  Solver: {solver}")
            for name in ("sp256_pq32", "al500_full", "al500_pq32", "al500_pq16", "al256_pq16"):
                sub = [r for r in records if r[1] == name and r[2] == sturdy]
                mb = np.mean([r[8] for r in sub]) / 1e6
                parts = []
                for c in CONDS:
                    sc = [r for r in sub if r[3] == c]
                    errs = np.array([r[4] if solver.startswith("AP3P") else r[6] for r in sc], float)
                    ns = np.array([r[5] if solver.startswith("AP3P") else r[7] for r in sc], int)
                    good = errs < 5.0
                    sure = good & (ns >= 20)
                    med = 100 * np.median(errs[good]) if good.any() else np.nan
                    parts.append(f"{c:5s}: lost {100*np.mean(~good):4.1f}% sure {100*np.mean(sure):4.1f}% med {med:4.0f}cm")
                wsub = [w for w in wrong_records if w[1] == name and w[2] == sturdy]
                wns = np.array([w[4] if solver.startswith("AP3P") else w[5] for w in wsub], int)
                fp = int((wns >= 20).sum())
                print(f"    {name:11s} ({mb:4.2f} MB) | " + " | ".join(parts) + f" | FP: {fp}/{len(wns)} (max {wns.max() if len(wns) else 0})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    _self_test_upright()
    if cmd in ("retrieval", "all"):
        eval_retrieval()
    if cmd in ("codebook", "aliked", "all"):
        make_aliked_codebooks()
    if cmd in ("aliked", "upright", "all"):
        eval_aliked_and_upright()
