"""Light refinement of LoopMap's cameras: predict, search nearby, adjust.
Idea from ZIPP (arXiv 2612.33552): the predicted cameras and depth say where a pixel lands in
another photo, so only a small window around it is searched. Not ZIPP: optical flow (Lucas-Kanade)
instead of its trained network, and COLMAP's bundle adjustment. No training. The search runs on the GPU
(gpu_search.py) when there is one; set DEVICE=cpu for OpenCV's version on the CPU.
local_ba.py IMAGES INITIAL OUT.npz     INITIAL has sparse/0 (COLMAP model) and depth/NAME.npy"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pycolmap, scipy.sparse, scipy.sparse.linalg
try:
    import torch
    from gpu_search import LongSearcher, Searcher
    GPU = os.environ.get("DEVICE", "cuda") != "cpu" and torch.cuda.is_available()
except ImportError:
    GPU = False

images, initial, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OFFSETS = tuple(int(k) for k in os.environ.get("OFFSETS", "1,2,3,5,8,12").split(","))  # photos ahead and behind
POINTS = int(os.environ.get("POINTS", 700))  # corners per photo for the cameras
CAMERA = os.environ.get("CAMERA", "SIMPLE_PINHOLE")  # SIMPLE_RADIAL also finds the lens distortion and saves straightened photos
CLAHE = os.environ.get("CLAHE", "1") == "1"  # even out the contrast before matching
BACK, NCC = os.environ.get("BACK", "offset"), float(os.environ.get("NCC", -1.5))  # where the backward check starts, least likeness
DENSE_HOW = (int(os.environ.get("REACH", 8)), 21, int(os.environ.get("LEVELS", 1)))
RESCALE, scales = os.environ.get("RESCALE", "all"), []  # all: one correction for the scene; photo: one each; no
CLEAN = float(os.environ.get("CLEAN", 0))  # pixels: drop worse matches after BA and adjust once more
ROUNDS, WINDOW = int(os.environ.get("ROUNDS", 3)), int(os.environ.get("WINDOW", 11))
HEAL = os.environ.get("HEAL", "0") == "1"  # for walks in metres: mend places where the route tears
HOLD = float(os.environ.get("HOLD", 0.03))  # BA keeps cameras near LoopMap's own, softly: allowed error as a share of the median depth
BOTTOM = float(os.environ.get("BOTTOM", 0))  # share of the photo's height to ignore at the bottom (the car's own hood)
FOCAL = float(os.environ.get("FOCAL", 0))  # pixels: the lens was measured, so do not adjust it
DENSE = 2500  # corners per photo for the 3D points, once the cameras are fixed
if initial.is_dir():
    rec = pycolmap.Reconstruction(str(initial / "sparse/0"))
    ids = sorted(rec.images, key=lambda i: rec.images[i].name)
    names = [rec.images[i].name for i in ids]
    assert len({rec.images[i].camera_id for i in ids}) == 1, "one camera expected"
    cam = rec.cameras[rec.images[ids[0]].camera_id]
    K = cam.calibration_matrix()
    w2c = np.stack([np.vstack([rec.images[i].cam_from_world().matrix(), [0, 0, 0, 1]]) for i in ids])
    depth = [np.load(initial / "depth" / f"{n}.npy") for n in names]
else:  # from loopmap_init.py
    z = np.load(initial)
    names, w2c, K, depth = [str(n) for n in z["names"]], z["w2c"], z["K"], [d.astype(np.float32) for d in z["depth"]]
    ids = list(range(1, len(names) + 1))
if FOCAL:
    K = K.copy(); K[0, 0] = K[1, 1] = FOCAL
color = [cv2.imread(str(images / n)) for n in names]
gray = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in color]
H, W = gray[0].shape
t0 = time.time()
radial = 0.0  # x -> x (1 + radial |x|^2), in units of the focal length


def bend(x):
    return x * (1 + radial * (x**2).sum(1, keepdims=True))


def straighten(x):
    y = x
    for _ in range(12 if radial else 0):
        y = x / (1 + radial * (y**2).sum(1, keepdims=True))
    return y


clahe = cv2.createCLAHE(2.0, (8, 8))
if CLAHE:
    gray = [clahe.apply(g) for g in gray]


def spread(g, points=POINTS, apart=8):
    """Corners spread over an 8 x 8 grid."""
    res = []
    for y in range(8):
        for x in range(8):
            m = (slice(y * H // 8, (y + 1) * H // 8), slice(x * W // 8, (x + 1) * W // 8))
            p = cv2.goodFeaturesToTrack(g[m], points // 64, 0.01, apart)
            if p is not None:
                res.append(p[:, 0] + [m[1].start, m[0].start])
    p = np.concatenate(res).astype(np.float32)
    return p[(p > 16).all(1) & (p[:, 0] < W - 16) & (p[:, 1] < H - max(16, BOTTOM * H))]


def at(d, p):
    h, w = d.shape
    p = p.astype(np.float32)
    return cv2.remap(d.astype(np.float32), (p[:, :1] + 0.5) * w / W - 0.5, (p[:, 1:] + 0.5) * h / H - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]


with ThreadPoolExecutor() as pool:
    corners = list(pool.map(spread, gray))


def lift():
    """The corners in 3D, from the predicted depth and the current cameras."""
    res = []
    for p, d, T in zip(corners, depth, w2c):
        c = np.c_[straighten((p + 0.5 - K[:2, 2]) / K[[0, 1], [0, 1]]), np.ones(len(p))] * at(d, p)[:, None]
        res.append((c - T[:3, 3]) @ T[:3, :3])
    return res


world = lift()
start = np.linalg.inv(w2c)[:, :3, 3]
sigma = HOLD * float(np.median([np.median(d) for d in depth]))
LONG = len(gray) > 600 and H * W > 640 * 480 or len(gray) > 1500  # too much for 12 GB at once
gpu = (LongSearcher if LONG else Searcher)(gray, depth) if GPU else None


def search(pair, reach, window, levels):
    """Corners of photo i found in photo j: indices, places."""
    i, j = pair
    c = world[i] @ w2c[j][:3, :3].T + w2c[j][:3, 3]
    guess = bend(c[:, :2] / np.maximum(c[:, 2:], 1e-6)) * K[[0, 1], [0, 1]] + K[:2, 2] - 0.5  # OpenCV: pixel centres at whole numbers
    ok = (c[:, 2] > 0) & (guess > 8).all(1) & (guess[:, 0] < W - 8) & (guess[:, 1] < H - 8)
    k = np.flatnonzero(ok)
    if not len(k):
        return k, guess[k], guess[k]
    k = k[np.abs(np.log(np.maximum(at(depth[j], guess[k]), 1e-6) / c[k, 2])) < 0.25]  # not hidden
    if not len(k):
        return k, guess[k], guess[k]
    a, g = corners[i][k], guess[k].astype(np.float32)
    opt = dict(winSize=(window, window), maxLevel=levels, criteria=(3, 30, 0.01), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    b, s1, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], a.copy(), g.copy(), **opt)
    good = (s1[:, 0] > 0) & (np.linalg.norm(b - g, axis=1) < reach)
    k, a, b, g = k[good], a[good], b[good], g[good]  # each corner is followed on its own, so the way back is needed only for these
    if not len(k):
        return k, b, g
    back, s2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], b, a + (b - g), **opt)
    good = (s2[:, 0] > 0) & (np.linalg.norm(back - a, axis=1) < 0.7)
    return k[good], b[good], g[good]


def search_all(*how):
    if gpu:
        return gpu.search(pairs, corners, world, w2c, K, *how, BACK, NCC, radial)
    assert BACK == "offset" and NCC < -1, "only in the GPU version"
    with ThreadPoolExecutor() as pool:
        return dict(zip(pairs, pool.map(lambda q: search(q, *how), pairs)))


def solve(rec, o):
    """Bundle adjustment. With HOLD, weakly seen stretches (sharp turns) cannot shrink or stretch freely."""
    if len(rec.points3D) < 10:
        print(f"warning: only {len(rec.points3D)} 3D tracks; keeping initial poses for this round", flush=True)
        return
    if not HOLD:
        return pycolmap.bundle_adjustment(rec, o)
    config, priors = pycolmap.BundleAdjustmentConfig(), []
    for i, c in zip(ids, start):
        config.add_image(i)
        priors.append(pycolmap.PosePrior(pose_prior_id=i, corr_data_id=rec.images[i].data_id, position=c, position_covariance=np.eye(3) * sigma**2, coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN))
    r = pycolmap.create_pose_prior_bundle_adjuster(o, pycolmap.PosePriorBundleAdjustmentOptions(), config, priors, rec).solve()
    if not r.is_solution_usable():
        print("warning: pose-prior BA unusable (sparse views); falling back to standard BA", flush=True)
        pycolmap.bundle_adjustment(rec, o)


def adjust(found, loss):
    """COLMAP bundle adjustment; returns errors per observation."""
    global K, w2c, world, rec, cam, radial
    per_image, tracks = [[] for _ in ids], [[[] for _ in c] for c in corners]
    for i, c in enumerate(corners):
        for n in range(len(c)):
            tracks[i][n].append((i, len(per_image[i])))
            per_image[i].append(c[n])
    for (i, j), (k, b, _) in found.items():
        for n, q in zip(k, b):
            tracks[i][n].append((j, len(per_image[j])))
            per_image[j].append(q)
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1, model=CAMERA, width=W, height=H, params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]] if CAMERA == "PINHOLE" else [(K[0, 0] + K[1, 1]) / 2, K[0, 2], K[1, 2]] + [radial] * (CAMERA == "SIMPLE_RADIAL")))
    for i, name, T, q in zip(ids, names, w2c, per_image):
        im = pycolmap.Image(name=name, camera_id=1, image_id=i, keypoints=np.asarray(q, float) + 0.5)  # COLMAP: pixel centres at .5
        rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(T[:3]))
    cam = rec.cameras[1]
    back = {}
    for min_obs in (4, 3, 2):
        back.clear()
        for i, t in enumerate(tracks):
            for n, obs in enumerate(t):
                if len(obs) >= min_obs:
                    x, y = corners[i][n].astype(int)
                    e = pycolmap.Track([pycolmap.TrackElement(ids[a], b) for a, b in obs])
                    back[rec.add_point3D(world[i][n], e, color[i][y, x, ::-1])] = (i, n)
        if len(back) >= max(40, len(ids) * 3) or min_obs == 2:
            if min_obs < 4:
                print(f"sparse drive: relaxed BA track threshold to >= {min_obs} views ({len(back)} points)", flush=True)
            break
        for pid in list(rec.points3D):
            rec.delete_point3D(pid)
    o = pycolmap.BundleAdjustmentOptions()
    o.refine_focal_length, o.refine_principal_point, o.refine_extra_params, o.print_summary = not FOCAL, False, CAMERA == "SIMPLE_RADIAL", False
    o.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    o.ceres.loss_function_scale = loss
    o.ceres.solver_options.max_num_iterations = 50
    o.ceres.max_num_images_direct_sparse_cpu_solver = 20000  # COLMAP goes approximate above 1,000 photos; a long route links only neighbours, so exact stays cheap
    solve(rec, o)
    if CLEAN:
        pose = {i: rec.images[i].cam_from_world() for i in ids}
        for p in list(rec.points3D):
            q = rec.points3D[p]
            for e in [(e.image_id, e.point2D_idx) for e in q.track.elements]:
                c = pose[e[0]] * q.xyz
                uv = cam.img_from_cam(c) if c[2] > 0 else None
                if uv is None or np.linalg.norm(uv - rec.images[e[0]].points2D[e[1]].xy) > CLEAN:
                    rec.delete_observation(*e)
                    if not rec.exists_point3D(p):
                        break
            if rec.exists_point3D(p) and rec.points3D[p].track.length() < 4:
                rec.delete_point3D(p)
            if not rec.exists_point3D(p):
                back.pop(p)
        solve(rec, o)
    K = cam.calibration_matrix()
    radial = float(cam.params[3]) if CAMERA == "SIMPLE_RADIAL" else 0.0
    w2c = np.stack([np.vstack([rec.images[i].cam_from_world().matrix(), [0, 0, 0, 1]]) for i in ids])
    # BA may move the scene's scale: bring each photo's predicted depth back in line with its adjusted points
    ratio = [[] for _ in ids]
    for p, (i, n) in back.items():
        ratio[i].append((w2c[i][2, :3] @ rec.points3D[p].xyz + w2c[i][2, 3], n))
    for i, r in enumerate(ratio):
        if len(r) >= 20 and RESCALE != "no":
            z, n = np.array(r).T
            scales.append((i, np.median(z / np.maximum(at(depth[i], corners[i][n.astype(int)]), 1e-6))))
    for i, r in scales if RESCALE == "photo" else [(i, np.median([r for _, r in scales])) for i in range(len(ids)) if scales]:
        depth[i] = depth[i] * r
    if gpu and LONG:
        gpu.depth = np.stack(depth)
    elif gpu:
        gpu.depth = torch.tensor(np.stack(depth), device="cuda", dtype=torch.float32)
    world = lift()  # points without a track follow their camera
    for p, (i, n) in back.items():
        world[i][n] = rec.points3D[p].xyz
    rec.update_point_3d_errors()
    return np.array([p.error for p in rec.points3D.values()]) if rec.points3D else np.array([0.0])


first = np.linalg.inv(w2c)  # LoopMap's own cameras, before any adjustment


def level(near=10):
    """Turn the street back upright. The camera positions are held to a line, and nothing holds the street against turning about that line: BA rolled whole
    streets by up to 50 degrees, though the first map is upright. Each photo turns with its points by what the photos around it (`near` each way) need on
    average, so the angles that BA found between neighbours stay."""
    global w2c, world
    c2w = np.linalg.inv(w2c)
    up = np.einsum("nij,nj->ni", c2w[:, :3, :3], first[:, 2, :3])  # where the first map's "up" points now; [0, 0, 1] if nothing turned
    mean = np.array([np.median(up[max(0, i - near) : i + near + 1], axis=0) for i in range(len(up))])
    mean = np.array([mean[max(0, i - near) : i + near + 1].mean(0) for i in range(len(up))])  # no steps between neighbours
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    turned = np.degrees(np.arccos(np.clip(mean[:, 2], -1, 1)))
    for i, (x, y, z) in enumerate(mean):
        if z < -0.99:
            continue  # upside down: no shortest way back, left to heal()
        v = np.array([[0, 0, -x], [0, 0, -y], [x, y, 0]])
        G = np.eye(3) + v + v @ v / (1 + z)  # shortest turn that brings `mean` to [0, 0, 1]
        world[i] = (world[i] - c2w[i, :3, 3]) @ G.T + c2w[i, :3, 3]
        c2w[i, :3, :3] = G @ c2w[i, :3, :3]
    w2c = np.linalg.inv(c2w)
    if turned.max() > 1:
        print(f"levelled: the street had turned by median {np.median(turned):.1f}, at most {turned.max():.1f} degrees", flush=True)


def heal(limit=0.12, tie=200, max_tilt_deg=None):
    """Where few corners can be followed (camera at the ground in a sharp turn), BA puts the strain of a whole street into one or two steps and the
    route tears; matches across the tear are then never found. Such steps get LoopMap's own movement back, and the difference is spread over
    about `tie` photos on either side. Also snaps back any camera whose gravity axis tilted over `max_tilt_deg` from its initial upright pose
    (prevents straight-road roll runaway that breaks iOS Upright PnP)."""
    global w2c, world, start
    if max_tilt_deg is None:
        max_tilt_deg = float(os.environ.get("MAX_TILT_DEG", "15.0"))
    c2w = np.linalg.inv(w2c)
    fixed = 0
    # Tilted cameras first: a torn step is laid along its camera, so a camera that points up would send the street up into the air
    if max_tilt_deg > 0:
        # World +Z (gravity up) in each camera's coordinates is row 2 of R_c2w (since R_c2w^T @ [0,0,1] = R_c2w[2, :])
        u_cur = c2w[:, 2, :3] / np.maximum(np.linalg.norm(c2w[:, 2, :3], axis=1, keepdims=True), 1e-9)
        u_init = first[:, 2, :3] / np.maximum(np.linalg.norm(first[:, 2, :3], axis=1, keepdims=True), 1e-9)
        tilt = np.degrees(np.arccos(np.clip((u_cur * u_init).sum(1), -1.0, 1.0)))
        spun = tilt > max_tilt_deg
        if spun.any():
            c2w[spun, :3, :3] = first[spun, :3, :3]
            w2c = np.linalg.inv(c2w)
            rebuilt = lift()
            for i in np.flatnonzero(spun):
                world[i] = rebuilt[i]
            print(f"healed {int(spun.sum())} tilted cameras (worst {tilt.max():.1f} deg, photo {names[int(tilt.argmax())]})", flush=True)
            fixed += int(spun.sum())
    move = lambda P: np.einsum("nji,nj->ni", P[:-1, :3, :3], np.diff(P[:, :3, 3], axis=0))
    a, b = move(c2w), move(first)
    s = np.linalg.norm(a, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-9)
    s = np.array([np.median(s[max(0, i - 40) : i + 41]) for i in range(len(s))])
    off = np.linalg.norm(a - b * s[:, None], axis=1)
    torn = off > max(limit, 6 * np.median(off))
    if torn.any():
        torn = np.convolve(torn, np.ones(5), "same") > 0  # its neighbours are usually bent too
        a[torn] = (b * s[:, None])[torn]
        step = np.einsum("nij,nj->ni", c2w[:-1, :3, :3], a)
        step[torn, 2] = (np.diff(first[:, 2, 3]) * s)[torn]  # heights come from the first map, which stands on the ground survey
        n = len(c2w)
        D = scipy.sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], (n - 1, n))
        new = scipy.sparse.linalg.splu((D.T @ D + scipy.sparse.identity(n) / tie**2).tocsc()).solve(D.T @ step + start / tie**2)
        shift = new - c2w[:, :3, 3]
        world = [x + d for x, d in zip(world, shift)]  # each point goes with its photo
        c2w[:, :3, 3], start = new, new
        w2c = np.linalg.inv(c2w)
        print(f"healed {int((off > max(limit, 6 * np.median(off))).sum())} torn steps (worst {off.max():.2f} m, photo {names[int(off.argmax())]}); cameras shifted by up to {np.linalg.norm(shift, axis=1).max():.2f} m", flush=True)
        fixed += int(torn.sum())
    return fixed


pairs = [(i, i + s * d) for i in range(len(ids)) for d in OFFSETS for s in (-1, 1) if 0 <= i + s * d < len(ids)]
for step, (reach, window, levels, loss) in enumerate(((40, 31, 3, 1.0), (8, 21, 1, 0.5), (4, WINDOW, 0, 0.5), (4, WINDOW, 0, 0.5))[:ROUNDS]):
    t = time.time()
    found = search_all(reach, window, levels)
    off = np.concatenate([np.linalg.norm(b - g, axis=1) for _, b, g in found.values()]) if found else np.array([], dtype=np.float32)
    t1 = time.time()
    print(f"round {step + 1}: searched in {t1 - t:.1f} s", flush=True)
    e = adjust(found, loss)
    if scales:
        print(f"depth rescaled by {np.median([r for _, r in scales]):.4f} (photos {min(r for _, r in scales):.3f} to {max(r for _, r in scales):.3f})"); scales.clear()
    med_off = float(np.median(off)) if len(off) else 0.0
    med_e = float(np.median(e)) if len(e) else 0.0
    print(f"round {step + 1}: {len(off)} matches, prediction off by median {med_off:.2f} px | {len(e)} points, error after BA median {med_e:.2f} px, focal {K[0, 0]:.1f} {K[1, 1]:.1f}, distortion {radial:.4f} | search {t1 - t:.1f} s, BA {time.time() - t1:.1f} s", flush=True)
    if HEAL:
        level()
        heal()



def triangulate(found):
    """3D points for the splat, cameras fixed: seen in 3+ photos, over 1.5 degrees apart, under 1.5 px error."""
    P = K @ w2c[:, :3]
    centre = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
    xyz, rgb = [], []
    flat = lambda p: straighten((p + 0.5 - K[:2, 2]) / K[[0, 1], [0, 1]]) * K[[0, 1], [0, 1]] + K[:2, 2] - 0.5
    for i, c in enumerate(corners):
        obs = [(i, np.arange(len(c)), flat(c))] + [(j, k, flat(b)) for (a, j), (k, b, _) in found.items() if a == i]
        M, seen = np.zeros((len(c), 4, 4)), np.zeros(len(c), int)
        for j, k, b in obs:
            for x in (0, 1):
                r = (b[:, x : x + 1] + 0.5) * P[j, 2] - P[j, x]
                r /= np.linalg.norm(r[:, :3], axis=1, keepdims=True)
                M[k] += r[:, :, None] * r[:, None]
            seen[k] += 1
        X = np.linalg.eigh(M)[1][:, :, 0]
        X = X[:, :3] / np.where(np.abs(X[:, 3:]) < 1e-12, 1e-12, X[:, 3:])
        err, wide, front = np.zeros(len(c)), np.zeros(len(c)), np.ones(len(c), bool)
        ray = lambda j, k: (X[k] - centre[j]) / np.linalg.norm(X[k] - centre[j], axis=1, keepdims=True)
        for j, k, b in obs:
            q = np.c_[X[k], np.ones(len(k))] @ P[j].T
            front[k] &= q[:, 2] > 0
            err[k] += np.linalg.norm(q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-9, 1e-9, q[:, 2:]) - b - 0.5, axis=1)
            wide[k] = np.maximum(wide[k], np.degrees(np.arccos(np.clip((ray(j, k) * ray(i, k)).sum(1), -1, 1))))
        ok = (seen >= 3) & front & (err / seen < 1.5) & (wide > 1.5)
        x, y = c[ok].astype(int).T
        xyz.append(X[ok]); rgb.append(color[i][y, x, ::-1])
    return np.concatenate(xyz), np.concatenate(rgb)


t = time.time()
with ThreadPoolExecutor() as pool:
    corners = list(pool.map(lambda g: spread(g, DENSE, 4), gray))
world = lift()
if gpu and LONG:
    gpu.keep_points = True
found = search_all(*DENSE_HOW)
t1 = time.time()
if gpu:
    xyz, own, place = gpu.triangulate()
    x, y = place.astype(int).T
    rgb = np.array([color[i][v, u, ::-1] for i, u, v in zip(own, x, y)])
else:
    xyz, rgb = triangulate(found)
print(f"dense points: corners and search {t1 - t:.1f} s, triangulation {time.time() - t1:.1f} s, {sum(len(q[0]) for q in found.values())} matches")
np.savez(out, names=names, w2c=w2c, K=np.stack([K] * len(ids)), xyz=xyz, rgb=rgb)
print(f"{out.name}: {len(xyz)} points from {sum(map(len, corners))} corners in {time.time() - t:.1f} s, {time.time() - t0:.1f} s after LoopMap")
if CAMERA == "SIMPLE_RADIAL":  # the splat needs photos without distortion
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    q = (bend(np.c_[u.ravel(), v.ravel()] / K[[0, 1], [0, 1]] - K[:2, 2] / K[[0, 1], [0, 1]]) * K[[0, 1], [0, 1]] + K[:2, 2] - 0.5).astype(np.float32).reshape(H, W, 2)
    folder = out.with_name(out.stem + "_photos"); folder.mkdir(exist_ok=True)
    for n, c in zip(names, color):
        cv2.imwrite(str(folder / n), cv2.remap(c, q, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), [cv2.IMWRITE_JPEG_QUALITY, 97])
    print("straightened photos in", folder)
