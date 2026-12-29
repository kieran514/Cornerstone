"""Shared by tools/scene3d.py (KITTI) and run_video.py: gravity from the camera path, one smooth
path from LoopMap's motion and the filter's positions, and the point cloud for 3d.html."""
import json

import cv2
import numpy as np

CAMERA, FAR, ZOOM, VOXEL = 1.65, 28.0, 18, 0.09


def level(P, keys, width=60):
    """Gravity without a sensor: over ~width photos, up is perpendicular to the camera's x axis
    and to the direction of travel; weakly tied to the camera's own up. Returns level poses
    (same positions, z forward, y down) and the up vector per frame."""
    R, C = P[keys, :3, :3], P[keys, :3, 3]
    d = np.gradient(C, axis=0) if len(keys) > 1 else np.zeros_like(C)
    n = np.linalg.norm(d, axis=1)
    move = n > 0.2 * np.percentile(n, 90)
    d = d / np.maximum(n, 1e-9)[:, None]
    X = np.einsum("ni,nj->nij", R[:, :, 0], R[:, :, 0]) + np.einsum("ni,nj->nij", d, d) * move[:, None, None]
    ups, t = [], np.arange(len(keys))
    for k in t:
        w = np.exp(-0.5 * ((t - k) / (width / 2)) ** 2)
        w /= w.sum()
        y = -(w[:, None] * R[:, :, 1]).sum(0)
        y /= np.linalg.norm(y)
        u = np.linalg.eigh(np.einsum("n,nij->ij", w, X) + 0.05 * (np.eye(3) - np.outer(y, y)))[1][:, 0]
        ups.append(u * np.sign(u @ y))
    every = np.arange(len(P))
    up = np.stack([np.interp(every, keys, np.array(ups)[:, k]) for k in range(3)], 1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    z = P[:, :3, 2] - (P[:, :3, 2] * up).sum(1)[:, None] * up
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    L = P.copy()
    L[:, :3, 1], L[:, :3, 2] = -up, z
    L[:, :3, 0] = np.cross(-up, z)
    return L, up


def height_scale(P, L, keys, chunk, scale, parts, half=25, camera=None):
    """How much to stretch LoopMap's distances so the camera stays at one height above the ground just ahead.
    Per frame, from running medians over ~2*half photos; 1 for the first quarter's typical height.
    camera: the camera's height in metres, if known; the answer is then metres per LoopMap unit."""
    h = []
    for k, c, s in zip(keys, chunk, scale):
        p = parts[c]
        j = np.searchsorted(p["frames"], k)
        d, K = p["depth"][j].astype(float) * s, p["K"][j]
        step = round(2 * K[0, 2] / d.shape[1])  # pixels between depth samples: 4, or 8 on KITTI
        v, u = np.mgrid[: d.shape[0], : d.shape[1]] * step + step // 2
        X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1) @ (L[k, :3, :3].T @ P[k, :3, :3]).T
        h.append(np.median(X[..., 1][(v > 0.78 * v.max()) & (abs(u - K[0, 2]) < 0.44 * K[0, 2])]))
    h = np.array(h)
    h = np.array([np.median(h[max(0, i - half) : i + half + 1]) for i in range(len(h))])
    pos = h > 0.2
    if not pos.any():
        return np.ones(len(P))
    h = np.where(pos, h, np.median(h[pos]))
    return np.interp(np.arange(len(P)), keys, (camera or np.median(h[: max(50, len(h) // 4)])) / h)


def plan(L):
    """Level poses to one path in the plane: x + iy and clockwise heading, in LoopMap's units."""
    rel = np.linalg.inv(L[:-1]) @ L[1:]
    turn = np.r_[0, np.cumsum(np.rad2deg(np.arctan2(rel[:, 0, 2], rel[:, 2, 2])))]
    step = (rel[:, 0, 3] + 1j * rel[:, 2, 3]) * np.exp(-1j * np.deg2rad(turn[:-1]))
    return np.r_[0, np.cumsum(step)], turn


def attach(path, turn, frames, xy, reach=15.0):
    """LoopMap's path, moved onto the filter's positions by a slowly changing shift, rotation and
    scale (Gaussian, `reach` m along the road). Smooth where the filter jitters."""
    s, arc = xy[:, 0] + 1j * xy[:, 1], np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    l, A, B = path[frames], [], []
    for a in arc:
        r = reach
        while True:
            w = np.exp(-0.5 * ((arc - a) / r) ** 2)
            w /= w.sum()
            lm, sm = (w * l).sum(), (w * s).sum()
            v = (w * abs(l - lm) ** 2).sum()
            m = (w * np.conj(l - lm) * (s - sm)).sum() / max(v, 1e-12)
            if (w * abs(s - sm) ** 2).sum() > 9 or r > 200:
                break
            r *= 1.5
        A.append(m)
        B.append(sm - m * lm)
    every = np.arange(len(path))
    it = lambda q: np.interp(every, frames, np.real(q)) + 1j * np.interp(every, frames, np.imag(q))
    # interpolate the moved points, not the offsets: those are huge far from the origin
    A = np.array(A)
    a = it(A)
    base = it(l)
    p = it(A * l + np.array(B)) + a * (path - base)
    return np.c_[p.real, p.imag], (turn - np.rad2deg(np.angle(a))) % 360, abs(a)


def densify(d, step, fine):
    """Interpolate 1/depth between samples `step` pixels apart, only inside cells on one surface."""
    q = 1 / d
    h, w = d.shape
    fv, fu = np.arange((h - 1) * fine) / fine, np.arange((w - 1) * fine) / fine
    a, b = fv.astype(int)[:, None], fu.astype(int)[None]
    r, c = (fv % 1)[:, None], (fu % 1)[None]
    corners = np.stack([q[a, b], q[a, b + 1], q[a + 1, b], q[a + 1, b + 1]])
    out = corners[0] * (1 - r) * (1 - c) + corners[1] * (1 - r) * c + corners[2] * r * (1 - c) + corners[3] * r * c
    ok = corners.max(0) / corners.min(0) < (1.35 if step == 8 else 1.17)
    v, u = np.broadcast_arrays(step // 2 + step * fv[:, None], step // 2 + step * fu[None])
    return 1 / out, v, u, ok


def tiles(projection, xy):
    """Corners in meters of the map tiles within 70 m of the route."""
    n = 2**ZOOM
    around = np.concatenate([xy + d for d in np.array([(0, 0), (70, 0), (-70, 0), (0, 70), (0, -70)])])
    ll = projection.unproject(around)
    tx = np.floor((ll[:, 1] + 180) / 360 * n).astype(int)
    ty = np.floor((1 - np.arcsinh(np.tan(np.deg2rad(ll[:, 0]))) / np.pi) / 2 * n).astype(int)
    out = []
    for a, b in sorted(set(zip(tx.tolist(), ty.tolist()))):
        c = [(np.rad2deg(np.arctan(np.sinh(np.pi * (1 - 2 * v / n)))), u / n * 360 - 180) for u, v in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1))]
        out.append([a, b, *projection.project(np.array(c)).ravel().round(2).tolist()])
    return out


def sky_mask(im):
    """Sky in a BGR photo, grey or blue: bright, plain areas that reach the top edge, their fringe,
    and pockets of the same color between branches."""
    a = im.astype(np.int16)
    bright, spread = a.max(2), a.max(2) - a.min(2)
    top = a[: len(a) // 8].reshape(-1, 3)
    level = np.percentile(top.max(1), 60)
    if level < 150 or np.mean((spread[: len(a) // 8] < 40) & (bright[: len(a) // 8] > 0.8 * level)) < 0.3:  # no sky at the top
        return np.zeros(bright.shape, bool)
    blue = (a[..., 0] >= a[..., 2] - 6) & (bright > 0.75 * level)
    plain = ((spread < 28) & (bright > 0.8 * level)) | (blue & (bright > 0.8 * level))
    n, lab = cv2.connectedComponents(plain.astype(np.uint8), connectivity=8)
    reach = np.zeros(n, bool)
    reach[np.unique(lab[:3])] = True
    reach[0] = False
    sky = cv2.dilate(reach[lab].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    around = cv2.blur(sky.astype(np.float32), (91, 91)) > 0.08
    return sky | (around & (spread < 40) & (bright > 0.62 * level))  # also twigs blurred into the sky


def build(name, site, lm, parts, P, L, xy, yaw, scale, image, projection, start=0, gt=None, camera=CAMERA, step=8, fine=4, extra=None, voxel=None):
    """Point cloud and track. xy, yaw, scale: per frame, from attach(). image(frame) -> BGR file path."""
    seen, points, colors, counts, track = np.zeros(0, np.int64), [], [], [], []
    clean = bool(extra and extra.get("video"))  # ordinary video: no haze from the sky, no passing cars
    length = np.linalg.norm(np.diff(xy[start:], axis=0), axis=1).sum()
    voxel = voxel or (0.13 if clean and length > 500 else VOXEL)
    votes, light, spacing = [], [], length / max(1, (np.asarray(lm["keyframes"]) >= start).sum())
    folder = site / "frames" / name
    folder.mkdir(parents=True, exist_ok=True)
    (site / "scene").mkdir(exist_ok=True)
    low = np.r_[xy[start:, 0].min() - 60, 0, -xy[start:, 1].max() - 60]
    fresh = []

    def settle():  # keep the first point in every cell; many photos at once, because sorting all cells per photo is slow
        nonlocal seen
        if not fresh:
            return
        keys = np.concatenate([f[0] for f in fresh])
        _, i = np.unique(keys, return_index=True)
        new = np.zeros(len(keys), bool)
        new[i] = True
        new &= ~np.isin(keys, seen)
        seen = np.concatenate([seen, keys[new]])
        for (_, p, col), n in zip(fresh, np.split(new, np.cumsum([len(f[0]) for f in fresh])[:-1])):
            points.append(p[n])
            colors.append(col[n])
            counts.append(int(n.sum()))
        fresh.clear()

    for k, c, s in zip(lm["keyframes"], lm["chunk"], lm["scale"]):
        if k < start:
            continue
        part = parts[c]
        j = np.searchsorted(part["frames"], k)
        d, v, u, ok = densify(part["depth"][j] * s * scale[k], step, fine)
        K = part["K"][j]
        X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
        X = X @ (L[k, :3, :3].T @ P[k, :3, :3]).T  # remove the tilt of the camera
        im = cv2.imread(str(image(k)))
        H, W = step * part["depth"].shape[1], step * part["depth"].shape[2]
        big = lambda a, n, N: ((a + 0.5) * N / n - 0.5).astype(np.float32)
        rgb = cv2.remap(im[..., ::-1], big(u, W, im.shape[1]), big(v, H, im.shape[0]), cv2.INTER_LINEAR)
        r, g, b = rgb.astype(int).transpose(2, 0, 1)
        up = camera - X[..., 1]
        sky = (up > 2) & (((b > r + 12) & (b > 120)) | (rgb.min(-1) > 225))
        if clean:
            sky |= (up > 1) & (cv2.remap(sky_mask(im).astype(np.uint8), big(u, W, im.shape[1]), big(v, H, im.shape[0]), cv2.INTER_NEAREST) > 0)
        ok = ok & ~sky & (d < FAR) & (d > 1) & (up > -0.6) & (up < 14)
        a = np.deg2rad(yaw[k])
        e = xy[k, 0] + X[..., 2] * np.sin(a) + X[..., 0] * np.cos(a)
        n = xy[k, 1] + X[..., 2] * np.cos(a) - X[..., 0] * np.sin(a)
        p, col = np.stack([e, up, -n], -1)[ok], rgb[ok]
        if clean:  # which 30 cm cells this photo saw something in
            near = np.floor((p - low) / 0.3).astype(np.int64) + 2**10
            q, i = np.unique((near[:, 0] << 42) | (near[:, 1] << 21) | near[:, 2], return_inverse=True)
            votes.append(q)
            light.append(np.bincount(i, col.max(1)) / np.bincount(i))
        cell = np.floor((p - low) / voxel).astype(np.int64) + 2**10
        key, first = np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2], return_index=True)
        fresh.append((key, p[first], col[first]))
        if len(fresh) == 60:
            settle()
        track.append([int(k), *xy[k], yaw[k], *([] if gt is None else gt[k, :2])])
        f = folder / f"{k}.jpg"
        if not f.exists():
            cv2.imwrite(str(f), cv2.resize(im, (620, round(620 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 75])
    settle()
    pts, rgb = np.concatenate(points), np.concatenate(colors)
    if clean:  # keep what several photos agree on
        cells, back, seen_by = np.unique(np.concatenate(votes), return_inverse=True, return_counts=True)
        usual = np.bincount(back, np.concatenate(light)) / seen_by
        need = 4 if spacing < 1 else 2  # photos are closer together on a walk
        near = np.floor((pts - low) / 0.3).astype(np.int64) + 2**10
        at = np.searchsorted(cells, (near[:, 0] << 42) | (near[:, 1] << 21) | near[:, 2])
        # near the ground, also drop what is far from the usual brightness there: tires and undersides of passing cars
        keep = (seen_by[at] >= need) & ((pts[:, 1] > 0.6) | (abs(rgb.max(1) - usual[at]) < 45))
        counts = [int(q.sum()) for q in np.split(keep, np.cumsum(counts)[:-1])]
        pts, rgb = pts[keep], rgb[keep]
    offset = np.array([pts[:, 0].min(), -1, pts[:, 2].min()])
    unit = 0.02 * max(1, int(np.ceil((pts - offset).max() / (65535 * 0.02))))  # 2 cm, coarser for long routes
    pts = np.round((pts - offset) / unit)
    assert pts.min() >= 0 and pts.max() < 65536
    (site / "scene" / f"{name}.bin").write_bytes(pts.astype("<u2").tobytes() + rgb.round().astype("u1").tobytes())
    meta = dict(source="loopmap", spacing=round(float(spacing), 2), size=round(voxel * 1.7, 3) if clean else 0.22, unit=unit, zoom=ZOOM, offset=offset.round(3).tolist(), length=int(length), cum=np.cumsum(counts).tolist(),
                track=np.round(track, 2).tolist(), tiles=tiles(projection, xy[start:]), **(extra or {}))
    (site / "scene" / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")))
    return len(pts), length
