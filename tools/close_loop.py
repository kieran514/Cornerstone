"""Pull two passes of the same road together after LoopMap: align their 3D points (they may face opposite ways),
then spread the correction along the path. No true positions. close_loop.py IN.npz OUT.npz   CPU only
IN: names, w2c, K, depth. Units come from the camera's height above the road (HEIGHT meters)."""
import os, sys, time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

HEIGHT, NEAR, AROUND, REACH = float(os.environ.get("HEIGHT", 1.84)), 22.0, 10, 15.0
t0 = time.time()
z = np.load(sys.argv[1])
C, D, K = np.linalg.inv(z["w2c"]), z["depth"].astype(np.float32), z["K"].reshape(-1, 3, 3)[0]
N, h, w = D.shape
sx = w / (2 * K[0, 2])
v, u = np.mgrid[2:h - 2:5, 2:w - 2:5]
rays = np.stack([((u + .5) / sx - K[0, 2]) / K[0, 0], ((v + .5) / sx - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
X = rays[None] * D[:, v, u][..., None]
road = (X[..., 2] / np.abs(X[..., 1]).clip(1e-9) < 8) & (np.abs(X[..., 0]) < .35 * X[..., 2]) & (rays[None, ..., 1] > .22) & (rays[None, ..., 1] < .36)
unit = HEIGHT / np.median(X[..., 1][road])
C[:, :3, 3] *= unit; X = X * unit
# normals from neighboring pixels; drop depth edges and far points
nx = np.cross(np.gradient(X, axis=2), np.gradient(X, axis=1)); nx /= np.linalg.norm(nx, axis=-1, keepdims=True).clip(1e-9)
edge = np.maximum(np.abs(np.gradient(X[..., 2], axis=1)), np.abs(np.gradient(X[..., 2], axis=2))) / X[..., 2]
good = (X[..., 2] > 2) & (X[..., 2] < NEAR) & (edge < .15) & ((v < .9 * h)[None])
world = lambda i, p: p @ C[i, :3, :3].T + C[i, :3, 3]


def cloud(i):
    """Points and normals within 18 m of camera i, seen from any photo nearby, in its frame, one per 15 cm cube."""
    a = range(max(0, i - AROUND), min(N, i + AROUND + 1)); T = np.linalg.inv(C[i])
    p = np.concatenate([world(j, X[j][good[j]]) for j in a]) @ T[:3, :3].T + T[:3, 3]
    n = np.concatenate([nx[j][good[j]] @ C[j, :3, :3].T for j in a]) @ T[:3, :3].T
    k = np.linalg.norm(p, axis=1) < 18
    p, n = p[k], n[k]
    f = np.unique(np.floor(p / .15).astype(int), axis=0, return_index=True)[1]
    return p[f], n[f]


def icp(a, b, T):
    """Move b onto a, point to plane, starting from T; flat ground gets less say than walls and trees."""
    (pa, na), (pb, nb) = a, b
    tree = cKDTree(pa)
    for reach in (3, 3, 2, 2, 1.5, 1, 1, .7, .7, .5, .5, .5):
        q = pb @ T[:3, :3].T + T[:3, 3]
        d, i = tree.query(q, distance_upper_bound=reach, workers=2)
        k = np.isfinite(d); q, i = q[k], i[k]; n = na[i]
        r = ((pa[i] - q) * n).sum(1)
        g = 1 / (1 + (r / .15) ** 2) * np.where(np.abs(n[:, 1]) > .8, .2, 1)
        J = np.c_[np.cross(q, n), n]
        A = (J * g[:, None]).T @ J
        dx = np.linalg.solve(A + 1e-6 * np.eye(6) * np.trace(A), (J * g[:, None]).T @ r)
        M = np.eye(4); M[:3, :3] = Rot.from_rotvec(dx[:3]).as_matrix(); M[:3, 3] = dx[3:]
        T = M @ T
    d = tree.query(pb @ T[:3, :3].T + T[:3, 3], workers=2)[0]
    return T, np.mean(d < .4), A / k.sum()


begin, original = C[:, :3, 3].copy(), C.copy()
for again in range(3):
    pos = C[:, :3, 3]; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    pairs, last = [], -9
    for i in range(N):  # the closest place on a later pass, every third photo
        late = np.flatnonzero(arc > arc[i] + 40)
        if i - last < 3 or not len(late):
            continue
        j = late[np.argmin(np.linalg.norm(pos[late] - pos[i], axis=1))]
        if np.linalg.norm(pos[j] - pos[i]) < REACH:
            pairs.append((i, j)); last = i
    links = []
    for i, j in pairs:
        T0 = np.linalg.inv(C[i]) @ C[j]
        T, share, firm = icp(cloud(i), cloud(j), T0)
        moved = np.linalg.norm(T[:3, 3] - T0[:3, 3]); turned = np.degrees(Rot.from_matrix(T[:3, :3] @ T0[:3, :3].T).magnitude())
        ok = share > .2 and moved < 6 and turned < 10
        print(f"   photos {i} and {j}: moved {moved:.2f} m, turned {turned:.1f} deg, {100 * share:.0f}% of points meet, weakest direction {np.linalg.eigvalsh(firm[3:, 3:])[0]:.3f}{'' if ok else '  rejected'}")
        if ok:
            links.append((i, j, T, np.linalg.cholesky(firm + 1e-6 * np.eye(6)).T / .03))
    if not links:
        sys.exit("no two passes could be aligned")
    R0, step = Rot.from_matrix(C[:, :3, :3]), [np.linalg.inv(original[k]) @ original[k + 1] for k in range(N - 1)]
    E = [(k, k + 1, T, .004 + .004 * np.linalg.norm(T[:3, 3]), np.radians(.04)) for k, T in enumerate(step)] + [(i, j, T, 1, 1) for i, j, T, _ in links]
    White = np.array([l[3] for l in links])
    I, Jx = np.array([e[0] for e in E]), np.array([e[1] for e in E]); Tr = np.array([e[2] for e in E]); st, sr = np.array([e[3] for e in E]), np.array([e[4] for e in E])
    Rm = Rot.from_matrix(Tr[:, :3, :3])


    def unpack(x):
        x = np.r_[np.zeros(6), x].reshape(N, 6)
        return R0 * Rot.from_rotvec(x[:, :3]), pos + x[:, 3:]


    def residual(x):
        R, t = unpack(x)
        a = R[I].inv()
        q = np.c_[(a.apply(t[Jx] - t[I]) - Tr[:, :3, 3]) / st[:, None], (Rm.inv() * (a * R[Jx])).as_rotvec() / sr[:, None]]
        n = len(step)
        # a link's error as a small motion in the frame of its first camera, weighed by what the points can tell
        M = (a * R[Jx])[n:] * Rm[n:].inv()
        turn = M.as_rotvec()
        q[n:] = np.einsum("nij,nj->ni", White, np.c_[turn, a[n:].apply((t[Jx] - t[I])[n:]) - M.apply(Tr[n:, :3, 3])])
        e = np.linalg.norm(q[n:], axis=1, keepdims=True)
        q[n:] *= (np.sqrt(2 * (np.sqrt(1 + e**2) - 1)) / np.maximum(e, 1e-9))  # odd links count less
        return q.ravel()


    S = lil_matrix((6 * len(E), 6 * N), dtype=int)
    for e in range(len(E)):
        S[6 * e:6 * e + 6, 6 * I[e]:6 * I[e] + 6] = 1; S[6 * e:6 * e + 6, 6 * Jx[e]:6 * Jx[e] + 6] = 1
    s = least_squares(residual, np.zeros(6 * (N - 1)), jac_sparsity=S[:, 6:], x_scale="jac", method="trf", max_nfev=60)
    R, t = unpack(s.x)
    C[:, :3, :3], C[:, :3, 3] = R.as_matrix(), t
out = np.tile(np.eye(4), (N, 1, 1)); out[:, :3, :3], out[:, :3, 3] = R.as_matrix(), t / unit
np.savez(sys.argv[2], **{k: z[k] for k in z.files if k not in ("w2c", "depth")}, w2c=np.linalg.inv(out), depth=z["depth"])
print(f"{len(links)} of {len(pairs)} places aligned; path moved by up to {np.linalg.norm(t - begin, axis=1).max():.2f} m; {time.time() - t0:.0f} s")
