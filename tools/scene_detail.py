"""150 m of drive 0018 for route_map/3d.html: every depth pixel of LoopMap, no interpolation,
photos placed by LoopMap's own path. The filter only places the whole stretch once."""
from scene3d import *
from scenelib import *

SITE = Path("route_map/scene")

z = np.load(OUT / "navpf_0018_loopmap_pose_1.npz")
r = np.load(CHUNKS / "detail_0018.npz")
frames, P, K, D = r["frames"], r["poses"], r["K"], r["depth"]
gt, projection = z["gt"], load(LONG["0018"])[0].tile_manager.projection


def filtered(k):
    n = np.searchsorted(z["frame"], k, "right") - 1
    t, turn = planar(z["poses"], z["frame"][n], k)[:2]
    return np.r_[advance([z["x"][n], z["y"][n], z["yaw"][n]], t * z["scale"][n]), z["yaw"][n] + turn]


ref = np.array([filtered(k) for k in frames])
# level: the path of the camera is flat, its x axis horizontal
C = P[:, :3, 3]
fwd = C[-1] - C[0]
right = P[:, :3, 0].mean(0)
up = np.cross(right, fwd)
up /= np.linalg.norm(up)
if up @ P[:, :3, 1].mean(0) > 0:
    up = -up
e2 = fwd - (fwd @ up) * up
e2 /= np.linalg.norm(e2)
B = np.stack([np.cross(e2, up), e2, up])  # right, forward, up
c = (C - C.mean(0)) @ B.T
g = ref[:, :2] - ref[:, :2].mean(0)
U, S, V = np.linalg.svd(g.T @ c[:, :2])
Q = U @ np.diag([1, np.linalg.det(U @ V)]) @ V
s = (g * (c[:, :2] @ Q.T)).sum() / (c[:, :2] ** 2).sum()
A = np.eye(3)
A[:2, :2] = Q
height = CAMERA
place = lambda X: s * (X - C.mean(0)) @ B.T @ A.T + np.r_[ref[:, :2].mean(0), height]
print("scale %.2f; largest gap to the filter %.2f m; camera height %.2f-%.2f" % (s, np.linalg.norm(place(C)[:, :2] - ref[:, :2], axis=1).max(), place(C)[:, 2].min(), place(C)[:, 2].max()))
src = Path("datasets/kitti/2011_09_30/2011_09_30_drive_0018_sync/image_02/data")
H, W = D.shape[1:]
v, u = np.mgrid[:H, :W]
ahead = np.zeros((H, W), bool)
ahead[-25:, W // 2 - 60 : W // 2 + 60] = True  # the road just in front of the car
z0 = [np.median(place((np.stack([(u - K[i, 0, 2]) / K[i, 0, 0], (v - K[i, 1, 2]) / K[i, 1, 1], u * 0 + 1], -1) * D[i][..., None])[ahead] @ P[i, :3, :3].T + C[i])[:, 2]) for i in range(len(frames))]
print("road at %.2f m before leveling (%.2f to %.2f)" % (np.median(z0), min(z0), max(z0)))
height = CAMERA - np.median(z0) + 0.05
pts, cols, counts, track, seen = [], [], [], [], np.zeros(0, np.int64)
low = ref[:, :2].min(0) - 60
for i, k in enumerate(frames):
    d = D[i]
    X = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * d, (v - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
    p = place(X.reshape(-1, 3) @ P[i, :3, :3].T + C[i]).reshape(H, W, 3)
    jump = np.zeros((H, W), bool)
    for ax in (0, 1):
        q = np.abs(np.diff(np.log(d), axis=ax)) > 0.04
        jump |= np.pad(q, [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)]) | np.pad(q, [(1, 0), (0, 0)] if ax == 0 else [(0, 0), (1, 0)])
    im = cv2.resize(cv2.imread(str(src / f"{k:010}.png"))[..., ::-1], (W, H), interpolation=cv2.INTER_AREA)
    a = im.astype(int)
    sky = (p[..., 2] > 2) & (((a[..., 2] > a[..., 0] + 12) & (a[..., 2] > 120)))
    ok = ~jump & ~sky & (d * s < 25) & (p[..., 2] > -0.6) & (p[..., 2] < 14)
    p, col = p[ok], im[ok]
    cell = np.floor((p - np.r_[low, -1]) / 0.05).astype(np.int64)
    key, first = np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2], return_index=True)
    new = ~np.isin(key, seen, assume_unique=True)
    seen = np.union1d(seen, key[new])
    pts.append(np.stack([p[:, 0], p[:, 2], -p[:, 1]], -1)[first[new]])
    cols.append(col[first[new]])
    counts.append(int(new.sum()))
    x, y = place(C[i][None])[0, :2]
    track.append([int(k), x, y, ref[i, 2], *gt[k, :2]])
    f = SITE.parent / "frames/0018" / f"{k}.jpg"
    if not f.exists():
        cv2.imwrite(str(f), cv2.resize(cv2.imread(str(src / f"{k:010}.png")), (620, 188), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 75])
q = np.concatenate(pts)
offset = np.array([q[:, 0].min(), -1, q[:, 2].min()])
(SITE / "0018detail.bin").write_bytes(np.round((q - offset) / 0.02).astype("<u2").tobytes() + np.concatenate(cols).tobytes())
meta = dict(source="loopmap", run=2, detail=True, frames="0018", zoom=ZOOM, offset=offset.round(3).tolist(), length=150, cum=np.cumsum(counts).tolist(), track=np.round(track, 2).tolist(), tiles=tiles(projection, gt[frames, :2]))
(SITE / "0018detail.json").write_text(json.dumps(meta, separators=(",", ":")))
print(len(q), "points")
