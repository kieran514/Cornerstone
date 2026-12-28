"""The fewest drives that cover every fused street once per direction; a street already covered is not mapped again. fuse_cover.py -> fused/cover.json
{trip: [[first photo, last photo], ...]}; the other drives are left for testing."""
from fuse_common import *
NEAR, FACING, SHORT = 10.0, 45.0, 60.0  # metres, degrees; new pieces shorter than SHORT metres are not worth a drive


def cover(R, near=NEAR, short=SHORT, joinup=60.0):
    """R: {trip: (photo, xy, yaw)}. Greedy: the drive with most new road first."""
    from scipy.spatial import cKDTree
    done, out, left = None, {}, dict(R)

    def new(xy, yaw):
        if done is None: m = np.ones(len(xy), bool)
        else: m = np.array([not any(abs(wrap(done[1][j] - y)) < FACING for j in js) for js, y in zip(cKDTree(done[0]).query_ball_point(xy, near), yaw)])
        go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; e = np.diff(np.r_[0, m.astype(int), 0]); P = [[a, b - 1] for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))]; Q = []
        for a, b in P:
            if Q and go[a] - go[Q[-1][1]] < joinup: Q[-1][1] = b
            else: Q.append([a, b])
        return [(a, b) for a, b in Q if go[b] - go[a] >= short], sum(go[b] - go[a] for a, b in Q if go[b] - go[a] >= short)
    while left:
        best = max(left, key=lambda t: new(*left[t][1:])[1]); P, metres = new(*left[best][1:])
        if metres < short: break
        k, xy, yaw = left.pop(best); out[best] = [[int(k[a]), int(k[b])] for a, b in P]; use = np.concatenate([np.arange(a, b + 1) for a, b in P]); done = (xy[use], yaw[use]) if done is None else (np.r_[done[0], xy[use]], np.r_[done[1], yaw[use]]); yield best, out[best], metres
    return


if __name__ == "__main__":
    R = {}
    for f in sorted(F.glob("trip*.npz")): z = np.load(f); R[int(f.stem[4:])] = z["frame"], xy_of(z["ll"]), z["yaw"]
    C = {}; total = 0
    for t, P, m in cover(R): C[t] = P; total += m; print(f"trip {t}: {len(P)} piece(s), {m/1000:.2f} km of new road, photos {P}")
    print(f"{total/1000:.2f} km from {len(C)} drives; left for testing: {sorted(set(R) - set(C))}"); (F / "cover.json").write_text(json.dumps(C))
