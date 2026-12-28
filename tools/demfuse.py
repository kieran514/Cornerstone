"""Height: LoopMap's height changes joined with DEM heights by robust weighted least squares (Cauchy IRLS)."""
import numpy as np


def fuse(dz, ds, h, drift=0.1, sd=2.4, corr=30.0, robust=3.0, iters=8):
    """min sum((z[i+1]-z[i]-dz)^2/(drift^2 ds)) + sum(rho((z-h-b)/sd_eff)), z[0] = 0.
    robust: Cauchy cutoff in units of sd, warm-started from LoopMap's smooth relative heights so contiguous
    bridge drops in bare-earth DTM or tree/roof spikes in DSM are rejected instead of pulling the road down.
    Set robust=None for exact L2."""
    n = len(h)
    from scipy.sparse import coo_matrix, vstack
    from scipy.sparse.linalg import spsolve
    wm = 1 / (drift * np.sqrt(np.maximum(ds, 0.01)))
    step = np.r_[ds, ds[-1]]
    wd0 = np.sqrt(np.clip(step / corr, 1e-3, 1)) / sd
    i = np.arange(n - 1)
    A = coo_matrix((np.r_[wm, -wm], (np.r_[i, i], np.r_[i + 1, i])), (n - 1, n + 1))
    j = np.arange(n)
    C = coo_matrix(([1e3], ([0], [0])), (1, n + 1))
    # Initialize robust weights against LoopMap's smooth local height (detrended by a wide running median)
    # so a sudden 10 m bridge drop in DTM is downweighted from iteration 0 instead of pulling the L2 init down.
    z_init = np.r_[0.0, np.cumsum(dz)]
    diff0 = h - z_init
    win = min(n, max(21, int(round(300.0 / max(float(np.median(ds)), 0.1))) | 1))
    from scipy.ndimage import median_filter
    b_loc = median_filter(diff0, size=win, mode="nearest")
    if robust is None:
        rob = np.ones(n, dtype=float)
    else:
        r0 = np.abs(diff0 - b_loc) / max(sd, 1e-6)
        rob = 1.0 / (1.0 + (r0 / robust) ** 2) ** 2
    z = np.zeros(n + 1, dtype=float)
    for k in range(iters if robust is not None else 1):
        wd = wd0 * np.sqrt(rob)
        B = coo_matrix((np.r_[wd, -wd], (np.r_[j, j], np.r_[j, np.full(n, n)])), (n, n + 1))
        M = vstack([A, B, C]).tocsr()
        y = np.r_[wm * dz, wd * h, 0]
        z = spsolve((M.T @ M).tocsc(), M.T @ y)
        if robust is None:
            break
        res = np.abs(z[:n] - h - z[n]) / max(sd, 1e-6)
        new_rob = 1.0 / (1.0 + (res / robust) ** 2) ** 2
        if k > 0 and np.max(np.abs(new_rob - rob)) < 1e-3:
            break
        rob = new_rob
    return z[:n]
