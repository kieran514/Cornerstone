"""local_ba.py's search on the GPU: every photo pair at once.
The same method as OpenCV's calcOpticalFlowPyrLK (pyramid, Scharr gradients, stopping rule, corner test),
as a CUDA program that PyTorch compiles, with the same forward and backward check."""
import numpy as np, torch
import torch.nn.functional as F

PAD = 24  # border around every photo, mirrored, so windows may reach over the edge


KERNEL = r"""
// One point per block of 32 threads; the template window sits in shared memory.
template <class V> __device__ __forceinline__ float at(const V* s, int w, int x, int y, float u, float v) {
  const V* p = s + (long long)y * w + x;
  float p0 = p[0], p1 = p[w], a = p0 + u * (p[1] - p0), b = p1 + u * (p[w + 1] - p1);
  return a + v * (b - a);
}
__device__ __forceinline__ int hold(int x, int hi) { return x < 0 ? 0 : (x > hi ? hi : x); }
__device__ __forceinline__ float total(float* red, float x, int t) {
  red[t] = x; __syncthreads();
  float s = 0; for (int k = 0; k < 32; k++) s += red[k];
  __syncthreads(); return s;
}
extern "C" __global__ void follow(const unsigned char* pyr, const short* grad, const long long* off, const int* size, const int* pi, const int* pj,
                                  const float* pa, const float* start, float* out, float* alike, int n_photos, int r, int levels, int H, int W, int pad) {
  __shared__ float T[961], X[961], Y[961], red[32];
  int p = blockIdx.x, t = threadIdx.x, side = 2 * r + 1, N = side * side;
  float bx = start[2 * p], by = start[2 * p + 1], ncc = -1; int ok = 1;
  for (int l = levels; l >= 0; l--) {
    float f = 1.f / (1 << l), h0 = H * f, w0 = W * f;
    int h = size[2 * l], w = size[2 * l + 1]; long long one = (long long)h * w;
    float ax = pa[2 * p] * f + pad - r, ay = pa[2 * p + 1] * f + pad - r;
    int x0 = floorf(ax), y0 = floorf(ay); float u = ax - x0, v = ay - y0;
    x0 = hold(x0, w - side - 1); y0 = hold(y0, h - side - 1);
    const unsigned char *I = pyr + off[l] + pi[p] * one, *J = pyr + off[l] + pj[p] * one;
    const short *GX = grad + 2 * off[l] + pi[p] * one, *GY = grad + 2 * off[l] + (n_photos + pi[p]) * one;
    float xx = 0, yy = 0, xy = 0;
    for (int k = t; k < N; k += 32) {
      int x = x0 + k % side, y = y0 + k / side;
      T[k] = at(I, w, x, y, u, v); float a = X[k] = at(GX, w, x, y, u, v) / 32, b = Y[k] = at(GY, w, x, y, u, v) / 32;
      xx += a * a; yy += b * b; xy += a * b;
    }
    xx = total(red, xx, t); yy = total(red, yy, t); xy = total(red, xy, t);
    float det = xx * yy - xy * xy, low = (xx + yy - sqrtf((xx - yy) * (xx - yy) + 4 * xy * xy)) / (2 * N);
    if (low < 1e-4f * 1024 || det < 1e-6f) { if (!l) ok = 0; continue; }  // OpenCV's threshold in its own units
    float qx = bx * f, qy = by * f, lx = 0, ly = 0;
    for (int step = 0; step < 30; step++) {
      if (qx < -r || qy < -r || qx > w0 + r || qy > h0 + r) { if (!l) ok = 0; break; }
      float cx = qx + pad - r, cy = qy + pad - r; int x1 = floorf(cx), y1 = floorf(cy); float a = cx - x1, b = cy - y1, su = 0, sv = 0;
      x1 = hold(x1, w - side - 1); y1 = hold(y1, h - side - 1);
      for (int k = t; k < N; k += 32) {
        float d = at(J, w, x1 + k % side, y1 + k / side, a, b) - T[k];
        su += d * X[k]; sv += d * Y[k];
      }
      su = total(red, su, t); sv = total(red, sv, t);
      float mx = (xy * sv - yy * su) / det, my = (xy * su - xx * sv) / det;
      qx += mx; qy += my;
      if (mx * mx + my * my <= 1e-4f) break;
      if (step && fabsf(mx + lx) < 0.01f && fabsf(my + ly) < 0.01f) { qx -= mx / 2; qy -= my / 2; break; }
      lx = mx; ly = my;
    }
    bx = qx / f; by = qy / f;
    if (!l && ok) {  // how alike the two windows look (correlation, -1 to 1)
      float cx = qx + pad - r, cy = qy + pad - r; int x1 = floorf(cx), y1 = floorf(cy); float a = cx - x1, b = cy - y1, s = 0, j = 0, ss = 0, jj = 0, sj = 0;
      x1 = hold(x1, w - side - 1); y1 = hold(y1, h - side - 1);
      float mid = T[N / 2];
      for (int k = t; k < N; k += 32) {
        float q = at(J, w, x1 + k % side, y1 + k / side, a, b) - mid, e = T[k] - mid;
        s += e; j += q; ss += e * e; jj += q * q; sj += e * q;
      }
      s = total(red, s, t); j = total(red, j, t); ss = total(red, ss, t); jj = total(red, jj, t); sj = total(red, sj, t);
      ncc = (sj - s * j / N) / sqrtf(fmaxf((ss - s * s / N) * (jj - j * j / N), 1e-6f));
    }
    __syncthreads();
  }
  if (!t) { out[2 * p] = bx; out[2 * p + 1] = by; alike[p] = ok ? ncc : -2; }
}
"""


class Searcher:
    def __init__(self, gray, depth, levels=3):
        self.dev = "cuda"
        self.H, self.W = gray[0].shape
        x = torch.tensor(np.stack(gray), device=self.dev)[:, None]  # whole numbers save memory: 5 bytes per pixel
        g = torch.tensor([1, 4, 6, 4, 1.0], device=self.dev) / 16
        s, d = torch.tensor([3, 10, 3.0], device=self.dev), torch.tensor([-1, 0, 1.0], device=self.dev)
        conv = lambda x, row, col: F.conv2d(F.conv2d(x, row[None, None, None]), col[None, None, :, None])
        edge = lambda q: F.pad(q, (PAD,) * 4, mode="reflect")
        photos, grads, off, size, at = [], [], [], [], 0
        for l in range(levels + 1):
            if l:  # OpenCV rounds each level to whole grey values
                x = torch.cat([conv(F.pad(p[None].float(), (2, 2, 2, 2), mode="reflect"), g, g)[..., ::2, ::2].add_(0.5).floor_().byte() for p in x])
            slope = [torch.cat([edge(conv(F.pad(p[None].float(), (1, 1, 1, 1), mode="reflect"), *c)).short() for p in x]) for c in ((d, s), (s, d))]
            q = torch.cat([edge(p[None].float()).byte() for p in x])
            photos.append(q.reshape(-1)); grads += [k.reshape(-1) for k in slope]
            off.append(at); at += q.numel(); size += q.shape[2:]
        self.pyr, self.grad, self.off, self.n = torch.cat(photos), torch.cat(grads), torch.tensor(off, device=self.dev), len(gray)
        self.size = torch.tensor(size, device=self.dev, dtype=torch.int32)
        self.kernel = torch.cuda._compile_kernel(KERNEL, "follow")
        self.depth = torch.tensor(np.stack(depth), device=self.dev, dtype=torch.float32)

    def track(self, i, a, j, b, window, levels):
        """Follow points a of photos i into photos j, starting at b. Also how alike the windows are; -2: lost."""
        assert window % 2 and window <= 31 and window // 2 < PAD
        n, out = len(a), torch.empty_like(b)
        if not n:
            return out, torch.zeros(0, device=self.dev)
        alike = torch.empty(n, device=self.dev)
        args = [self.pyr, self.grad, self.off, self.size, i.int(), j.int(), a.contiguous(), b.contiguous(), out, alike, self.n, window // 2, levels, self.H, self.W, PAD]
        self.kernel(grid=(n, 1, 1), block=(32, 1, 1), args=args)
        torch.cuda.synchronize()  # the inputs must outlive the kernel
        return out, alike

    def lookup(self, j, p):
        """Depth of photos j at p."""
        n, h, w = self.depth.shape
        x, y = ((p[:, 0] + 0.5) * w / self.W - 0.5).clamp(0, w - 1), ((p[:, 1] + 0.5) * h / self.H - 0.5).clamp(0, h - 1)
        x0, y0 = x.floor().long().clamp(max=w - 2), y.floor().long().clamp(max=h - 2)
        k, d = j * h * w + y0 * w + x0, self.depth.reshape(-1)
        return torch.lerp(torch.lerp(d[k], d[k + 1], x - x0), torch.lerp(d[k + w], d[k + w + 1], x - x0), y - y0)

    @torch.no_grad()
    def search(self, pairs, corners, world, w2c, K, reach, window, levels, back_from="offset", ncc=-1.5, radial=0.0):
        """Same result as local_ba.py's search for every pair: {(i, j): (indices, places, predictions)}."""
        t = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), device=self.dev, dtype=d)
        first = np.r_[0, np.cumsum([len(c) for c in corners])]
        C, X = t(np.concatenate(corners)), t(np.concatenate(world), torch.float64)
        T, K, found = t(w2c, torch.float64), t(K, torch.float64), {}
        P, I, J = t(np.arange(len(pairs)), torch.long), t([p[0] for p in pairs], torch.long), t([p[1] for p in pairs], torch.long)
        n = t(np.diff(first), torch.long)[I]
        pair = torch.repeat_interleave(P, n)
        start = t(first, torch.long)[I]
        c = torch.arange(len(pair), device=self.dev) - torch.repeat_interleave(n.cumsum(0) - n, n) + start[pair]
        j = J[pair]
        z = torch.einsum("nij,nj->ni", T[j, :3, :3], X[c]) + T[j, :3, 3]
        q = z[:, :2] / z[:, 2:].clamp(min=1e-6)
        g = (q * (1 + radial * (q**2).sum(1, keepdim=True)) * K[[0, 1], [0, 1]] + K[:2, 2] - 0.5).float()
        size = t([self.W - 8, self.H - 8])
        ok = (z[:, 2] > 0) & (g > 8).all(1) & (g < size).all(1)
        pair, c, j, g, z = pair[ok], c[ok], j[ok], g[ok], z[ok, 2]
        ok = (self.lookup(j, g).clamp(min=1e-6) / z).log().abs() < 0.25  # not hidden
        pair, c, j, g = pair[ok], c[ok], j[ok], g[ok]
        i, a = I[pair], C[c]
        b, good = self.track(i, a, j, g, window, levels)
        k = torch.nonzero((good > ncc) & ((b - g).norm(dim=1) < reach))[:, 0]
        back, fine = self.track(j[k], b[k], i[k], a[k] + (b[k] - g[k] if back_from == "offset" else 0), window, levels)
        k = k[(fine > -2) & ((back - a[k]).norm(dim=1) < 0.7)]
        b = b[k]
        self.flat = dict(corner=c[k], photo=j[k], place=b, first=first, corners=C, T=T, K=K, radial=radial)  # for triangulate()
        cut = np.searchsorted(pair[k].cpu().numpy(), np.arange(len(pairs) + 1))
        idx, b, g = (c[k] - start[pair[k]]).cpu().numpy(), b.cpu().numpy(), g[k].cpu().numpy()
        for q, p in enumerate(pairs):
            m = slice(cut[q], cut[q + 1]); found[p] = (idx[m], b[m], g[m])
        return found

    @torch.no_grad()
    def triangulate(self):
        """3D points from the last search, cameras fixed; the same tests as local_ba.py. Returns points, photo, corner place."""
        f = self.flat; T, C = f["T"], f["corners"]
        own = torch.repeat_interleave(torch.arange(len(T), device=self.dev), torch.as_tensor(np.diff(f["first"]), device=self.dev))
        n, c = len(C), torch.cat([torch.arange(len(C), device=self.dev), f["corner"]])
        j, uv = torch.cat([own, f["photo"]]), torch.cat([C, f["place"]]).double() + 0.5
        P, size, mid = f["K"] @ T[:, :3], f["K"][[0, 1], [0, 1]], f["K"][:2, 2]
        bent = x = (uv - mid) / size
        for _ in range(12 if f["radial"] else 0):  # places in the photos without lens distortion
            x = bent / (1 + f["radial"] * (x**2).sum(1, keepdim=True))
        uv = x * size + mid
        rows = uv[:, :, None] * P[j, 2][:, None] - P[j, :2]
        rows = rows / rows[..., :3].norm(dim=2, keepdim=True)
        M = torch.zeros(n, 4, 4, dtype=torch.float64, device=self.dev).index_add_(0, c, rows.transpose(1, 2) @ rows)
        seen = torch.zeros(n, device=self.dev, dtype=torch.float64).index_add_(0, c, torch.ones(len(c), device=self.dev, dtype=torch.float64))
        k = torch.nonzero(seen >= 3)[:, 0]
        X = torch.full((n, 3), float("nan"), dtype=torch.float64, device=self.dev)
        v = torch.as_tensor(np.linalg.eigh(M[k].cpu().numpy())[1][:, :, 0], device=self.dev)  # the GPU version needs 25 GiB
        X[k] = v[:, :3] / torch.where(v[:, 3:].abs() < 1e-12, 1e-12, v[:, 3:])
        q = torch.einsum("nij,nj->ni", P[j, :, :3], X[c]) + P[j, :, 3]
        err = torch.zeros(n, dtype=torch.float64, device=self.dev).index_add_(0, c, (q[:, :2] / q[:, 2:] - uv).norm(dim=1)) / seen
        behind = torch.zeros(n, dtype=torch.float64, device=self.dev).index_add_(0, c, (~(q[:, 2] > 0)).double())
        centre = -torch.einsum("nji,nj->ni", T[:, :3, :3], T[:, :3, 3])
        ray = F.normalize(X[c] - centre[j], dim=1)
        angle = torch.rad2deg((ray * ray[c]).sum(1).clamp(-1, 1).arccos())  # the first n rows are each corner's own view
        wide = torch.zeros(n, dtype=torch.float64, device=self.dev).scatter_reduce_(0, c, angle.nan_to_num(0), "amax")
        ok = (seen >= 3) & (behind == 0) & (err < 1.5) & (wide > 1.5)
        return X[ok].cpu().numpy(), own[ok].cpu().numpy(), C[ok].cpu().numpy()


class LongSearcher:
    """Searcher for more photos than fit on the GPU: a stretch at a time, with the photos its pairs reach on either side. Same results."""
    def __init__(self, gray, depth, stretch=400):
        self.gray, self.depth, self.stretch, self.points = gray, np.stack(depth), stretch, []

    def search(self, pairs, corners, world, w2c, K, *how):
        found, self.points, n = {}, [], len(self.gray)
        depth = self.depth.cpu().numpy() if torch.is_tensor(self.depth) else self.depth
        for a in range(0, n, self.stretch):
            b = min(a + self.stretch, n); mine = [p for p in pairs if a <= p[0] < b]
            lo, hi = min(min(p) for p in mine), max(max(p) for p in mine) + 1
            s = Searcher(self.gray[lo:hi], depth[lo:hi])
            f = s.search([(i - lo, j - lo) for i, j in mine], corners[lo:hi], world[lo:hi], w2c[lo:hi], K, *how)
            found.update({(i + lo, j + lo): v for (i, j), v in f.items()})
            if self.keep_points:
                x, own, place = s.triangulate(); own = own + lo; m = (own >= a) & (own < b); self.points.append((x[m], own[m], place[m]))
            del s; torch.cuda.empty_cache()
        return found

    keep_points = False

    def triangulate(self):
        return tuple(np.concatenate(q) for q in zip(*self.points))
