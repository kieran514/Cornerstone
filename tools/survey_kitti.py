"""Size, length and map coverage of KITTI raw drives, from the index of the remote zips and
a few of their GPS records. Images are not downloaded and nothing is saved.
"""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

sys.path[:0] = ["tools", "."]
import numpy as np
from scipy.spatial import cKDTree

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
NAMES = sys.argv[1:]


class Remote:
    """Seekable file over HTTP ranges, with 1 MB of read-ahead."""

    def __init__(self, url):
        self.url, self.pos, self.buf, self.at, self.total = url, 0, b"", 0, 0
        with urlopen(Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    seekable = readable = lambda self: True
    tell = lambda self: self.pos

    def seek(self, n, whence=0):
        self.pos = n + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.at <= self.pos and self.pos + n <= self.at + len(self.buf)):
            end = min(self.size, self.pos + max(n, 4096)) - 1
            with urlopen(Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"}), timeout=60) as r:
                assert r.status == 206
                self.buf, self.at = r.read(), self.pos
                self.total += len(self.buf)
        a = self.pos - self.at
        self.pos += n
        return self.buf[a : a + n]


def survey(name):
    f = Remote(f"{BASE}/{name}/{name}_sync.zip")
    z = zipfile.ZipFile(f)
    info = z.infolist()
    size = lambda s: sum(i.compress_size for i in info if s in i.filename) / 1e9
    ox = sorted(i.filename for i in info if "/oxts/data/" in i.filename and i.filename.endswith(".txt"))
    gps = np.array([np.array(z.read(x).split()[:2], float) for x in ox[:: max(len(ox) // 60, 1)]])
    return name, f.size / 1e9, size("/image_02/"), size("/oxts/"), len(ox), gps, f.total / 1e6


if __name__ == "__main__":
    from selfteach import load_data

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(survey, NAMES))
    data, _, XY, _, drives, _ = load_data()
    box, tiles = data.tile_manager.bbox, data.tile_manager
    for name, zipped, cam, ox, n, gps, used in rows:
        p = tiles.projection.project(gps)
        inside = np.mean(((p > box.min_ + 200) & (p < box.max_ - 200)).all(1))
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        near = {}
        for d in np.unique(drives):
            q = np.mean(cKDTree(XY[drives == d]).query(p)[0] < 50)
            if q > 0:
                near[d[-9:-5]] = f"{100 * q:.0f}%"
        print(f"{name}: zip {zipped:.1f} GB, left colour camera {cam:.1f} + gps {ox:.2f} GB, {n} frames, >= {length:.0f} m, on map {100 * inside:.0f}%, within 50 m of used drives {near} (read {used:.1f} MB)")
