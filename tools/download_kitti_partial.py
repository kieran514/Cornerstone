"""Fetch only image_02 and oxts of KITTI raw drives, with HTTP ranges into a sparse zip.

python tools/download_kitti_partial.py 2011_09_30_drive_0018 ...
"""
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, "tools")
from survey_kitti import BASE, Remote

OUT = Path(__file__).parent.parent / "datasets/kitti"
CHUNK = 16 << 20


def piece(args):
    url, path, a, b = args
    for attempt in range(30):
        try:
            with urlopen(Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60) as r:
                assert r.status == 206
                data = r.read()
            assert len(data) == b - a
            with open(path, "r+b") as f:
                f.seek(a)
                f.write(data)
            return b - a
        except (OSError, AssertionError) as e:
            print("retry", path.name, repr(e)[:100], flush=True)
            time.sleep(3)
    raise RuntimeError(url)


for name in sys.argv[1:]:
    url, path = f"{BASE}/{name}/{name}_sync.zip", OUT / f"{name}_partial.zip"
    f = Remote(url)
    z = zipfile.ZipFile(f)
    info = sorted(z.infolist(), key=lambda i: i.header_offset)
    ends = [i.header_offset for i in info[1:]] + [z.start_dir]
    keep = [i.filename for i in info if "/image_02/" in i.filename or "/oxts/" in i.filename]
    spans = []
    for i, end in zip(info, ends):
        if i.filename in set(keep) if len(keep) < 50 else ("/image_02/" in i.filename or "/oxts/" in i.filename):
            if spans and spans[-1][1] == i.header_offset:
                spans[-1][1] = end
            else:
                spans.append([i.header_offset, end])
    spans.append([z.start_dir, f.size])
    with open(path, "wb") as g:
        g.truncate(f.size)  # sparse: the rest takes no space
    jobs = [(url, path, a, min(a + CHUNK, e)) for s, e in spans for a in range(s, e, CHUNK)]
    total, done, start = sum(b - a for *_, a, b in jobs), 0, time.time()
    with ThreadPoolExecutor(4) as pool:
        for k, n in enumerate(pool.map(piece, jobs)):
            done += n
            if k % 20 == 0:
                print(f"{name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB, {done / 1e6 / (time.time() - start):.0f} MB/s", flush=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(OUT, keep)  # verifies the CRC of each file
    path.unlink()
    print("ready", name, len(keep), "files", flush=True)
print("ALL DONE")
