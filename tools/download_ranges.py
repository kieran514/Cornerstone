"""Resumable download over several connections, checked against the server's size.
download_ranges.py URL OUT [CONNECTIONS]"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

url, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
STEP = 32 << 20
size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
if os.path.exists(out) and os.path.getsize(out) == size:
    sys.exit(print("have", out))
part, done = out + ".part", out + ".done"
have = set(map(int, open(done).read().split())) if os.path.exists(done) else set()
fd = os.open(part, os.O_RDWR | os.O_CREAT)
os.ftruncate(fd, size)

def get(a):
    b = min(a + STEP, size) - 1
    for t in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
            data = r.read()
            if r.status == 206 and len(data) == b - a + 1:
                os.pwrite(fd, data, a)
                return a
        except OSError:
            pass
        time.sleep(2 * t + 1)
    raise SystemExit(f"failed at {a}")

t0, got = time.time(), 0
with ThreadPoolExecutor(n) as ex, open(done, "a") as log:
    for k, a in enumerate(ex.map(get, [a for a in range(0, size, STEP) if a not in have])):
        print(a, file=log, flush=True)
        got += STEP
        if k % 10 == 0:
            print(f"{os.path.basename(out)} {(len(have) * STEP + got) / 1e9:.1f} of {size / 1e9:.1f} GB, {got / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
os.fsync(fd)
os.rename(part, out)
os.remove(done)
print("DONE", out, flush=True)
