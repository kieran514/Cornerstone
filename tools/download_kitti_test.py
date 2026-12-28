"""Download only the KITTI Test2 drives (35 GB of zips), keeping image_02 and oxts."""
import shutil, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import urllib3

ROOT = Path(__file__).parent.parent
OUT = ROOT / "datasets/kitti"
URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
TILES = "https://cvg-data.inf.ethz.ch/OrienterNet_CVPR2023/tiles/kitti.pkl"


def fetch(url, path):
    for attempt in range(100):
        try:
            total = int(requests.head(url, timeout=60).headers["content-length"])
            have = path.stat().st_size if path.exists() else 0
            if have < total:
                r = requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=60)
                r.raise_for_status()
                with open(path, "ab" if r.status_code == 206 else "wb") as f:
                    shutil.copyfileobj(r.raw, f, 1 << 22)
            if path.stat().st_size == total:
                return
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as e:
            print("retry", path.name, repr(e)[:150], flush=True)
        time.sleep(5)
    raise RuntimeError(f"could not download {url}")


def get(url, keep):
    path = OUT / url.rsplit("/", 1)[1]
    done = OUT / f".{path.name}.done"
    if done.exists():
        return
    fetch(url, path)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if keep(n)]
        z.extractall(OUT, names)  # also verifies the CRC of each file
    path.unlink()
    done.touch()
    print("ready", path.name, len(names), "files", flush=True)


OUT.mkdir(parents=True, exist_ok=True)
for f in (ROOT / "maploc/data/kitti").glob("*_files.txt"):
    shutil.copy(f, OUT)
lines = (OUT / "test2_files.txt").read_text().split("\n")
drives = sorted({l.split()[0].split("/")[1] for l in lines if l})
dates = sorted({d[:10] for d in drives})
jobs = [(f"{URL}/{d}_calib.zip", lambda n: True) for d in dates]
jobs += [(f"{URL}/{d[:-5]}/{d}.zip", lambda n: "/image_02/" in n or "/oxts/" in n) for d in drives]
with ThreadPoolExecutor(3) as ex:
    list(ex.map(lambda j: get(*j), jobs))
fetch(TILES, OUT / "tiles.pkl")
print("ALL DONE")
