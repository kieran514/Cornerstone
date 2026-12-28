"""One 3D map of every dashcam drive that fits the street map: LoopMap's points and the routes from dashcam_all.py, all in one frame. Runs on the CPU.
Drives over the same road are lined up by fuse_solve.py. dashcam_3d.py [watch]   watch: add drives as they finish"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2"); ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np
D = Path(os.environ.get("CORNERSTONE_DASHCAM", Path(__file__).resolve().parent.parent.parent / "dashcam")); M, SITE = D / "maps", D / "3d"
from local_anchors import load_anchors
HOME = next(iter(load_anchors(D).values()), (0.0, 0.0))
CAMERA, FAR_VIEW, NEAR_VIEW = 1.10, 250_000, 14_000_000  # the height the distances were set with; points per drive for the whole map, and when riding along


def route(t, I):
    """The fused route on the filter's photos where there is one for this very route, else the drive's own."""
    from vps.drive_scene import on_photos
    from fuse_common import F, Drive, ll_of, xy_of
    z = dict(np.load(M / f"trip{t:02d}" / I["file"])); f = F / f"trip{t:02d}.npz"
    if I["file"] != name_of(I): q = np.load(f); d = Drive(t); keep = (z["frame"] >= d.pick[0]) & (z["frame"] <= d.pick[-1]); z["frame"] = z["frame"][keep]; xy, z["yaw"] = on_photos(d, xy_of(q["ll"]), q["yaw"], z["frame"]); z["ll"] = ll_of(xy)
    return z


def name_of(I):
    """What the 3D is built from: the route's file, and which fusion."""
    f = D / f"fused/trip{I['trip']:02d}.npz"; return f"{I['file']} fused {int(f.stat().st_mtime)}" if f.exists() and str(np.load(f)["source"]) == I["file"] else I["file"]


def one(t):
    import scenelib, schemas
    from maploc.utils.geo import Projection
    scenelib.ZOOM = 16; d = M / f"trip{t:02d}"; I = json.loads((d / "info.json").read_text()); z = route(t, I); lm = schemas.Motion.load(d / "work/motion.npz").model_dump(); P, keys = lm["poses"], lm["keyframes"]
    L, _ = scenelib.level(P, keys); parts = [schemas.Chunk.load(f).model_dump() for f in sorted((d / "work/chunks").glob("chunk_*.npz"))]; proj = Projection(*HOME)
    path, turn = scenelib.plan(L); xy, yaw, scale = scenelib.attach(path, turn, z["frame"], proj.project(z["ll"])); files = sorted((d / "work/photos").glob("*.jpg")); name = f"trip{t:02d}"
    n, length = scenelib.build(name, SITE, lm, parts, P, L, xy, yaw, scale, lambda k: files[k], proj, int(z["frame"][0]), camera=CAMERA, step=4, fine=4, voxel=0.07, extra=dict(video=True))
    b, j = SITE / f"scene/{name}.bin", SITE / f"scene/{name}.json"; m = json.loads(j.read_text()); raw = np.frombuffer(b.read_bytes(), np.uint8); p, c = raw[: n * 6].reshape(-1, 6), raw[n * 6 :].reshape(-1, 3)
    r = np.random.default_rng(0).random(n); keep = r < NEAR_VIEW / n; few = r < FAR_VIEW / n; cum = np.r_[0, np.cumsum(keep)]
    (SITE / f"scene/{name}_far.bin").write_bytes(p[few].tobytes() + c[few].tobytes()); b.write_bytes(p[keep].tobytes() + c[keep].tobytes())
    start = int(z["frame"][0]); scenelib.ZOOM = 18; m.update(near_tiles=scenelib.tiles(proj, xy[start:]), far=int(few.sum()), cum=cum[m["cum"]].tolist(), trip=t, start=I["start"], end=I["end"], miss=I["miss"], back=I["back"], file=name_of(I)); j.write_text(json.dumps(m, separators=(",", ":")))
    return t, int(keep.sum()), length


def index(good, infos):
    names = [f"trip{i['trip']:02d}" for i in good if (SITE / f"scene/trip{i['trip']:02d}_far.bin").exists() and '"size":0.119' in (SITE / f"scene/trip{i['trip']:02d}.json").read_text()]
    tmp = SITE / "scene/index.tmp"; tmp.write_text(json.dumps(dict(ready=names, poor=[i["trip"] for i in infos if not i.get("ok")]))); tmp.replace(SITE / "scene/index.json")


if __name__ == "__main__":
    (SITE / "scene").mkdir(parents=True, exist_ok=True); page = SITE / "index.html"
    if not page.is_symlink(): page.symlink_to(ROOT / "tools/drives3d.html")
    while True:
        infos = [json.loads(f.read_text()) for f in sorted(M.glob("trip*/info.json"))]; good = [i for i in infos if i.get("ok")]
        old = lambda i: (lambda f: not f.exists() or (lambda m: m.get("file") != name_of(i) or m["size"] != 0.119)(json.loads(f.read_text())))(SITE / f"scene/trip{i['trip']:02d}.json")
        todo = [i["trip"] for i in good if old(i)]; running = os.system("pgrep -f tools/dashcam_all.py >/dev/null") == 0
        if todo:
            with ProcessPoolExecutor(2) as ex:
                for t, n, l in ex.map(one, todo): print(time.strftime("%H:%M"), f"trip {t}: {n/1e6:.2f} million points, {l:.0f} m", flush=True); index(good, infos)
        index(good, infos)
        if "watch" not in sys.argv or (not todo and not running): break
        if not todo: time.sleep(20)
    print("3DDONE", flush=True)
