"""Put an ordinary video on the map: camera motion from LoopMap, position from OrienterNet and
OpenStreetMap, height from the free Copernicus DEM. No training, no GPS after the start.

python run_video.py --video drive.mp4 --lat 48.98 --lon 8.39
python run_video.py --video walk.mp4 --lat 48.98 --lon 8.39 --mode walk --gpx phone.gpx
python run_video.py --recording street-2026-01-02-10-00-00 --mode walk   (from the iPhone app)
python run_video.py --view out/drive          (look at a finished result again)

Writes out/<name>/3d.html, index.html (2D map) and track.csv. Downloads the OSM data and the
DEM tile around the route by itself, which tells those servers roughly where the video is.
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
HOME = Path(os.environ.get("LOOPMAP_HOME", ROOT.parent / "loopmap"))
CKPT = Path(os.environ.get("LOOPMAP_CKPT", ROOT.parent / "model.safetensors"))
FPS, STRIDE = 10, 4  # as in the KITTI evaluation: photos at 10 Hz, LoopMap on every 4th
SPEEDS = dict(auto=(0.3, 40), walk=(0.3, 3), drive=(2, 40))  # m/s, average while moving: start of the scale search
AGENT = {"User-Agent": "orienternet-video-demo"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path)
    p.add_argument("--recording", type=Path, help="a folder recorded with the iPhone app: its video, lens, GPS and ARKit's real distances are used (tools/phone_recording.py)")
    p.add_argument("--lat", type=float, help="latitude of the first frame (default: from the video's metadata)")
    p.add_argument("--lon", type=float)
    p.add_argument("--heading", type=float, help="rough compass heading at the start, if known (within 30 deg)")
    p.add_argument("--mode", choices=list(SPEEDS), default="auto", help="walk or drive narrows the speed the filter starts from (default: auto, both)")
    p.add_argument("--gpx", type=Path, help="a GPS trace to draw on the 2D map for comparison; never used to find the position. Also works with --view")
    p.add_argument("--gps", type=Path, help="a GPX track recorded during the video, with times: fused with the camera's movement and the street map (tools/fuse_gps.py)")
    p.add_argument("--gps-late", type=float, default=0, help="seconds to add to the GPS clock if it is far from the video's; up to 30 s is found automatically")
    p.add_argument("--gps-same-clock", action="store_true", help="the GPS times are the photos' own times (as with Mapillary, Panoramax or KartaView): do not look for a shift")
    p.add_argument("--radius", type=float, default=10, help="error of the start position in meters")
    p.add_argument("--fov", type=float, help="horizontal field of view in degrees (default: estimated by LoopMap)")
    p.add_argument("--height", type=float, default=1.6, help="camera height above the ground in meters, for the 3D view")
    p.add_argument("--start", type=float, default=0, help="skip the first seconds")
    p.add_argument("--seconds", type=float, help="use only this many seconds")
    p.add_argument("--stride", type=int, default=STRIDE, help="use every N-th 10 Hz photo as a keyframe (default 4; use 8-10 for ~3-4x faster walking mapping at ~1.5-2 m spacing)")
    p.add_argument("--live", action="store_true", help="LoopMap in short windows (16 photos, 2 passes): faster, less accurate")
    p.add_argument("--stack", choices=["research", "commercial"], default="commercial", help="commercial (default): MapAnything-Apache + Apache-2.0 Cornerstone-Compass v2; research: LoopMap + OrienterNet (NC weights)")
    p.add_argument("--recon", choices=["loopmap", "mapanything"], default=None, help="Override 3D reconstruction backend (default from --stack)")
    p.add_argument("--ground", choices=["orienternet", "autocompass", "geom", "hybrid"], default=None, help="Override 2D map geo-grounding backend (default from --stack; autocompass = Apache-2.0 Cornerstone-Compass v2)")
    p.add_argument("--compass-ckpt", type=Path, default=ROOT / "experiments/selfteach/autocompass_v2/best.pt", help="Checkpoint for --ground autocompass")
    p.add_argument("--name")
    p.add_argument("--out", type=Path, default=ROOT / "out")
    p.add_argument("--no-scene", action="store_true", help="stop after track.csv: no 3D scene and no map pages (all that vps/whole_walk.py and vps/tiles.py need)")
    p.add_argument("--view", type=Path, help="only show a finished result")
    a = p.parse_args()
    a.recon = a.recon or ("mapanything" if a.stack == "commercial" else "loopmap")
    a.ground = a.ground or ("autocompass" if a.stack == "commercial" else "orienternet")
    a.rec = None
    if a.recording:
        if a.video or a.gps:
            p.error("--recording brings its own video and GPS")
        from phone_recording import Recording

        a.rec = Recording(a.recording)
        a.video, a.fov, a.name = a.rec.video, a.fov or a.rec.fov, a.name or a.recording.resolve().name
        first = a.rec.start(a.start)
        if a.lat is None and first:
            a.lat, a.lon, a.radius = first[0], first[1], min(max(a.radius, 2 * first[2]), 60)
    if not a.view and not a.video:
        p.error("--video is needed")
    for f in (a.video, a.gpx, a.gps, a.view):
        if f and not f.exists():
            p.error(f"{f} does not exist")
    return a


def view(folder, port=8130):
    print(f"Open http://localhost:{port}/3d.html (Ctrl+C to stop)", flush=True)
    subprocess.run([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_gpx(path):
    """Points of a GPX file as [[(lat, lon), ...] per segment]."""
    import xml.etree.ElementTree as ET

    name = lambda e: e.tag.split("}")[-1]
    point = lambda e: [round(float(e.get("lat")), 7), round(float(e.get("lon")), 7)]
    lines = [[point(q) for q in e if name(q) in ("trkpt", "rtept")] for e in ET.parse(path).getroot().iter() if name(e) in ("trkseg", "rte")]
    lines = [k for k in lines if len(k) > 1]
    if not lines:
        sys.exit(f"{path} has no track")
    return lines


def timed_gps(path, video, start, late):
    """Seconds after the first photo and (lat, lon) of every timed GPX point. The video's own creation time ties the two clocks."""
    import xml.etree.ElementTree as ET
    from datetime import datetime

    clock = lambda s: datetime.fromisoformat(s.strip().replace("Z", "+00:00")).timestamp()
    out = []
    for e in ET.parse(path).getroot().iter():
        if e.tag.split("}")[-1] == "trkpt":
            t = [q.text for q in e if q.tag.split("}")[-1] == "time"]
            if t:
                out.append((clock(t[0]), float(e.get("lat")), float(e.get("lon"))))
    if len(out) < 10:
        sys.exit(f"{path} has fewer than 10 points with a time")
    made = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
    if not made:
        sys.exit("The video has no creation time, so --gps cannot be lined up with it")
    out = sorted(set(out))
    return [(t - clock(made) - start + late, la, lo) for t, la, lo in out]


def write_gpx(site, path):
    """The reference trace next to the map page, and how far our route is from it."""
    lines = read_gpx(path) if path else []
    (site / "gpx.js").write_text("window.GPX=" + json.dumps(lines, separators=(",", ":")))
    if not lines:
        return
    import csv
    import math

    ours = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader((site / "track.csv").open())][::10]
    kx, ky = 111320 * math.cos(math.radians(ours[0][0])), 110574

    def away(p):
        best = 1e9
        for line in lines:
            for a, b in zip(line, line[1:]):
                ax, ay, bx, by = (a[1] - p[1]) * kx, (a[0] - p[0]) * ky, (b[1] - p[1]) * kx, (b[0] - p[0]) * ky
                n = (bx - ax) ** 2 + (by - ay) ** 2
                t = min(max(-(ax * (bx - ax) + ay * (by - ay)) / n, 0), 1) if n else 0
                best = min(best, math.hypot(ax + t * (bx - ax), ay + t * (by - ay)))
        return best

    d = sorted(map(away, ours))
    print(f"   distance to the GPS trace (which has errors of its own): median {d[len(d) // 2]:.1f} m, 90% within {d[int(0.9 * (len(d) - 1))]:.1f} m", flush=True)


def video_gps(video):
    if not shutil.which("exiftool"):
        return None
    r = json.loads(subprocess.run(["exiftool", "-n", "-j", "-GPSLatitude", "-GPSLongitude", str(video)], capture_output=True, text=True).stdout or "[{}]")[0]
    return (r["GPSLatitude"], r["GPSLongitude"]) if r.get("GPSLatitude") else None


def extract(a, folder):
    """Photos at 10 Hz, at most 1280 pixels wide; ffmpeg applies the phone's rotation."""
    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.glob("*.jpg")):
        cut = ["-ss", str(a.start)] + (["-t", str(a.seconds)] if a.seconds else [])
        subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", str(a.video), "-vf", f"fps={FPS},scale='min(1280,iw)':-2", "-q:v", "3", "-start_number", "0", str(folder / "%06d.jpg")], check=True)
    files = sorted(folder.glob("*.jpg"))
    if len(files) < 5 * FPS:
        sys.exit(f"Only {len(files) / FPS:.0f} s of video: at least 5 s of motion are needed.")
    return files


def download(url, path, fields=None, tries=4):
    import urllib3

    for n in range(tries):
        r = urllib3.request("GET", url, fields=fields, timeout=60, headers=AGENT)
        if r.status == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.data)
            tmp.replace(path)
            return True
        if r.status in (403, 404):
            return False
        time.sleep(3 * (n + 1))
    sys.exit(f"{url.split('/')[2]} answered {r.status}: {r.data[:200]!r}")


class LazyMap:
    """OpenStreetMap around the current position, downloaded as the route goes on."""

    HALF = 500

    def __init__(self, projection, cache, commercial=True):
        import numpy as np
        if commercial:
            from geo_utils import BoundaryBox, OSMTileManager as TileManager
        else:
            from maploc.osm.tiling import TileManager
            from maploc.utils.geo import BoundaryBox

        self.np, self.TileManager, self.Box = np, TileManager, BoundaryBox
        self.projection, self.cache, self.now = projection, cache, None
        self.bbox = BoundaryBox(np.full(2, -24e3), np.full(2, 24e3))

    def query(self, box):
        np = self.np
        if self.now is None or not (self.now.bbox.contains(box.min_ - 1) and self.now.bbox.contains(box.max_ + 1)):
            c = np.round((box.min_ + box.max_) / 2 / 50) * 50
            area = self.Box(c - self.HALF, c + self.HALF)
            path = self.cache / ("osm_%.5f_%.5f.json" % tuple(self.projection.unproject(c)))
            if not path.exists():
                # Reuse any already-cached OSM tile whose +-HALF box fully covers `box` (offline & polite to OSM API!)
                best_d, best_p, best_area = 1e9, None, None
                near_d, near_p, near_area = 1e9, None, None
                for cand in self.cache.glob("osm_*.json"):
                    parts = cand.stem.split("_")
                    if len(parts) != 3:
                        continue
                    try:
                        c_xy = self.projection.project(np.array([float(parts[1]), float(parts[2])]))
                    except ValueError:
                        continue
                    c_area = self.Box(c_xy - self.HALF, c_xy + self.HALF)
                    d = float(np.linalg.norm(c_xy - c))
                    if c_area.contains(box.min_ - 5) and c_area.contains(box.max_ + 5) and d < best_d:
                        best_d, best_p, best_area = d, cand, c_area
                    if d < near_d:
                        near_d, near_p, near_area = d, cand, c_area
                if best_p is not None:
                    path, area = best_p, best_area
                elif near_p is not None and near_d < 350.0:
                    path, area = near_p, self.Box(np.minimum(near_area.min_, box.min_ - 5), np.maximum(near_area.max_, box.max_ + 5))
            if not path.exists():
                print("   downloading OpenStreetMap around %.5f, %.5f" % tuple(self.projection.unproject(c)), flush=True)
                w = self.projection.unproject(self.Box(c - self.HALF - 5, c + self.HALF + 5))
                (b, l), (t, r) = w.min_, w.max_
                try:
                    ok_dl = download("https://api.openstreetmap.org/api/0.6/map.json", path, dict(bbox=f"{l},{b},{r},{t}"))
                except Exception:
                    ok_dl = False
                if not ok_dl:
                    if near_p is not None:
                        path, area = near_p, self.Box(np.minimum(near_area.min_, box.min_ - 5), np.maximum(near_area.max_, box.max_ + 5))
                    else:
                        sys.exit("OpenStreetMap refused the request")
            self.now = self.TileManager.from_bbox(self.projection, area, 2, path)
        return self.now.query(box)


class Photos:
    """What the filter needs instead of the KITTI loader: photos, levelled and at the model's focal."""

    def __init__(self, files, focal, L, P, tiles, commercial=True):
        self.files, self.focal, self.L, self.P, self.tile_manager, self.commercial = files, focal, L, P, tiles, commercial

    def dataset(self, _):
        return self

    def __getitem__(self, k):
        import cv2
        import numpy as np
        import torch

        if self.commercial:
            from geo_utils import SimpleCamera, rectify_rgb_clean
            bgr = cv2.imread(str(self.files[k]))
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            f = self.focal * w
            down = self.P[k, :3, :3].T @ self.L[k, :3, 1]
            roll, pitch = float(np.rad2deg(np.arctan2(-down[0], down[1]))), float(np.rad2deg(np.arcsin(np.clip(down[2], -1, 1))))
            rect, f_new = rectify_rgb_clean(im, f, roll, pitch, target_f=256.0)
            nh, nw = rect.shape[:2]
            cam = SimpleCamera(nw, nh, f_new, f_new, nw / 2.0, nh / 2.0)
            return dict(image=torch.from_numpy(rect).permute(2, 0, 1).float().div_(255), camera=cam)

        from maploc.data.image import pad_image, rectify_image, resize_image
        from maploc.utils.io import read_image
        from maploc.utils.wrappers import Camera

        im = read_image(self.files[k])
        h, w = im.shape[:2]
        f = self.focal * w
        cam = Camera.from_dict(dict(model="PINHOLE", width=w, height=h, params=np.array([f, f, w / 2, h / 2], np.float32))).float()
        down = self.P[k, :3, :3].T @ self.L[k, :3, 1]  # gravity in the camera
        roll, pitch = np.rad2deg(np.arctan2(-down[0], down[1])), np.rad2deg(np.arcsin(np.clip(down[2], -1, 1)))
        im = torch.from_numpy(im).permute(2, 0, 1).float().div_(255)
        im, valid = rectify_image(im, cam, roll=roll, pitch=pitch)
        size = (cam.size * (256 / cam.f)).round().int()
        im, _, cam, _ = resize_image(im, size.tolist(), camera=cam, valid=valid)
        size = (torch.ceil(size / 32) * 32).int()
        im, _, cam = pad_image(im, size.tolist(), cam, crop_and_center=True)
        return dict(image=im, camera=cam.float())


def heights(projection, xy, cache):
    """Copernicus GLO-30 surface heights at the route, or None where there is no tile."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import map_coordinates

    Image.MAX_IMAGE_PIXELS = None
    ll, out = projection.unproject(xy), np.full(len(xy), np.nan)
    cell = np.floor(ll).astype(int)
    for la, lo in np.unique(cell, axis=0):
        n = f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03}_00_DEM"
        path = cache / f"{n}.tif"
        if not path.exists():
            print("   downloading the Copernicus height tile (about 40 MB)", flush=True)
            if not download(f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif", path):
                return None
        H, m = np.array(Image.open(path)), (cell == (la, lo)).all(1)
        out[m] = map_coordinates(H, [(la + 1 - ll[m, 0]) * H.shape[0], (ll[m, 1] - lo) * H.shape[1]], order=1, mode="nearest")
    return out


def main():
    a = arguments()
    if a.view:
        if a.gpx:
            write_gpx(a.view, a.gpx)
        return view(a.view)
    if a.gpx:
        read_gpx(a.gpx)  # complain now, not after minutes of work
    clock = {}
    began = lap = time.time()

    def mark(name):
        nonlocal lap
        clock[name], lap = time.time() - lap, time.time()

    timed = timed_gps(a.gps, a.video, a.start, a.gps_late) if a.gps else None
    if a.rec and len(a.rec.gps) >= 10:
        timed = [(g[0] - a.start, g[1], g[2]) for g in a.rec.gps if g[4] < 60] or None
    if timed and (a.lat is None or a.lon is None):
        near = min(timed, key=lambda q: abs(q[0]))
        if abs(near[0]) < 60:
            a.lat, a.lon = near[1:]
            a.radius = max(a.radius, 25)
            print("Start position from the GPS track", flush=True)
    if a.lat is None or a.lon is None:
        gps = video_gps(a.video)
        if gps is None:
            sys.exit("The video has no GPS position: give --lat and --lon of the first frame.")
        a.lat, a.lon = gps
        print("Start position from the video's metadata", flush=True)
    site = a.out / (a.name or a.video.stem)
    work = site / "work"
    settings = dict(video=str(a.video.resolve()), start=a.start, seconds=a.seconds, live=a.live, stack=a.stack, recon=a.recon, ground=a.ground)
    if (work / "settings.json").exists():
        old_s = json.loads((work / "settings.json").read_text())
        old_s.setdefault("stack", "research"); old_s.setdefault("recon", "loopmap"); old_s.setdefault("ground", "orienternet")
        if old_s != settings:
            sys.exit(f"{site} holds another video or other settings: choose another --name.")
    work.mkdir(parents=True, exist_ok=True)
    (work / "settings.json").write_text(json.dumps(settings))
    print("1/5 Extracting photos", flush=True)
    files = extract(a, work / "photos")
    mark("photos")
    if a.recon == "mapanything":
        if (work / "chunks" / ".complete").exists() and any((work / "chunks").glob("chunk_*.npz")):
            print(f"2/5 Reusing completed MapAnything-Apache chunks in {work / 'chunks'}", flush=True)
        else:
            print(f"2/5 Camera motion with MapAnything-Apache (Apache-2.0): {len(files) / FPS:.0f} s of video", flush=True)
            import mapping_env
            import warm

            ma_py, env = mapping_env.mapanything()
            win, ov = ("16", "6") if a.live else ("32", "10")
            warm.run_script(ma_py, [ROOT / "tools/mapanything_loop.py", "--video-chunks", work / "photos", work / "chunks", a.stride, "--window", win, "--overlap", ov], env)
        mark("MapAnything")
    else:
        print(f"2/5 Camera motion with LoopMap: {len(files) / FPS:.0f} s of video", flush=True)
        subprocess.run([str(HOME / "venv/bin/python"), "-W", "ignore", str(ROOT / "tools/loopmap_video.py"), str(work / "photos"), str(work / "chunks"), str(CKPT), str(a.stride), "live" if a.live else "full"], check=True)
        mark("LoopMap")

    import numpy as np
    import torch
    from loopmap_chain import chain
    if a.stack == "commercial":
        from geo_utils import Projection
    else:
        from maploc.utils.geo import Projection

    import schemas

    checked = [schemas.Chunk.load(f) for f in sorted((work / "chunks").glob("chunk_*.npz"))]
    chain("video", work / "chunks", work / "motion.npz", metric=(a.recon == "mapanything"))
    lm = schemas.Motion.load(work / "motion.npz").model_dump()
    P, keys = lm["poses"], lm["keyframes"]
    import scenelib

    L, up = scenelib.level(P, keys)
    parts = [q.model_dump() for q in checked]
    wide = parts[0]["size"][1]
    focal = 0.5 / np.tan(np.deg2rad(a.fov) / 2) if a.fov else float(np.median(np.concatenate([p["K"][:, 0, 0] for p in parts])) / wide)
    print("   field of view %.0f deg%s" % (2 * np.rad2deg(np.arctan(0.5 / focal)), "" if a.fov else " (estimated)"), flush=True)

    real, P0 = None, P  # metres per LoopMap unit, from the phone's own tracking
    if a.rec:
        from phone_recording import rescale, stretch

        seconds = np.arange(len(P)) / FPS + a.start
        real = stretch(P[:, :3, 3], *a.rec.at(seconds))
        if real is None:
            print("   ARKit was lost for most of the recording: its distances are not used", flush=True)
        else:
            P, L = rescale(P, real), rescale(L, real)
            print(f"   real distances from ARKit; LoopMap's unit changed by up to {100 * (real.max() / real.min() - 1):.0f}% along the route", flush=True)

    ground_label = {
        "geom": "zero-NC geometric 3D-to-map PF",
        "autocompass": "Apache-2.0 Cornerstone-Compass v2 neural BEV",
        "hybrid": "OrienterNet BEV + 3D wall/ground hybrid",
        "orienternet": "OrienterNet BEV",
    }[a.ground]
    print(f"3/5 Finding the position on OpenStreetMap ({ground_label})", flush=True)
    if a.ground == "autocompass":
        import pf_core as nf
    else:
        import navpf3 as nf

    nf.SPEED = SPEEDS[a.mode]
    cache = ROOT / "cache"
    projection = Projection(a.lat, a.lon)

    compass_model = None
    if a.ground == "autocompass":
        from autocompass_v2 import CornerstoneCompassV2
        from bench_autocompass_ground import CompassTracker

        if not a.compass_ckpt.is_file():
            raise SystemExit(
                f"Missing Cornerstone-Compass v2 checkpoint: {a.compass_ckpt}\n"
                "Download it (26 MB) with: bash tools/setup_mapping.sh\n"
                "Or pass --compass-ckpt <path> (or --ground geom for zero-weight geometric grounding on roads)."
            )

        def load_compass():
            ck = torch.load(a.compass_ckpt, map_location="cuda", weights_only=True)
            model = CornerstoneCompassV2(
                feat_dim=ck.get("feat_dim", 24),
                n_rot=ck.get("n_rot", 64),
                backbone=ck.get("backbone", "dinov2_vits14_reg"),
                load_dino=True,
            ).cuda().eval()
            model.load_state_dict(ck["model"], strict=False)
            return model

        from warm import kept

        compass_model = kept(f"compass {a.compass_ckpt}", load_compass)
        base_cls = CompassTracker
    elif a.ground in ("geom", "hybrid"):
        import geom_maploc as gm
        bev_pts = gm.extract_bev_points(P0, L, keys, lm["chunk"], lm["scale"], parts)
        if a.ground == "geom" and a.heading is None:
            import navpf4
            navpf4.GOOD = 0.7
            base_cls = navpf4.choosing(gm.GeomTracker)
        else:
            base_cls = gm.HybridTracker if a.ground == "hybrid" else gm.GeomTracker
    else:
        base_cls = nf.Tracker

    class Tracker(base_cls):
        def ratio(self, j, center, p, T, alpha):
            r = super().ratio(j, center, p, T, alpha)
            if a.heading is not None and not self.begun:
                r = r * (((p[2] - a.heading + 180) % 360 - 180).abs() < 30)
            self.begun = True
            return r

    is_comm = (a.stack == "commercial")
    lazy = LazyMap(projection, cache, commercial=is_comm)
    photos = Photos(files, focal, L, P, lazy, commercial=is_comm)
    if a.ground == "autocompass":
        nav = Tracker(photos, L, compass_model)
    elif a.ground in ("geom", "hybrid"):
        nav = Tracker(photos, L, bev_pts, keys)
    else:
        nav = Tracker(photos, L)
    nav.sigma, nav.join = nf.SIGMA, nf.JOIN
    # the camera's height above the ground is a second ruler; each guess trusts it or LoopMap, and the street map decides
    nav.height = scenelib.height_scale(P0, L, keys, lm["chunk"], lm["scale"], parts, half=max(1, round(10 * FPS / float(np.median(np.diff(keys))))))
    if real is not None:
        nav.height = nav.height / real  # the choice is now between ARKit's distances and the camera's height
    nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
    nav.start_frame = lambda: (int(moving[0]), moving)
    if real is not None:  # metres are known to a few percent; no need to search all speeds
        v = nav.arc[moving[-1]] - nav.arc[moving[0]]
        v *= nf.HZ / (len(moving) - 1)
        nf.SPEED = (v / 1.1, v * 1.1)
    nf.PRIOR, nav.begun = a.radius, False
    pf_kw = dict(nf.SETTINGS)
    if a.ground == "geom":
        pf_kw["T"] = 1.5
    z = nav.track(np.zeros(2), None, False, seed=0, **pf_kw)
    q = nav.smoothed
    if timed:
        from fuse_gps import PHOTO_GPS, with_track

        T = np.array(timed)
        q, said = with_track(P, nav.chunks, q, T[:, 0], projection.project(T[:, 1:]), **(dict(search=0.0, spread=PHOTO_GPS) if a.gps_same_clock else dict(search=0.0) if a.rec else {}))  # a recording has one clock: a shift would only hide GPS errors
        print("   " + said, flush=True)
    mark("map filter")

    print("4/5 Heights", flush=True)
    import lidar

    first = int(q["frame"][0])
    path, turn = scenelib.plan(L)
    xy, yaw, scale = scenelib.attach(path, turn, q["frame"], np.c_[q["x"], q["y"]])
    dz = np.r_[(np.diff(P[:, :3, 3], axis=0) * up[:-1]).sum(1) * scale[:-1]]
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    ll = projection.unproject(xy)
    laser = lidar.heights(ll[:, 0], ll[:, 1], cache)
    fine = np.isfinite(laser).mean() > 0.95
    if fine:
        print("   ground heights from England's 1 m laser survey", flush=True)
        i = np.flatnonzero(np.isfinite(laser))
        h = np.interp(np.arange(len(laser)), i, laser[i])
    else:
        h = heights(projection, xy, cache)
    if h is None:
        print("   no height tile here: heights are LoopMap's own", flush=True)
        height = np.r_[0, np.cumsum(dz)]
    else:
        from demfuse import fuse

        height = fuse(dz, ds, h, sd=0.3, corr=5.0) if fine else fuse(dz, ds, h)  # laser: 0.15 m survey error, more beside the road
        height += np.median(h - height)
    share = np.interp(np.arange(len(P)), z["frame"], z["share"])
    np.savetxt(site / "track.csv", np.c_[np.arange(len(P)) / FPS + a.start, ll, height, yaw, share][first:], delimiter=",", fmt="%.2f,%.7f,%.7f,%.2f,%.1f,%.2f", header="seconds,lat,lon,height_m,heading_deg,confidence", comments="")
    wrong = schemas.track((site / "track.csv").read_text())
    if wrong:
        sys.exit("The route is not usable: " + "; ".join(wrong[:5]))
    mark("heights")
    if a.no_scene:
        print(f"\nDone in {time.time() - began:.0f} s, without the 3D scene and the map pages: " + ", ".join(f"{k} {v:.0f} s" for k, v in clock.items()))
        return

    print("5/5 Building the 3D scene and the map", flush=True)
    n, length = scenelib.build("video", site, lm, parts, P, L, xy, yaw, scale if real is None else scale * real, lambda k: files[k], projection, first, camera=a.height, step=4, fine=2, extra=dict(video=True))
    meta = (site / "scene/video.json").read_text()
    blob = base64.b64encode((site / "scene/video.bin").read_bytes()).decode()
    (site / "scene.js").write_text(f'window.LOCAL={{json:{meta},bin:"{blob}"}}')
    shutil.rmtree(site / "scene")
    page = (ROOT / "tools/scene3d.html").read_text().replace('<script type="importmap">', '<script src="scene.js"></script><script type="importmap">')
    (site / "3d.html").write_text(page)
    k = keys[keys >= first]
    data = dict(p=ll[k].round(7).tolist(), h=height[k].round(1).tolist(), yaw=yaw[k].round(1).tolist(), c=share[k].round(2).tolist(), f=k.tolist(), fps=FPS)
    (site / "index.html").write_text((ROOT / "tools/video_map.html").read_text().replace("/*DATA*/", "const D=" + json.dumps(data, separators=(",", ":"))))
    write_gpx(site, a.gpx)
    mark("3D scene")
    low = 100 * np.mean(z["share"] < 0.5)
    print(f"\nDone in {time.time() - began:.0f} s: {length:.0f} m of route, {n / 1e6:.1f} million points.")
    print("   " + ", ".join(f"{k} {v:.0f} s" for k, v in clock.items()))
    print(f"   the filter was unsure (less than half of its belief in one place) for {low:.0f}% of the photos")
    print(f"   distances: the map trusted the camera's height {100 * np.mean(q['ruler']):.0f}% of the time, {'LoopMap' if real is None else 'ARKit'}'s own the rest")
    print(f"   {site / '3d.html'}\n   {site / 'index.html'}\n   python run_video.py --view {site}")


if __name__ == "__main__":
    main()
