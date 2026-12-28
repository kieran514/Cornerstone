"""Answers photos from the phone page (phone/index.html) with a position on an S2 corner map. Runs on the PC with the GPU; reached only over the private network.
phone_server.py MAP_DIR HOST PORT [RECORD_DIR]
POST /locate: a JPEG; headers X-Lat X-Lon X-Accuracy (metres), X-Fov (degrees across the photo, if the phone knows its lens), X-Session, X-Record 1 to keep the photo, X-Meta (json, kept with it).   GET /health
Recordings from the app ("Record a street") go to RECORD_DIR/recordings/NAME: GET /recordings/NAME/FILE says how many bytes are here, PUT adds the next piece at X-Offset, so a broken upload carries on. Nothing that arrived can be overwritten."""
import json, re, shutil, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
import schemas
from vps.tiles import SURE, Tiles
LONG = np.arange(54, 79, 6.0)  # coarse 5-angle sweep across the photo's long side (halves GPU stall for uncalibrated browsers)
gpu, files, sessions = threading.Lock(), threading.Lock(), {}


def across(long, w, h): return np.degrees(2 * np.arctan(w / max(w, h) * np.tan(np.radians(long / 2))))


def _parse_up(meta_str):
    """Extract optional unit world-up vector in the upright camera frame (OpenCV RDF) from X-Meta JSON."""
    if not meta_str: return None
    try:
        m = json.loads(meta_str)
        u = m.get("up")
        if isinstance(u, list) and len(u) == 3:
            v = np.asarray(u, dtype=float)
            n = float(np.linalg.norm(v))
            if np.isfinite(v).all() and 0.5 < n < 1.5:
                return v / n
    except Exception:
        pass
    return None


def answer(im, lat, lon, accuracy, ses, lens=None, g_cam=None):
    t = time.time(); h, w = im.shape[:2]; error = float(np.clip(2 * accuracy, 40, 100)); ask = lambda f: (S.locate(im, lat, lon, lens or across(f, w, h), error, g_cam=g_cam) if g_cam is not None else S.locate(im, lat, lon, lens or across(f, w, h), error)); f = ses["fov"]; g, T, n, k = ask(f)
    if not lens and n >= SURE and ses["tries"] < 3:  # find the lens: the angle under which most corners agree
        R = {q: ask(q) for q in LONG if q != f}; R[f] = (g, T, n, k); ses["votes"] += [R[q][2] if q in R else 0 for q in LONG]; ses["tries"] += 1; v = ses["votes"]; i = int(v.argmax())
        step = float(LONG[1] - LONG[0])
        if 0 < i < len(LONG) - 1: a, b, c = v[i - 1 : i + 2]; ses["fov"] = float(LONG[i] + step * np.clip((a - c) / (2 * (a - 2 * b + c) or 1), -.5, .5))
        else: ses["fov"] = float(LONG[i])
        g, T, n, k = ask(ses["fov"])
    out = dict(found=g is not None, sure=bool(n >= SURE), corners=int(n), passes=int(k), fov=round(lens or ses["fov"], 1), ms=round(1000 * (time.time() - t)))
    if g is not None:
        out.update(lat=round(g[0], 8), lon=round(g[1], 8), height=round(float(g[2]), 2), yaw=round(float(np.degrees(np.arctan2(T[0, 2], T[1, 2])) % 360), 2), pitch=round(float(np.degrees(np.arcsin(np.clip(T[2, 2], -1, 1)))), 1))
        x = next((x for q, x in reversed(S.area(lat, lon, error).agreed) if np.array_equal(q, T)), None)  # agreeing corners for the phone to draw: metres right, down, forward of the photo's camera
        if x is not None: c = np.unique(np.round((x - T[:3, 3]) @ T[:3, :3], 2), axis=0); out["points"] = c[:: max(1, len(c) // 80)].tolist()
    return schemas.PhotoAnswer(**out).model_dump(exclude_none=True, exclude_unset=True)


PIECE = 16_000_000


def recording(path):
    m = re.fullmatch(rf"/recordings/({schemas.NAME})/({'|'.join(map(re.escape, schemas.FILES))})", path); return KEEP / "recordings" / m[1] / m[2] if m and KEEP else None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass  # positions are not written to the log

    def reply(self, code, d): b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        f = recording(self.path)
        self.reply(200, dict(ok=True, cells=len(S.have), extractor=getattr(S, "extractor", "superpoint"), aspect_look=getattr(S, "aspect_look", False))) if self.path == "/health" else self.reply(200, dict(size=f.stat().st_size if f.exists() else 0)) if f else self.reply(404, {})

    def do_PUT(self):
        f = recording(self.path)
        try: n, at = int(self.headers["Content-Length"]), int(self.headers["X-Offset"]); assert f and 0 < n <= PIECE and at >= 0
        except (AssertionError, TypeError, ValueError): self.close_connection = True; return self.reply(400, dict(error="bad request"))
        b = self.rfile.read(n)
        if len(b) < n: self.close_connection = True; return
        with files:
            have = f.stat().st_size if f.exists() else 0
            if at != have: return self.reply(409, dict(error="other offset expected", size=have))
            if shutil.disk_usage(KEEP).free < 20e9: return self.reply(507, dict(error="the PC's disk is nearly full", size=have))
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("ab") as o: o.write(b)
        self.reply(200, dict(size=have + n))
        if f.name == "info.json": bad, warn = schemas.recording(f.parent); print(f"recording {f.parent.name}:", "; ".join(bad + warn) or "fine", flush=True)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0)); assert self.path == "/locate" and 0 < n < 8_000_000; raw = self.rfile.read(n); im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1); assert im is not None and 200 <= max(im.shape[:2]) <= 4100; q = self.headers; a = schemas.PhotoRequest.read(q); lat, lon, acc, lens = a.lat, a.lon, a.accuracy, a.fov
            m = max(im.shape[:2]); im = im if m <= 1280 else cv2.resize(im, None, fx=1280 / m, fy=1280 / m, interpolation=cv2.INTER_AREA); name = re.sub(r"[^A-Za-z0-9_-]", "", a.session)[:40] or "none"
        except (AssertionError, TypeError, ValueError, cv2.error): self.close_connection = True; return self.reply(400, dict(error="bad request"))
        try:
            g_cam = _parse_up(a.meta)
            with gpu, torch.no_grad(): ses = sessions.setdefault(name, dict(fov=63.0, tries=0, votes=np.zeros(len(LONG)), n=0)); out = answer(im, lat, lon, acc, ses, lens, g_cam=g_cam); ses["n"] += 1; k = ses["n"]
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); return self.reply(503, dict(error="the GPU is full"))
        if KEEP and a.record == "1":
            d = KEEP / name; d.mkdir(parents=True, exist_ok=True); (d / f"{k:05d}.jpg").write_bytes(raw)
            with (d / "answers.jsonl").open("a") as f: f.write(json.dumps(dict(photo=k, time=time.time(), gps=[lat, lon, acc], meta=a.meta[:2000], **out)) + "\n")
        self.reply(200, out)


if __name__ == "__main__":
    S = Tiles(sys.argv[1]); KEEP = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    if KEEP: KEEP.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():  # load every cell now, not while someone is waiting
        z = np.load(S.dir / f"{next(iter(sorted(S.dir.glob('*.npz')))).name}"); S.locate(np.zeros((720, 1280, 3), np.uint8), *z["origin"][:2], 63)
    print("ready:", len(S.have), "cells", flush=True); ThreadingHTTPServer((sys.argv[2], int(sys.argv[3])), Handler).serve_forever()
