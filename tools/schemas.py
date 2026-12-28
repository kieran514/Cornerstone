"""What every stage of the pipeline hands to the next, as pydantic models. Wrong data stops where it appears, with a reason, instead of becoming a wrong map.

phone        RecordingInfo, FrameRow, GpsRow -> recording(folder)      tools/phone_recording.py reads it, ios/ writes it
LoopMap      Chunk (one per window), Motion (all joined)               run_video.py
route        TrackRow (track.csv), Settings                            run_video.py
refined walk Whole                                                     vps/whole_walk.py -> vps/tiles.py
map          MapIndex, MapCell                                         vps/tiles.py
live         PhotoRequest, PhotoAnswer, KeptAnswer                     vps/phone_server.py, ios/, phone/
python tools/schemas.py PATH...     check a recording folder, an out/NAME folder or a map folder"""
import json, math, sys
from pathlib import Path
from typing import Annotated, Literal, Optional
import numpy as np
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
FILES = ("video.mov", "frames.csv", "gps.csv", "info.json")
NAME = r"street-\d{4}-\d\d-\d\d-\d\d-\d\d-\d\d"


class Exact(BaseModel): model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, arbitrary_types_allowed=True)  # strict: "5" and True are not numbers


def within(lo, hi): return Annotated[float, Field(ge=lo, le=hi)]
Lat, Lon, Height, Seconds = within(-90, 90), within(-180, 180), within(-500, 9000), within(0, 86400)


# ---- from the phone
class RecordingInfo(Exact):
    version: Literal[1] = 1
    width: Annotated[int, Field(ge=320, le=8000)]  # of the camera's sideways picture
    height: Annotated[int, Field(ge=240, le=8000)]
    sideways: bool  # the phone was upright, so the picture must be turned
    seconds: Optional[Seconds] = None
    metres: Optional[within(0, 1e6)] = None
    start: Optional[within(1.5e9, 5e9)] = None
    repaired: bool = False


class FrameRow(Exact):  # one per video frame; ARKit's axes: metres, y up
    t: Seconds
    x: within(-1e5, 1e5)
    y: within(-1e4, 1e4)
    z: within(-1e5, 1e5)
    qx: within(-1.001, 1.001)
    qy: within(-1.001, 1.001)
    qz: within(-1.001, 1.001)
    qw: within(-1.001, 1.001)
    fx: within(200, 10000)
    fy: within(200, 10000)
    good: within(0, 1)

    @model_validator(mode="after")
    def unit(self):
        if abs(math.sqrt(self.qx**2 + self.qy**2 + self.qz**2 + self.qw**2) - 1) > 0.01: raise ValueError("the direction is not a unit quaternion")
        return self


class GpsRow(Exact):  # -1: the phone does not know
    t: within(-3600, 86400)
    lat: Lat
    lon: Lon
    alt: Height
    accuracy: within(-1, 1e5)
    vertical_accuracy: within(-1, 1e5)
    speed: within(-1, 150)
    course: within(-1, 360)


class TrackRow(Exact):  # track.csv, the finished route
    seconds: Seconds
    lat: Lat
    lon: Lon
    height_m: Height
    heading_deg: within(-0.1, 360.1)
    confidence: within(0, 1.0001)


class PhotoRequest(BaseModel):  # header texts, so numbers in quotes are right here
    model_config = ConfigDict(allow_inf_nan=False, populate_by_name=True)
    lat: Lat = Field(alias="X-Lat")
    lon: Lon = Field(alias="X-Lon")
    accuracy: within(0, 1e5) = Field(alias="X-Accuracy")
    fov: Annotated[Optional[within(20, 120)], BeforeValidator(lambda v: None if v == "" else v)] = Field(None, alias="X-Fov")
    session: str = Field("", alias="X-Session")
    record: str = Field("", alias="X-Record")
    meta: str = Field("", alias="X-Meta")

    @classmethod
    def read(cls, headers): return cls(**{k: headers.get(k) for k in (f.alias for f in cls.model_fields.values()) if headers.get(k) is not None})


class PhotoAnswer(Exact):
    found: bool
    sure: bool
    corners: Annotated[int, Field(ge=0)]
    passes: Annotated[int, Field(ge=0, le=100)]
    fov: within(20, 120)
    ms: within(0, 1e6)
    lat: Optional[Lat] = None
    lon: Optional[Lon] = None
    height: Optional[Height] = None
    yaw: Optional[within(0, 360)] = None
    pitch: Optional[within(-90, 90)] = None
    points: list[Annotated[list[float], Field(min_length=3, max_length=3)]] = []  # agreeing corners, metres right, down, forward

    @model_validator(mode="after")
    def whole(self):
        if self.found and None in (self.lat, self.lon, self.height, self.yaw): raise ValueError("found, but without a position")
        if self.sure and not self.found: raise ValueError("sure, but nothing found")
        return self


class KeptAnswer(PhotoAnswer):  # a line of answers.jsonl
    photo: Annotated[int, Field(ge=1)]
    time: within(1.5e9, 5e9)
    gps: Annotated[list[float], Field(min_length=3, max_length=3)]
    meta: str


# ---- between the programs on the PC
def array(kinds, *shape, finite=True):
    """A numpy array of these dtype kinds; shape with None where any length is right."""
    def check(a):
        a = np.asarray(a)
        if a.dtype.kind not in kinds: raise ValueError(f"numbers of type {a.dtype}, expected {kinds}")
        if a.ndim != len(shape) or any(s is not None and s != n for s, n in zip(shape, a.shape)): raise ValueError(f"shape {a.shape}, expected {shape}")
        if finite and a.dtype.kind == "f" and not np.isfinite(a).all(): raise ValueError("holds nan or infinity")
        return a
    return Annotated[np.ndarray, BeforeValidator(check)]


def cameras(P):
    R = P[:, :3, :3].astype(float)
    if abs(P[:, 3] - [0, 0, 0, 1]).max() > 1e-5: raise ValueError("the last row of a pose is not 0 0 0 1")
    if len(P) and (abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)).max() > 5e-3 or np.linalg.det(R).min() < 0): raise ValueError("a pose does not hold a rotation")
    return P


def lens(K):
    K3 = K.reshape(-1, 3, 3)
    if (K3[:, 0, 0] <= 0).any() or (K3[:, 1, 1] <= 0).any() or abs(K3[:, 2] - [0, 0, 1]).max() > 1e-6: raise ValueError("not a camera matrix")
    return K


def positive(a):
    if not (a > 0).all(): raise ValueError("must be above zero")
    return a


def nonnegative(a):
    if not (a >= 0).all(): raise ValueError("must be zero or above")
    return a


def rising(a):
    if len(a) and (a[0] < 0 or (np.diff(a) <= 0).any()): raise ValueError("photo numbers must rise")
    return a


def same(n, **a):
    for k, v in a.items():
        if len(v) != n: raise ValueError(f"{k} has {len(v)} entries, expected {n}")


Poses, Numbers = Annotated[array("f", None, 4, 4), AfterValidator(cameras)], Annotated[array("iu", None), AfterValidator(rising)]


class Arrays(Exact):
    @classmethod
    def load(cls, file):
        with np.load(file) as z: d = {k: z[k] for k in z.files}
        try: return cls(**d)
        except ValidationError as e: raise ValueError(f"{file}: " + why(e)) from None


class Chunk(Arrays):  # one LoopMap window
    frames: Numbers
    poses: Poses
    depth: Annotated[array("f", None, None, None), AfterValidator(positive)]
    K: Optional[Annotated[array("f", None, 3, 3), AfterValidator(lens)]] = None  # live windows were once saved without it
    size: array("iu", 2)

    @model_validator(mode="after")
    def lengths(self): same(len(self.frames), poses=self.poses, depth=self.depth, **({} if self.K is None else dict(K=self.K))); return self


class Motion(Arrays):  # LoopMap's windows joined: a pose per photo, no metres yet
    poses: Poses
    keyframes: Numbers
    chunk: array("iu", None)
    scale: Annotated[array("f", None), AfterValidator(positive)]

    @model_validator(mode="after")
    def lengths(self):
        same(len(self.keyframes), chunk=self.chunk, scale=self.scale)
        if len(self.keyframes) == 0 or self.keyframes[-1] >= len(self.poses): raise ValueError("keyframes point past the last pose")
        if (np.diff(self.chunk) < 0).any(): raise ValueError("windows are out of order")
        return self


class Whole(Arrays):  # the refined walk, metres east-north-up
    frame: Numbers
    c2w: Poses
    K: Annotated[array("f", 3, 3), AfterValidator(lens)]
    stretch: Annotated[array("f", None), AfterValidator(positive)]

    @model_validator(mode="after")
    def lengths(self): same(len(self.frame), c2w=self.c2w, stretch=self.stretch); return self


class MapCell(Arrays):  # one S2 cell of the corner map; metres from its origin
    x: array("i", None, 3)
    d: Optional[array("i", None, None)] = None  # full descriptors (256 B SuperPoint or 128 B ALIKED) ...
    p: Optional[array("u", None, 32)] = None  # ... or 32-byte PQ codes, read with fingerprints.npy
    r: array("u", None)
    n: Annotated[array("iu", None), AfterValidator(nonnegative)]  # corners per saved view (0 if fully occluded)
    c2w: Poses
    look: array("f", None, None)
    K: Annotated[array("f", 3, 3), AfterValidator(lens)]
    wh: array("iu", 2)
    mid: array("f", 3)
    origin: array("f", 3)  # latitude, longitude, height
    extractor: Annotated[Literal["superpoint", "aliked"], BeforeValidator(lambda v: str(v.item()) if isinstance(v, np.ndarray) else str(v))] = "superpoint"

    @model_validator(mode="after")
    def lengths(self):
        if (self.d is None) == (self.p is None): raise ValueError("fingerprints are needed once: d or p")
        exp_d = 128 if self.extractor == "aliked" else 256
        if self.d is not None and self.d.shape[1] != exp_d: raise ValueError(f"d shape {self.d.shape}, expected (None, {exp_d})")
        same(int(self.n.sum()), x=self.x, r=self.r, **({"d": self.d} if self.p is None else {"p": self.p})); same(len(self.n), c2w=self.c2w, look=self.look)
        if abs(self.origin[0]) > 90 or abs(self.origin[1]) > 180: raise ValueError("origin is not a latitude and longitude")
        return self


class MapIndex(Exact):
    kind: Literal["corners in S2 cells"]
    level: Annotated[int, Field(ge=10, le=20)]
    cells: Annotated[list[Annotated[str, Field(pattern=r"^[0-9a-f]{1,16}$")]], Field(min_length=1)]
    extractor: Literal["superpoint", "aliked"] = "superpoint"
    aspect_look: bool = False


class Settings(Exact):  # out/NAME/work/settings.json
    video: str
    start: within(0, 1e6)
    seconds: Optional[Annotated[float, Field(gt=0)]]
    live: bool
    stack: Literal["research", "commercial"] = "research"
    recon: Literal["loopmap", "mapanything"] = "loopmap"
    ground: Literal["orienternet", "autocompass", "geom", "hybrid"] = "orienternet"


# ---- reading them
def why(e): return "; ".join(f"{'.'.join(map(str, q['loc'])) or 'data'}: {q['msg'].removeprefix('Value error, ')}" for q in e.errors()[:5])


def rows(text, model, what):
    """-> rows, errors, warnings. A crash may cut off the last line, so that one is only a warning."""
    names, lines, bad, warn = list(model.model_fields), text.split("\n"), [], []; head = lines[0].strip().lstrip("# ")
    if head != ",".join(names): return [], [f"{what}: the columns are {head[:80]!r}, not {','.join(names)}"], []
    last, D, at = max((i for i, l in enumerate(lines) if l.strip()), default=0), [], []
    for i, l in enumerate(lines[1:], 1):
        if not l.strip(): continue
        try: v = [float(q) for q in l.split(",")]
        except ValueError: v = []
        if len(v) == len(names): D.append(dict(zip(names, v))); at.append(i + 1)
        elif i == last: warn.append(f"{what}: the last line is cut off")
        else: bad.append(f"{what}: line {i + 1} cannot be read")
    try: out = TypeAdapter(list[model]).validate_python(D)
    except ValidationError as e: return [], bad + [f"{what}: line {at[q['loc'][0]]}: {' '.join(map(str, q['loc'][1:]))} {q['msg'].removeprefix('Value error, ')}".replace("  ", " ") for q in e.errors()[:5]], warn
    return out, bad, warn


def recording(folder):
    """-> errors (it cannot be mapped), warnings (it can, but look at it)."""
    import re
    folder = Path(folder); missing = [f"{f} is missing" for f in FILES if not (folder / f).exists()]
    if missing: return missing, []
    bad, warn, info = [], [], None
    if not re.fullmatch(NAME, folder.name): warn.append(f"unusual name {folder.name}")
    if (folder / "video.mov").stat().st_size < 1000: bad.append("video.mov is empty")
    try: info = RecordingInfo.model_validate_json((folder / "info.json").read_text())
    except ValidationError as e: bad.append("info.json: " + why(e))
    F, b, w = rows((folder / "frames.csv").read_text(errors="replace"), FrameRow, "frames.csv"); bad += b[:5]; warn += w; G, b, w = rows((folder / "gps.csv").read_text(errors="replace"), GpsRow, "gps.csv"); bad += b[:5]; warn += w
    if len(F) < 150 and not bad: bad.append(f"frames.csv: only {len(F)} frames; at least 5 s are needed")
    if F:
        step = np.diff([f.t for f in F]); lost = 1 - np.mean([f.good for f in F])
        if len(step) and step.min() <= 0: bad.append("frames.csv: time does not always go forward")
        if len(step) and step.max() > 0.5: warn.append(f"the video stands still for up to {step.max():.1f} s")
        if lost > 0.2: warn.append(f"ARKit was not tracking for {100 * lost:.0f}% of the time")
        if info and info.seconds is not None and abs(info.seconds - F[-1].t) > 2: warn.append("frames.csv and info.json disagree about the length")
        if info and len(F) > 30:
            # Check if phone rotated 90 deg between portrait and landscape mid-recording
            q = np.array([[f.qx, f.qy, f.qz, f.qw] for f in F[::max(1, len(F) // 200)]])
            col0_y = 2.0 * (q[:, 0] * q[:, 1] + q[:, 3] * q[:, 2])
            col1_y = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 2] ** 2)
            sideways_now = np.abs(col0_y) > np.abs(col1_y)
            if sideways_now.any() and (~sideways_now).any():
                changed = float(min(sideways_now.mean(), (~sideways_now).mean()))
                if changed > 0.1:
                    warn.append(f"phone orientation changed mid-recording ({100 * changed:.0f}% of frames rotated)")
    good = [g.accuracy for g in G if g.accuracy > 0]
    if not good: warn.append("no usable GPS: give --lat and --lon when mapping")
    elif np.median(good) > 30: warn.append("GPS was poor: typically worse than 30 m")
    return bad, warn


def torn(whole, motion, limit=0.12):
    """Places where refining broke the route: a step over `limit` metres (and 6 times the usual) from LoopMap's own step at the local scale, in any direction.
    A map test with photos of the same walk cannot see this: map and photos are bent alike."""
    f = whole.frame; step = lambda P: np.einsum("nji,nj->ni", P[:-1, :3, :3].astype(float), np.diff(P[:, :3, 3].astype(float), axis=0)); a, b = step(whole.c2w), step(motion.poses[f])
    s = np.linalg.norm(a, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-9); s = np.array([np.median(s[max(0, i - 40) : i + 41]) for i in range(len(s))]); off = np.linalg.norm(a - b * s[:, None], axis=1); k = np.flatnonzero(off > max(limit, 6 * np.median(off)))
    return [f"photos {f[q[0]]} to {f[q[-1] + 1]}: refining tore the route by up to {off[q].max():.2f} m in one step" for q in np.split(k, np.flatnonzero(np.diff(k) > 5) + 1) if len(q)]


def track(text):
    T, bad, warn = rows(text, TrackRow, "track.csv"); bad = bad + warn  # nothing may be cut off here
    if len(T) > 1 and min(np.diff([q.seconds for q in T])) <= 0: bad.append("track.csv: time does not always go forward")
    return bad


def street_map(folder):
    """Errors of a finished S2 map: the index, every cell, and that each file lies where its name says."""
    from vps import s2
    folder = Path(folder)
    try: index = MapIndex.model_validate_json((folder / "index.json").read_text())
    except (ValidationError, OSError) as e: return ["index.json: " + (why(e) if isinstance(e, ValidationError) else str(e))]
    files, bad = sorted(folder.glob("*.npz")), []; have = {f.name.split(".")[0] for f in files}
    if have != set(index.cells): bad.append(f"index.json and the files differ: {sorted(have ^ set(index.cells))[:3]}")
    for f in files:
        try: c = MapCell.load(f)
        except ValueError as e: bad.append(str(e)); continue
        if s2.token(s2.cell(c.origin[0], c.origin[1], index.level)) != f.name.split(".")[0]: bad.append(f"{f.name}: its origin lies in another cell")
    return bad


def result(folder):
    """Errors of an out/NAME folder of run_video.py."""
    w = Path(folder) / "work"; bad = []
    for f, go in [(w / "motion.npz", Motion.load), *((c, Chunk.load) for c in sorted((w / "chunks").glob("chunk_*.npz"))), *((c, Whole.load) for c in Path(folder).glob("whole.npz"))]:
        try: go(f)
        except (ValueError, OSError) as e: bad.append(str(e))
    if not bad and (Path(folder) / "whole.npz").exists(): bad += torn(Whole.load(Path(folder) / "whole.npz"), Motion.load(w / "motion.npz"))
    return bad + (track((Path(folder) / "track.csv").read_text()) if (Path(folder) / "track.csv").exists() else ["track.csv is missing"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); fail = False
    for p in map(Path, sys.argv[1:]):
        bad, warn = recording(p) if (p / "info.json").exists() else (street_map(p), []) if (p / "index.json").exists() else (result(p), []); fail |= bool(bad); print(p.name + ":", "; ".join(["ERROR " + b for b in bad] + warn) or "fine")
    sys.exit(fail)
