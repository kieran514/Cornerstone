"""Clean-room Apache-2.0 geospatial projection, bounding box, OpenStreetMap rasterizer,
and camera roll/pitch rectification helpers — zero dependency on non-commercial `maploc/`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class BoundaryBox:
    """Axis-aligned 2D bounding box in local ENU metres or (lat, lon)."""

    def __init__(self, min_: Any, max_: Any):
        self.min_ = np.asarray(min_, dtype=np.float64).reshape(2)
        self.max_ = np.asarray(max_, dtype=np.float64).reshape(2)

    @property
    def size(self) -> np.ndarray:
        return self.max_ - self.min_

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.min_ + self.max_)

    def contains(self, pt: Any) -> bool:
        p = np.asarray(pt, dtype=np.float64)
        return bool(np.all(p >= self.min_) and np.all(p <= self.max_))

    def __add__(self, delta: Any) -> "BoundaryBox":
        d = np.asarray(delta, dtype=np.float64)
        return BoundaryBox(self.min_ + d, self.max_ + d)

    def __and__(self, other: "BoundaryBox") -> "BoundaryBox":
        return BoundaryBox(np.maximum(self.min_, other.min_), np.minimum(self.max_, other.max_))


class Projection:
    """Local WGS-84 tangent-plane East-North projection (metres) around (lat0, lon0)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self.kx = 111320.0 * math.cos(math.radians(self.lat0))
        self.ky = 110574.0

    def project(self, latlon: Any) -> Any:
        if isinstance(latlon, BoundaryBox):
            return BoundaryBox(self.project(latlon.min_), self.project(latlon.max_))
        arr = np.asarray(latlon, dtype=np.float64)
        e = (arr[..., 1] - self.lon0) * self.kx
        n = (arr[..., 0] - self.lat0) * self.ky
        return np.stack([e, n], axis=-1)

    def unproject(self, xy: Any) -> Any:
        if isinstance(xy, BoundaryBox):
            return BoundaryBox(self.unproject(xy.min_), self.unproject(xy.max_))
        arr = np.asarray(xy, dtype=np.float64)
        lat = self.lat0 + arr[..., 1] / self.ky
        lon = self.lon0 + arr[..., 0] / max(self.kx, 1e-6)
        return np.stack([lat, lon], axis=-1)


@dataclass
class CleanCanvas:
    """3-channel semantic map raster `(3, H, W)` uint8 (area, way, node) matching BEV grounders."""
    bbox: BoundaryBox
    raster: np.ndarray  # (3, H, W) uint8
    ppm: float

    @property
    def w(self) -> int:
        return int(self.raster.shape[2])

    @property
    def h(self) -> int:
        return int(self.raster.shape[1])

    def to_uv(self, xy: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        u = (arr[..., 0] - self.bbox.min_[0]) * self.ppm
        v = (self.bbox.max_[1] - arr[..., 1]) * self.ppm
        return np.stack([u, v], axis=-1)

    def to_xy(self, uv: np.ndarray) -> np.ndarray:
        arr = np.asarray(uv, dtype=np.float64)
        x = self.bbox.min_[0] + arr[..., 0] / self.ppm
        y = self.bbox.max_[1] - arr[..., 1] / self.ppm
        return np.stack([x, y], axis=-1)


# Exact 1-based semantic class indices matching Cornerstone-Compass v2's OSM embedding tables
# Areas (1..7): 1=building, 2=parking, 3=playground, 4=grass, 5=park, 6=forest, 7=water
_BUILDING_TAGS = {"building", "building:part"}
_AREA_CLASS = {
    "building": 1, "parking": 2, "playground": 3, "pitch": 3,
    "grass": 4, "meadow": 4, "flowerbed": 4, "grassland": 4,
    "park": 5, "garden": 5, "dog_park": 5,
    "forest": 6, "wood": 6, "water": 7, "riverbank": 7,
}
# Ways (1..10): 1=fence, 2=wall, 3=hedge, 4=kerb, 5=building_outline, 6=cycleway, 7=path, 8=road, 9=busway, 10=tree_row
_WAY_CLASS = {
    "fence": 1, "wall": 2, "retaining_wall": 2, "hedge": 3, "kerb": 4,
    "cycleway": 6,
    "pedestrian": 7, "footway": 7, "steps": 7, "path": 7, "corridor": 7,
    "motorway": 8, "trunk": 8, "primary": 8, "secondary": 8, "tertiary": 8,
    "service": 8, "construction": 8, "track": 8, "unclassified": 8, "residential": 8,
    "motorway_link": 8, "trunk_link": 8, "primary_link": 8, "secondary_link": 8, "tertiary_link": 8,
    "busway": 9, "tree_row": 10,
}
# Nodes (1..33): 1=tree, 2=stone, 3=crossing, 4=lamp, 5=traffic_signal, 6=bus_stop, 7=stop_sign, ...
_NODE_CLASS = {
    "tree": 1, "stone": 2, "block": 2, "crossing": 3, "street_lamp": 4,
    "traffic_signals": 5, "bus_stop": 6, "stop": 7, "motorway_junction": 8,
    "stop_position": 9, "gate": 10, "lift_gate": 10, "swing_gate": 10, "cycle_barrier": 10,
    "bollard": 11, "bank": 12, "post_office": 12, "restaurant": 13, "fast_food": 13,
    "cafe": 14, "bar": 14, "pub": 14, "biergarten": 14, "pharmacy": 15, "fuel": 16,
    "bicycle_parking": 17, "bicycle_rental": 17, "charging_station": 18,
    "parking_entrance": 19, "atm": 20, "toilets": 21, "vending_machine": 22,
    "fountain": 23, "waste_basket": 24, "bench": 25, "post_box": 26,
    "artwork": 27, "recycling": 28, "give_way": 29, "clock": 30,
    "fire_hydrant": 31, "flagpole": 32, "utility_pole": 32, "street_cabinet": 33,
}


class SimpleCamera:
    """Clean-room Apache-2.0 camera object matching the .size / .f / .c / .float() interface used by CompassTracker."""

    def __init__(self, width: float, height: float, fx: float, fy: float, cx: float, cy: float):
        import torch
        self._size = torch.tensor([float(width), float(height)], dtype=torch.float32)
        self._f = torch.tensor([float(fx), float(fy)], dtype=torch.float32)
        self._c = torch.tensor([float(cx), float(cy)], dtype=torch.float32)

    @property
    def size(self):
        return self._size

    @property
    def f(self):
        return self._f

    @property
    def c(self):
        return self._c

    def float(self) -> "SimpleCamera":
        return self

    def to(self, *args, **kwargs) -> "SimpleCamera":
        self._size = self._size.to(*args, **kwargs)
        self._f = self._f.to(*args, **kwargs)
        self._c = self._c.to(*args, **kwargs)
        return self


class OSMTileManager:
    """Clean-room OpenStreetMap JSON rasterizer (Apache-2.0, zero maploc dependency)."""

    def __init__(self, projection: Projection, bbox: BoundaryBox, ppm: float, raster: np.ndarray):
        self.projection = projection
        self.bbox = bbox
        self.ppm = float(ppm)
        self.raster = raster  # (3, H, W) uint8

    @classmethod
    def from_bbox(cls, projection: Projection, bbox: BoundaryBox, ppm: float, osm_json_path: Path) -> "OSMTileManager":
        w = max(1, int(round(bbox.size[0] * ppm)))
        h = max(1, int(round(bbox.size[1] * ppm)))
        area_ch = np.zeros((h, w), dtype=np.uint8)
        way_ch = np.zeros((h, w), dtype=np.uint8)
        node_ch = np.zeros((h, w), dtype=np.uint8)

        data = json.loads(Path(osm_json_path).read_text())
        nodes: dict[int, tuple[float, float]] = {}
        elements = data.get("elements", [])

        def ll_to_px(lat: float, lon: float) -> tuple[int, int]:
            xy = projection.project(np.array([lat, lon]))
            u = int(round((xy[0] - bbox.min_[0]) * ppm - 0.5))
            v = int(round((bbox.max_[1] - xy[1]) * ppm - 0.5))
            return u, v

        # Use per-class priority masks so lowest 1-based class ID wins on overlap (matches training rasterizer!)
        area_masks = {c: np.zeros((h, w), dtype=np.uint8) for c in range(1, 8)}
        way_masks = {c: np.zeros((h, w), dtype=np.uint8) for c in range(1, 11)}
        node_masks = {c: np.zeros((h, w), dtype=np.uint8) for c in range(1, 34)}

        for el in elements:
            if el.get("type") == "node":
                nid = int(el["id"])
                lat, lon = float(el["lat"]), float(el["lon"])
                nodes[nid] = (lat, lon)
                tags = el.get("tags") or {}
                cls_id = 0
                for k in ("highway", "natural", "barrier", "amenity"):
                    val = tags.get(k)
                    if val in _NODE_CLASS:
                        cls_id = _NODE_CLASS[val]
                        break
                if cls_id > 0:
                    u, v = ll_to_px(lat, lon)
                    if 0 <= u < w and 0 <= v < h:
                        node_masks[cls_id][v, u] = 255

        # Draw polygons (areas/buildings + 1px building_outline class 5) and 1px way centerlines (matches training!)
        for el in elements:
            if el.get("type") != "way":
                continue
            tags = el.get("tags") or {}
            nds = el.get("nodes") or []
            pts = [ll_to_px(*nodes[n]) for n in nds if n in nodes]
            if len(pts) < 2:
                continue
            poly = np.array(pts, dtype=np.int32)
            is_closed = len(nds) >= 4 and nds[0] == nds[-1]

            if any(k in tags for k in _BUILDING_TAGS) and is_closed:
                cv2.fillPoly(area_masks[1], [poly], 255)
                cv2.polylines(way_masks[5], [poly], False, 255, thickness=1)
                continue
            for k in ("landuse", "leisure", "natural", "amenity"):
                val = tags.get(k)
                if val in _AREA_CLASS and is_closed:
                    cv2.fillPoly(area_masks[int(_AREA_CLASS[val])], [poly], 255)
                    break

            hw = tags.get("highway")
            bar = tags.get("barrier")
            nat = tags.get("natural")
            if hw in _WAY_CLASS:
                cv2.polylines(way_masks[int(_WAY_CLASS[hw])], [poly], False, 255, thickness=1)
            elif bar in _WAY_CLASS:
                cv2.polylines(way_masks[int(_WAY_CLASS[bar])], [poly], False, 255, thickness=1)
            elif nat in _WAY_CLASS:
                cv2.polylines(way_masks[int(_WAY_CLASS[nat])], [poly], False, 255, thickness=1)

        def _collapse(masks_dict: dict[int, np.ndarray]) -> np.ndarray:
            out_ch = np.zeros((h, w), dtype=np.uint8)
            for cid in sorted(masks_dict.keys(), reverse=True):
                out_ch[masks_dict[cid] > 0] = cid
            return out_ch

        raster = np.stack([_collapse(area_masks), _collapse(way_masks), _collapse(node_masks)], axis=0)
        return cls(projection, bbox, ppm, raster)

    def query(self, box: BoundaryBox) -> CleanCanvas:
        w = max(1, int(round(box.size[0] * self.ppm)))
        h = max(1, int(round(box.size[1] * self.ppm)))
        out = np.zeros((3, h, w), dtype=np.uint8)
        x0 = int(round((box.min_[0] - self.bbox.min_[0]) * self.ppm))
        y0 = int(round((self.bbox.max_[1] - box.max_[1]) * self.ppm))
        src_x0, src_y0 = max(0, x0), max(0, y0)
        src_x1, src_y1 = min(self.raster.shape[2], x0 + w), min(self.raster.shape[1], y0 + h)
        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
            dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
            out[:, dst_y0:dst_y1, dst_x0:dst_x1] = self.raster[:, src_y0:src_y1, src_x0:src_x1]
        return CleanCanvas(bbox=box, raster=out, ppm=self.ppm)


def rectify_rgb_clean(img_rgb: np.ndarray, focal_px: float, roll_deg: float, pitch_deg: float, target_f: float = 256.0):
    """Clean-room OpenCV roll/pitch gravity rectification + focal normalization (Apache-2.0)."""
    h, w = img_rgb.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    H_warp = K @ (Rx @ Rz) @ np.linalg.inv(K)
    rect = cv2.warpPerspective(img_rgb, H_warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    scale = target_f / max(focal_px, 1e-6)
    nw = max(32, int(round(w * scale / 32.0)) * 32)
    nh = max(32, int(round(h * scale / 32.0)) * 32)
    resized = cv2.resize(rect, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    return resized, float(focal_px * (nw / w))
