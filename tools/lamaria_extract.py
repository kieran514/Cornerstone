"""LaMAria recording -> upright pinhole photos at 10 Hz from the glasses' forward colour camera,
plus the true position and heading of that camera per photo. Runs in LaMAria's own environment.
lamaria_extract.py ROOT SEQUENCE [LIMIT_SECONDS]"""
import sys
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core import calibration, data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from pyproj import Transformer
from scipy.spatial.transform import Rotation, Slerp

root, seq = Path(sys.argv[1]), sys.argv[2]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
ORIGIN = np.array([2683594.412, 1247727.747, 417.307])  # LV95, from LaMAria's constants.py
W, F = 1024, 512.0  # 90 degrees wide
out = root / "photos" / seq
out.mkdir(parents=True, exist_ok=True)

vrs = data_provider.create_vrs_data_provider(str(root / "vrs" / f"{seq}.vrs"))
stream = vrs.get_stream_id_from_label("camera-rgb")
device = vrs.get_device_calibration()
src = device.get_camera_calib("camera-rgb")
size = vrs.get_image_configuration(stream).image_width
if size != src.get_image_size()[0]:
    src = src.rescale(np.array([size, size]), size / src.get_image_size()[0])
pin = calibration.get_linear_camera_calibration(W, W, F, "pinhole", src.get_transform_device_camera())
up = calibration.rotate_camera_calib_cw90deg(pin)
T_dc = up.get_transform_device_camera().to_matrix()
# These poses are world_from_camera-slam-left, not the IMU: solved from the gyroscope (0.3 deg
# residual), and gravity from the accelerometer then points straight up.
T_ic = np.linalg.inv(device.get_transform_device_sensor("camera-slam-left").to_matrix()) @ T_dc

g = np.loadtxt(root / "gt" / f"gt_{seq}.txt")
stamps = np.array(vrs.get_timestamps_ns(stream, TimeDomain.DEVICE_TIME))
grid = np.arange(g[0, 0], min(g[-1, 0], g[0, 0] + limit * 1e9), 1e8)
t = np.array([stamps[np.abs(stamps - a).argmin()] for a in grid]).clip(g[0, 0], g[-1, 0])
print(seq, "colour camera", size, "px at", round(1e9 / np.median(np.diff(stamps)), 1), "Hz;", len(t), "photos", flush=True)
for n, a in enumerate(t):
    f = out / f"{n:06}.jpg"
    if not f.exists():
        im = vrs.get_image_data_by_time_ns(stream, int(a), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        im = np.rot90(calibration.distort_by_calibration(im, pin, src), 3)
        cv2.imwrite(str(f), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])

R = Slerp(g[:, 0] - g[0, 0], Rotation.from_quat(g[:, 4:8]))(t - g[0, 0]).as_matrix()
p = np.stack([np.interp(t, g[:, 0], g[:, k]) for k in (1, 2, 3)], 1)
C, Rc = p + R @ T_ic[:3, 3], R @ T_ic[:3, :3]
ll = np.stack(Transformer.from_crs(2056, 4326, always_xy=False).transform(C[:, 0] + ORIGIN[0], C[:, 1] + ORIGIN[1]), 1)
to_ll = Transformer.from_crs(2056, 4326, always_xy=False).transform
a, b = np.array(to_ll(C[0, 0] + ORIGIN[0], C[0, 1] + ORIGIN[1])), np.array(to_ll(C[0, 0] + ORIGIN[0], C[0, 1] + ORIGIN[1] + 100))
grid_north = np.rad2deg(np.arctan2((b - a)[1] * np.cos(np.deg2rad(a[0])), (b - a)[0]))  # of the Swiss grid, clockwise from true north
print("Swiss grid north is %.2f deg from true north" % grid_north)
yaw = (np.rad2deg(np.arctan2(Rc[:, 0, 2], Rc[:, 1, 2])) + grid_north) % 360  # clockwise from true north
pitch = np.rad2deg(np.arcsin(Rc[:, 2, 2]))
np.savez(root / "gt" / f"{seq}.npz", t=t, ll=ll, z=C[:, 2] + ORIGIN[2], yaw=yaw, pitch=pitch, enu=C)
v = C[20:] - C[:-20]
go = np.linalg.norm(v[:, :2], axis=1) > 1.6
turn = (yaw[10:-10] - grid_north - np.rad2deg(np.arctan2(v[:, 0], v[:, 1])) + 180) % 360 - 180
print("check: camera heading minus walking direction, median %.1f deg, half within %.1f; pitch median %.1f, looking down more than 40 deg in %.0f%% of photos; camera right axis tilt %.1f" % (np.median(turn[go]), np.median(abs(turn[go])), np.median(pitch), 100 * np.mean(pitch < -40), np.median(np.rad2deg(np.arcsin(Rc[:, 2, 0])))), flush=True)
print("DONE", seq, len(t), flush=True)
