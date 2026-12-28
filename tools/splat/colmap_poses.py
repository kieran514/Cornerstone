"""COLMAP's standard incremental reconstruction, no calibration given. colmap_poses.py IMAGES OUT [sequential]"""
import json, sys, time
from pathlib import Path
import pycolmap

images, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True)
db, t = out / "db.db", time.time()
ro = pycolmap.ImageReaderOptions()
ro.camera_model = "SIMPLE_PINHOLE" if "simple" in sys.argv else "PINHOLE"
pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
pycolmap.match_sequential(db) if "sequential" in sys.argv else pycolmap.match_exhaustive(db)
models = pycolmap.incremental_mapping(db, images, out / "models")
best = max(models.values(), key=lambda m: m.num_reg_images())
(out / "sparse/0").mkdir(parents=True)
best.write(out / "sparse/0")
r = dict(seconds=time.time() - t, registered=best.num_reg_images(), total=len(list(images.iterdir())), points=best.num_points3D(), reprojection=best.compute_mean_reprojection_error(), gpu_sift=bool(pycolmap.has_cuda))
(out / "info.json").write_text(json.dumps(r))
print("COLMAP", r, best.cameras)
