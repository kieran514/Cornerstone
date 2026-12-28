"""COLMAP model -> npz for train.py (which runs in another environment). export.py SPARSE OUT.npz"""
import sys, numpy as np, pycolmap
m = pycolmap.Reconstruction(sys.argv[1])
ims = sorted((i for i in m.images.values() if i.has_pose), key=lambda i: i.name)
T = np.stack([np.vstack([i.cam_from_world().matrix(), [0, 0, 0, 1]]) for i in ims])
K = np.stack([m.cameras[i.camera_id].calibration_matrix() for i in ims])
for c in m.cameras.values():
    assert c.model.name in ("PINHOLE", "SIMPLE_PINHOLE"), c.model
p = list(m.points3D.values())
np.savez(sys.argv[2], names=[i.name for i in ims], w2c=T, K=K, xyz=np.array([q.xyz for q in p]), rgb=np.array([q.color for q in p]))
print(sys.argv[2], len(ims), "photos,", len(p), "points, focal", K[:, 0, 0].mean().round(1))
