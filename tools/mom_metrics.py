"""Our runs with MoM's metric (its Tab. 5 and 12): every video frame, NO alignment.
2D ATE [m] (RMSE), position recall at 1/3/5 m, yaw recall at 1/3/5 deg.
MoM's KITTI sequences are the drives: 00=0027, 05=0018, 06=0020, 09=0033."""
from navigate import *

SEQ = {"0027": "00", "0018": "05", "0020": "06", "0033": "09"}
MOM = {"00": (1.29, 60.5, 95.9, 100.0, 84.9, 99.5, 99.6), "05": (0.93, 69.8, 100.0, 100.0, 93.3, 100.0, 100.0),
       "06": (1.62, 34.6, 100.0, 100.0, 91.9, 99.0, 100.0), "09": (1.93, 17.9, 91.0, 100.0, 69.6, 100.0, 100.0)}


def metric(z):
    P, gt, e, a = z["poses"], z["gt"], [], []
    for n, (i, j) in enumerate(zip(z["frame"], np.r_[z["frame"][1:], len(gt)])):
        for f in range(i, j):
            t, turn = planar(P, i, f)[:2]
            p = advance([z["x"][n], z["y"][n], z["yaw"][n]], t * z["scale"][n])
            e.append(np.hypot(*(np.asarray(p)[:2] - gt[f, :2])))
            a.append(abs((z["yaw"][n] + turn - gt[f, 2] + 180) % 360 - 180))
    e, a = np.array(e), np.array(a)
    return (np.sqrt((e**2).mean()), *(100 * (e < t).mean() for t in (1, 3, 5)), *(100 * (a < t).mean() for t in (1, 3, 5)))


if __name__ == "__main__":
    for drive, seq in SEQ.items():
        print(f"{seq} (drive {drive})  MoM published ", MOM[seq])
        for motion in ("loopmap", "vo", "rtk"):
            for f in sorted(OUT.glob(f"navpf_{drive}_{motion}_pose_?.npz")):
                print(f"   {motion:8} run {f.stem[-1]}", np.round(metric(np.load(f)), 1))
