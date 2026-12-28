"""tools/scale_window.py on more KITTI drives (download_kitti_partial.py).

python tools/scale_long.py check | cache DRIVE | run DRIVE [LIMIT] | summary DRIVE...
"""
import sys

import scale_window
from scale_window import *
from maploc.data import KittiDataModule

LONG = {"0018": "2011_09_30_drive_0018", "0033": "2011_09_30_drive_0033",
        # the rest of KITTI odometry, by sequence: 0027 and 0034 exist on two dates.
        # 1028 is 0028 cut to the frames of sequence 08 (tools/kitti_rest.py)
        "s01": "2011_10_03_drive_0042", "s02": "2011_10_03_drive_0034", "s04": "2011_09_30_drive_0016",
        "s07": "2011_09_30_drive_0027", "s08": "2011_09_30_drive_1028", "s10": "2011_09_30_drive_0034"}
encode, IMAGES = scale_window.encode_images, {}


def load(name):
    data = KittiDataModule(dict(max_init_error_rotation=None, splits=dict(test=[f"{name[:10]}/{name}_sync"])))
    data.setup("test")
    t = data.data["test"]
    drives = np.array([n[1] for n in data.splits["test"]])
    return data, None, t["t_c2w"][:, :2].double().numpy(), t["roll_pitch_yaw"][:, 2].double().numpy(), drives, t["index"].numpy()


def photos(data, idx, workers=6):
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(data.dataset("test"), list(map(int, idx))),
        batch_size=None, num_workers=workers, collate_fn=lambda x: x,
    )
    return {int(i): (d["image"].half().clone(), d["camera"]._data.clone()) for i, d in zip(idx, loader)}


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "check":  # same poses and photos as the usual loader
        _, _, XY, YAW, drives, index = load_data()
        name, old = TEST["0005"], torch.load(OUT / "images_variety.pt")
        data, _, xy, yaw, _, fr = load(name)
        where = {f: i for i, f in enumerate(fr)}
        mine = np.flatnonzero(drives == name + "_sync")
        b = np.array([where[f] for f in index[mine]])
        print("pose difference", np.abs(XY[mine] - xy[b]).max(), np.abs(YAW[mine] - yaw[b]).max())
        keys = [i for i in mine if i in old][:5]
        new = photos(data, [where[index[i]] for i in keys], 2)
        print("photo difference", [max((old[i][k].float() - new[where[index[i]]][k].float()).abs().max().item() for k in (0, 1)) for i in keys])
    elif command == "cache":
        data, _, xy, _, drives, index = load(LONG[rest[0]])
        keys = keyframes(xy, drives, index)[LONG[rest[0]]]
        torch.save(photos(data, keys), OUT / f"images_{rest[0]}.pt")
        print(rest[0], len(keys), "photos,", len(keys[::4]), "labels")
    elif command == "run":
        name = LONG[rest[0]]
        IMAGES.update(torch.load(OUT / f"images_{rest[0]}.pt"))
        scale_window.ALL[rest[0]] = name
        scale_window.load_data = lambda: load(name)
        scale_window.encode_images = lambda model, cached, idx: encode(model, IMAGES, list(map(int, idx)))
        scale_window.run(rest[0], int(rest[1]) if len(rest) > 1 else None)
    else:
        print('### cap per window (amended)')
        scale_window.summary(rest)
        print('\n### cap per drive (original frozen range)')
        scale_window.summary(rest, True)
