"""Tests of the AutoCompass GPS loss and data pipeline. Run: python -m pytest tests"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from maploc.data.mapillary.dataset import MapillaryDataModule
from maploc.data.torch import collate
from maploc.models.voting import log_softmax_spatial, nll_loss_xy_chunk
from maploc.module import GenericModule
from maploc.osm.parser import Groups
from maploc.osm.raster import Canvas
from maploc.osm.tiling import TileManager
from maploc.utils.geo import BoundaryBox, Projection

CKPT = Path(__file__).parent.parent / "experiments/orienternet_mgl.ckpt"


def test_loss_matches_brute_force():
    lp = log_softmax_spatial(torch.randn(2, 20, 24, 8, dtype=torch.double))
    xy = torch.tensor([[5.2, 7.9], [22.0, 1.0]])  # x, y. The second is at the border.
    r = 3
    loss = nll_loss_xy_chunk(lp, xy, r)
    for b, (u, v) in enumerate([(5, 8), (22, 1)]):
        chunk = lp[b, max(v - r, 0) : v + r + 1, max(u - r, 0) : u + r + 1]
        assert torch.isclose(loss[b], -chunk.exp().sum().log().float(), atol=1e-5)
    # no heading supervision, and zero loss if the chunk covers everything
    assert torch.allclose(loss, nll_loss_xy_chunk(lp.roll(3, -1), xy, r))
    assert torch.allclose(nll_loss_xy_chunk(lp, xy, 99), torch.zeros(2), atol=1e-5)


def test_loss_masked_cells():
    scores = torch.randn(1, 20, 20, 8)
    scores[:, :6] = -np.inf
    scores.requires_grad_()
    loss = nll_loss_xy_chunk(
        log_softmax_spatial(scores), torch.tensor([[10.0, 5.0]]), 3
    )
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(scores.grad).all()
    with pytest.raises(ValueError):
        nll_loss_xy_chunk(
            log_softmax_spatial(scores), torch.tensor([[10.0, 1.0]]), 2
        )


def write_synthetic_scene(root, num_views):
    """A synthetic scene in the MGL format, whose GPS is identical to the GT."""
    (root / "fake/images").mkdir(parents=True)
    rng = np.random.RandomState(0)
    projection = Projection(43.6, 1.44)
    bbox = BoundaryBox([-256.0, -256.0], [256.0, 256.0])
    canvas = Canvas(bbox, 2)
    canvas.raster = rng.randint(0, 7, (3, canvas.h, canvas.w)).astype(np.uint8)
    groups = {k: v for k, v in vars(Groups).items() if not k.startswith("__")}
    TileManager({(0, 0): canvas}, bbox, 512, 2, projection, groups).save(
        root / "fake/tiles.pkl"
    )
    views = {}
    for i in range(num_views):
        xy = rng.uniform(-60, 60, 2)
        name = f"{i}_undistorted"
        views[name] = dict(
            camera_id="cam",
            latlong=projection.unproject(xy).tolist(),
            t_c2w=[*xy.tolist(), 0.0],
            R_c2w=np.eye(3).tolist(),
            roll_pitch_yaw=[0.0, 0.0, float(rng.uniform(0, 360))],
            capture_time=i,
            gps_position=[*projection.unproject(xy).tolist(), 0.0],
            compass_angle=0.0,
            chunk_id=0,
        )
        image = rng.randint(0, 255, (512, 512, 3)).astype(np.uint8)
        cv2.imwrite(str(root / f"fake/images/{name}.jpg"), image)
    camera = dict(
        id="cam", model="PINHOLE", width=512, height=512, params=[256.0] * 4
    )
    dump = {"seq": dict(views=views, cameras={"cam": camera}, points={})}
    (root / "fake/dump.json").write_text(json.dumps(dump))


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("MGL")
    write_synthetic_scene(root, 8)
    with initialize_config_module("maploc.conf", version_base=None):
        cfg = compose(
            "autocompass_gps_3060",
            ["experiment.name=test", "data.scenes=[fake]", "data.split=null"],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.data.data_dir = str(root)
    OmegaConf.resolve(cfg)
    return cfg


def test_gps_is_augmented_like_gt(cfg):
    data = MapillaryDataModule(cfg.data)
    data.prepare_data()
    data.setup()
    dataset = data.dataset("train")
    headings = set()
    for i in range(48):
        d = dataset[i % len(dataset)]
        # up to the float32 precision of the projection
        assert torch.allclose(d["uv_gps"], d["uv"], atol=0.05), (d["uv_gps"], d["uv"])
        u, v = d["uv_gps"].round().int().tolist()
        assert d["map_mask"][v, u]
        headings.add((i % len(dataset), round(d["roll_pitch_yaw"][-1].item())))
    assert len(headings) > 2 * len(dataset)  # the augmentations were active


@pytest.mark.skipif(not CKPT.exists(), reason="needs the pretrained weights")
def test_training_step_from_pretrained(cfg):
    data = MapillaryDataModule(cfg.data)
    data.setup()
    dataset = data.dataset("train")
    batch = collate([dataset[0], dataset[1]])
    module = GenericModule.load_from_checkpoint(CKPT, strict=True, cfg=cfg)
    assert module.model.conf.gps_chunk_radius == 5
    module.train()
    assert not any(
        m.training
        for m in module.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(device)
    batch = module.transfer_batch_to_device(batch, torch.device(device), 0)
    optimizer = module.configure_optimizers()["optimizer"]
    values = []
    for _ in range(4):  # overfit the same batch
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            loss = module.model.loss(module(batch), batch)["total"].mean()
        optimizer.zero_grad()
        loss.backward()
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
        values.append(loss.item())
    print("losses", values)
    assert values[-1] < values[0]
