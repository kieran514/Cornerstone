"""Tests of the AutoCompass relative-pose losses. Run: python -m pytest tests"""

import itertools

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from test_gps_chunk import CKPT, write_synthetic_scene

from maploc.data.mapillary.dataset import MapillaryDataModule
from maploc.models.voting import (
    log_softmax_spatial,
    nll_loss_relative_pose,
    undo_augmentation,
)
from maploc.module import GenericModule


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("MGL")
    write_synthetic_scene(root, 8)
    with initialize_config_module("maploc.conf", version_base=None):
        cfg = compose(
            "autocompass_rel_3060",
            ["experiment.name=test", "data.scenes=[fake]", "data.split=null"],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.data.data_dir = str(root)
    cfg.data.loading.train.num_workers = 2
    OmegaConf.resolve(cfg)
    return cfg


def brute_force(p0, p1, du, dv, dk):
    h, w, n = p0.shape
    xy = rot = 0
    for v, u in itertools.product(range(h), range(w)):
        if 0 <= v + dv < h and 0 <= u + du < w:
            xy += p0[v, u].sum() * p1[v + dv, u + du].sum()
    for k in range(n):
        rot += p0[:, :, k].sum() * p1[:, :, (k + dk) % n].sum()
    return -xy.log(), -rot.log()


@pytest.mark.parametrize("du,dv,dk", [(0, 0, 0), (3, -2, 5), (-4, 6, -3), (-1, -5, 9)])
def test_loss_matches_brute_force(du, dv, dk):
    lp0, lp1 = log_softmax_spatial(torch.randn(2, 9, 11, 8, dtype=torch.double) * 2)
    xy, rot = nll_loss_relative_pose(lp0, lp1, (du, dv), dk * 45)
    xy_bf, rot_bf = brute_force(lp0.exp(), lp1.exp(), du, dv, dk)
    assert torch.isclose(xy, xy_bf.float(), atol=1e-4)
    assert torch.isclose(rot, rot_bf.float(), atol=1e-4)


def test_interpolation_and_masks():
    scores = torch.randn(2, 12, 12, 8) * 2
    scores[:, :3] = -np.inf
    scores.requires_grad_()
    lp0, lp1 = log_softmax_spatial(scores)
    xy, rot = nll_loss_relative_pose(lp0, lp1, (1.25, -2.5), 60)
    corners = [
        (wu * wv, nll_loss_relative_pose(lp0, lp1, (u, v), 0)[0])
        for (u, wu), (v, wv) in itertools.product(
            [(1, 0.75), (2, 0.25)], [(-3, 0.5), (-2, 0.5)]
        )
    ]
    assert torch.isclose(xy, sum(w * x for w, x in corners), atol=1e-4)
    r1, r2 = (nll_loss_relative_pose(lp0, lp1, (0, 0), a)[1] for a in (45, 90))
    assert torch.isclose(rot, r1 * 2 / 3 + r2 / 3, atol=1e-4)
    (xy + rot).backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0


def test_undo_augmentation(cfg):
    """A peak at the augmented pose has to land on the original pose."""
    data = MapillaryDataModule(cfg.data)
    data.setup()
    dataset = data.dataset("train")
    n, seen = 360, set()
    for i in range(80):
        d = dataset[i % len(dataset)]
        h, w = d["map"].shape[-2:]
        u, v = d["uv"].round().long().tolist()
        k = round(d["roll_pitch_yaw"][-1].item()) % n
        volume = torch.zeros(h, w, n)
        volume[v, u, k] = 1
        out = undo_augmentation(volume, d["aug_rot90"], d["aug_flip"])
        v, u, k = (x.item() for x in torch.where(out))
        assert np.allclose([u, v], d["uv_north"].numpy(), atol=0.51 + 1e-3)
        assert abs((k - d["yaw_north"].item() + 180) % 360 - 180) <= 0.51
        seen.add((d["aug_rot90"], d["aug_flip"]))
    assert {r for r, _ in seen} == {0, 1, 2, 3} and {f for _, f in seen} == {0, 1, 2}


@pytest.mark.skipif(not CKPT.exists() or not torch.cuda.is_available(), reason="needs the pretrained weights and a GPU")
def test_training_step_from_pretrained(cfg):
    data = MapillaryDataModule(cfg.data)
    data.setup()
    batch = next(iter(data.train_dataloader()))
    assert len(batch["image"]) == 2 and batch["index"][0] != batch["index"][1]
    module = GenericModule.load_from_checkpoint(CKPT, strict=True, cfg=cfg)
    assert module.model.conf.relative_pose_loss
    assert module.model.conf.gps_chunk_radius is None
    module.train().cuda()
    batch = module.transfer_batch_to_device(batch, torch.device("cuda"), 0)
    optimizer = module.configure_optimizers()["optimizer"]
    values = []
    for _ in range(4):
        with torch.autocast("cuda", torch.bfloat16):
            losses = module.model.loss(module(batch), batch)
        optimizer.zero_grad()
        losses["total"].mean().backward()
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
        values.append({k: round(v.mean().item(), 3) for k, v in losses.items()})
    print("losses", values)
    assert values[-1]["total"] < values[0]["total"]
