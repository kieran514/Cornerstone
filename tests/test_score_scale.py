"""The match scores should not depend on the batch size. Runs on the CPU."""

import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from maploc.models.orienternet import OrienterNet


def make_model(score_batch_size):
    with initialize_config_module("maploc.conf", version_base=None):
        overrides = ["experiment.name=test", "model.num_rotations=8"]
        overrides.append(f"model.score_batch_size={score_batch_size}")
        cfg = compose("autocompass_gps_3060", overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.model.image_encoder.backbone.pretrained = False
    OmegaConf.resolve(cfg)
    return OrienterNet(cfg.model).eval()


@pytest.mark.parametrize("name", ["autocompass_gps_3060", "autocompass_rel_3060"])
def test_configs_use_the_official_scale(name):
    with initialize_config_module("maploc.conf", version_base=None):
        assert compose(name, ["experiment.name=x"]).model.score_batch_size == 4


def test_score_scale():
    torch.manual_seed(0)
    f_bev, f_map = torch.randn(4, 8, 64, 129), torch.randn(4, 8, 64, 64)
    valid = torch.rand(1, 64, 129).expand(4, -1, -1) > 0.0
    confidence = torch.rand(4, 64, 129)

    def scores(model, n):
        return model.exhaustive_voting(f_bev[:n], f_map[:n], valid[:n], confidence[:n])

    official, fixed = make_model("null"), make_model(4)
    # The official scale depends on the batch size, ours matches it for a batch of 4.
    assert torch.allclose(scores(official, 1)[0], 4 * scores(official, 4)[0], atol=1e-4)
    for n in (1, 2, 4):
        assert torch.allclose(scores(fixed, n), scores(official, 4)[:n], atol=1e-5)
