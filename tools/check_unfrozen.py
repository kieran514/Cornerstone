"""Before training, encoding the cached images has to match the cached features."""
import sys

import torch

sys.argv = ["x", "train", "--arm", "gt2_unf", "--seed", "99", "--steps", "10"]
exec(open("tools/selfteach.py").read().replace("__file__", "'tools/selfteach.py'").split("dict(cache=cache")[0])
model, cached = Matcher(), torch.load(OUT / "images_test.pt")
bevs, valids = torch.load(OUT / "cache_test.pt")
index = [0, 300, 700]
with torch.no_grad():
    bev, valid = encode_images(model, cached, index)
ref = bevs[index].float().cuda()
error = ((bev - ref).norm() / ref.norm()).item()
print("relative difference of the features", error)
assert error < 1e-2 and (valid.cpu() == valids[index]).all()
del model
train(args)
(OUT / "head_gt2_unf_99.pt").unlink()
print("CHECK OK")
