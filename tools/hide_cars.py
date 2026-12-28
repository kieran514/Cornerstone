"""Blur every vehicle and person in photos we show: number plates and faces go with them.
hide_cars.py OUT_DIR PHOTO...   writes blurred copies under the same names; IN PLACE if OUT_DIR is '.'"""
import sys; from pathlib import Path
import cv2, numpy as np
KINDS = (1, 2, 3, 4, 6, 8)  # person, bicycle, car, motorcycle, bus, truck


def hide(im, boxes):
    """im with each box (x0, y0, x1, y1) blurred so hard that no writing survives, fading out softly round it"""
    H, W = im.shape[:2]; out = im.copy()
    for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4):
        w, h = x1 - x0, y1 - y0; m = 0.06 * max(w, h) + 3; a, b, c, d = int(max(0, x0 - 2 * m)), int(max(0, y0 - 2 * m)), int(min(W, x1 + 2 * m)), int(min(H, y1 + 2 * m))
        if c - a < 2 or d - b < 2: continue
        q = out[b:d, a:c]; s = max(4.0, 0.055 * max(w, h)); soft = cv2.GaussianBlur(q, (0, 0), s); k = np.zeros(q.shape[:2], np.float32); cv2.rectangle(k, (int(x0 - m) - a, int(y0 - m) - b), (int(x1 + m) - a, int(y1 + m) - b), 1.0, -1); k = np.maximum(cv2.GaussianBlur(k, (0, 0), m / 2), 0)[..., None]
        yy, xx = np.mgrid[b:d, a:c]; k[(xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)] = 1; out[b:d, a:c] = (q * (1 - k) + soft * k).round().astype(np.uint8)
    return out


if __name__ == "__main__":
    import torch; from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights as WT
    net = fasterrcnn_resnet50_fpn(weights=WT.COCO_V1, min_size=800, max_size=1400).eval().cuda(); O, F = sys.argv[1], [Path(f) for f in sys.argv[2:]]; n = 0
    if O != ".": Path(O).mkdir(parents=True, exist_ok=True)
    for i in range(0, len(F), 4):
        ims = [cv2.imread(str(f)) for f in F[i : i + 4]]
        with torch.no_grad(): R = net([torch.from_numpy(q[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255 for q in ims])
        for f, q, r in zip(F[i : i + 4], ims, R):
            b = r["boxes"].cpu().numpy()[np.isin(r["labels"].cpu().numpy(), KINDS) & (r["scores"].cpu().numpy() > 0.2)]; n += len(b); cv2.imwrite(str(f if O == "." else Path(O) / f.name), hide(q, b), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(len(F), "photos,", n, "people and vehicles blurred")
