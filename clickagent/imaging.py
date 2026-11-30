"""Letterboxing (ShowUI-pi's resize_with_pad): fit a screenshot inside the model's H x W frame with its exact aspect
ratio, anchored top-left, padding the rest with black. Used identically by prep_images, training, the simulator
(via the stored fit sizes) and the live demo.

Coordinates: everything (state, labels) stays in 0..1 of the PAGE. A page point (x, y) sits in the model image at
pixel (x * fit_w, y * fit_h), i.e. at (x * fit_w / W, y * fit_h / H) in 0..1 of the frame.
"""

import numpy as np
from PIL import Image


def letterbox(im, hw):
    """PIL image -> (uint8 array (3, H, W), (fit_h, fit_w)) with the page scaled to fit and padded bottom/right."""
    H, W = hw
    w0, h0 = im.size
    s = min(W / w0, H / h0)
    fw, fh = min(W, max(1, round(w0 * s))), min(H, max(1, round(h0 * s)))
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(im.convert("RGB").resize((fw, fh), Image.BICUBIC), (0, 0))
    return np.asarray(canvas).transpose(2, 0, 1).copy(), (fh, fw)
