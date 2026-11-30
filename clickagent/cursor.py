"""Draw a mouse cursor into screenshots, identically in training, the simulator and the live demo.

v3 puts the cursor in the image (as in ShowUI-pi's screen recordings) so "how far is the cursor from the button"
becomes a visual comparison. We always draw it ourselves at the known cursor position, so it never depends on
whether the OS screenshot includes a cursor.

Images are uint8 tensors (B, 3, H, W) at model resolution; positions are (B, 2) in 0..1 (the arrow's tip).
"""

import numpy as np
import torch
from PIL import Image, ImageDraw

# classic arrow pointer, tip at (0, 0), in "model pixels" (at 640x384 a 1280px-wide page is scaled by 0.5, so this
# is ~2x the size of a real cursor on that page: big enough to be unmistakable at 16px patches)
_ARROW = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]


def _sprite(scale=1.0):
    pts = [(x * scale + 1, y * scale + 1) for x, y in _ARROW]
    w, h = int(13 * scale) + 3, int(21 * scale) + 3
    fill = Image.new("L", (w, h), 0)
    ImageDraw.Draw(fill).polygon(pts, fill=255)
    outline = Image.new("L", (w, h), 0)
    ImageDraw.Draw(outline).polygon(pts, outline=255, fill=0)
    big = Image.new("L", (w, h), 0)
    ImageDraw.Draw(big).polygon(pts, fill=255, outline=255)
    f = np.asarray(fill) > 0
    o = (np.asarray(big) > 0) & ~f | (np.asarray(outline) > 0)
    return torch.from_numpy(f), torch.from_numpy(o)


_FILL, _OUTLINE = _sprite()


def draw_cursor(imgs, pos):
    """imgs uint8 (B,3,H,W) -> new uint8 tensor with a black arrow (white outline) whose tip is at pos (B,2) in 0..1."""
    out = imgs.clone()
    B, _, H, W = out.shape
    fill, outline = _FILL.to(out.device), _OUTLINE.to(out.device)
    sh, sw = fill.shape
    tip = (pos.float() * torch.tensor([W, H], device=pos.device)).round().long().cpu().tolist()
    for b, (x, y) in enumerate(tip):
        x0, y0 = x - 1, y - 1                        # sprite has a 1px margin before the tip
        xs, ys = max(x0, 0), max(y0, 0)
        xe, ye = min(x0 + sw, W), min(y0 + sh, H)
        if xs >= xe or ys >= ye:
            continue
        f = fill[ys - y0 : ye - y0, xs - x0 : xe - x0]
        o = outline[ys - y0 : ye - y0, xs - x0 : xe - x0]
        region = out[b, :, ys:ye, xs:xe]
        region[:, o] = 255
        region[:, f] = 0
    return out
