"""v5: the target is shown to the policy as a box drawn into its input image (like the cursor in v3).

The box comes from a grounding model (at run time) or from page metadata (training). It is drawn in MODEL pixels,
after letterboxing, so training and inference draw exactly the same thing:
  a magenta band (THICK px) a few px outside the element, with a 1 px white line on its inner side
  (white keeps it visible on magenta-ish pages; hollow so the element itself stays visible).
"""
import torch

MAGENTA = (255, 0, 255)
GAP, THICK = 2, 3   # model pixels (model input is 640x384, i.e. ~2 page px per model px)


def page_to_frame(box, fit, H, W):
    """box (B,4) [x0,y0,x1,y1] in 0..1 of the PAGE -> same in 0..1 of the letterboxed frame."""
    if fit is None:
        return box
    sx = fit[:, 1].to(box.dtype).to(box.device) / W
    sy = fit[:, 0].to(box.dtype).to(box.device) / H
    return box * torch.stack([sx, sy, sx, sy], 1)


def draw_box(imgs, box, fit=None):
    """imgs uint8 (B,3,H,W); box (B,4) page 0..1 (rows with box[:,0] < 0 are left unmarked). Returns a new tensor."""
    out = imgs.clone()
    B, _, H, W = out.shape
    b = page_to_frame(box.float(), fit, H, W) * torch.tensor([W, H, W, H], device=box.device, dtype=torch.float32)
    xs = torch.arange(W, device=out.device, dtype=torch.float32)[None, None, :]
    ys = torch.arange(H, device=out.device, dtype=torch.float32)[None, :, None]

    def rect(m):   # pixels inside the box grown by m
        return ((xs >= (b[:, 0] - m)[:, None, None]) & (xs <= (b[:, 2] + m)[:, None, None]) &
                (ys >= (b[:, 1] - m)[:, None, None]) & (ys <= (b[:, 3] + m)[:, None, None]))

    valid = (box[:, 0] >= 0)[:, None, None]
    white = (rect(GAP + 1) & ~rect(GAP)) & valid
    mag = (rect(GAP + 1 + THICK) & ~rect(GAP + 1)) & valid
    for c in range(3):
        ch = out[:, c]
        ch[white] = 255
        ch[mag] = MAGENTA[c]
    return out


def jitter_boxes(box, strength=0.08, shift_p=0.2, shift=0.25):
    """Training augmentation: grounder/tracker boxes are not pixel-exact (IoU ~0.8). box (B,4) page 0..1."""
    w = (box[:, 2] - box[:, 0]).clamp(min=1e-3)
    h = (box[:, 3] - box[:, 1]).clamp(min=1e-3)
    size = torch.stack([w, h, w, h], 1)
    out = box + torch.randn_like(box) * strength * size
    move = (torch.rand(box.shape[0], 1, device=box.device) < shift_p).float()
    d = (torch.rand(box.shape[0], 2, device=box.device) * 2 - 1) * shift * torch.stack([w, h], 1)
    out = out + move * torch.cat([d, d], 1)
    x0, x1 = torch.minimum(out[:, 0], out[:, 2]), torch.maximum(out[:, 0], out[:, 2])
    y0, y1 = torch.minimum(out[:, 1], out[:, 3]), torch.maximum(out[:, 1], out[:, 3])
    return torch.stack([x0, y0, x1, y1], 1).clamp(0, 1)
