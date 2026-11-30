"""Flow-matching point-and-click policy.

  screenshot ──► SmolVLM2 vision encoder + connector (frozen) ──► 64 image tokens ┐
  instruction ──► token embeddings (frozen) ───────────────────► ≤16 text tokens  ┴► first N LM layers (trained)
                                                                                         │ hidden states of every layer
  state [button,x,y] ─► state token ┐                                                    ▼
  noisy action chunk (20x4) + time ─┴─► action expert: N blocks of (self-attn, cross-attn to LM layer i, MLP)
                                                     ──► velocity (20x4)

Training: flow matching (predict the direction from a noisy chunk back to the clean one).
Inference: start from pure noise and take K Euler steps along the predicted velocity.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

from .common import ACT_DIM, CHUNK, IMG_H, IMG_W, MAX_TEXT, N_IMG_TOKENS, PIXEL_SHUFFLE, STATE_DIM, VLM_ID


class Backbone(nn.Module):
    """SmolVLM2 with the LM cut to its first `n_layers` blocks."""

    def __init__(self, n_layers=8, train_vision=False):
        super().__init__()
        vlm = AutoModelForImageTextToText.from_pretrained(VLM_ID, dtype=torch.float32)
        self.vision = vlm.model.vision_model
        self.connector = vlm.model.connector
        lm = vlm.model.text_model
        lm.layers = lm.layers[:n_layers]
        lm.config.num_hidden_layers = n_layers
        self.lm = lm
        self.n_layers = n_layers
        self.width = lm.config.hidden_size
        frozen = [*lm.embed_tokens.parameters()]
        if not train_vision:
            frozen += [*self.vision.parameters(), *self.connector.parameters()]
        for p in frozen:
            p.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(VLM_ID)

    @torch.no_grad()
    def encode_images(self, pixels):
        """No-grad image encoding (caching, simulator, demo). See encode()."""
        return self.encode(pixels)

    def encode(self, pixels):
        """pixels: (B,3,H,W) in [-1,1] -> (B, (H/64)*(W/64), 960): 512x512 -> 64 tokens, 1024x576 -> 144.

        SmolVLM2's own connector assumes a square patch grid. A 1024x576 image gives a 64x36 grid, so we do the
        same pixel shuffle by hand for a rectangle (same element order as the pretrained one, as ShowUI-pi does),
        then apply the pretrained projection.
        """
        h = self.vision(pixel_values=pixels).last_hidden_state           # (B, 36*64, 768)
        B, _, D = h.shape
        ph, pw, s = pixels.shape[-2] // 16, pixels.shape[-1] // 16, PIXEL_SHUFFLE
        x = h.view(B, ph, pw, D)
        x = x.view(B, ph, pw // s, D * s).permute(0, 2, 1, 3)
        x = x.reshape(B, pw // s, ph // s, D * s * s).permute(0, 2, 1, 3)
        x = x.reshape(B, (ph // s) * (pw // s), D * s * s)                # (B, 9*16, 768*16)
        return self.connector.modality_projection(x)                      # (B, 144, 960)

    def tokenize(self, texts, device):
        t = self.tokenizer(texts, padding="max_length", max_length=MAX_TEXT, truncation=True, return_tensors="pt")
        return t.input_ids.to(device), t.attention_mask.to(device)

    def forward(self, img_tokens, text_ids, text_mask):
        """Returns per-layer hidden states [(B,L,960)] * n_layers and the key mask (B,L)."""
        txt = self.lm.embed_tokens(text_ids)
        x = torch.cat([img_tokens.to(txt.dtype), txt], 1)
        mask = torch.cat([torch.ones(img_tokens.shape[:2], dtype=text_mask.dtype, device=x.device), text_mask], 1)
        out = self.lm(inputs_embeds=x, attention_mask=mask, output_hidden_states=True, use_cache=False)
        return list(out.hidden_states[1:]), mask.bool()


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t[:, None] * freqs[None] * 1000
    return torch.cat([ang.sin(), ang.cos()], -1)


class ExpertBlock(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, h, ctx, ctx_pad):
        x = self.n1(h)
        h = h + self.self_attn(x, x, x, need_weights=False)[0]
        h = h + self.cross_attn(self.n2(h), ctx, ctx, key_padding_mask=ctx_pad, need_weights=False)[0]
        return h + self.mlp(self.n3(h))


class Expert(nn.Module):
    def __init__(self, n_layers, ctx_dim, d=512, heads=8, ff=1536):
        super().__init__()
        self.d = d
        self.ctx_proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, d)) for _ in range(n_layers))
        self.state_in = nn.Linear(STATE_DIM, d)
        self.action_in = nn.Linear(ACT_DIM, d)
        self.action_time = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1 + CHUNK, d) * 0.02)
        self.blocks = nn.ModuleList(ExpertBlock(d, heads, ff) for _ in range(n_layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ACT_DIM))

    def project(self, hiddens):
        return [p(h) for p, h in zip(self.ctx_proj, hiddens)]

    def forward(self, ctxs, ctx_mask, state, x_t, t):
        a = self.action_in(x_t)
        te = time_embedding(t, self.d).to(a.dtype)[:, None].expand(-1, CHUNK, -1)
        a = self.action_time(torch.cat([a, te], -1))
        h = torch.cat([self.state_in(state)[:, None], a], 1) + self.pos
        pad = ~ctx_mask
        for blk, ctx in zip(self.blocks, ctxs):
            h = blk(h, ctx, pad)
        return self.out(h[:, 1:])


class Policy(nn.Module):
    def __init__(self, n_layers=8, expert_dim=512, noise_std=1.0, action_mode="delta", train_vision=False,
                 cursor=False, img_hw=(576, 1024), letterbox=False, marker=None):
        """action_mode: "delta" (v0/v1/v3: x,y = per-frame moves x ACTION_SCALE) or "absolute" (v2: positions in -1..1).
        noise_std: std of the flow-matching start noise (v0/v1/v3: 1.0, v2: 0.3).
        train_vision: vision encoder + connector are trained (v3) instead of frozen.
        cursor: the cursor is drawn into the image at the state position (v3); img_hw: model input size;
        letterbox: screenshots keep their aspect ratio inside img_hw, padded bottom/right (v3, as ShowUI-pi).
        marker: "box" = the target is drawn into the image as a box (v5; fmcua/marker.py), None = instruction only."""
        super().__init__()
        self.backbone = Backbone(n_layers, train_vision=train_vision)
        self.expert = Expert(n_layers, self.backbone.width, d=expert_dim)
        self.noise_std = noise_std
        self.action_mode = action_mode
        self.cursor = cursor
        self.img_hw = tuple(img_hw)
        self.letterbox = letterbox
        self.marker = marker
        self.config = {"n_layers": n_layers, "expert_dim": expert_dim, "noise_std": noise_std, "action_mode": action_mode,
                       "train_vision": train_vision, "cursor": cursor, "img_hw": list(self.img_hw),
                       "letterbox": letterbox, "marker": marker}

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        s = torch.load(path, map_location=map_location)
        cfg = s["config"]
        policy = cls(n_layers=cfg["n_layers"], expert_dim=cfg.get("expert_dim", 512),
                     noise_std=cfg.get("noise_std", 1.0), action_mode=cfg.get("action_mode", "delta"),
                     train_vision=cfg.get("train_vision", False), cursor=cfg.get("cursor", False),
                     img_hw=cfg.get("img_hw", (576, 1024)), letterbox=cfg.get("letterbox", False),
                     marker=cfg.get("marker"))
        missing, unexpected = policy.load_state_dict(s["model"], strict=False)
        assert not unexpected, unexpected
        must_have = ("expert.", "backbone.lm.layers.") + (("backbone.vision.", "backbone.connector.")
                                                            if cfg.get("train_vision") else ())
        assert all(not k.startswith(must_have) for k in missing), [k for k in missing if k.startswith(must_have)][:5]
        return policy

    def trainable_state_dict(self):
        """Only the weights that training changes (the frozen parts are reloaded from Hugging Face)."""
        trained = {n for n, p in self.named_parameters() if p.requires_grad} | {"backbone.lm.norm.weight"}
        return {k: v for k, v in self.state_dict().items() if k in trained}

    def pixels(self, imgs_uint8, pos=None, fit=None, box=None):
        """uint8 (B,3,H,W) at model resolution -> pixels in [-1,1], with the cursor drawn if this policy sees one.
        pos: (B,2) cursor in 0..1 of the PAGE. fit: (B,2) [fit_h, fit_w] of the letterboxed page inside the frame.
        box: (B,4) target box [x0,y0,x1,y1] in 0..1 of the PAGE, drawn if this policy uses a marker (v5)."""
        if self.marker == "box" and box is not None:
            from .marker import draw_box
            imgs_uint8 = draw_box(imgs_uint8, box.to(imgs_uint8.device), fit)
        if self.cursor:
            from .cursor import draw_cursor
            if fit is not None:
                H, W = imgs_uint8.shape[-2:]
                pos = pos * torch.stack([fit[:, 1].to(pos.dtype) / W, fit[:, 0].to(pos.dtype) / H], 1).to(pos.device)
            imgs_uint8 = draw_cursor(imgs_uint8, pos)
        return imgs_uint8.float() / 127.5 - 1

    def apply_action(self, pos, a):
        """New cursor position (n,2 in 0..1) after executing the first action a (n,4)."""
        if self.action_mode == "absolute":
            return ((a[:, :2] + 1) / 2).clamp(0, 1)
        from .common import ACTION_SCALE
        return (pos + a[:, :2] / ACTION_SCALE).clamp(0, 1)

    def plan_positions(self, pos, chunk):
        """All 20 planned cursor positions (n,20,2 in 0..1) from a chunk (n,20,4), for drawing/diagnostics."""
        if self.action_mode == "absolute":
            return ((chunk[..., :2] + 1) / 2).clamp(0, 1)
        from .common import ACTION_SCALE
        return pos[:, None] + chunk[..., :2].cumsum(1) / ACTION_SCALE

    def prefix(self, img_tokens, text_ids, text_mask):
        hiddens, mask = self.backbone(img_tokens, text_ids, text_mask)
        return self.expert.project(hiddens), mask

    def loss(self, img_tokens, text_ids, text_mask, state, actions, t=None, dim_weight=None):
        """t: optional per-example noise levels (B,); default Beta(1.5, 1). dim_weight: (4,) per action dim (v5 masks
        "done", which becomes a rule at run time). Returns (mean loss, per-dim, per-example)."""
        ctxs, mask = self.prefix(img_tokens, text_ids, text_mask)
        B = actions.shape[0]
        noise = torch.randn_like(actions) * self.noise_std
        if t is None:
            t = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(actions.device) * 0.999 + 0.001
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions   # t=1 pure noise, t=0 clean
        v = self.expert(ctxs, mask, state, x_t, t)
        err = F.mse_loss(v.float(), (noise - actions).float(), reduction="none")   # (B, CHUNK, 4)
        per_dim = err.mean((0, 1))
        if dim_weight is not None:
            w = dim_weight.to(per_dim.device, per_dim.dtype)
            return (per_dim * w).sum() / w.sum(), per_dim.detach(), err.mean((1, 2)).detach()
        return per_dim.mean(), per_dim.detach(), err.mean((1, 2)).detach()

    @torch.no_grad()
    def sample(self, ctxs, mask, state, steps=4):
        # keep the chunk being denoised in float32: absolute positions in bf16 would be rounded to ~2-5 px steps
        x = torch.randn(state.shape[0], CHUNK, ACT_DIM, device=state.device, dtype=torch.float32) * self.noise_std
        wdt = self.expert.action_in.weight.dtype      # fp32 (+autocast) in training/eval, fp16 in the Mac demo
        for i in range(steps):
            t = torch.full((state.shape[0],), 1 - i / steps, device=state.device)
            v = self.expert(ctxs, mask, state.to(wdt), x.to(wdt), t)
            x = x - v.float() / steps
        return x

    @torch.no_grad()
    def act(self, img_tokens, text_ids, text_mask, state, steps=4):
        ctxs, mask = self.prefix(img_tokens, text_ids, text_mask)
        return self.sample(ctxs, mask, state, steps)


def to_uint8(pil_images, hw=(IMG_H, IMG_W)):
    """PIL screenshots -> uint8 (B,3,H,W) at model resolution (bicubic resize; x,y coords stay aligned)."""
    import numpy as np
    arr = np.stack([np.asarray(im.convert("RGB").resize((hw[1], hw[0]), 3)) for im in pil_images])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def frames_uint8(pil_images, hw, letterbox=False):
    """PIL screenshots -> (uint8 (B,3,H,W), fit (B,2) [fit_h, fit_w] or None), exactly as prep_images makes them."""
    if not letterbox:
        return to_uint8(pil_images, hw), None
    import numpy as np
    from .imaging import letterbox as lb
    out = [lb(im, hw) for im in pil_images]
    return torch.from_numpy(np.stack([a for a, _ in out])), torch.tensor([f for _, f in out], dtype=torch.int32)


def preprocess(pil_images, device, dtype, hw=(IMG_H, IMG_W)):
    """PIL screenshots -> (B,3,H,W) normalized to [-1,1] (SmolVLM2's mean/std are 0.5). No cursor."""
    return (to_uint8(pil_images, hw).to(device).float() / 127.5 - 1).to(dtype)


assert N_IMG_TOKENS == 144
