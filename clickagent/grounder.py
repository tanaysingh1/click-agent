"""The grounder: instruction + screenshot -> box of the element to click.

UI-Venus-1.5-2B (Apache-2.0, inclusionAI), 6-bit MLX build. Runs on Apple-silicon GPUs via mlx-vlm, ~0.4-0.9 s per call
at 1288 px wide (full resolution matters on real pages: 25/25 vs ~17/25 at half width in our test).
"""
import re
import time

GROUNDER = "mlx-community/UI-Venus-1.5-2B-6bit"
INSTRUCTION = "click the target in the box"      # the policy's constant instruction (the box carries the target)


class Grounder:
    def __init__(self, model_id=GROUNDER, width=1288):
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        self.gen, self.tmpl = generate, apply_chat_template
        self.model, self.proc = load(model_id)
        self.width = width

    def box(self, img, instruction):
        """PIL screenshot -> ((x0, y0, x1, y1) in screenshot pixels or None, raw model text, seconds)."""
        W, H = img.size
        im = img.resize((self.width, round(self.width * H / W / 28) * 28))
        q = f'Output the bounding box [x1, y1, x2, y2] of the UI element for: "{instruction}"'
        prompt = self.tmpl(self.proc, self.model.config, q, num_images=1)
        t0 = time.perf_counter()
        out = self.gen(self.model, self.proc, prompt, image=[im], max_tokens=40, temperature=0.0, verbose=False).text
        dt = time.perf_counter() - t0
        # coordinates come back on a 0-1000 grid; drop the "2" in "bbox_2d"/"point_2d" before reading numbers
        n = [float(v) for v in re.findall(r"-?\d+\.?\d*", out.replace("bbox_2d", "").replace("point_2d", ""))]
        if len(n) >= 4:
            b = (n[0] / 1000 * W, n[1] / 1000 * H, n[2] / 1000 * W, n[3] / 1000 * H)
        elif len(n) >= 2:                                  # a point only: assume a small control around it
            x, y = n[0] / 1000 * W, n[1] / 1000 * H
            b = (x - 30, y - 14, x + 30, y + 14)
        else:
            return None, out, dt
        return (min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])), out, dt
