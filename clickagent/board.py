"""Demo video: one green target among moving red targets; the agent must click the green one.

Grounder (UI-Venus-1.5-2B) finds it once; the board KEEPS MOVING while the grounder thinks (those frames are in the
video); a colour template tracker follows it every frame; the v5 policy chases the drawn box at 15 Hz.
The board advances one step per control frame (speeds are px per 15 Hz step), so the video plays in real time.

  uv run python -m clickagent.board --show            # live window
  uv run python -m clickagent.board --video green.mp4
"""
import argparse
import base64
import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from .model import Policy, frames_uint8
from .weights import default_checkpoint
from .grounder import INSTRUCTION, Grounder
from .overlay import draw_cursor
from .overlay import Video, header

BOARD = (Path(__file__).resolve().parent / "assets" / "board.html").as_uri()


class ColorTracker:
    """Template matching on half-size COLOUR frames by squared difference (absolute colour counts; a correlation
    score normalised per channel cannot tell a red ring from a green one)."""
    def __init__(self, scale=0.5, pad=4):
        self.scale, self.pad = scale, pad

    def reset(self, rgb, box):
        H, W = rgb.shape[:2]
        x0, y0 = max(0, int(box[0]) - self.pad), max(0, int(box[1]) - self.pad)
        x1, y1 = min(W, int(box[2]) + self.pad), min(H, int(box[3]) + self.pad)
        self.tmpl = cv2.resize(rgb[y0:y1, x0:x1], None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.off, self.size = (box[0] - x0, box[1] - y0), (box[2] - box[0], box[3] - box[1])

    def update(self, rgb):
        small = cv2.resize(rgb, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(small, self.tmpl, cv2.TM_SQDIFF_NORMED)
        mn, _, loc, _ = cv2.minMaxLoc(r)
        score = 1.0 - mn
        x0, y0 = loc[0] / self.scale + self.off[0], loc[1] / self.scale + self.off[1]
        return (x0, y0, x0 + self.size[0], y0 + self.size[1]), score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="local checkpoint (default: download from Hugging Face)")
    ap.add_argument("--say", default="Click the green target")
    ap.add_argument("--red", type=int, default=7)
    ap.add_argument("--speed", type=float, default=7, help="px per 15 Hz step (7 = 105 px/s)")
    ap.add_argument("--size", type=int, default=70)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--hz", type=float, default=15)
    ap.add_argument("--max-seconds", type=float, default=10)
    ap.add_argument("--video", default=None)
    ap.add_argument("--show", action="store_true", help="live window on screen")
    args = ap.parse_args()
    W, H = 1280, 800
    dev, dt = "mps", torch.float16
    pol = Policy.from_checkpoint(args.ckpt or default_checkpoint()).to(dev, dt).eval()
    ids, mask = pol.backbone.tokenize([INSTRUCTION], dev)
    grounder = Grounder()
    video = Video(args.video, fps=int(args.hz)) if args.video else None
    steps, results = [args.say], []
    last_show = [time.perf_counter()]

    def out(img_rgb, n=1):
        """send a composed frame to the video and/or the live window (paced at the control rate)."""
        if video is not None:
            video.add(img_rgb, n)
        if args.show:
            for _ in range(n):
                cv2.imshow("click agent - live", img_rgb[:, :, ::-1]); cv2.waitKey(1)
                wait = 1 / args.hz - (time.perf_counter() - last_show[0])
                if wait > 0:
                    time.sleep(wait)
                last_show[0] = time.perf_counter()

    def frame(arr, box, x, y, down, done_flag, status):
        img = np.ascontiguousarray(arr[:, :, ::-1])
        if box is not None:
            cv2.rectangle(img, (int(box[0]) - 4, int(box[1]) - 4), (int(box[2]) + 4, int(box[3]) + 4), (255, 0, 255), 3)
        draw_cursor(img, x * W, y * H, down)
        return np.vstack([header(W, steps, 1 if done_flag else 0, [done_flag], status), img[:, :, ::-1]])

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": W, "height": H})
        cdp = page.context.new_cdp_session(page)
        grab = lambda: np.asarray(Image.open(io.BytesIO(base64.b64decode(
            cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 90})["data"]))).convert("RGB").resize((W, H)))
        for ep in range(args.episodes):
            page.goto(f"{BOARD}?seed={args.seed + ep}&red={args.red}&speed={args.speed}&size={args.size}")
            rng = np.random.default_rng(args.seed + ep)
            x, y, button = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9)), 0.0
            page.mouse.move(x * W, y * H)
            arr = grab()
            if args.show:
                out(frame(arr, None, x, y, False, False, "grounder: finding the target..."))
            box, raw, g_s = grounder.box(Image.fromarray(arr), args.say)
            gx, gy, gw, gh = page.evaluate("window.__green()")
            truth = (gx, gy, gx + gw, gy + gh)
            ok_ground = box is not None and truth[0] <= (box[0] + box[2]) / 2 <= truth[2] and truth[1] <= (box[1] + box[3]) / 2 <= truth[3]
            print(f"ep {ep + 1}: grounder {g_s * 1000:.0f} ms -> {raw.strip()!r}  (on the green target: {ok_ground})", flush=True)
            tracker = ColorTracker(); tracker.reset(arr, box)
            # the world keeps moving while the grounder thinks: advance it by the same number of 15 Hz steps
            for _ in range(round(g_s * args.hz)):
                page.evaluate("window.__step()")
                if video is not None or args.show:
                    out(frame(grab(), None, x, y, False, False, "grounder: finding the target (board keeps moving)..."))
            done, press_in, frame_ms, lost, off_green = False, False, [], 0, 0
            for f in range(int(args.max_seconds * args.hz)):
                t0 = time.perf_counter()
                if button == 0:
                    page.evaluate("window.__step()")
                arr = grab()
                tb, score = tracker.update(arr)
                if score < 0.5:
                    lost += 1
                box = tb
                gx, gy, gw, gh = page.evaluate("window.__green()")
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                off_green += not (gx <= cx <= gx + gw and gy <= cy <= gy + gh)
                b01 = torch.tensor([[box[0] / W, box[1] / H, box[2] / W, box[3] / H]], device=dev)
                with torch.no_grad():
                    u8, fit = frames_uint8([Image.fromarray(arr)], pol.img_hw, pol.letterbox)
                    pix = pol.pixels(u8.to(dev), torch.tensor([[x, y]], device=dev), fit.to(dev), b01).to(dt)
                    pre = pol.prefix(pol.backbone.encode_images(pix), ids, mask)
                    a = pol.sample(*pre, torch.tensor([[button, x, y]], device=dev, dtype=dt), steps=4)[0, 0].float().cpu()
                x, y = pol.apply_action(torch.tensor([[x, y]]), a[None])[0].tolist()
                page.mouse.move(x * W, y * H)
                inside = box[0] <= x * W <= box[2] and box[1] <= y * H <= box[3]
                nb = 1.0 if a[2] > 0 else 0.0
                if nb and not button:
                    page.mouse.down(); press_in = inside
                released = bool(button and not nb)
                if released:
                    page.mouse.up()
                button = nb
                frame_ms.append((time.perf_counter() - t0) * 1000)
                if video is not None or args.show:
                    out(frame(arr, box, x, y, bool(button), False, "model: chasing the box (15 fps)"))
                if released and press_in and inside:
                    done = True; break
            clicked = page.evaluate("window.__clicked")
            hit = done and clicked == "green"
            results.append(hit)
            if video is not None or args.show:
                msg = "done: clicked the green target" if hit else f"missed (clicked: {clicked})"
                out(frame(grab(), None, x, y, False, hit, msg), n=int(1.5 * args.hz))
            print(f"ep {ep + 1}: {'HIT green' if hit else 'MISS'} (page says clicked={clicked}) after {len(frame_ms)} frames; "
                  f"compute median {np.median(frame_ms):.0f} ms; tracker weak {lost}, box NOT on green in {off_green}/{len(frame_ms)} frames", flush=True)
        browser.close()
    print(f"green hits {sum(results)}/{len(results)}")
    if video is not None:
        print("saved", args.video, video.save())


if __name__ == "__main__":
    main()
