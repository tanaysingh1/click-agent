"""Run the agent on a web page (headless Chromium; a window shows what happens).

  uv run python -m clickagent.web --url https://example.com/ --say "Click Learn more"
  uv run python -m clickagent.web --url https://news.ycombinator.com/ --say "Click login" --video hn.mp4

Each instruction is handled in turn: grounder -> box -> tracker + policy at a fixed 15 Hz -> done when a press and a
release both land inside the box. Real mouse events go to the page, so links really get followed.
"""
import argparse
import base64
import io
import time

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from .grounder import INSTRUCTION, Grounder
from .model import Policy, frames_uint8
from .overlay import Video, draw_cursor, header
from .tracker import Tracker
from .weights import default_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--say", nargs="+", required=True, help="one or more instructions, done in order")
    ap.add_argument("--ckpt", default=None, help="local checkpoint (default: download from Hugging Face)")
    ap.add_argument("--hz", type=float, default=15)
    ap.add_argument("--max-seconds", type=float, default=8)
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--min-score", type=float, default=0.6, help="tracker score below this -> ground again")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--video", default=None, help="save an MP4 with the steps on top")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    W, H = map(int, args.size.split("x"))
    dev, dt = ("mps", torch.float16) if torch.backends.mps.is_available() else ("cpu", torch.float32)
    pol = Policy.from_checkpoint(args.ckpt or default_checkpoint()).to(dev, dt).eval()
    ids, mask = pol.backbone.tokenize([INSTRUCTION], dev)
    grounder = Grounder()
    rng = np.random.default_rng(args.seed)
    video = Video(args.video, fps=int(args.hz)) if args.video else None
    done_flags = [False] * len(args.say)

    def show(arr, box, x, y, down, cur, status):
        img = np.ascontiguousarray(arr[:, :, ::-1])
        if box is not None:
            cv2.rectangle(img, (int(box[0]) - 4, int(box[1]) - 4), (int(box[2]) + 4, int(box[3]) + 4), (255, 0, 255), 3)
        draw_cursor(img, x * W, y * H, down)
        out = np.vstack([header(W, args.say, cur, done_flags, status), img[:, :, ::-1]])
        if not args.no_window:
            cv2.imshow("click-agent", out[:, :, ::-1]); cv2.waitKey(1)
        if video is not None:
            video.add(out)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": W, "height": H})
        cdp = page.context.new_cdp_session(page)
        grab = lambda: np.asarray(Image.open(io.BytesIO(base64.b64decode(
            cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 90})["data"]))).convert("RGB").resize((W, H)))
        page.goto(args.url, wait_until="networkidle")
        x, y = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))
        page.mouse.move(x * W, y * H)
        for si, say in enumerate(args.say):
            arr = grab()
            show(arr, None, x, y, False, si, "grounder: finding the target...")
            box, raw, g_s = grounder.box(Image.fromarray(arr), say)
            print(f'"{say}": grounder {g_s * 1000:.0f} ms -> {raw.strip()!r}', flush=True)
            if box is None:
                print("  grounder found nothing; stopping"); break
            if video is not None:
                video.add(video.frames[-1], n=round(g_s * args.hz) - 1)     # the pause, in real time
            tracker = Tracker(); tracker.reset(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), box)
            button, press_in, done, frame_ms, regrounds = 0.0, False, False, [], 0
            next_t = time.perf_counter()
            for f in range(int(args.max_seconds * args.hz)):
                t0 = time.perf_counter()
                arr = grab()
                tb, score = tracker.update(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
                if (tb is None or score < args.min_score) and button == 0:
                    box, raw, _ = grounder.box(Image.fromarray(arr), say); regrounds += 1
                    if box is None:
                        break
                    tracker.reset(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), box); next_t = time.perf_counter()
                elif tb is not None:
                    box = tb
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
                show(arr, box, x, y, bool(button), si, "policy: moving the cursor (15 fps)")
                if released and press_in and inside:
                    done = True; break
                next_t += 1 / args.hz
                time.sleep(max(0.0, next_t - time.perf_counter()))
            done_flags[si] = done
            print(f'"{say}": {"DONE" if done else "gave up"} after {len(frame_ms)} frames; compute per frame median '
                  f'{np.median(frame_ms or [0]):.0f} ms (budget {1000 / args.hz:.0f}); re-grounds {regrounds}', flush=True)
            time.sleep(0.8)
            for _ in range(int(args.hz)):
                show(grab(), None, x, y, False, si + 1 if done else si, "done" if done else "gave up")
            if not done:
                break
        print("final page:", page.url)
        browser.close()
    if video is not None:
        print("saved", args.video, video.save())


if __name__ == "__main__":
    main()
