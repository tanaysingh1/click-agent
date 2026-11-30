"""Instruction -> click on a REAL macOS app window: grounder + tracker + v5 policy at 15 Hz, moving the real mouse.

SEES ONLY THE WINDOW: captures the app window's own pixels by window id (other windows on top never appear).
ACTS ONLY ON THE WINDOW: the cursor is confined to the window's rectangle, and before every press/release it checks
that the topmost window under the cursor is the app's window; if anything else is there, it stops without clicking.
KILL SWITCH: if you move the mouse yourself, the cursor is no longer where the agent put it -> it stops at once.
One click per instruction, then it stops.

  uv run python -m clickagent.desktop --app "App Store" --say "Click Arcade" "Click Categories"
Needs Screen Recording + Accessibility permission for the terminal app.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import Quartz
import torch
from PIL import Image

from .model import Policy, frames_uint8
from .weights import default_checkpoint
from .grounder import INSTRUCTION, Grounder
from .tracker import Tracker
from .overlay import draw_cursor
from .overlay import Video, header


def seg_dist(p, a, b):
    """Distance from point p to segment a-b (the cursor may still be between the last two commanded points)."""
    p, a, b = np.asarray(p, float), np.asarray(a, float), np.asarray(b, float)
    d = b - a; t = 0.0 if not d.any() else float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1))
    return float(np.linalg.norm(p - (a + t * d)))


def on_screen():
    return Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                                             Quartz.kCGNullWindowID)        # front-to-back order


def window_info(app):
    w = [w for w in on_screen() if w.get("kCGWindowOwnerName") == app and w.get("kCGWindowLayer") == 0]
    if not w:
        raise SystemExit(f"no on-screen window for {app!r}")
    b = dict(w[0]["kCGWindowBounds"])
    return int(b["X"]), int(b["Y"]), int(b["Width"]), int(b["Height"]), w[0]["kCGWindowNumber"]


def capture(wid, W, H):
    """Only this window's pixels (even if something covers it)."""
    img = Quartz.CGWindowListCreateImage(Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, wid,
                                         Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution)
    w, h, bpr = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img), Quartz.CGImageGetBytesPerRow(img)
    buf = np.frombuffer(Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img)), np.uint8)
    arr = buf.reshape(h, bpr // 4, 4)[:, :w, [2, 1, 0]]            # BGRA -> RGB
    im = Image.fromarray(np.ascontiguousarray(arr))
    return im if im.size == (W, H) else im.resize((W, H))


_main = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
SCREEN = (_main.size.width, _main.size.height)


def topmost_owner(x, y):
    """Owner app of the frontmost visible window under the global point (x, y)."""
    for w in on_screen():
        b = w["kCGWindowBounds"]
        full = b["X"] <= 0 and b["Y"] <= 0 and b["Width"] >= SCREEN[0] and b["Height"] >= SCREEN[1]
        if w.get("kCGWindowAlpha", 1) == 0 or w.get("kCGWindowLayer", 0) >= 25 or (w.get("kCGWindowLayer", 0) > 0 and full):
            continue                       # invisible overlays, system HUD layers, the Dock's full-screen catcher
        if b["X"] <= x < b["X"] + b["Width"] and b["Y"] <= y < b["Y"] + b["Height"]:
            return w.get("kCGWindowOwnerName")
    return None


def mouse_pos():
    p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return p.x, p.y


def mouse(kind, x, y):
    t = {"move": Quartz.kCGEventMouseMoved, "drag": Quartz.kCGEventLeftMouseDragged,
         "down": Quartz.kCGEventLeftMouseDown, "up": Quartz.kCGEventLeftMouseUp}[kind]
    ev = Quartz.CGEventCreateMouseEvent(None, t, (x, y), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="local checkpoint (default: download from Hugging Face)")
    ap.add_argument("--app", default="App Store")
    ap.add_argument("--say", nargs="+", required=True, help="one or more instructions, run in order")
    ap.add_argument("--hz", type=float, default=15)
    ap.add_argument("--max-seconds", type=float, default=8)
    ap.add_argument("--min-score", type=float, default=0.6)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--video", default=None, help="save an MP4 with the step list on top")
    ap.add_argument("--avoid", default=None, help='safety: a thing the agent must never press, e.g. "the Get button for X"')
    ap.add_argument("--dry-run", action="store_true", help="ground + show the box, move nothing")
    args = ap.parse_args()

    subprocess.run(["open", "-a", args.app]); time.sleep(1.5)
    dev, dt = "mps", torch.float16
    pol = Policy.from_checkpoint(args.ckpt or default_checkpoint()).to(dev, dt).eval()
    ids, mask = pol.backbone.tokenize([INSTRUCTION], dev)
    grounder = Grounder()
    gif = []
    video = Video(args.video, fps=int(args.hz)) if args.video else None
    steps_done = [False] * len(args.say)

    def frame_with_header(arr_rgb, box, x, y, down, cur, status=""):
        img = np.ascontiguousarray(arr_rgb[:, :, ::-1])
        if box is not None:
            cv2.rectangle(img, (int(box[0]) - 4, int(box[1]) - 4), (int(box[2]) + 4, int(box[3]) + 4), (255, 0, 255), 3)
        if x is not None:
            draw_cursor(img, x * img.shape[1], y * img.shape[0], down)
        return np.vstack([header(img.shape[1], args.say, cur, steps_done, status), img[:, :, ::-1]])

    for si, say in enumerate(args.say):
        subprocess.run(["open", "-a", args.app]); time.sleep(0.8)
        X, Y, W, H, wid = window_info(args.app)
        grab = lambda: capture(wid, W, H)
        shot = grab()
        if video is not None:
            mx0, my0 = mouse_pos()
            cx0, cy0 = float(np.clip((mx0 - X) / W, 0, 1)), float(np.clip((my0 - Y) / H, 0, 1))
        box, raw, g_s = grounder.box(shot, say)
        avoid = None
        if args.avoid:
            avoid, _, g2 = grounder.box(shot, args.avoid); g_s += g2
            print(f"  no-press zone ({args.avoid}): {None if avoid is None else [round(v) for v in avoid]}", flush=True)
        if video is not None:                                  # real time: show the grounder's pause as it happened
            video.add(frame_with_header(np.asarray(shot), None, cx0, cy0, False, si, "grounder: finding the target..."),
                      n=round(g_s * args.hz))
        print(f'"{say}": grounder {g_s * 1000:.0f} ms -> {raw.strip()!r} box {None if box is None else [round(v) for v in box]}', flush=True)
        if box is None:
            continue
        if args.dry_run:
            img = np.asarray(shot).copy()
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 0, 255), 3)
            out = f"dry_{say.replace(' ', '_')}.jpg"; Image.fromarray(img).save(out); print("  saved", out); continue
        tracker = Tracker(); tracker.reset(cv2.cvtColor(np.asarray(shot), cv2.COLOR_RGB2GRAY), box)
        mx, my = mouse_pos()                                  # start from wherever the real cursor is
        x, y = float(np.clip((mx - X) / W, 0.02, 0.98)), float(np.clip((my - Y) / H, 0.02, 0.98))
        mouse("move", X + x * W, Y + y * H)
        for _ in range(20):                                   # let macOS apply the move before the kill-switch check
            mx, my = mouse_pos()
            if abs(mx - (X + x * W)) <= 2 and abs(my - (Y + y * H)) <= 2:
                break
            time.sleep(0.01)
        button, press_in, done, frame_ms, regrounds, why, strikes = 0.0, False, False, [], 0, "", 0
        prev_cmd = (X + x * W, Y + y * H)
        period, next_t = 1.0 / args.hz, time.perf_counter()
        for f in range(int(args.max_seconds * args.hz)):
            t0 = time.perf_counter()
            px_, py_ = mouse_pos()
            off = seg_dist((px_, py_), prev_cmd, (X + x * W, Y + y * H)) > 12
            strikes = strikes + 1 if off else 0          # two frames in a row: a late-applied event can't do that
            if strikes >= 2:
                why = f"you moved the mouse -> stopped (cursor {px_:.0f},{py_:.0f} vs agent {X + x * W:.0f},{Y + y * H:.0f})"; break
            shot = grab(); arr = np.asarray(shot)
            tb, score = tracker.update(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
            if tb is None or score < args.min_score:
                if button == 0:
                    box, raw, g_s = grounder.box(shot, say); regrounds += 1
                    if box is None:
                        why = "target lost"; break
                    tracker.reset(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), box); next_t = time.perf_counter()
            else:
                box = tb
            b01 = torch.tensor([[box[0] / W, box[1] / H, box[2] / W, box[3] / H]], device=dev)
            with torch.no_grad():
                u8, fit = frames_uint8([shot], pol.img_hw, pol.letterbox)
                pix = pol.pixels(u8.to(dev), torch.tensor([[x, y]], device=dev), fit.to(dev), b01).to(dt)
                pre = pol.prefix(pol.backbone.encode_images(pix), ids, mask)
                a = pol.sample(*pre, torch.tensor([[button, x, y]], device=dev, dtype=dt), steps=4)[0, 0].float().cpu()
            prev_cmd = (X + x * W, Y + y * H)
            x, y = pol.apply_action(torch.tensor([[x, y]]), a[None])[0].tolist()
            gx, gy = X + x * W, Y + y * H
            nb = 1.0 if a[2] > 0 else 0.0
            mouse("drag" if button else "move", gx, gy)
            inside = box[0] <= x * W <= box[2] and box[1] <= y * H <= box[3]
            if nb != button and topmost_owner(gx, gy) != args.app:
                why = f"another window ({topmost_owner(gx, gy)}) is under the cursor -> stopped without clicking"
                if button:
                    mouse("up", gx, gy)
                break
            if nb and not button and avoid is not None and avoid[0] - 6 <= x * W <= avoid[2] + 6 and avoid[1] - 6 <= y * H <= avoid[3] + 6:
                why = "press would land in the no-press zone -> stopped without clicking"; break
            if nb and not button:
                mouse("down", gx, gy); press_in = inside
            released = bool(button and not nb)
            if released:
                mouse("up", gx, gy)
            button = nb
            frame_ms.append((time.perf_counter() - t0) * 1000)
            if args.gif:
                img = np.ascontiguousarray(arr[:, :, ::-1])
                cv2.rectangle(img, (int(box[0]) - 4, int(box[1]) - 4), (int(box[2]) + 4, int(box[3]) + 4), (255, 0, 255), 2)
                draw_cursor(img, x * W, y * H, bool(button))
                bar = np.full((40, W, 3), 24, np.uint8)
                cv2.putText(bar, f'"{say}"', (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
                gif.append(cv2.resize(np.vstack([img, bar]), (W // 2, (H + 40) // 2), interpolation=cv2.INTER_AREA)[:, :, ::-1])
            if video is not None:
                video.add(frame_with_header(arr, box, x, y, bool(button), si, "model: moving the cursor (15 fps)"))
            if released and press_in and inside:
                done = True; break
            next_t += period
            time.sleep(max(0.0, next_t - time.perf_counter()))
        fm = np.array(frame_ms or [0.0])
        print(f'"{say}": {"DONE" if done else "STOPPED " + (why or "timeout")} after {len(frame_ms)} frames; compute/frame '
              f'median {np.median(fm):.0f} ms, p90 {np.percentile(fm, 90):.0f} ms (budget {1000 / args.hz:.0f}); re-grounds {regrounds}', flush=True)
        if args.gif:
            time.sleep(0.6)
            end = np.asarray(grab())
            gif += [cv2.resize(np.vstack([end, np.full((40, W, 3), 24, np.uint8)]), (W // 2, (H + 40) // 2))] * 12
        steps_done[si] = done
        if video is not None:
            time.sleep(0.5)
            end = np.asarray(grab())
            msg = "done" if done else f"stopped: {why or 'timeout'}"
            video.add(frame_with_header(end, None, x, y, False, si + 1 if done else si, msg), n=int(1.2 * args.hz))
        if not done:
            break
        if why.startswith(("you moved", "another window")):
            break
        time.sleep(1.0)
    if video is not None:
        print("saved", args.video, video.save())
    if args.gif and gif:
        ims = [Image.fromarray(g).quantize(colors=128, method=Image.Quantize.FASTOCTREE) for g in gif]
        ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=int(1000 / args.hz), loop=0, optimize=True)
        print("saved", args.gif)


if __name__ == "__main__":
    main()
