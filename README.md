# click-agent

Type an instruction, and the cursor moves there and clicks it, in real time, on your Mac.

<p align="center"><img src="docs/app_store_two_steps.gif" width="640" alt="Clicking Work, then Microsoft Outlook, in the real macOS App Store"></p>
<p align="center"><sub>The real App Store app on a Mac. The agent gets one step at a time: "Click Work", and only once that is done, "Click Microsoft Outlook". Real speed.</sub></p>

<p align="center"><img src="docs/moving_green_target.gif" width="640" alt="Chasing a moving green target among moving red ones"></p>
<p align="center"><sub>"Click the green target": every target moves (~105 px/s), and the board keeps moving while the model thinks. 10/10 in testing.</sub></p>

This repo is the small runnable version. The model, how it was trained and the full results are on Hugging Face:
**[tanaysingh1/click-policy-v5](https://huggingface.co/tanaysingh1/click-policy-v5)**.

## How it works

<p align="center"><img src="docs/how_it_works.svg" width="760" alt="Instruction and screenshot go to the grounder, which gives a box; a tracker follows the box every frame; the click policy moves the mouse"></p>

Three parts, each doing one job:

| Part | Job | How often | Cost |
|---|---|---|---|
| **Grounder**, [UI-Venus-1.5-2B](https://huggingface.co/inclusionAI/UI-Venus-1.5-2B) (off the shelf) | reads the instruction and the screenshot and returns the **box** of the element to click | once per step, and again only if the tracker loses the element | ~0.9 s |
| **Tracker**, OpenCV template matching | finds that element again in every new frame, so the box follows it if it moves | every frame | ~3 ms |
| **Click policy v5** (ours, 260M) | sees the screenshot with its own cursor and the box drawn in, and outputs the next mouse move and button state | every frame, 15 per second | ~36 ms |

Why split it: understanding *any* instruction needs a model that has seen millions of real screens, and those models
are too slow to run every frame (0.4 to 0.9 s on a Mac). Moving smoothly onto a target, even a moving one, needs a fast
model that looks again every frame. So the slow model decides **what**, once, and the fast one handles **how**,
continuously. The policy never reads the instruction: the drawn box is its only target signal.

A step is **done** when a mouse press and a release both land inside the box.

## Run it

Needs an Apple-silicon Mac (the grounder runs on the GPU through [MLX](https://github.com/ml-explore/mlx)) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tanaysingh1/click-agent && cd click-agent
uv sync
uv run playwright install chromium
```

The first run downloads the click policy (~420 MB) from Hugging Face and the grounder (~1.8 GB).

**1. A web page** (headless browser; a window shows what happens):
```bash
uv run python -m clickagent.web --url https://example.com/ --say "Click Learn more"
uv run python -m clickagent.web --url https://news.ycombinator.com/ --say "Click login" --video hn.mp4
```

**2. A real app window on your Mac:**
```bash
uv run python -m clickagent.desktop --app "App Store" --say "Click Arcade" "Click Categories"
uv run python -m clickagent.desktop --app "App Store" --say "Click Arcade" --dry-run     # only shows where it would click
```
This moves your real mouse. The first time, macOS needs to give your terminal app **Screen Recording** and
**Accessibility** permission (System Settings → Privacy & Security). Safety rails:
- it only sees the one app window (captured by window id, so nothing else on your screen is read);
- it only presses when that app's window is the topmost window under the cursor;
- **touch the mouse and it stops**;
- `--avoid "the Get button for X"` marks something it must never press;
- try `--dry-run` first on anything that matters.

**3. The moving-targets board:**
```bash
uv run python -m clickagent.board --show                     # live window
uv run python -m clickagent.board --speed 10 --red 12 --show  # faster, more decoys
uv run python -m clickagent.board --video green.mp4
```

Every command also takes `--video out.mp4` to save a recording with the steps listed on top.

## Use it from Python

```python
from clickagent.model import Policy
from clickagent.weights import default_checkpoint
from clickagent.grounder import Grounder

policy = Policy.from_checkpoint(default_checkpoint())   # click policy v5 (config is inside the checkpoint)
grounder = Grounder()                                    # UI-Venus-1.5-2B, MLX
box, raw, seconds = grounder.box(pil_screenshot, "Click the search field")
```
`clickagent/web.py` is a complete, short control loop to copy from.

## What to expect

Measured on one Apple M-series laptop:

| | Result |
|---|---|
| Policy clicks the boxed element (simulator, 900 test episodes) | **~99%** |
| Grounder, 25 instructions on 8 real websites, full resolution | **25/25** |
| example.com, "Click Learn more" (real link followed) | 3/3 |
| macOS App Store: Arcade, Categories, Work, Microsoft Outlook | 4/4 steps |
| Green target among 7 moving red ones, ~105 px/s | 10/10 |
| Time per frame | ~53 ms in a Mac app window, ~65 ms in the headless browser (budget 67 ms at 15 fps) |

Known limits:
- The grounder is the ceiling: if it boxes the wrong thing, the policy confidently clicks the wrong thing. It scores ~93% on the ScreenSpot-v2 benchmark and ~58% on the harder ScreenSpot-Pro (dense professional apps).
- The tracker can lose an element that is covered or changes a lot; the grounder is then asked again (~0.9 s pause).
- 15 fps is not much headroom in the browser (the screenshot itself takes ~20 ms); the drawing for the live window and video adds a little more.
- One click per step: no typing, scrolling or dragging yet.
- Tested on a handful of real apps and sites, not a benchmark of them.

## Credits

[SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) (the policy's backbone),
[UI-Venus-1.5](https://huggingface.co/inclusionAI/UI-Venus-1.5-2B) (the grounder),
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm), and the ideas in
[ShowUI-π](https://arxiv.org/abs/2512.24965), [SmolVLA](https://arxiv.org/abs/2506.01844) and [π0](https://arxiv.org/abs/2410.24164).
Apache-2.0.
