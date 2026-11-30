"""Demo-video helpers: a step list header and an H.264 MP4 writer (plays inline on Discord)."""
import cv2
import numpy as np


def draw_cursor(img, x, y, down):
    """Viewer-only arrow (BGR image, tip at x, y; red while the button is held). Never shown to the model."""
    pts = np.array([[0, 0], [0, 22], [6, 16], [10.5, 25], [14, 23.4], [9.6, 14.6], [18, 14.6]]) + [x, y]
    pts = pts.round().astype(np.int32)
    cv2.fillPoly(img, [pts], (45, 24, 224) if down else (17, 17, 17), lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (255, 255, 255), 2, lineType=cv2.LINE_AA)

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, WHITE, GREY, MAGENTA = (90, 200, 90), (245, 245, 245), (130, 130, 130), (255, 0, 255)


def header(width, steps, current, done, status=""):
    """RGB header image. steps: list of instruction strings; current: index being worked on (or len = all done);
    done: list of bools. Done steps are green with a tick, the current one white with an arrow, later ones grey."""
    row_h, pad = 34, 12
    h = pad * 2 + row_h * len(steps) + (28 if status else 0)
    img = np.full((h, width, 3), 22, np.uint8)
    for i, s in enumerate(steps):
        y = pad + row_h * i + 24
        if done[i]:
            col = GREEN
            cv2.line(img, (16, y - 8), (22, y - 2), col, 3, cv2.LINE_AA); cv2.line(img, (22, y - 2), (34, y - 16), col, 3, cv2.LINE_AA)
        elif i == current:
            col = WHITE
            cv2.arrowedLine(img, (14, y - 8), (34, y - 8), col, 3, cv2.LINE_AA, tipLength=0.45)
        else:
            col = GREY
        cv2.putText(img, f"Step {i + 1}:  {s}", (46, y), FONT, 0.78, col, 2, cv2.LINE_AA)
    if status:
        cv2.putText(img, status, (46, h - 14), FONT, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    return img


class Video:
    """Collects RGB frames of a fixed width; pads height to a constant so the MP4 has one size."""
    def __init__(self, path, fps=15):
        self.path, self.fps, self.frames = path, fps, []

    def add(self, rgb, n=1):
        for _ in range(max(1, int(n))):
            self.frames.append(rgb)

    def save(self, max_width=1280):
        if not self.frames:
            return
        H = max(f.shape[0] for f in self.frames); W = self.frames[0].shape[1]
        s = min(1.0, max_width / W)
        ow, oh = int(W * s) // 2 * 2, int(H * s) // 2 * 2
        out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"avc1"), self.fps, (ow, oh))
        for f in self.frames:
            if f.shape[0] < H:
                f = np.vstack([f, np.full((H - f.shape[0], W, 3), 22, np.uint8)])
            out.write(cv2.resize(f, (ow, oh), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        out.release()
        return ow, oh, len(self.frames)
