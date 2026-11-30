"""The tracker: once the grounder has found the element, follow it in every new frame (~3 ms) by template matching.

Grey + normalised correlation: robust to the element dimming/highlighting (hover, pressed, success states).
For tasks where COLOUR is the distinguishing feature (e.g. "the green target" among red ones) use ColorTracker in
board.py, which matches absolute colour (squared difference).
"""
import cv2


class Tracker:
    def __init__(self, scale=0.5, pad=4):
        self.scale, self.pad, self.tmpl = scale, pad, None

    def reset(self, gray, box):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        H, W = gray.shape
        x0, y0, x1, y1 = max(0, x0 - self.pad), max(0, y0 - self.pad), min(W, x1 + self.pad), min(H, y1 + self.pad)
        self.tmpl = cv2.resize(gray[y0:y1, x0:x1], None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.off = (box[0] - x0, box[1] - y0)
        self.size = (box[2] - box[0], box[3] - box[1])

    def update(self, gray):
        """-> (new box, match score 0..1). A low score means the element changed or vanished: ground again."""
        small = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        th, tw = self.tmpl.shape
        if th < 3 or tw < 3 or th >= small.shape[0] or tw >= small.shape[1]:
            return None, 0.0
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(small, self.tmpl, cv2.TM_CCOEFF_NORMED))
        x0, y0 = loc[0] / self.scale + self.off[0], loc[1] / self.scale + self.off[1]
        return (x0, y0, x0 + self.size[0], y0 + self.size[1]), score
