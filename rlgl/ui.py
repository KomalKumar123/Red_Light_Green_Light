"""Drawing helpers: anti-aliased text via Pillow, batched once per frame."""
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # pragma: no cover
    Image = None

FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
             Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental")]
FONT_FILES = {
    "regular": ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"],
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"],
}

WHITE = (255, 255, 255)
GREY = (160, 160, 170)
DIM = (110, 110, 120)
GREEN = (60, 200, 90)
RED = (50, 50, 235)
AMBER = (0, 180, 255)
BLUE = (230, 160, 60)
PANEL_BG = (28, 24, 22)
CARD_BG = (44, 38, 35)

PLAYER_COLORS = [(255, 170, 60), (90, 220, 255), (255, 110, 200), (120, 255, 160),
                 (80, 160, 255), (210, 140, 255), (255, 230, 120), (170, 255, 255),
                 (140, 200, 120), (200, 200, 255)]


class Text:
    """Collects text draws and renders them in one Pillow pass."""
    _cache = {}

    def __init__(self):
        self.ops = []

    @classmethod
    def font(cls, size, weight="regular"):
        key = (size, weight)
        if key not in cls._cache:
            f = None
            if Image is not None:
                for d in FONT_DIRS:
                    for name in FONT_FILES[weight]:
                        p = d / name
                        if p.exists():
                            f = ImageFont.truetype(str(p), size)
                            break
                    if f:
                        break
                if f is None:
                    try:
                        f = ImageFont.load_default(size)
                    except TypeError:
                        f = ImageFont.load_default()
            cls._cache[key] = f
        return cls._cache[key]

    def size(self, text, size, weight="regular"):
        f = self.font(size, weight)
        if f is None:
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 2)
            return w, h
        x0, y0, x1, y1 = f.getbbox(text)
        return x1 - x0, y1 - y0

    def add(self, text, xy, size=20, color=WHITE, weight="regular", anchor="la"):
        self.ops.append((str(text), (int(xy[0]), int(xy[1])), size, color, weight, anchor))

    _patches = {}

    @classmethod
    def _patch(cls, text, size, color, weight):
        """Rendered text as (BGR, alpha, x_offset, y_offset), cached."""
        key = (text, size, color, weight)
        p = cls._patches.get(key)
        if p is None:
            f = cls.font(size, weight)
            x0, y0, x1, y1 = f.getbbox(text)
            w, h = max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)
            im = Image.new("L", (w, h), 0)
            ImageDraw.Draw(im).text((-x0 + 1, -y0 + 1), text, font=f, fill=255)
            alpha = np.asarray(im, np.float32)[..., None] / 255.0
            bgr = np.empty((h, w, 3), np.float32)
            bgr[:] = color
            p = (bgr, alpha, x0 - 1, y0 - 1, x1 - x0, f.getmetrics())
            if len(cls._patches) > 3000:
                cls._patches.clear()
            cls._patches[key] = p
        return p

    def render(self, img):
        if not self.ops:
            return img
        if Image is None or self.font(20) is None:
            for text, (x, y), size, color, _, _ in self.ops:
                cv2.putText(img, text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 30,
                            color, 2, cv2.LINE_AA)
            self.ops = []
            return img
        H, W = img.shape[:2]
        for text, (x, y), size, color, weight, anchor in self.ops:
            if not text.strip():
                continue
            bgr, alpha, ox, oy, tw, (asc, desc) = self._patch(text, size, color, weight)
            if anchor == "mm":
                x, y = x - tw // 2, y - (asc + desc) // 2
            x, y = x + ox, y + oy
            h, w = alpha.shape[:2]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            a = alpha[y1 - y:y2 - y, x1 - x:x2 - x]
            roi = img[y1:y2, x1:x2].astype(np.float32)
            img[y1:y2, x1:x2] = (roi * (1 - a) + bgr[y1 - y:y2 - y, x1 - x:x2 - x] * a).astype(np.uint8)
        self.ops = []
        return img


def rounded_rect(img, p1, p2, color, radius=10, thickness=-1):
    x1, y1 = map(int, p1)
    x2, y2 = map(int, p2)
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def blend_rect(img, p1, p2, color, alpha=0.6):
    x1, y1 = max(0, int(p1[0])), max(0, int(p1[1]))
    x2, y2 = min(img.shape[1], int(p2[0])), min(img.shape[0], int(p2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def meter(img, x, y, w, h, value, threshold=1.0):
    """Horizontal motion meter; value is a ratio of the threshold."""
    rounded_rect(img, (x, y), (x + w, y + h), (60, 60, 60), h // 2)
    v = float(np.clip(value / (1.5 * threshold), 0, 1))
    if v > 0:
        col = GREEN if value < 0.6 * threshold else AMBER if value < threshold else RED
        rounded_rect(img, (x, y), (x + max(h, int(w * v)), y + h), col, h // 2)
    tx = x + int(w / 1.5)
    cv2.line(img, (tx, y - 2), (tx, y + h + 2), WHITE, 1)
