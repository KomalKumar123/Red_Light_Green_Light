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
# (file, variable-font style) in order of preference. Bahnschrift is the DIN
# road-sign face that ships with Windows 10/11; others are fallbacks.
FONT_FILES = {
    "display": [("bahnschrift.ttf", "Bold Condensed"), ("ARIALNB.TTF", None),
                ("DejaVuSansCondensed-Bold.ttf", None), ("segoeuib.ttf", None), ("arialbd.ttf", None)],
    "bold": [("bahnschrift.ttf", "SemiBold SemiCondensed"), ("segoeuib.ttf", None),
             ("DejaVuSans-Bold.ttf", None), ("arialbd.ttf", None)],
    "regular": [("bahnschrift.ttf", "SemiCondensed"), ("segoeui.ttf", None),
                ("DejaVuSans.ttf", None), ("arial.ttf", None)],
}

# BGR. Road-signal palette: asphalt, signal lamps, road-marking yellow.
WHITE = (240, 242, 245)
GREY = (170, 172, 176)
DIM = (105, 107, 112)
INK = (14, 14, 16)
ASPHALT = (24, 23, 22)
GREEN = (95, 205, 20)        # signal green
RED = (40, 40, 230)          # signal red
AMBER = (0, 175, 255)        # signal amber
YELLOW = (0, 212, 255)       # road-marking yellow (accent)
BLUE = (230, 160, 60)
PANEL_BG = ASPHALT
CARD_BG = (40, 38, 36)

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
                for name, style in FONT_FILES.get(weight, FONT_FILES["regular"]):
                    for d in FONT_DIRS:
                        p = d / name
                        if not p.exists():
                            continue
                        f = ImageFont.truetype(str(p), size)
                        if style:
                            try:
                                f.set_variation_by_name(style)
                            except Exception:
                                pass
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
            elif anchor.startswith("r"):
                x = x - tw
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


# ---------------------------------------------------------------- signage
def corners(img, box, color, t=3, frac=0.22):
    """Tracking brackets on the four corners of a box (instead of a full rectangle)."""
    x1, y1, x2, y2 = map(int, box)
    L = int(max(12, min(x2 - x1, y2 - y1) * frac))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, t, cv2.LINE_AA)


def hazard(img, p1, p2, a=YELLOW, b=INK, w=14):
    """Diagonal hazard stripes filling a rectangle."""
    x1, y1 = max(0, int(p1[0])), max(0, int(p1[1]))
    x2, y2 = min(img.shape[1], int(p2[0])), min(img.shape[0], int(p2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    yy, xx = np.mgrid[y1:y2, x1:x2]
    on = ((xx + yy) // w) % 2 == 0
    sub = img[y1:y2, x1:x2]
    sub[on] = a
    sub[~on] = b


def keycap(img, txt, x, y, key, size=22, fg=INK, bg=YELLOW):
    """Square key label; returns its width."""
    kw, _ = txt.size(key, size, "display")
    w = max(kw + 18, size + 14)
    h = size + 12
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    txt.add(key, (x + w // 2, y + h // 2), size, fg, "display", "mm")
    return w


def bib(img, txt, x, y, number, band, w=58, h=52, state="ok"):
    """Race bib: white card, coloured top band, big black number."""
    face = {"ok": WHITE, "out": (70, 70, 78), "finished": WHITE}.get(state, WHITE)
    cv2.rectangle(img, (x, y), (x + w, y + h), face, -1)
    if state == "flagged":
        hazard(img, (x, y), (x + w, y + 10), w=7)
    else:
        cv2.rectangle(img, (x, y), (x + w, y + 9), RED if state == "out" else band, -1)
    for cx in (x + 7, x + w - 7):                       # safety-pin holes
        cv2.circle(img, (cx, y + 16), 2, (150, 150, 150), -1, cv2.LINE_AA)
    num_col = (200, 200, 205) if state == "out" else INK
    txt.add(str(number), (x + w // 2, y + 9 + (h - 9) // 2 + 1), int(h * 0.62), num_col, "display", "mm")
    if state == "out":
        cv2.line(img, (x + 6, y + h - 8), (x + w - 6, y + 14), RED, 3, cv2.LINE_AA)


def signal(img, x, y, lit, lamp=26, blink=False):
    """Horizontal traffic signal housing with red / amber / green lamps.
    lit: 'red' | 'amber' | 'green' | None. Returns the housing width."""
    pad, gap = 10, 8
    w = pad * 2 + lamp * 6 + gap * 2
    h = lamp * 2 + pad * 2
    cv2.rectangle(img, (x - 4, y - 4), (x + w + 4, y + h + 4), YELLOW, -1)    # backplate
    cv2.rectangle(img, (x, y), (x + w, y + h), (12, 12, 12), -1)
    cols = {"red": RED, "amber": AMBER, "green": GREEN}
    for i, name in enumerate(("red", "amber", "green")):
        cx = x + pad + lamp + i * (lamp * 2 + gap)
        cy = y + pad + lamp
        on = lit == name and not blink
        c = cols[name]
        if on:
            cv2.circle(img, (cx, cy), lamp, c, -1, cv2.LINE_AA)
            cv2.circle(img, (cx - lamp // 3, cy - lamp // 3), lamp // 4,
                       tuple(min(255, v + 90) for v in c), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (cx, cy), lamp, tuple(int(v * 0.16) + 14 for v in c), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), lamp, (45, 45, 45), 2, cv2.LINE_AA)
    return w + 8
