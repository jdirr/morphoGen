"""The demonstration video of morphoGen (tools/video): its segments drawn frame by frame
and encoded by ffmpeg.

    python tools/video/compose.py tools/video/out/frames tools/video/out/terminal.json \\
        -o tools/video/out/morphogen.mp4

The shots of the interface are those of capture.js: screenshots of the page, with the key
frames of the camera and of the pointer, drawn here in a window (the camera eased between
its key frames, the pointer and its clicks drawn over the page). The other segments are
drawn here: the gallery of the models, the title, the command line (its commands run for
real by make_video.py) and the call to try it. 1080 x 1350 pixels (4:5: the feed of
LinkedIn on a phone and on a desktop), 30 frames per second, H.264 without sound (the
feed plays videos muted: every word is on the screen).

``--still T`` writes the frame at T seconds as a PNG instead of the video, to check a
frame without encoding it all.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import subprocess
import sys
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "docs" / "_static" / "gallery"


def model_count() -> int:
    """The number of models that the documentation describes, as its pages and the README
    count them: the rows of the tables of models of docs/models.md (one less than the
    registry while ``voronoi`` and ``laguerre`` share a row; test_doc_pages checks the same)."""
    rows, in_table = 0, False
    for line in (ROOT / "docs" / "models.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| Model | Description |"):
            in_table = True
        elif not line.startswith("|"):
            in_table = False
        elif in_table and not line.startswith("|---"):
            rows += 1
    return rows


W, H, FPS = 1080, 1350, 30

# The colours of the documentation site and of the posters of the releases
NAVY = (31, 78, 121)  # #1f4e79
DEEP = (22, 50, 78)  # #16324e
PAPER = (236, 236, 230)  # #ecece6
RED = (214, 96, 77)  # #d6604d
CORAL = (232, 128, 108)  # the red, lighter, for small text on the navy
WHITE = (255, 255, 255)
MUTED = (178, 196, 214)

# The window that shows the interface: its content has the shape of capture.js's camera
WIN_X, WIN_Y, WIN_W = 24, 268, 1032
CHROME = 44
CONTENT_H = 920
WIN_H = CHROME + CONTENT_H
RADIUS = 16

FONT_FILES = {
    "display": ["InterDisplay-Bold.otf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
    "bold": ["Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
    "semibold": ["Inter-SemiBold.otf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
    "medium": ["Inter-Medium.otf", "Inter-Regular.otf", "DejaVuSans.ttf"],
    "regular": ["Inter-Regular.otf", "DejaVuSans.ttf"],
    "mono": ["JetBrainsMono-Regular.ttf", "DejaVuSansMono.ttf"],
    "monobold": ["JetBrainsMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
}
RAW = ["-liga", "-calt"]  # no ligatures in the terminal: its text is that of the programs
FONT_DIRS = [
    Path("/usr/share/fonts"),
    Path.home() / ".fonts",
    Path("/Library/Fonts"),
    Path("C:/Windows/Fonts"),
]


@cache
def font_path(kind: str) -> str:
    for name in FONT_FILES[kind]:
        for folder in FONT_DIRS:
            if folder.is_dir():
                found = next(iter(folder.rglob(name)), None)
                if found:
                    return str(found)
    raise FileNotFoundError(f"no font for {kind}: {FONT_FILES[kind]}")


@cache
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path(kind), size)


def ease(u: float) -> float:
    """Cubic ease in and out of [0, 1]."""
    u = min(1.0, max(0.0, u))
    return 4 * u**3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def ease_out(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


def keyed(keys: list[dict], t: float, fields: tuple[str, ...]) -> tuple[float, ...]:
    """The values of `fields` at time t between key frames (eased between two keys)."""
    if t <= keys[0]["t"]:
        return tuple(keys[0][f] for f in fields)
    for a, b in itertools.pairwise(keys):
        if a["t"] <= t < b["t"]:
            u = ease((t - a["t"]) / (b["t"] - a["t"]))
            return tuple(a[f] + (b[f] - a[f]) * u for f in fields)
    return tuple(keys[-1][f] for f in fields)


def with_alpha(image: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.999:
        return image
    out = image.copy()
    a = out.getchannel("A").point(lambda v: int(v * alpha))
    out.putalpha(a)
    return out


def paste(base: Image.Image, image: Image.Image, xy, alpha: float = 1.0) -> None:
    if alpha <= 0.001:
        return
    base.alpha_composite(with_alpha(image, alpha), (round(xy[0]), round(xy[1])))


@lru_cache(maxsize=512)
def text_image(text: str, kind: str, size: int, fill=WHITE, tracking: float = 0.0) -> Image.Image:
    """A line of text on a transparent image, its ink from x = 0 and its baseline at the
    ascent of the font (so that lines of one font align)."""
    f = font(kind, size)
    ascent, descent = f.getmetrics()
    if tracking:
        widths = [f.getlength(c) for c in text]
        width = int(sum(widths) + tracking * max(0, len(text) - 1)) + 4
    else:
        width = int(f.getlength(text)) + 4
    image = Image.new("RGBA", (max(1, width), ascent + descent + 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if tracking:
        x = 0.0
        for c, w in zip(text, widths, strict=False):
            draw.text((x, 0), c, font=f, fill=fill)
            x += w + tracking
    else:
        draw.text((0, 0), text, font=f, fill=fill)
    return image


def wrap(text: str, kind: str, size: int, width: int) -> list[str]:
    f = font(kind, size)
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if f.getlength(trial) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


@cache
def background() -> Image.Image:
    """The navy of the site, a little lighter at the bottom, with a soft light at the top."""
    y = np.linspace(0, 1, H)[:, None, None]
    top, bottom = np.array(DEEP, float), np.array(NAVY, float)
    rgb = top + (bottom - top) * y**1.3
    x = np.linspace(-1, 1, W)[None, :, None]
    glow = np.exp(-((x * 0.9) ** 2) - ((y - 0.08) / 0.35) ** 2) * 18
    rgb = np.clip(rgb + glow, 0, 255).astype(np.uint8)
    rgb = np.broadcast_to(rgb, (H, W, 3)).copy()
    return Image.fromarray(rgb, "RGB").convert("RGBA")


def rounded_mask(size, radius, top=True, bottom=True, scale=4) -> Image.Image:
    w, h = size
    big = Image.new("L", (w * scale, h * scale), 0)
    d = ImageDraw.Draw(big)
    d.rounded_rectangle(
        (0, 0, w * scale - 1, h * scale - 1),
        radius * scale,
        fill=255,
        corners=(top, top, bottom, bottom),
    )
    return big.resize(size, Image.Resampling.LANCZOS)


@cache
def shadow(size, radius, blur=28, opacity=0.55, spread=0) -> Image.Image:
    w, h = size
    pad = blur * 3
    image = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (pad - spread, pad - spread, pad + w + spread, pad + h + spread),
        radius,
        fill=int(255 * opacity),
    )
    image.putalpha(mask.filter(ImageFilter.GaussianBlur(blur)))
    return image


# -- the logo of morphoGen (docs/_static/logo.svg: a periodic cell of a random medium) --------


@cache
def logo(size: int) -> Image.Image:
    s = 8  # supersampling
    n = size * s
    k = n / 64.0
    image = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    cell = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(cell)
    d.rounded_rectangle((4 * k, 4 * k, 60 * k, 60 * k), 9 * k, fill=PAPER)
    for cx, cy, r in [(23, 26, 11), (46, 43, 9), (58, 15, 8), (2, 15, 8), (21, 60, 8), (21, 4, 8)]:
        d.ellipse(((cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k), fill=NAVY)
    d.ellipse(((41 - 5) * k, (20 - 5) * k, (41 + 5) * k, (20 + 5) * k), fill=RED)
    clip = Image.new("L", (n, n), 0)
    ImageDraw.Draw(clip).rounded_rectangle((4 * k, 4 * k, 60 * k, 60 * k), 9 * k, fill=255)
    image.paste(cell, (0, 0), clip)
    ImageDraw.Draw(image).rounded_rectangle(
        (4 * k, 4 * k, 60 * k, 60 * k), 9 * k, outline=NAVY, width=int(2.5 * k)
    )
    return image.resize((size, size), Image.Resampling.LANCZOS)


# -- the pointer -------------------------------------------------------------------------

ARROW = [(0, 0), (0, 15.5), (3.8, 12.0), (6.4, 18.0), (9.0, 16.9), (6.5, 11.1), (11.4, 11.1)]


@lru_cache(maxsize=64)
def pointer(height: int) -> Image.Image:
    s = 8
    k = height * s / 18.0
    pad = 6 * s
    w, h = int(12 * k) + 2 * pad, int(18.5 * k) + 2 * pad
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pts = [(pad + x * k, pad + y * k) for x, y in ARROW]
    shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shade).polygon([(x + 1.2 * k, y + 1.8 * k) for x, y in pts], fill=(0, 0, 0, 90))
    shade = shade.filter(ImageFilter.GaussianBlur(1.6 * k))
    image.alpha_composite(shade)
    d = ImageDraw.Draw(image)
    d.polygon(pts, fill=(20, 20, 20, 255))
    inner = [(pad + x * k, pad + y * k) for x, y in _inset(ARROW, 1.25)]
    d.polygon(inner, fill=(255, 255, 255, 255))
    return image.resize((w // s, h // s), Image.Resampling.LANCZOS)


def _inset(points, amount):
    """The polygon moved inwards by `amount` (its edges offset along their normals)."""
    n = len(points)
    area = sum(
        points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
        for i in range(n)
    )
    sign = 1 if area > 0 else -1
    lines = []
    for i in range(n):
        (x0, y0), (x1, y1) = points[i], points[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        nx, ny = -dy / length * sign, dx / length * sign
        lines.append(((x0 + nx * amount, y0 + ny * amount), (dx, dy)))
    out = []
    for i in range(n):
        (p, d1), (q, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            out.append(q)
            continue
        t = ((q[0] - p[0]) * d2[1] - (q[1] - p[1]) * d2[0]) / den
        out.append((p[0] + d1[0] * t, p[1] + d1[1] * t))
    return out


def draw_click(layer: Image.Image, x: float, y: float, age: float) -> None:
    """The ring of a click, `age` seconds after it."""
    if not 0 <= age < 0.5:
        return
    u = age / 0.5
    r = 10 + 30 * ease_out(u)
    a = int(200 * (1 - u))
    s = 4
    size = int(2 * (r + 6))
    ring = Image.new("RGBA", (size * s, size * s), (0, 0, 0, 0))
    ImageDraw.Draw(ring).ellipse(
        (s * 6, s * 6, s * (size - 6), s * (size - 6)),
        outline=(*RED, a),
        width=int(4 * s),
        fill=(*RED, a // 4),
    )
    ring = ring.resize((size, size), Image.Resampling.LANCZOS)
    layer.alpha_composite(ring, (int(x - size / 2), int(y - size / 2)))


# -- the band of the captions --------------------------------------------------------------


def caption_layer(base: Image.Image, captions: list[dict], t: float) -> None:
    """The kicker and the caption at the top, those of the time t: the old caption fades
    out, then the new one comes up; a kicker that stays stays still."""
    current = None
    for i, c in enumerate(captions):
        if c["t"] <= t:
            current = i
    if current is None:
        return
    c = captions[current]
    previous = captions[current - 1] if current > 0 else None
    age = t - c["t"]
    if previous is not None and previous["text"] == c["text"] and previous["kicker"] == c["kicker"]:
        draw_kicker(base, c, 1.0)
        draw_text(base, c, 1.0, 0)
        return
    same_kicker = previous is not None and previous["kicker"] == c["kicker"]
    if previous is not None and age < 0.16:
        draw_text(base, previous, 1 - age / 0.16, 0)
        if not same_kicker:
            draw_kicker(base, previous, 1 - age / 0.16)
    u = ease_out((age - 0.12) / 0.32) if previous is not None else ease_out(age / 0.35)
    draw_kicker(base, c, 1.0 if same_kicker else u)
    draw_text(base, c, u, 16 * (1 - u))


def draw_kicker(base, c, alpha):
    if c.get("kicker") and alpha > 0:
        paste(base, text_image(c["kicker"], "semibold", 27, CORAL, tracking=3.2), (52, 62), alpha)


def draw_text(base, c, alpha, rise):
    if alpha <= 0:
        return
    y = 108 + rise
    for line in wrap(c["text"], "display", 58, W - 104)[:2]:
        paste(base, text_image(line, "display", 58), (52, y), alpha)
        y += 70


def footer(base: Image.Image, t_global: float, total: float, alpha: float = 1.0) -> None:
    paste(base, logo(40), (52, 1270), alpha)
    paste(base, text_image("morphoGen", "semibold", 30), (104, 1271), alpha)
    note = text_image("free and open source", "medium", 26, MUTED)
    paste(base, note, (W - 52 - note.width, 1275), alpha)
    # the progress of the video, a thin line at the very bottom
    bar = Image.new("RGBA", (W, 6), (255, 255, 255, 28))
    ImageDraw.Draw(bar).rectangle((0, 0, int(W * min(1.0, t_global / total)), 6), fill=(*RED, 255))
    paste(base, bar, (0, H - 6), alpha)


# -- the window ------------------------------------------------------------------------------


@cache
def window_frame(dark: bool = False) -> tuple[Image.Image, Image.Image]:
    """The chrome of the window (its bar with three dots) and the mask of its content."""
    chrome = Image.new("RGBA", (WIN_W, WIN_H), (0, 0, 0, 0))
    bar_colour = (28, 40, 54) if dark else (232, 234, 237)
    mask = rounded_mask((WIN_W, WIN_H), RADIUS)
    fill = Image.new("RGBA", (WIN_W, WIN_H), (*bar_colour, 255))
    chrome.paste(fill, (0, 0), mask)
    d = ImageDraw.Draw(chrome)
    for i, colour in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        cx, cy, r = 24 + i * 22, CHROME // 2, 7
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=colour)
    content_mask = rounded_mask((WIN_W, CONTENT_H), RADIUS, top=False)
    return chrome, content_mask


def address_bar(chrome: Image.Image, text: str, dark: bool = False) -> Image.Image:
    out = chrome.copy()
    d = ImageDraw.Draw(out)
    x0, x1 = 100, WIN_W - 100
    pill = (255, 255, 255) if not dark else (40, 55, 72)
    d.rounded_rectangle((x0, 8, x1, CHROME - 8), 9, fill=pill)
    label = text_image(text, "medium", 19, (90, 98, 110) if not dark else MUTED)
    out.alpha_composite(label, (int((x0 + x1 - label.width) / 2), 11))
    return out


def window(
    base: Image.Image, content: Image.Image, address: str, dy: float = 0, dark=False
) -> None:
    chrome, mask = window_frame(dark)
    sh = shadow((WIN_W, WIN_H), RADIUS, blur=26, opacity=0.5)
    pad = (sh.width - WIN_W) // 2
    base.alpha_composite(sh, (WIN_X - pad, int(WIN_Y + 14 + dy) - pad))
    frame = address_bar(chrome, address, dark)
    body = content.convert("RGBA")
    body.putalpha(mask)
    frame.alpha_composite(body, (0, CHROME))
    base.alpha_composite(frame, (WIN_X, int(WIN_Y + dy)))


# -- the segments ------------------------------------------------------------------------------


class Segment:
    duration: float = 0.0
    fade_in: float = 0.4  # the crossfade with the segment before
    footer: bool = True

    def render(self, t: float) -> Image.Image:  # an RGBA image W x H
        raise NotImplementedError


class Gallery(Segment):
    """The opening: the models of the gallery, tiles that come one after the other, and the
    hook over them."""

    #: the renders of docs/_static/gallery, in the order of the grid
    NAMES = tuple(
        """
        voronoi tpms trabecular_bone woven_textile concrete strut_lattice nacre
        food_chocolate spinodoid defective_polycrystal osteons hierarchy coated_spheres
        random_walk_fibers superalloy level_set_foam armour_sandwich reaction_diffusion
        widmanstatten delaunay_network tpms_layers seeded_laguerre menger_sponge
        food_coffee_bed columnar_dendrites hierarchical_lattice crossed_lamellar jacks
        cox_nanocomposite geodesic_voronoi interlocked_icosahedra harmonic long_fibers
        titanium_lamellar random_lattice coextruded_wire ferrite_pearlite rock_cracks
        osteomorphic dense_packing lath_martensite seeded_matrix strand equiaxed_dendrites
        hierarchy_fabric nested_grains vascular_tree graded_lattice
        """.split()
    )

    def __init__(self, duration: float, captions: list[dict]):
        self.duration = duration
        self.captions = captions
        self.fade_in = 0.0
        cols, rows = 6, 8
        self.tile = 188
        rng = random.Random(7)
        order = list(range(cols * rows))
        rng.shuffle(order)
        self.tiles = []
        for i, name in enumerate(self.NAMES[: cols * rows]):
            path = GALLERY / f"{name}.png"
            if not path.is_file():
                continue
            im = Image.open(path).convert("RGBA")
            im.thumbnail((self.tile - 12, self.tile - 12), Image.Resampling.LANCZOS)
            col, row = i % cols, i // cols
            cx = (col + 0.5) * self.tile - (cols * self.tile - W) / 2 + (row % 2) * 0
            cy = (row + 0.5) * self.tile - (rows * self.tile - H) / 2
            self.tiles.append((im, cx, cy, order.index(i) / (cols * rows)))
        self.footer = False

    def render(self, t: float) -> Image.Image:
        base = background().copy()
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        zoom = 1.10 - 0.10 * ease(t / self.duration)
        for im, cx, cy, delay in self.tiles:
            u = 1.0 if delay < 0.75 else ease_out((t - (delay - 0.75) * 2.0) / 0.45)
            if u <= 0:
                continue
            s = zoom * (0.82 + 0.18 * u)
            w, h = max(1, int(im.width * s)), max(1, int(im.height * s))
            tile = im.resize((w, h), Image.Resampling.BILINEAR)
            x = W / 2 + (cx - W / 2) * zoom - w / 2
            y = H / 2 + (cy - H / 2) * zoom - h / 2
            paste(layer, tile, (x, y), u)
        base.alpha_composite(layer)
        # a dark band under the hook, then its words
        band = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(band)
        top, bottom = 430, 920
        for y in range(top - 160, bottom + 160):
            edge = min(1.0, (y - (top - 160)) / 160, ((bottom + 160) - y) / 160)
            d.line([(0, y), (W, y)], fill=(*DEEP, int(225 * max(0.0, edge))))
        paste(base, band, (0, 0), 1.0)
        for c in self.captions:
            age = t - c["t"]
            if age < 0:
                continue
            u = 1.0 if c["t"] <= 0 else ease_out(age / 0.45)
            image = text_image(
                c["text"],
                c.get("font", "display"),
                c["size"],
                c.get("fill", WHITE),
                tracking=c.get("tracking", 0),
            )
            paste(base, image, ((W - image.width) / 2, c["y"] + 18 * (1 - u)), u)
        return base


class Title(Segment):
    def __init__(self, duration: float):
        self.duration = duration
        self.footer = False

    def render(self, t: float) -> Image.Image:
        base = background().copy()
        u = ease_out(t / 0.6)
        size = int(230 * (0.92 + 0.08 * u))
        mark = logo(size)
        paste(base, mark, ((W - size) / 2, 360 + (230 - size) / 2), u)
        name = text_image("morphoGen", "display", 124)
        v = ease_out((t - 0.25) / 0.5)
        paste(base, name, ((W - name.width) / 2, 640 + 14 * (1 - v)), v)
        w_ = ease_out((t - 0.55) / 0.5)
        for i, line in enumerate(
            ["Virtual microstructures for the", "mechanics and physics of materials"]
        ):
            image = text_image(line, "medium", 44, PAPER)
            paste(base, image, ((W - image.width) / 2, 812 + 56 * i + 12 * (1 - w_)), w_)
        z = ease_out((t - 0.9) / 0.5)
        line = text_image(
            "Python package  ·  command line  ·  graphical interface", "medium", 29, MUTED
        )
        paste(base, line, ((W - line.width) / 2, 960), z)
        return base


class GuiShot(Segment):
    """A shot of capture.js: the page in the window, the camera and the pointer eased."""

    def __init__(self, folder: Path, name: str, tail: float = 0.0, enter: bool = False):
        self.folder = Path(folder)
        data = json.loads((self.folder / f"{name}.json").read_text())
        self.data = data
        self.duration = data["duration"] + tail
        self.scale = data["scale"]
        self.view = data["viewport"]
        self.aspect = data["aspect"]
        self.frames = data["frames"]
        self.times = [f["t"] for f in self.frames]
        self.enter = enter
        self.fade_in = 0.45 if enter else 0.0
        self._cache = (None, None)
        self._view = (None, None)

    def image(self, t: float) -> tuple[Image.Image, str]:
        i = max(0, np.searchsorted(self.times, t + 1e-6, side="right") - 1)
        frame = self.frames[i]
        key = frame["img"]
        if self._cache[0] != key:
            self._cache = (key, Image.open(self.folder / key).convert("RGB"))
        url = frame["url"].split("://", 1)[-1]
        return self._cache[1], url

    def render(self, t: float) -> Image.Image:
        base = background().copy()
        page, url = self.image(t)
        cx, cy, cw = keyed(self.data["camera"], t, ("x", "y", "w"))
        ch = cw / self.aspect
        s = self.scale
        box = ((cx - cw / 2) * s, (cy - ch / 2) * s, (cx + cw / 2) * s, (cy + ch / 2) * s)
        key = (self._cache[0], tuple(round(v, 3) for v in box))
        if self._view[0] != key:
            view = page.resize(
                (WIN_W, CONTENT_H), Image.Resampling.LANCZOS, box=box, reducing_gap=3.0
            )
            self._view = (key, view.convert("RGBA"))
        content = self._view[1].copy()
        # the pointer and its clicks, from the coordinates of the page to those of the window
        zoom = WIN_W / cw

        def to_window(x, y):
            return (x - (cx - cw / 2)) * zoom, (y - (cy - ch / 2)) * zoom

        for click in self.data["clicks"]:
            age = t - click["t"]
            if 0 <= age < 0.5:
                draw_click(content, *to_window(click["x"], click["y"]), age)
        px, py = keyed(self.data["cursor"], t, ("x", "y"))
        wx, wy = to_window(px, py)
        pressed = any(0 <= t - c["t"] < 0.12 for c in self.data["clicks"])
        height = int(min(44, max(26, 21 * zoom)) * (0.88 if pressed else 1.0))
        arrow = pointer(height)
        pad = 6 * height / 18
        content.alpha_composite(arrow, (int(wx - pad), int(wy - pad)))
        for badge in self.data.get("badges", []):
            if badge["t"] <= t < badge["until"]:
                u = min(ease_out((t - badge["t"]) / 0.25), ease_out((badge["until"] - t) / 0.25))
                draw_badge(content, badge["seconds"], u)
        dy = 0.0
        if self.enter:
            dy = 70 * (1 - ease_out(t / 0.6))
        window(base, content, url, dy)
        caption_layer(base, self.data["captions"], t)
        return base


def draw_badge(content: Image.Image, seconds: float, alpha: float) -> None:
    """How long the computation took: its wait is cut from the video."""
    if seconds < 10:
        text = f"computed in {seconds:.1f} s"
    elif seconds < 90:
        text = f"computed in {seconds:.0f} s"
    else:
        minutes, rest = divmod(round(seconds), 60)
        text = f"computed in {minutes} min {rest:02d} s"
    label = text_image(text, "semibold", 24, WHITE)
    w, h = label.width + 64, 46
    pill = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(pill)
    d.rounded_rectangle((0, 0, w - 1, h - 1), h // 2, fill=(16, 36, 58, 225))
    # a stopwatch
    d.ellipse((16, 12, 38, 34), outline=(*CORAL, 255), width=3)
    d.line((27, 23, 27, 16), fill=(*CORAL, 255), width=3)
    d.line((24, 9, 30, 9), fill=(*CORAL, 255), width=3)
    pill.alpha_composite(label, (48, 9))
    paste(content, pill, (WIN_W - w - 22, CONTENT_H - h - 22), alpha)


class Terminal(Segment):
    """The command line: commands typed, their outputs (those of real runs, make_video.py)."""

    def __init__(self, script: list[dict], captions: list[dict], tail: float = 1.2):
        self.captions = captions
        self.size = 23
        self.line_h = 34
        self.left = 30
        f = font("mono", self.size)
        self.char_w = f.getlength("M")
        self.columns = int((WIN_W - 2 * self.left) // self.char_w)
        self.rows = int((CONTENT_H - 40) // self.line_h)
        self.fade_in = 0.4
        # the events: (time, kind, text); a prompt waits after each output
        events, badges, t = [(0.3, "prompt", "")], [], 0.3
        self.lit: list[tuple[float, list[str]]] = []
        for step in script:
            if "pause" in step:
                t += step["pause"]
                continue
            if "caption" in step:
                at = 0.0 if not captions else t  # the first one from the start
                captions.append(
                    {"t": at, "kicker": step.get("kicker", ""), "text": step["caption"]}
                )
                continue
            t += step.get("before", 0.35)
            cps = step.get("cps", 36)
            for i, ch in enumerate(step["cmd"]):
                events.append((t + i / cps, "type", ch))
            t += len(step["cmd"]) / cps + step.get("enter", 0.3)
            events.append((t, "enter", ""))
            if step.get("seconds"):
                badges.append({"t": t, "until": t + 1.8, "seconds": step["seconds"]})
            t += step.get("wait", 0.15)
            rate = step.get("lines_per_s", 45)
            for line in step.get("out", []):
                for piece in self._wrapped(line):
                    events.append((t, "out", piece))
                    t += 1 / rate
            if step.get("highlight"):
                self.lit.append((t + 0.2, step["highlight"]))
            events.append((t, "prompt", ""))
            t += step.get("after", 0.6)
        self.events = events
        self.badges = badges
        self.duration = t + tail

    def _wrapped(self, line: str) -> list[str]:
        if not line:
            return [""]
        return [line[i : i + self.columns] for i in range(0, len(line), self.columns)]

    def _lit(self, text: str, t: float) -> bool:
        return any(t >= when and any(key in text for key in keys) for when, keys in self.lit)

    def buffer(self, t: float) -> tuple[list[tuple[str, str]], bool]:
        lines: list[tuple[str, str]] = []  # (kind, text)
        typing = False
        for when, kind, text in self.events:
            if when > t:
                break
            if kind == "prompt":
                lines.append(("cmd", ""))
                typing = True
            elif kind == "type":
                lines[-1] = ("cmd", lines[-1][1] + text)
            elif kind == "enter":
                typing = False
            elif kind == "out":
                lines.append(("out", text))
        return lines, typing

    def render(self, t: float) -> Image.Image:
        base = background().copy()
        content = Image.new("RGBA", (WIN_W, CONTENT_H), (13, 27, 42, 255))
        d = ImageDraw.Draw(content)
        lines, typing = self.buffer(t)
        visible = lines[-self.rows :]
        mono, bold = font("mono", self.size), font("monobold", self.size)
        y = 24
        for i, (kind, text) in enumerate(visible):
            if kind == "cmd":
                d.text((self.left, y), "$", font=bold, fill=CORAL, features=RAW)
                d.text(
                    (self.left + 2 * self.char_w, y),
                    text,
                    font=bold,
                    fill=(240, 244, 248),
                    features=RAW,
                )
                if i == len(visible) - 1 and typing and (t * 2) % 2 < 1.2:
                    x = self.left + (2 + len(text)) * self.char_w
                    d.rectangle(
                        (x, y + 4, x + self.char_w - 2, y + self.line_h - 6), fill=(240, 244, 248)
                    )
            else:
                if self._lit(text, t):
                    d.rounded_rectangle(
                        (self.left - 10, y - 3, WIN_W - self.left + 10, y + self.line_h - 5),
                        6,
                        fill=(214, 96, 77, 70),
                    )
                    d.text((self.left, y), text, font=mono, fill=(255, 236, 230), features=RAW)
                else:
                    d.text((self.left, y), text, font=mono, fill=(169, 188, 208), features=RAW)
            y += self.line_h
        for badge in self.badges:
            if badge["t"] <= t < badge["until"]:
                u = min(ease_out((t - badge["t"]) / 0.25), ease_out((badge["until"] - t) / 0.25))
                draw_badge(content, badge["seconds"], u)
        window(base, content, "bash", 0, dark=True)
        caption_layer(base, self.captions, t)
        return base


class Closing(Segment):
    """The call to try it, and where."""

    def __init__(self, duration: float):
        self.duration = duration
        self.footer = False

    def render(self, t: float) -> Image.Image:
        base = background().copy()

        def show(image, x, y, start, rise=14):
            u = ease_out((t - start) / 0.5)
            paste(
                base, image, (x if x is not None else (W - image.width) / 2, y + rise * (1 - u)), u
            )

        show(logo(120), None, 150, 0.0)
        show(text_image("Free and open source.", "display", 70), None, 318, 0.15)
        show(text_image("Try it on your materials,", "display", 62, PAPER), None, 430, 0.45)
        show(text_image("tell me what is missing.", "display", 62, CORAL), None, 510, 0.75)
        # pip install, in a pill
        cmd = text_image("pip install morphogen", "monobold", 40, WHITE)
        pill = Image.new("RGBA", (cmd.width + 80, 84), (0, 0, 0, 0))
        ImageDraw.Draw(pill).rounded_rectangle(
            (0, 0, pill.width - 1, 83),
            18,
            fill=(13, 27, 42, 235),
            outline=(255, 255, 255, 60),
            width=2,
        )
        pill.alpha_composite(cmd, (40, 16))
        show(pill, None, 680, 1.15)
        show(
            text_image("or the installers for Windows and macOS", "medium", 30, MUTED),
            None,
            790,
            1.3,
        )
        for i, (label, link) in enumerate(
            [("Docs", "jdirr.github.io/morphoGen"), ("Code", "github.com/jdirr/morphoGen")]
        ):
            lab = text_image(label, "semibold", 32, CORAL, tracking=1)
            val = text_image(link, "semibold", 38, WHITE)
            width = 120 + val.width
            x0 = (W - width) / 2
            show(lab, x0, 935 + 70 * i + 6, 1.6 + 0.15 * i)
            show(val, x0 + 120, 935 + 70 * i, 1.6 + 0.15 * i)
        show(
            text_image("GPL-3.0  ·  Windows, macOS, Linux  ·  Python 3.12+", "medium", 27, MUTED),
            None,
            1170,
            2.0,
        )
        return base


# -- the timeline --------------------------------------------------------------------------


class Slowed(Segment):
    """A segment played `factor` times slower: its clock, its length and its crossfade (the
    camera, the pointer, the captions and the animations eased on the slower clock)."""

    def __init__(self, inner: Segment, factor: float):
        self.inner = inner
        self.factor = float(factor)
        self.duration = inner.duration * self.factor
        self.fade_in = inner.fade_in * self.factor
        self.footer = inner.footer
        self.data = getattr(inner, "data", {})

    def render(self, t: float) -> Image.Image:
        return self.inner.render(t / self.factor)


#: How much slower than the clock of the capture the video plays (the pace asked for: 1.5
#: at first, then 10 % faster)
SLOW = 1.35

#: The shots of capture.js, in their order in the video
CASES = ("am", "cox", "woven", "ebsd")


def timeline(frames: Path, terminal: Path, slow: float = SLOW) -> list[Segment]:
    script = json.loads(terminal.read_text(encoding="utf-8"))
    hook = [
        {
            "t": 0.0,
            "text": "morphoGen  ·  free and open source",
            "font": "semibold",
            "size": 32,
            "y": 488,
            "fill": CORAL,
            "tracking": 0.5,
        },
        {
            "t": 0.0,
            "text": f"{model_count()} models of microstructures",
            "font": "display",
            "size": 66,
            "y": 566,
        },
        {
            "t": 0.8,
            "text": "Lattices, composites, polycrystals:",
            "font": "medium",
            "size": 48,
            "y": 690,
            "fill": PAPER,
        },
        {
            "t": 1.2,
            "text": "four studies, start to finish.",
            "font": "medium",
            "size": 48,
            "y": 753,
            "fill": PAPER,
        },
    ]
    segments: list[Segment] = [Gallery(4.4, hook), Title(2.5)]
    # the four cases, each in a session of its own (capture.js), one after the other
    for i, name in enumerate(CASES):
        if (frames / f"{name}.json").is_file():
            shot = GuiShot(frames, name, enter=(i == 0))
            if i > 0:
                shot.fade_in = 0.4  # a crossfade from the case before
            segments.append(shot)
    captions: list[dict] = []
    segments.append(Terminal(script, captions))
    segments.append(Closing(6.5))
    if slow != 1.0:
        segments = [Slowed(segment, slow) for segment in segments]
    return segments


def render(segments: list[Segment], t: float, starts: list[float], total: float) -> Image.Image:
    current = None
    for i, (segment, start) in enumerate(zip(segments, starts, strict=False)):
        if start <= t < start + segment.duration:
            current = i
    if current is None:
        current = len(segments) - 1
    segment, start = segments[current], starts[current]
    image = segment.render(t - start)
    shown = 1.0 if segment.footer else 0.0
    nxt = current + 1
    if nxt < len(segments) and segments[nxt].fade_in > 0 and t >= starts[nxt]:
        u = ease((t - starts[nxt]) / segments[nxt].fade_in)
        image = Image.blend(image, segments[nxt].render(t - starts[nxt]), u)
        shown = shown * (1 - u) + (1.0 if segments[nxt].footer else 0.0) * u
    if shown > 0:
        footer(image, t, total, shown)
    return image


def layout(segments: list[Segment]) -> tuple[list[float], float]:
    starts, t = [], 0.0
    for i, segment in enumerate(segments):
        if i > 0:
            t -= segment.fade_in
        starts.append(t)
        t += segment.duration
    return starts, t


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames", type=Path, help="the folder of capture.js")
    parser.add_argument(
        "terminal", type=Path, help="the commands and their outputs (make_video.py)"
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("morphogen.mp4"))
    parser.add_argument(
        "--still", type=float, action="append", help="a frame at this time, as a PNG"
    )
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument(
        "--slow", type=float, default=SLOW, help=f"times slower than the capture ({SLOW})"
    )
    args = parser.parse_args(argv)
    segments = timeline(args.frames, args.terminal, args.slow)
    starts, total = layout(segments)
    print(f"{len(segments)} segments, {total:.1f} s")
    for segment, start in zip(segments, starts, strict=False):
        print(
            f"  {start:6.2f} s  {segment.duration:5.2f} s  {type(segment).__name__}"
            f" {getattr(segment, 'data', {}).get('name', '')}"
        )
    if args.still:
        for t in args.still:
            single = args.output.suffix == ".png" and len(args.still) == 1
            path = (
                args.output
                if single
                else args.output.with_name(f"{args.output.stem}_{t:05.2f}.png")
            )
            render(segments, t, starts, total).convert("RGB").save(path)
            print(path)
        return 0
    n = round(total * FPS)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(args.crf),
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for k in range(n):
            frame = render(segments, k / FPS, starts, total).convert("RGB")
            ffmpeg.stdin.write(frame.tobytes())
            if k % 150 == 0:
                print(f"  frame {k} / {n}", flush=True)
        ffmpeg.stdin.close()
        ffmpeg.wait()
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
