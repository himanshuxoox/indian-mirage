"""Draw one synthetic text-line crop that looks like a detector crop from a street photo.

Two steps, both logged so any training error can be traced back to its settings:

1. ``draw_text``: the line in a given font on a signboard-like background:
   board colour pairs (red on yellow, white on blue, ...), gradients, painted-wall
   texture or a busy colour field; optional outline and drop shadow, a stretched
   or squeezed font, rules above/below, and pieces of a neighbouring line cut off
   at the top or bottom edge, as tight detector boxes often include.
2. ``augment``: the photo: perspective tilt, small rotation, blur and motion blur,
   low resolution, dusk lighting and colour casts, a shadow band, sensor noise,
   JPEG compression.

``render_sample`` does both from one ``random.Random``, so a sample is fully
determined by (text, font, seed): Track B can render on the fly and still
reproduce any sample from its log.

Needs Pillow with Raqm (complex text layout), numpy and OpenCV.
"""

from __future__ import annotations

import io
import random
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fonts import FontEntry

# (background, text) colour pairs seen on Indian shop boards and road signs
BOARD_COLOURS = [
    ((250, 250, 245), (200, 20, 25)), ((250, 250, 245), (20, 40, 140)), ((250, 250, 245), (15, 15, 15)),
    ((255, 214, 0), (190, 10, 20)), ((255, 214, 0), (10, 10, 10)), ((200, 20, 25), (255, 255, 255)),
    ((200, 20, 25), (255, 220, 0)), ((10, 70, 160), (255, 255, 255)), ((10, 70, 160), (255, 230, 0)),
    ((20, 120, 50), (255, 255, 255)), ((15, 15, 15), (255, 210, 0)), ((15, 15, 15), (255, 255, 255)),
    ((255, 140, 0), (255, 255, 255)), ((120, 20, 110), (255, 255, 255)), ((240, 235, 200), (110, 30, 20)),
    ((0, 120, 130), (255, 255, 255)), ((255, 255, 255), (230, 90, 0)), ((185, 225, 250), (10, 30, 100)),
]
MAX_HEIGHT = 80  # saved crops are scaled down to this height at most


def _luma(c) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def _jitter(c, rng: random.Random, amount: int = 18):
    return tuple(int(min(255, max(0, v + rng.randint(-amount, amount)))) for v in c)


def _random_colour(rng: random.Random):
    return tuple(rng.randint(0, 255) for _ in range(3))


def _contrasting(bg, rng: random.Random, min_diff: float = 90):
    for _ in range(30):
        c = _random_colour(rng)
        if abs(_luma(c) - _luma(bg)) >= min_diff:
            return c
    return (0, 0, 0) if _luma(bg) > 128 else (255, 255, 255)


def load_pil_font(entry: FontEntry, size: int, rng: random.Random, params: dict):
    font = ImageFont.truetype(str(entry.path), size, layout_engine=ImageFont.Layout.RAQM)
    if entry.variable and entry.weight_axis:
        lo, default, hi = entry.weight_axis
        try:
            axes = font.get_variation_axes()
            values = []
            for ax in axes:
                name = ax.get("name", b"")
                name = name.decode() if isinstance(name, bytes) else str(name)
                if name.lower().startswith("weight"):
                    w = rng.uniform(max(lo, 300), hi)
                    values.append(w)
                    params["weight"] = round(w)
                else:
                    values.append(ax.get("default", ax["minimum"]))
            font.set_variation_by_axes(values)
        except Exception:  # FreeType without variation support: keep the default instance
            params["weight"] = default
    else:
        params["weight"] = entry.weight
    return font


def _background(w: int, h: int, bg, rng: random.Random, params: dict) -> Image.Image:
    style = rng.choices(["solid", "gradient", "texture", "field"], weights=[0.5, 0.18, 0.17, 0.15])[0]
    params["bg_style"] = style
    if style == "solid":
        return Image.new("RGB", (w, h), bg)
    if style == "gradient":
        other = _jitter(bg, rng, 60)
        t = np.linspace(0, 1, w if rng.random() < 0.6 else h, dtype=np.float32)
        ramp = (np.array(bg, np.float32)[None] * (1 - t[:, None]) + np.array(other, np.float32)[None] * t[:, None])
        arr = np.broadcast_to(ramp[None], (h, w, 3)) if len(t) == w else np.broadcast_to(ramp[:, None], (h, w, 3))
        return Image.fromarray(arr.astype(np.uint8))
    nrng = np.random.default_rng(rng.getrandbits(32))
    if style == "texture":  # painted wall / metal sheet: low-frequency blotches around the board colour
        small = nrng.normal(0, rng.uniform(8, 25), (max(2, h // 8), max(2, w // 8), 3))
        noise = np.array(Image.fromarray(np.clip(small + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
                         np.float32) - 128
        return Image.fromarray(np.clip(np.array(bg, np.float32) + noise, 0, 255).astype(np.uint8))
    # field: a busy colour patch (poster, wall, sky), very low frequency
    small = nrng.integers(0, 256, (2, rng.randint(2, 5), 3)).astype(np.uint8)
    field = np.array(Image.fromarray(small).resize((w, h), Image.BICUBIC), np.float32)
    return Image.fromarray((0.5 * field + 0.5 * np.array(bg, np.float32)).astype(np.uint8))


def draw_text(text: str, entry: FontEntry, rng: random.Random, neighbours: Optional[list[str]] = None):
    """Clean signboard-style crop of ``text`` and the settings used."""
    params: dict = {"font": entry.family, "font_file": entry.path.name, "category": entry.category}
    size = rng.randint(26, 72)
    params["size"] = size
    font = load_pil_font(entry, size, rng, params)

    if rng.random() < 0.7:
        bg, fg = rng.choice(BOARD_COLOURS)
        if rng.random() < 0.5:
            bg, fg = fg, bg
        bg, fg = _jitter(bg, rng), _jitter(fg, rng)
    else:
        bg = _random_colour(rng)
        fg = _contrasting(bg, rng, min_diff=rng.choice([80, 110, 140]))
    params["bg"], params["fg"] = list(bg), list(fg)

    stroke = 0
    stroke_fill = None
    if rng.random() < 0.22:
        stroke = max(1, round(size * rng.uniform(0.03, 0.08)))
        stroke_fill = _contrasting(fg, rng, 100) if rng.random() < 0.5 else ((255, 255, 255) if _luma(fg) < 128
                                                                              else (0, 0, 0))
    params["stroke"] = stroke

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
    tw, th = right - left, bottom - top
    if rng.random() < 0.08:
        pads = [rng.randint(1, 3) for _ in range(4)]  # very tight detector box
    else:
        pads = [round(size * rng.uniform(0.05, 0.6)), round(size * rng.uniform(0.03, 0.35)),
                round(size * rng.uniform(0.05, 0.6)), round(size * rng.uniform(0.03, 0.35))]
    pl, pt, pr, pb = pads
    shadow = rng.random() < 0.12
    sdx, sdy = (rng.choice([-1, 1]) * max(1, round(size * rng.uniform(0.02, 0.07))),
                max(1, round(size * rng.uniform(0.02, 0.07)))) if shadow else (0, 0)
    w, h = tw + pl + pr + abs(sdx), th + pt + pb + abs(sdy)
    img = _background(w, h, bg, rng, params)
    draw = ImageDraw.Draw(img)
    x, y = pl - left + max(0, -sdx), pt - top
    if shadow:
        draw.text((x + sdx, y + sdy), text, font=font, fill=_jitter((40, 40, 40), rng, 30),
                  stroke_width=stroke, stroke_fill=(40, 40, 40))
    params["shadow"] = shadow

    params["rules"] = 0
    if rng.random() < 0.15:  # board edges / ruled lines above and below the text, never across it
        params["rules"] = 1
        lw = max(1, round(size * rng.uniform(0.03, 0.1)))
        colour = fg if rng.random() < 0.6 else _contrasting(bg, rng)
        if pt > lw + 1:
            draw.rectangle([0, 0, w, lw - 1], fill=colour)
        if pb > lw + 1:
            draw.rectangle([0, h - lw, w, h], fill=colour)

    params["neighbour"] = None
    if neighbours and rng.random() < 0.15:  # a cut-off piece of the line above or below
        other = rng.choice(neighbours)
        nfont = ImageFont.truetype(str(entry.path), max(12, round(size * rng.uniform(0.7, 1.2))),
                                   layout_engine=ImageFont.Layout.RAQM)
        nb = probe.textbbox((0, 0), other, font=nfont)
        visible = rng.uniform(0.15, 0.35) * (nb[3] - nb[1])
        # stay inside the padding so the piece never touches the real line
        if rng.random() < 0.5 and min(visible, pt - 2) >= 2:
            visible = min(visible, pt - 2)
            ny = -(nb[3] - visible)
            params["neighbour"] = "top"
        elif min(visible, pb - 2) >= 2:
            visible = min(visible, pb - 2)
            ny = h - visible - nb[1]
            params["neighbour"] = "bottom"
        if params["neighbour"]:
            draw.text((rng.randint(-size, max(1, w // 3)), ny), other, font=nfont, fill=fg)

    draw.text((x, y), text, font=font, fill=fg, stroke_width=stroke, stroke_fill=stroke_fill)

    params["hscale"] = 1.0
    if rng.random() < 0.2:  # condensed or wide lettering
        params["hscale"] = round(rng.uniform(0.75, 1.25), 3)
        img = img.resize((max(1, round(w * params["hscale"])), h), Image.BICUBIC)
    return img, params


def augment(img: Image.Image, rng: random.Random):
    """Phone-photo effects on a clean crop; returns the new image and what was applied."""
    import cv2

    aug: dict = {}
    arr = np.array(img)
    h, w = arr.shape[:2]

    if rng.random() < 0.35:  # perspective tilt
        # Each output corner samples a point OUTSIDE the crop, so the sampled quad contains the
        # whole crop: the text gets tilted and squeezed, but never cut off at an edge.
        dx, dy = 0.05 * w, 0.18 * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        out_dir = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        dst = np.float32([[px + sx * rng.uniform(0, dx), py + sy * rng.uniform(0, dy)]
                          for (px, py), (sx, sy) in zip(src, out_dir)])
        m = cv2.getPerspectiveTransform(dst, src)
        arr = cv2.warpPerspective(arr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        aug["perspective"] = 1
    if rng.random() < 0.25:  # small rotation on a canvas grown to fit, so the line ends stay inside
        angle = rng.uniform(-2.5, 2.5)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        arr = cv2.warpAffine(arr, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        h, w = arr.shape[:2]
        aug["rotate"] = round(angle, 2)
    if rng.random() < 0.3:
        sigma = rng.uniform(0.4, 1.6)
        arr = cv2.GaussianBlur(arr, (0, 0), sigma)
        aug["blur"] = round(sigma, 2)
    if rng.random() < 0.12:
        k = rng.choice([3, 5, 7, 9])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        arr = cv2.filter2D(arr, -1, kernel)
        aug["motion_blur"] = k
    if rng.random() < 0.25:  # far-away board: few pixels high
        small_h = rng.randint(14, 28)
        if small_h < h:
            small_w = max(1, round(w * small_h / h))
            arr = cv2.resize(cv2.resize(arr, (small_w, small_h), interpolation=cv2.INTER_AREA), (w, h),
                             interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
            aug["low_res"] = small_h
    out = arr.astype(np.float32)
    if rng.random() < 0.35:  # lighting
        gain, contrast, gamma = rng.uniform(0.5, 1.25), rng.uniform(0.6, 1.15), rng.uniform(0.75, 1.4)
        mean = out.mean()
        out = np.clip((out - mean) * contrast + mean, 0, 255) * gain
        out = 255.0 * (np.clip(out, 0, 255) / 255.0) ** gamma
        aug["light"] = [round(gain, 2), round(contrast, 2), round(gamma, 2)]
    if rng.random() < 0.15:  # colour cast (sodium lamp, dusk, white balance)
        cast = [rng.uniform(0.8, 1.2) for _ in range(3)]
        out = out * np.array(cast, np.float32)
        aug["cast"] = [round(c, 2) for c in cast]
    if rng.random() < 0.12:  # shadow band
        x0 = rng.uniform(0, w)
        slope = rng.uniform(-2, 2)
        yy, xx = np.mgrid[0:h, 0:w]
        side = (xx - x0 - slope * (yy - h / 2)) > 0
        soft = cv2.GaussianBlur(side.astype(np.float32), (0, 0), max(1.0, h / 6))
        factor = rng.uniform(0.45, 0.85)
        out = out * (1 - (1 - factor) * soft[..., None])
        aug["shadow_band"] = round(factor, 2)
    if rng.random() < 0.3:
        sigma = rng.uniform(2, 12)
        out = out + np.random.default_rng(rng.getrandbits(32)).normal(0, sigma, out.shape)
        aug["noise"] = round(sigma, 1)
    arr = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.05:
        arr = np.repeat(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        aug["gray"] = 1
    img = Image.fromarray(arr)
    if rng.random() < 0.5:
        q = rng.randint(20, 90)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        aug["jpeg"] = q
    return img, aug


def fit_height(img: Image.Image, max_height: int = MAX_HEIGHT) -> Image.Image:
    if img.height <= max_height:
        return img
    w = max(1, round(img.width * max_height / img.height))
    return img.resize((w, max_height), Image.LANCZOS)


MIN_CONTRAST = 15.0  # luminance standard deviation below which the text is likely unreadable


def contrast(img: Image.Image) -> float:
    return float(np.asarray(img.convert("L"), np.float32).std())


def render_sample(text: str, entry: FontEntry, rng: random.Random, neighbours: Optional[list[str]] = None,
                  do_augment: bool = True, max_height: int = MAX_HEIGHT, attempts: int = 3):
    """(RGB image, params): ``text`` drawn in ``entry``, then optionally photo-augmented.

    A crop that ends up nearly flat (dark board darkened further, low-contrast colours plus blur)
    would teach the model to read text it cannot see, so it is drawn again, up to ``attempts`` times.
    """
    for attempt in range(1, attempts + 1):
        img, params = draw_text(text, entry, rng, neighbours)
        params["aug"] = {}
        if do_augment:
            img, params["aug"] = augment(img, rng)
        img = fit_height(img, max_height)
        if contrast(img) >= MIN_CONTRAST:
            break
    params["attempts"] = attempt
    params["contrast"] = round(contrast(img), 1)
    params["width"], params["height"] = img.size
    return img, params


def contact_sheet(images: list[Image.Image], width: int = 1200, gap: int = 6,
                  background=(235, 235, 235)) -> Image.Image:
    """Stack crops in rows for a quick look (no text drawn, labels stay in labels.txt)."""
    rows, row, row_w, row_h = [], [], 0, 0
    for im in images:
        im = fit_height(im, 64)
        if row and row_w + im.width + gap > width:
            rows.append((row, row_h))
            row, row_w, row_h = [], 0, 0
        row.append(im)
        row_w += im.width + gap
        row_h = max(row_h, im.height)
    if row:
        rows.append((row, row_h))
    sheet = Image.new("RGB", (width, sum(h + gap for _, h in rows) + gap), background)
    y = gap
    for row, row_h in rows:
        x = gap
        for im in row:
            sheet.paste(im.crop((0, 0, min(im.width, width - x), im.height)), (x, y))
            x += im.width + gap
        y += row_h + gap
    return sheet

