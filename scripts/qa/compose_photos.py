"""Puts the rendered garment photos (data/qa/photos/*.png) on a blurred shop backdrop, as JPEGs."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/qa/photos")


def backdrop(w, h, seed):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None, None]
    wall = np.array([200, 190, 175]) * (1 - y * 0.25) + np.array([150, 140, 128]) * (y * 0.25)
    img = Image.fromarray(np.broadcast_to(wall, (h, w, 3)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(h * 0.82), w, h], fill=(120, 108, 96))  # floor
    for _ in range(14):  # racks of clothes, out of focus
        x = int(r.uniform(-40, w))
        top = int(r.uniform(h * 0.15, h * 0.45))
        col = tuple(int(c) for c in r.integers(40, 220, 3))
        d.rectangle([x, top, x + int(r.uniform(20, 70)), int(h * r.uniform(0.6, 0.85))], fill=col)
    d.rectangle([0, int(h * 0.12), w, int(h * 0.13)], fill=(90, 90, 92))  # the rail
    return img.filter(ImageFilter.GaussianBlur(14))


for i, p in enumerate(sorted(out.glob("*.png"))):
    fg = Image.open(p).convert("RGBA")
    bg = backdrop(*fg.size, i).convert("RGBA")
    bg.alpha_composite(fg)
    bg.convert("RGB").save(p.with_suffix(".jpg"), quality=90)
