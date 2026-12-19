"""Draws the Wearlens logo: a camera lens hanging from a clothes hanger's hook (the hanger's
shoulders inside the lens), a glint on the glass and an AI spark, on the app's indigo-violet
gradient. Writes public/logo.svg (the header and favicon) and the app icons.
Run from frontend/:  ../backend/.venv/Scripts/python ../scripts/make_logo.py"""
import math

import numpy as np
from PIL import Image, ImageDraw

A, B = (99, 117, 255), (168, 99, 255)  # gradient, top left to bottom right
CX, CY, R, RING_W = 256, 300, 128, 28  # the lens
APEX, LEFT, RIGHT = (256, 248), (170, 330), (342, 330)  # the hanger, inside the lens
HOOK_C, HOOK_R, HOOK_END = (256, 138), 22, 165  # its curl: centre, radius, open end (degrees, y down)
STROKE = 22
GLINT = (CX, CY, R - 40, 200, 250)  # an arc on the glass: centre, radius, from, to (degrees)
SPARK = (398, 108, 36)


def _star(sx, sy, sr):
    return [(sx + sr * f * math.cos(t), sy + sr * f * math.sin(t))
            for i in range(8) for t, f in [(i * math.pi / 4 - math.pi / 2, 1 if i % 2 == 0 else 0.3)]]


def _pt(c, r, deg):
    return c[0] + r * math.cos(math.radians(deg)), c[1] + r * math.sin(math.radians(deg))


def svg() -> str:
    hx, hy = _pt(HOOK_C, HOOK_R, HOOK_END)
    gc, gr, g0, g1 = (GLINT[0], GLINT[1]), GLINT[2], GLINT[3], GLINT[4]
    (ax, ay), (bx, by) = _pt(gc, gr, g0), _pt(gc, gr, g1)
    star = " ".join(f"{x:.1f},{y:.1f}" for x, y in _star(*SPARK))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs><linearGradient id="wl" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="rgb{A}"/><stop offset="1" stop-color="rgb{B}"/></linearGradient></defs>
  <rect width="512" height="512" rx="112" fill="url(#wl)"/>
  <g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="{CX}" cy="{CY}" r="{R}" stroke-width="{RING_W}"/>
    <path d="M{APEX[0]} {APEX[1]} V{HOOK_C[1] + HOOK_R} A{HOOK_R} {HOOK_R} 0 1 0 {hx:.1f} {hy:.1f}" stroke-width="{STROKE}"/>
    <path d="M{APEX[0]} {APEX[1]} L{LEFT[0]} {LEFT[1]} H{RIGHT[0]} Z" stroke-width="{STROKE}"/>
    <path d="M{ax:.1f} {ay:.1f} A{gr} {gr} 0 0 1 {bx:.1f} {by:.1f}" stroke-width="12" stroke-opacity=".55"/>
  </g>
  <polygon points="{star}" fill="#fff"/>
</svg>
'''


def png(size: int, pad: float = 0.0, rounded: bool = True) -> Image.Image:
    S = 2048
    k = S / 512 * (1 - 2 * pad)
    o = S * pad
    P = lambda x, y: (o + x * k, o + y * k)  # noqa: E731
    yy, xx = np.mgrid[0:S, 0:S]
    t = ((xx + yy) / (2 * S - 2))[..., None]
    grad = (np.array(A) * (1 - t) + np.array(B) * t).astype(np.uint8)
    g = Image.fromarray(np.dstack([grad, np.full((S, S), 255, np.uint8)]), "RGBA")
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), radius=int(112 * S / 512) if rounded else 0, fill=255)
    im.paste(g, (0, 0), mask)
    W = (255, 255, 255, 255)
    d = ImageDraw.Draw(im)

    def dot(x, y, w):
        h = w * k / 2
        X, Y = P(x, y)
        d.ellipse([X - h, Y - h, X + h, Y + h], fill=W)

    def arc(c, r, w, a0, a1, draw=d, fill=W):
        X, Y = P(*c)
        rr, h = r * k, w * k / 2
        draw.arc([X - rr - h, Y - rr - h, X + rr + h, Y + rr + h], a0, a1, fill=fill, width=int(w * k))

    arc((CX, CY), R, RING_W, 0, 360)
    pts = [APEX, (HOOK_C[0], HOOK_C[1] + HOOK_R)]
    d.line([P(*p) for p in pts], fill=W, width=int(STROKE * k))
    arc(HOOK_C, HOOK_R, STROKE, HOOK_END, 450)
    dot(*_pt(HOOK_C, HOOK_R, HOOK_END), STROKE)
    tri = [APEX, LEFT, RIGHT, APEX]
    d.line([P(*p) for p in tri], fill=W, width=int(STROKE * k), joint="curve")
    for p in tri:
        dot(*p, STROKE)
    glint = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glint)
    arc((GLINT[0], GLINT[1]), GLINT[2], 12, GLINT[3], GLINT[4], draw=gd)
    for a_ in (GLINT[3], GLINT[4]):
        X, Y = P(*_pt((GLINT[0], GLINT[1]), GLINT[2], a_))
        h = 6 * k
        gd.ellipse([X - h, Y - h, X + h, Y + h], fill=W)
    glint.putalpha(glint.getchannel("A").point(lambda v: int(v * 0.55)))
    im.alpha_composite(glint)
    d.polygon([P(*p) for p in _star(*SPARK)], fill=W)
    return im.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    open("public/logo.svg", "w", encoding="utf-8").write(svg())
    png(192).save("public/icons/icon-192.png")
    png(512).save("public/icons/icon-512.png")
    png(512, pad=0.1, rounded=False).save("public/icons/icon-maskable-512.png")
    png(180, rounded=False).convert("RGB").save("public/icons/apple-touch-icon.png")
    png(64).save("public/icons/icon-64.png")
