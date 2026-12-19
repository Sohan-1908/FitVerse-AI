"""Photo of a garment → what it is, its colours, and the closest garment in the 3D library.

1. Cut-out: the capture screen asks the user to fill a guide box with the garment. OpenCV GrabCut,
   seeded with that box, separates it from the shop background (no extra model needed).
2. Type: Marqo-FashionSigLIP compares the cut-out with text labels ("a photo of a hoodie", ...).
   Each label maps to a kind the 3D library has (a hoodie is tried on as a sweater), or to None
   for things the app cannot try on yet (jackets, bags, hats).
   For bottoms, the leg length too (full, three-quarter, shorts): mostly from the cut-out's shape
   (how long the legs are against the rise), the model's reading where that can't be measured.
3. Colour: k-means in Lab over the garment pixels; the biggest cluster is the colour the 3D garment
   is dyed, and the share of the rest says whether it is plain or patterned.
4. Match: among library garments of that kind, the one whose shape description ("a camisole top
   with thin straps") is closest to the photo, preferring garments made for the user's body type.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..garments import Item
from .fashion import FashionModel

# label shown to the user → library kind (None: not supported yet)
LABELS: dict[str, str | None] = {
    "t-shirt": "t-shirt",
    "long-sleeved t-shirt": "long-sleeve tee",
    "polo shirt": "polo",
    "button-up shirt": "shirt",
    "dress shirt": "shirt",
    "flannel shirt": "shirt",
    "blouse": "shirt",
    "sweater": "sweater",
    "hoodie": "sweater",
    "sweatshirt": "sweater",
    "tank top": "tank top",
    "camisole": "tank top",
    "jeans": "trousers",
    "trousers": "trousers",
    "leggings": "trousers",
    "shorts": "shorts",
    "skirt": "skirt",
    "dress": "dress",
    "boots": "boots",
    "flat shoes": "flats",
    "sandals": "flats",
    "high heels": "flats",
    "sneakers": "trainers",
    "jacket": None,
    "coat": None,
    "blazer": None,
    "handbag": None,
    "hat": None,
    "scarf": None,
    "belt": None,
}
# What the user can pick when the guess is wrong: one per library kind.
KIND_LABELS = {
    "t-shirt": "T-shirt", "long-sleeve tee": "Long-sleeve tee", "polo": "Polo / short-sleeve shirt",
    "shirt": "Shirt / blouse (long sleeves)", "sweater": "Sweater / hoodie", "tank top": "Tank / cami",
    "trousers": "Trousers / jeans", "shorts": "Shorts", "skirt": "Skirt", "dress": "Dress", "boots": "Boots",
    "flats": "Flat shoes", "trainers": "Trainers",
}
SLOTS = {"tops": "top", "bottoms": "bottom", "dresses": "dress", "shoes": "shoes"}

# Sleeve length is checked separately for tops, because a label can be right about the type and
# wrong about the sleeves ("button-up shirt" covers both). It can switch to the matching kind.
SLEEVES = {"long": "a top with long sleeves", "short": "a top with short sleeves", "none": "a sleeveless top"}
BY_SLEEVE = {
    "t-shirt": {"long": "long-sleeve tee"},
    "long-sleeve tee": {"short": "t-shirt"},
    "polo": {"long": "shirt"},
    "shirt": {"short": "polo"},
}
KIND_NAME = {"long-sleeve tee": "long-sleeved t-shirt", "t-shirt": "t-shirt", "shirt": "button-up shirt",
             "polo": "polo shirt"}  # shown as "looks like" after a sleeve switch

# Leg length, for bottoms: like the sleeves, a label can be right about the type ("trousers") and
# wrong about the length (a three-quarter cargo is still trousers). Each length is worn as such: an
# Avaturn piece's legs are lengthened or cut to it.
LENGTHS = {"full": ["full-length trousers that reach the ankles", "long pants down to the feet"],
           "three-quarter": ["three-quarter length trousers that end at mid-calf", "capri pants ending below the knee"],
           "shorts": ["shorts that end above the knee", "short pants"]}
LEG_KINDS = {"trousers", "shorts"}
BY_LENGTH = {"trousers": {"shorts": "shorts"}, "shorts": {"full": "trousers", "three-quarter": "trousers"}}
# legs / rise (crotch to hem against waist to crotch) at which a bottom is three-quarter, and full.
# Measured on a flat-lay cargo: full 2.5, cut to mid-calf 1.55, cut to the knee 0.73 (the rise is
# about 28 cm; the inseam of trousers about 80, of three-quarters about 50, of shorts under 30).
SHORTS_BELOW, FULL_FROM = 1.15, 2.1

WORK = 640  # longest side used for the cut-out and colours


@dataclass
class Recognition:
    label: str  # best label, e.g. "hoodie"
    kind: str | None  # library kind, None if unsupported
    confidence: float  # 0..1, how clearly the best kind beat the others
    colour_hex: str
    palette: list[tuple[str, float]]  # (hex, share of garment pixels), biggest first
    pattern: str  # "plain" | "patterned"
    alternatives: list[tuple[str, float]] = field(default_factory=list)  # other likely labels
    cutout: np.ndarray | None = None  # RGBA crop of the garment, for the result screen
    mask_share: float = 0.0  # garment pixels / guide box pixels (low means the cut-out failed)
    sleeves: str | None = None  # "long" | "short" | "none" for tops, if clear
    length: str | None = None  # "full" | "three-quarter" | "shorts" for bottoms, if clear
    legs_ratio: float | None = None  # legs / rise, measured on the cut-out (None: no crotch found)
    hems: str | None = None  # "gathered" (drawstring or elastic at the ankles) | "open", bottoms, if clear
    swatch: np.ndarray | None = None  # RGB, the print as cloth to wrap the 3D garment in (patterned)
    swatch_m: float | None = None  # how many metres of cloth the swatch is across
    style: str | None = None  # "sport" | "casual" | "smart", if clear: what the stylist matches
    fit: str | None = None  # "wide" | "straight" | "slim", bottoms' legs, if clear
    waist: str | None = None  # "drawstring", bottoms, if clear
    cords: str | None = None  # the drawstring's colour (hex), where it stands out from the cloth
    stripes: list[tuple[str, float]] | None = None  # side stripes down the legs: (hex, metres wide)
    # each, from the cloth outward
    trims: dict[str, str] | None = None  # a striped top's neckband and cuffs, where one colour: {"neck": hex,
    # "cuffs": hex} (a Breton tee's are navy)


def _hex(rgb) -> str:
    r, g, b = (int(round(float(c))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def cutout(rgb: np.ndarray, box: tuple[float, float, float, float] = (0.1, 0.1, 0.9, 0.9)):
    """Garment mask from GrabCut seeded with the guide box (fractions of width/height).

    Returns (small_rgb, mask bool, box_px). Works on a copy scaled to WORK pixels."""
    h, w = rgb.shape[:2]
    s = WORK / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    h, w = small.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    rect = (x0, y0, max(2, x1 - x0), max(2, y1 - y0))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    # (GrabCut starts from a random split of the colours: the same photo came out a little different
    # each time, enough to read a cargo's gathered ankles as open one time in two)
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = np.zeros((h, w), bool)
    # Keep the largest blob (the garment), drop specks.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = lab == big
    box_area = max(1, rect[2] * rect[3])
    if fg.sum() < 0.08 * box_area:  # GrabCut found nothing sensible: use the whole guide box
        fg = np.zeros((h, w), bool)
        fg[y0:y1, x0:x1] = True
    return small, fg, (x0, y0, x1, y1)


def _crop(small: np.ndarray, fg: np.ndarray, pad: float = 0.06, also: np.ndarray | None = None):
    """The cut-out's box (padded) of the photo and of its mask (and of `also`, another mask)."""
    ys, xs = np.nonzero(fg)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    py, px = int((y1 - y0) * pad), int((x1 - x0) * pad)
    y0, x0 = max(0, y0 - py), max(0, x0 - px)
    y1, x1 = min(small.shape[0], y1 + py), min(small.shape[1], x1 + px)
    if also is not None:
        return small[y0:y1, x0:x1], fg[y0:y1, x0:x1], also[y0:y1, x0:x1]
    return small[y0:y1, x0:x1], fg[y0:y1, x0:x1]


def _on_white(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Product-shot look: the garment on white, squared up (the model squashes to a square)."""
    out = np.full_like(rgb, 255)
    out[m] = rgb[m]
    h, w = out.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), 255, np.uint8)
    sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = out
    return sq


def colours(rgb: np.ndarray, m: np.ndarray, k: int = 4):
    px = rgb[m].reshape(-1, 3)
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    k = max(1, min(k, len(lab)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=k) / len(labels)
    order = np.argsort(-shares)
    # Clusters that are just lighter/darker versions of the main colour (folds, shadows) are one colour.
    main = centres[order[0]]
    same = [i for i in order if np.linalg.norm((centres[i] - main)[1:]) < 12]
    plain_share = float(shares[same].sum())
    rgbs = cv2.cvtColor(centres.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    # The dye colour: the 3D garment's texture already has its own folds and shading, so take the
    # cloth's colour in good light (70th-percentile lightness), not its average with the shadows.
    main_px = lab[np.isin(labels.ravel(), same)]
    dye = np.array([np.percentile(main_px[:, 0], 70), np.median(main_px[:, 1]), np.median(main_px[:, 2])])
    dye_rgb = cv2.cvtColor(np.clip(dye, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(3)
    palette = [(_hex(rgbs[i]), round(float(shares[i]), 3)) for i in order]
    return _hex(dye_rgb), palette, ("plain" if plain_share >= 0.72 else "patterned")


def cloth_only(small: np.ndarray, fg: np.ndarray, near: float = 14.0) -> np.ndarray:
    """The cut-out without the background seen through it: GrabCut keeps the gap between trouser
    legs as garment (a flat-lay's white came out as a block, no legs). Pixels the colour of the
    photo's border (Lab distance under `near`) go."""
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    m = fg & ~(np.linalg.norm(lab - bg, axis=2) < near)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def legs_ratio(m: np.ndarray) -> float | None:
    """How long a bottom's legs are against its rise: the first rows (from the waist down) where
    the cut-out is two legs with a gap between them are the crotch; (hem - crotch) / (crotch -
    waist). None if it never splits (a skirt, a crumpled photo)."""
    ys, xs = np.nonzero(m)
    if len(ys) < 50:
        return None
    top, bot = int(ys.min()), int(ys.max())
    w = int(xs.max() - xs.min())
    need, gap = max(3, int(0.06 * w)), max(2, int(0.01 * w))
    split = []
    for y in range(top, bot + 1):
        d = np.diff(np.concatenate([[0], m[y].astype(np.int8), [0]]))
        runs = [(a, b) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b - a >= need]
        split.append(any(runs[i + 1][0] - runs[i][1] >= gap for i in range(len(runs) - 1)))
    run = max(3, int(0.05 * (bot - top)))
    for i in range(len(split) - run):
        if sum(split[i:i + run]) >= 0.8 * run:
            crotch = top + i
            if crotch - top < 0.05 * (bot - top):  # (split from the waist: two shoes, not a bottom)
                return None
            return round((bot - crotch) / max(1, crotch - top), 2)
    return None


def leg_length(model: FashionModel, emb: np.ndarray, ratio: float | None, sure: float = 0.8) -> str | None:
    """A bottom's leg length: by its legs against its rise where that was measured; else the
    model's reading, if sure (it tells full length from shorts well, but took trousers cut off at
    mid-calf for full length)."""
    if ratio is not None:
        return "shorts" if ratio < SHORTS_BELOW else "three-quarter" if ratio < FULL_FROM else "full"
    names = [k for k, ps in LENGTHS.items() for _ in ps]
    probs = _softmax(model.embed_texts([f"a photo of {p}" for ps in LENGTHS.values() for p in ps]) @ emb)
    agg = {k: float(sum(p for n, p in zip(names, probs) if n == k)) for k in LENGTHS}
    best = max(agg, key=agg.get)
    return best if agg[best] >= sure else None


# The ankles of trousers: gathered in (a drawstring or elastic: cargo and joggers) or left open.
CUFFS = {"gathered": ["cargo pants with drawstring cuffs gathered at the ankles", "joggers with elastic cuffed ankles"],
         "open": ["trousers with straight open hems", "wide leg pants with loose open hems"]}
OPEN_FROM = 0.88  # legs this wide at the hem (of their width higher up), or wider, aren't gathered
# A print that is mostly shades of one colour (camouflage: olive, brown, black) passes for plain by
# hue: the model says.
PRINTS = {"print": ["camouflage print trousers", "an all-over printed pattern", "a floral print", "a striped pattern",
                    "a checked pattern"],
          "plain": ["plain solid colour fabric", "a plain garment with no pattern"]}
# The garment's real size, to print its pattern at (metres, top to bottom as photographed).
GARMENT_M = {"full": 1.02, "three-quarter": 0.8, "shorts": 0.5, "top": 0.7, "dress": 1.0}


# What the garment is for: the stylist builds sporty looks round track pants (a jersey, trainers),
# smart ones round tailored trousers. Asked of every garment.
STYLES = {"sport": ["athletic sportswear for the gym", "track pants or joggers for running", "a sports jersey",
                    "activewear"],
          "casual": ["casual everyday clothes", "jeans or cargo pants", "a casual t-shirt or hoodie"],
          "smart": ["formal smart clothes", "tailored suit trousers or chinos", "a dress shirt"]}
# How loose a bottom's legs are: worn that loose (an Avaturn piece's legs are let out to it).
FITS = {"wide": ["loose wide leg trousers", "baggy relaxed fit pants"], "straight": ["straight leg trousers"],
        "slim": ["slim fit skinny trousers", "tapered slim pants"]}
WAISTS = {"drawstring": ["an elastic waist with a drawstring", "sweatpants with drawstring waist"],
          "fly": ["trousers with a button, zip fly and belt loops", "jeans with belt loops"]}


def _zero_shot(model: FashionModel, emb: np.ndarray, groups: dict[str, list[str]], sure: float) -> str | None:
    """The group of prompts the photo is closest to (their probabilities summed), if that is sure."""
    names = [k for k, ps in groups.items() for _ in ps]
    probs = _softmax(model.embed_texts([p for ps in groups.values() for p in ps]) @ emb)
    agg = {k: float(sum(p for n, p in zip(names, probs) if n == k)) for k in groups}
    best = max(agg, key=agg.get)
    return best if agg[best] >= sure else None


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab, L 0..100 (OpenCV's 8-bit Lab rescaled)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def side_stripes(small: np.ndarray, fg: np.ndarray, cloth: np.ndarray, metres: float = 1.02,
                 steady: float = 0.7, apart: float = 18.0, off_ground: float = 20.0) -> list[tuple[str, float]] | None:
    """Stripes down the outside of the legs (track pants): along each side of the cut-out, the leg's
    edge straightened out, a band of columns that keeps one colour down the leg (`steady`: the
    share of rows that do), unlike the cloth (`apart`, Lab) and unlike the photo's ground
    (`off_ground`): the ground beside a leg changes as it goes (a bench, the wall). A stripe on
    the very edge of the photo can be outside the guide box, so its columns are looked for just
    beyond the cut-out too. The first side that has one: [(hex, metres wide), ...] from the cloth
    outward (the garment, top to bottom, `metres` long). None if neither side has one."""
    rows = np.nonzero(fg.any(axis=1))[0]
    cols = np.nonzero(fg.any(axis=0))[0]
    if len(rows) < 40 or cloth.sum() < 200:
        return None
    lab = _lab(small)
    main = np.median(lab[cloth], axis=0)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    ground = np.median(border, axis=0)
    y0, y1 = int(rows[0]), int(rows[-1])
    win = max(8, int(0.09 * (cols[-1] - cols[0])))
    best = None
    for side in (1, -1):
        strip = []
        for y in range(int(y0 + 0.2 * (y1 - y0)), int(y0 + 0.9 * (y1 - y0))):
            xs = np.nonzero(fg[y])[0]
            if len(xs) < 5:
                continue
            e = int(xs[-1] if side > 0 else xs[0])
            idx = [e + side * k for k in range(-win, win + 1)]
            if min(idx) >= 0 and max(idx) < small.shape[1]:
                strip.append(lab[y, idx])
        if len(strip) < 20:
            continue
        s_ = np.array(strip)
        med = np.median(s_, axis=0)
        steady_ = (np.linalg.norm(s_ - med, axis=2) < 12).mean(axis=0)
        stripe = ((steady_ >= steady) & (np.linalg.norm(med - main, axis=1) >= apart)
                  & (np.linalg.norm(med - ground, axis=1) >= off_ground))
        cloth_ = np.linalg.norm(med - main, axis=1) < apart / 2
        # (the band starts where the cloth ends: the last cloth column, then stripe columns)
        last = max((k for k in range(len(med)) if cloth_[k]), default=None)
        if last is None or last + 1 >= len(med) or not stripe[last + 1]:
            continue
        bands, k = [], last + 1
        while k < len(med) and stripe[k]:
            j = k
            while j + 1 < len(med) and stripe[j + 1] and np.linalg.norm(med[j + 1] - med[k]) < apart:
                j += 1
            bands.append((med[k:j + 1].mean(axis=0), j - k + 1))
            k = j + 1
        width = sum(n for _, n in bands)
        if width < 2 or width > 0.4 * win * 2:
            continue
        px_m = metres / max(1, y1 - y0)
        out = []
        for c, n in bands:
            c8 = np.array([c[0] * 255 / 100, c[1] + 128, c[2] + 128], np.float32)
            rgb = cv2.cvtColor(np.clip(c8, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(3)
            out.append((_hex(rgb), round(n * px_m, 4)))
        if best is None or width > best[0]:
            best = (width, out)
    return best[1] if best else None


def cord_colour(small: np.ndarray, cloth: np.ndarray, fg: np.ndarray, apart: float = 25.0) -> str | None:
    """A drawstring's colour where it hangs at the front of the waist (white cords on grey track
    pants): the bits of the waist's middle (its top fifth, middle half) far from the cloth's colour.
    None if there are too few to be cords."""
    rows = np.nonzero(fg.any(axis=1))[0]
    cols = np.nonzero(fg.any(axis=0))[0]
    if len(rows) < 40 or cloth.sum() < 200:
        return None
    lab = _lab(small)
    main = np.median(lab[cloth], axis=0)
    y0, y1, x0, x1 = rows[0], rows[0] + int(0.22 * (rows[-1] - rows[0])), cols[0], cols[-1]
    xa, xb = int(x0 + 0.25 * (x1 - x0)), int(x0 + 0.75 * (x1 - x0))
    region = np.zeros_like(fg)  # (within each row's span of the cut-out: GrabCut took white cords for
    # the ground, holes in it)
    for y in range(y0, y1):
        xs = np.nonzero(fg[y])[0]
        if len(xs):
            region[y, xs[0]:xs[-1] + 1] = True
    region = region[y0:y1, xa:xb]
    px = lab[y0:y1, xa:xb][region]
    if len(px) < 50:
        return None
    off = px[np.linalg.norm(px - main, axis=1) >= apart]
    if len(off) < 0.01 * len(px) or len(off) > 0.25 * len(px):
        return None
    c = np.median(off, axis=0)
    c8 = np.array([c[0] * 255 / 100, c[1] + 128, c[2] + 128], np.float32)
    return _hex(cv2.cvtColor(np.clip(c8, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(3))


def hem_narrowing(m: np.ndarray) -> float | None:
    """How wide a bottom's legs are at their hem against higher up (60-80% down): a drawstring or
    elastic gathers them in. None without two legs to measure."""
    rows = np.nonzero(m.any(axis=1))[0]
    if len(rows) < 40:
        return None
    y0, y1 = rows[0], rows[-1]

    def width(f0, f1):
        ws = []
        for y in range(int(y0 + f0 * (y1 - y0)), int(y0 + f1 * (y1 - y0)) + 1):
            r = np.diff(np.concatenate([[0], m[y].astype(np.int8), [0]]))
            runs = sorted(np.nonzero(r == -1)[0] - np.nonzero(r == 1)[0])[-2:]
            if len(runs) == 2 and min(runs) >= 3:
                ws.append(np.mean(runs))
        return float(np.median(ws)) if len(ws) >= 2 else None
    ref, hem = width(0.6, 0.8), width(0.95, 0.985)
    return round(hem / ref, 3) if ref and hem else None


def hem_style(model: FashionModel, emb: np.ndarray, narrowing: float | None, sure: float = 0.8) -> str | None:
    """Whether a bottom's ankles are gathered in (by the model, where its legs do narrow at the hem)."""
    if narrowing is not None and narrowing >= OPEN_FROM:
        return "open"
    names = [k for k, ps in CUFFS.items() for _ in ps]
    probs = _softmax(model.embed_texts([p for ps in CUFFS.values() for p in ps]) @ emb)
    agg = {k: float(sum(p for n, p in zip(names, probs) if n == k)) for k in CUFFS}
    best = max(agg, key=agg.get)
    return best if agg[best] >= sure else None


def printed(model: FashionModel, emb: np.ndarray, sure: float = 0.8) -> bool:
    names = [k for k, ps in PRINTS.items() for _ in ps]
    probs = _softmax(model.embed_texts([p for ps in PRINTS.values() for p in ps]) @ emb)
    return float(sum(p for n, p in zip(names, probs) if n == "print")) >= sure


def swatch(rgb: np.ndarray, m: np.ndarray, out: int = 256, patch: int = 40, overlap: int = 14,
           seed: int = 0) -> np.ndarray | None:
    """A piece of the photographed print as flat cloth, `out` px square: patches of the garment
    (whole ones, inside its cut-out, off its waistband and hems) quilted together, each the best
    fit to the ones beside it, blended where they overlap (one patch tiled showed the same blot over
    and over; the photo's folds and seams are only in some patches). It tiles: its right edge runs
    on into its left, its bottom into its top. None if there's too little."""
    rows = np.nonzero(m.any(axis=1))[0]
    if len(rows) < patch * 2:
        return None
    y0, y1 = rows[0] + int(0.15 * (rows[-1] - rows[0])), rows[-1] - int(0.08 * (rows[-1] - rows[0]))
    inside = np.zeros_like(m)
    inside[y0:y1] = m[y0:y1]
    ii = np.pad(inside.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    h, w = m.shape
    ys, xs = np.mgrid[0:h - patch:2, 0:w - patch:2]
    full = (ii[ys + patch, xs + patch] - ii[ys, xs + patch] - ii[ys + patch, xs] + ii[ys, xs]) == patch * patch
    cand = np.stack([ys[full], xs[full]], 1)
    if len(cand) < 8:
        return None
    src = rgb.astype(np.float32)
    rng = np.random.default_rng(seed)
    step = patch - overlap
    n = -(-out // step)
    size = n * step + overlap
    res = np.zeros((size, size, 3), np.float32)
    ramp = np.linspace(0, 1, overlap, dtype=np.float32)
    for by in range(n):
        for bx in range(n):
            y, x = by * step, bx * step
            pick = cand[rng.choice(len(cand), min(160, len(cand)), replace=False)]
            pats = np.stack([src[a:a + patch, b:b + patch] for a, b in pick])
            cost = np.zeros(len(pick), np.float32)
            if bx:
                cost += ((pats[:, :, :overlap] - res[y:y + patch, x:x + overlap]) ** 2).sum((1, 2, 3))
            if by:
                cost += ((pats[:, :overlap, :] - res[y:y + overlap, x:x + patch]) ** 2).sum((1, 2, 3))
            good = np.nonzero(cost <= np.quantile(cost, 0.1) + 1e-6)[0]  # (the best tenth: only the best, rows of alike)
            p = pats[rng.choice(good)]
            a = np.ones((patch, patch, 1), np.float32)
            if bx:
                a[:, :overlap, 0] = np.minimum(a[:, :overlap, 0], ramp[None, :])
            if by:
                a[:overlap, :, 0] = np.minimum(a[:overlap, :, 0], ramp[:, None])
            res[y:y + patch, x:x + patch] = res[y:y + patch, x:x + patch] * (1 - a) + p * a
    # (made `overlap` bigger, that much of its far edges blended over its near ones: seamless)
    tile = res[:out, :out].copy()
    r = ramp[None, :, None]
    tile[:, :overlap] = res[:out, out:out + overlap] * (1 - r) + tile[:, :overlap] * r
    r = ramp[:, None, None]
    tile[:overlap, :] = res[out:out + overlap, :out] * (1 - r) + tile[:overlap, :] * r
    return tile.clip(0, 255).astype(np.uint8)


def stripe_swatch(rgb: np.ndarray, m: np.ndarray, explained: float = 0.6, repeats: int = 3,
                  side: int = 128) -> tuple[np.ndarray, float] | None:
    """Stripes, straight: if the garment's body is striped across (or down), one repeat of its
    stripes, averaged over every repeat in the photo, laid out `side` px square (whole repeats, so
    it tiles). Quilted from patches, stripes wavered, and didn't meet where patches met. With how
    many of the photo's pixels one of the swatch's is. None if it isn't stripes: the rows' own
    colours not `explained` of how the body's colours vary, or fewer than `repeats` repeats."""
    ys, xs = np.nonzero(m)
    if len(ys) < 100:
        return None
    h, w = ys.max() - ys.min(), xs.max() - xs.min()
    box = (slice(ys.min() + int(0.2 * h), ys.min() + int(0.85 * h)), slice(xs.min() + int(0.3 * w), xs.min() + int(0.7 * w)))
    if m[box].mean() < 0.9:  # (the body's middle, off the sleeves and the neck)
        return None
    region = rgb[box].astype(np.float32)
    for across in (True, False):
        r = region if across else region.transpose(1, 0, 2)
        lum = r @ np.array([0.299, 0.587, 0.114], np.float32)
        if lum.var() < 100 or lum.mean(1).var() < explained * lum.var():
            continue
        prof = lum.mean(1) - lum.mean()
        f = np.abs(np.fft.rfft(prof * np.hanning(len(prof))))
        k = int(np.argmax(f[repeats:])) + repeats
        period = len(prof) / k
        if period < 3:
            continue
        n = max(4, int(round(period)))
        phase = (np.floor(np.arange(len(prof)) / period * n) % n).astype(int)
        rows = r.mean(1)
        one = np.stack([rows[phase == i].mean(0) if (phase == i).any() else rows.mean(0) for i in range(n)])
        reps = max(1, int(round(side / n)))
        col = np.tile(one, (reps, 1))  # (reps * n px down)
        sw = np.broadcast_to(col[:, None, :], (len(col), len(col), 3)).clip(0, 255).astype(np.uint8)
        return (np.ascontiguousarray(sw if across else sw.transpose(1, 0, 2)), period / n)
    return None


def trims(rgb: np.ndarray, m: np.ndarray, sure: float = 0.85) -> dict[str, str]:
    """A striped top's neckband and sleeve cuffs, where each is one of its two colours: the band just
    inside the cut-out's neckline (its top edge, mid-width) and just inside each sleeve's end (its
    bottom edge, the outer half of the sleeve), `sure` of it the one colour (the body: about half).
    Its two colours split by brightness. (Not the hem: Avaturn's front hem piece is curved, 6 cm
    deep in the middle; in one colour it was a broad band.)"""
    ys, xs = np.nonzero(m)
    if len(ys) < 100:
        return {}
    top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
    hh, ww = bot - top + 1, right - left + 1
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    body = m[top + int(0.3 * hh):top + int(0.7 * hh)]
    cut = float(np.median(lum[top + int(0.3 * hh):top + int(0.7 * hh)][body]))
    under = np.nonzero(m[top + int(0.75 * hh)])[0]  # (the body's width, under the sleeves)
    if len(under) == 0:
        return {}
    tx0, tx1 = under.min(), under.max()
    deep = range(1, max(2, int(round(0.02 * hh))) + 1)

    def band(cols, from_top: bool) -> str | None:
        px = []
        for x in cols:
            c = np.nonzero(m[:, x])[0]
            if len(c):
                px += [(c.min() + d, x) if from_top else (c.max() - d, x) for d in deep]
        px = [(y, x) for y, x in px if 0 <= y < m.shape[0] and m[y, x]]
        if len(px) < 6:
            return None
        a = np.array(px)
        dark = lum[a[:, 0], a[:, 1]] < cut
        for side in (dark, ~dark):
            if side.mean() >= sure:
                return _hex(rgb[a[side, 0], a[side, 1]].astype(np.float32).mean(0))
        return None

    out = {}
    neck = band(range(left + int(0.4 * ww), left + int(0.6 * ww)), True)
    cuffs = [band(range(left, left + (tx0 - left) // 2), False) if tx0 - left >= 4 else None,
             band(range(right - (right - tx1) // 2, right + 1), False) if right - tx1 >= 4 else None]
    if neck:
        out["neck"] = neck
    if cuffs[0] and cuffs[1]:
        out["cuffs"] = cuffs[0]
    return out


def crisp(sw: np.ndarray, up: int = 4, off: float = 0.06) -> np.ndarray | None:
    """A two-colour print (stripes, checks) made crisp, `up` times bigger: smoothly enlarged, each
    pixel pushed to the nearer of its two colours (from a small photo, a navy-and-white stripe was
    4 px each: on the avatar, a watery blur). It still tiles. None if the print isn't two colours
    (pixels more than `off` of the way between them, off the line from one to the other)."""
    x = sw.reshape(-1, 3).astype(np.float32)
    lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
    a, b = x[lum <= np.quantile(lum, 0.15)].mean(0), x[lum >= np.quantile(lum, 0.85)].mean(0)
    d = b - a
    if float(np.linalg.norm(d)) < 60:
        return None
    t = ((x - a) @ d) / (d @ d)
    if float(np.mean(np.linalg.norm(x - (a + np.clip(t, 0, 1)[:, None] * d), axis=1))) > off * float(np.linalg.norm(d)):
        return None
    k = 4  # (enlarged with its far edges round it: it runs on into itself, so no seam where it tiles)
    big = cv2.resize(np.pad(sw, ((k, k), (k, k), (0, 0)), mode="wrap"), None, fx=up, fy=up,
                     interpolation=cv2.INTER_CUBIC)[k * up:-k * up, k * up:-k * up].astype(np.float32)
    t = np.clip(((big.reshape(-1, 3) - a) @ d) / (d @ d) * 2.5 - 0.75, 0, 1)
    t = t * t * (3 - 2 * t)
    return (a + t[:, None] * d).reshape(big.shape).clip(0, 255).astype(np.uint8)


def _softmax(sims: np.ndarray) -> np.ndarray:
    p = np.exp(100 * (sims - sims.max()))  # SigLIP/CLIP-style temperature
    return p / p.sum()


def sleeve_length(model: FashionModel, emb: np.ndarray, sure: float = 0.6) -> str | None:
    probs = _softmax(model.embed_texts(list(SLEEVES.values())) @ emb)
    i = int(np.argmax(probs))
    return list(SLEEVES)[i] if probs[i] >= sure else None


def recognise(model: FashionModel, rgb: np.ndarray, box=(0.1, 0.1, 0.9, 0.9)) -> Recognition:
    small, fg, (x0, y0, x1, y1) = cutout(rgb, box)
    crop, m = _crop(small, fg)
    labels = list(LABELS)
    text = model.embed_texts([f"a photo of a {lab}" for lab in labels])
    img = model.embed_image(_on_white(crop, m))
    raw = model.embed_image(small[y0:y1, x0:x1])  # the box as photographed, background and all
    emb = img + 0.5 * raw
    probs = _softmax(text @ emb)
    order = np.argsort(-probs)
    best = labels[order[0]]
    kind = LABELS[best]
    # Confidence: probability mass of every label that maps to the same kind.
    conf = float(sum(probs[i] for i, lab in enumerate(labels) if LABELS[lab] == kind))
    sleeves = sleeve_length(model, emb) if kind in BY_SLEEVE else None
    switched = BY_SLEEVE.get(kind or "", {}).get(sleeves or "")
    if switched:
        kind, best = switched, KIND_NAME[switched]
    length = ratio = hems = None
    cloth = cloth_only(small, fg)
    # (a white garment on a white ground goes with the ground: then the cut-out as it is)
    cm = _crop(small, fg, also=cloth)[2] if cloth.sum() > 0.4 * fg.sum() else None
    if kind in LEG_KINDS:
        ratio = legs_ratio(cm) if cm is not None else None
        length = leg_length(model, emb, ratio)
        to = BY_LENGTH.get(kind, {}).get(length or "")
        if to:
            kind, best = to, ("shorts" if to == "shorts" else "trousers")
        if length in ("full", "three-quarter"):
            hems = hem_style(model, emb, hem_narrowing(cm) if cm is not None else None)
    # (the background seen between trouser legs, counted as the garment, was a colour of its own)
    sm = cm if cm is not None else m
    hexc, palette, pattern = colours(crop, sm)
    if pattern == "plain" and printed(model, emb):
        pattern = "patterned"
    style = _zero_shot(model, emb, STYLES, 0.6) if kind else None
    fit = waist = cords = stripes = None
    if kind in LEG_KINDS:
        fit = _zero_shot(model, emb, FITS, 0.6)
        waist = "drawstring" if _zero_shot(model, emb, WAISTS, 0.8) == "drawstring" else None
        if waist and cm is not None:
            cords = cord_colour(small, cloth, fg)
        if pattern == "plain" and cm is not None:
            stripes = side_stripes(small, fg, cloth, GARMENT_M.get(length or "", GARMENT_M["full"]))
    style = plausible_style(style, kind, pattern, waist, hems)
    if best == "leggings" and fit in ("wide", "straight"):
        best = "trousers"  # (leggings cling: straight or loose legs are trousers)
    sw = sw_m = None
    trim = None
    if pattern == "patterned" and (st := stripe_swatch(crop, m)) is not None:
        sw, each = st
        trim = (trims(crop, m) or None) if kind in BY_SLEEVE or kind in ("t-shirt", "long-sleeve tee", "polo") else None
        tall = int(np.ptp(np.nonzero(m.any(axis=1))[0])) + 1
        metres = GARMENT_M.get(length or "", GARMENT_M["dress"] if kind == "dress" else GARMENT_M["top"])
        sw_m = round(sw.shape[1] * each * metres / tall, 4)
        sw = c if (c := crisp(sw)) is not None else sw
    elif pattern == "patterned":
        sw = swatch(crop, sm)
        if sw is None and sm is not m:  # (white stripes on a white ground went with the ground: the
            # cloth left was thin navy strips, no whole patch of it; the cut-out as it is has them)
            sm = m
            sw = swatch(crop, sm)
        tall = int(np.ptp(np.nonzero(sm.any(axis=1))[0])) + 1
        metres = GARMENT_M.get(length or "", GARMENT_M["dress"] if kind == "dress" else GARMENT_M["top"])
        sw_m = round(sw.shape[1] * metres / tall, 4) if sw is not None else None
        if sw is not None:
            sw = c if (c := crisp(sw)) is not None else sw  # (the same metres across, more pixels)
    rgba = np.dstack([crop, (m * 255).astype(np.uint8)])
    return Recognition(
        label=best, kind=kind, confidence=round(conf, 3), colour_hex=hexc, palette=palette, pattern=pattern,
        alternatives=[(labels[i], round(float(probs[i]), 3)) for i in order[1:5]],
        cutout=rgba, mask_share=round(float(fg.sum()) / max(1, (x1 - x0) * (y1 - y0)), 3), sleeves=sleeves,
        length=length, legs_ratio=ratio, hems=hems, swatch=sw, swatch_m=sw_m, style=style, fit=fit,
        waist=waist, cords=cords, stripes=stripes, trims=trim,
    )


# Kinds that are never sportswear, whatever the style vote says (a plaid mini skirt, a floral
# maxi dress, a striped blouse all read as "activewear" to the zero-shot prompts).
NEVER_SPORT = {"skirt", "dress", "shirt", "polo", "flats", "boots"}


def plausible_style(style: str | None, kind: str | None, pattern: str | None, waist: str | None,
                    hems: str | None) -> str | None:
    """The style vote, kept only where the garment bears it out. "sport" needs evidence: trousers
    or shorts with a drawstring waist or gathered (cuffed) ankles, a top in plain cloth (a print
    is rarely activewear); never a skirt, dress or shirt. Otherwise the garment is read as casual."""
    if style != "sport":
        return style
    if kind in NEVER_SPORT:
        return "casual"
    if kind in LEG_KINDS:
        return style if waist == "drawstring" or hems == "gathered" else "casual"
    return style if pattern == "plain" else "casual"


def style_of(item: Item) -> str:
    """What a library garment is for: "sport" (tagged so: joggers, a jersey, running trainers),
    "smart" (formality 2) or "casual"."""
    if "sport" in item.tags:
        return "sport"
    return "smart" if item.formality >= 2 else "casual"


OUTLINE_N = 48  # outlines are compared at this size, each stretched to its own box
TEXT_W = 1.5  # weight of the cut's description against the outline (chosen on 18 test photos: 1.5-2 got all)


def _box(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
    """A mask cropped to its box and stretched to OUTLINE_N square, and the box's height / width."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 20:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    small = cv2.resize(m.astype(np.uint8) * 255, (OUTLINE_N, OUTLINE_N), interpolation=cv2.INTER_AREA) > 127
    return small, m.shape[0] / m.shape[1]


def outline_match(photo_mask: np.ndarray, garment_mask: np.ndarray) -> float:
    """How alike two front outlines are: their overlap, each in its own box, less the difference of
    their proportions (a mini skirt is wide and short; a knee-length one taller, flaring)."""
    a, b = _box(photo_mask), _box(garment_mask)
    if a is None or b is None:
        return 0.0
    (pa, ra), (pb, rb) = a, b
    iou = float((pa & pb).sum()) / max(1, int((pa | pb).sum()))
    return iou - 0.5 * abs(float(np.log(ra / rb)))


def choose(model: FashionModel, kind: str, items: list[Item], body: str,
           photo_embedding: np.ndarray | None = None, style: str | None = None,
           photo_mask: np.ndarray | None = None) -> Item:
    """The library garment of `kind` that best matches the photo's cut: among those made for the
    user's body (a man's tee came out as a woman's crew tee), the one whose front outline is most
    like the photo's cut-out (photo_mask; garments.outline), with its cut's description. Sportswear
    from sportswear (track pants are made from joggers, not suit trousers: those, dyed light grey,
    showed their sheen and the welts of their pockets); other styles don't decide (a floral maxi
    dress read as smart came out as the only smart dress, a shift dress)."""
    from ..garments import outline

    cands = [i for i in items if i.kind == kind]
    if not cands:
        raise ValueError(f"no library garment of kind {kind!r}")
    cands = [i for i in cands if body in i.fits] or cands
    if style == "sport":
        cands = [i for i in cands if style_of(i) == style] or cands
    if len(cands) == 1 or photo_embedding is None:  # (nothing to compare the photo with: its style)
        return ([i for i in cands if style and style_of(i) == style] or cands)[0]
    score = TEXT_W * (model.embed_texts([i.shape for i in cands]) @ photo_embedding)
    shapes = [outline(i.id) for i in cands] if photo_mask is not None else []
    if shapes and all(s is not None for s in shapes):  # (the user's own Avaturn pieces have none)
        score = score + np.array([outline_match(photo_mask, s) for s in shapes])
    return cands[int(np.argmax(score))]


def photo_embedding(model: FashionModel, cut: np.ndarray) -> np.ndarray:
    """Embedding of a stored RGBA cut-out (as saved by the try-on job)."""
    rgb, m = cut[..., :3], cut[..., 3] > 127
    return model.embed_image(_on_white(np.ascontiguousarray(rgb), m))
