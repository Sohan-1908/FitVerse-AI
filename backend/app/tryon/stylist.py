"""Complete the look: five outfits built around the garment the user photographed.

Rule-based and explainable, no model needed. The stylist adds the missing pieces (a bottom and
shoes for a top; a top and shoes for a bottom; shoes for a dress; a top and a bottom for shoes)
from the 3D library, each dyed to a colour from a small wardrobe palette, and scores every
combination:

- colour harmony with the photographed garment and between the added pieces: neutrals go with
  anything; analogous hues (close on the colour wheel) and muted complements work; hues a quarter
  turn apart clash; neighbouring pieces need some light/dark contrast or the outfit looks muddy;
- a printed garment gets plain neutral partners;
- formality: a smart shirt wants smart trousers, not cargo pants;
- skin tone: a top added near the face should not be the same lightness and hue as the skin;
- style: what the photographed garment is for (the photo says: track pants are sportswear) sets the
  pieces around it: sporty looks round track pants (a jersey or a hoodie, running trainers), not a
  dress shirt and polished shoes; and the accessories each look is finished with.

The five best looks that differ in the piece next to the photographed garment are returned, each
with a one-line reason. Colours work in CIE Lab (lightness L 0..100, hue angle on the a/b plane).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product

from ..garments import Item, accessories
from .recognise import SLOTS, style_of

# Wardrobe colours the stylist dyes added pieces in, and the slots each suits.
# (name, hex, neutral, slots)
SHADES: list[tuple[str, str, bool, tuple[str, ...]]] = [
    ("black", "#1d1e22", True, ("top", "bottom", "shoes")),
    ("charcoal", "#3b3e45", True, ("top", "bottom")),
    ("navy", "#25304d", True, ("top", "bottom", "shoes")),
    ("mid-grey", "#8a8d93", True, ("top", "bottom")),
    ("white", "#efefea", True, ("top", "bottom", "shoes")),
    ("cream", "#e6dcc6", True, ("top", "bottom")),
    ("beige", "#c4ae8a", True, ("bottom", "shoes")),
    ("denim blue", "#4a6184", True, ("bottom",)),
    ("olive", "#5a5f3e", True, ("top", "bottom")),
    ("brown", "#5e3f2a", True, ("bottom", "shoes")),
    ("tan", "#a5754a", True, ("shoes",)),
    ("burgundy", "#6b2232", False, ("top", "bottom")),
    ("rust", "#a4502c", False, ("top",)),
    ("mustard", "#c99a2e", False, ("top",)),
    ("sage", "#9aab8c", False, ("top",)),
    ("sky blue", "#9dbbd8", False, ("top",)),
    ("blush", "#e0b4ac", False, ("top",)),
    # (more shades for the pieces next to the garment: with ten, every navy top got the same six)
    ("khaki", "#8f8a5c", True, ("bottom",)),
    ("stone", "#b8ae9c", True, ("bottom", "shoes")),
    ("light grey", "#c4c6c9", True, ("top", "bottom", "shoes")),
    ("light denim", "#8aa3c2", True, ("bottom",)),
    ("chocolate", "#3e2a20", True, ("bottom", "shoes")),
    ("forest green", "#2e4a36", False, ("top", "bottom")),
    ("terracotta", "#b45f45", False, ("top", "bottom")),
    ("teal", "#1f6f70", False, ("top",)),
    ("lilac", "#b7a0d0", False, ("top",)),
    ("coral", "#e2725b", False, ("top",)),
]

# Names for the photographed garment's colour (nearest in Lab), used in the reasons.
COLOUR_NAMES = {
    "black": "#1d1e22", "charcoal": "#3b3e45", "grey": "#8a8d93", "light grey": "#c4c6c9", "white": "#efefea",
    "cream": "#e6dcc6", "beige": "#c4ae8a", "brown": "#5e3f2a", "tan": "#a5754a", "navy": "#25304d",
    "blue": "#2f5fb0", "denim blue": "#4a6184", "sky blue": "#9dbbd8", "teal": "#1f6f70", "green": "#2f7a3e",
    "olive": "#5a5f3e", "sage": "#9aab8c", "mustard": "#c99a2e", "yellow": "#e8cf3a", "orange": "#e07a2a",
    "rust": "#a4502c", "red": "#c0282d", "maroon": "#4a181b", "burgundy": "#6b2232", "pink": "#e58fae",
    "blush": "#e0b4ac", "purple": "#5d3a7a", "lilac": "#b7a0d0",
}

NOUNS = {
    "t-shirt": "tee", "long-sleeve tee": "long-sleeve tee", "polo": "polo", "shirt": "shirt", "sweater": "sweater",
    "tank top": "tank top", "trousers": "trousers", "shorts": "shorts", "skirt": "skirt", "dress": "dress",
    "boots": "boots", "flats": "flats", "trainers": "trainers",
}
PLURAL = {"trousers", "shorts", "boots", "flats", "trainers"}
VIBES = ("Casual", "Smart-casual", "Smart")
# What each style is worn with, by how well a piece suits it: pieces of the style get a bonus; ones
# that are wrong for it (a dress shirt with track pants) a penalty big enough that they come last.
STYLE_FORMALITY = {"sport": 0, "casual": 0, "smart": 2}
# Accessories each look is finished with (catalogue ids, garments/accessories.json: said, and worn
# where the avatar can wear them): one from each group (for the neck, the wrist, the hand or the
# rest), different in each look. Sporty looks get no jewellery (rings with track pants). No chains or
# necklaces: worn on the avatar, they came out through the neck of the top.
EXTRA_GROUPS = {
    "sport": [["sports-watch", "fitness-band", "silicone-wristband"],
              ["baseball-cap", "headband"],
              ["gym-duffel", "water-bottle", "running-belt"]],
    "casual": [["leather-bracelet", "beaded-bracelet", "leather-strap-watch"],
               ["silver-ring", "signet-ring", "black-steel-ring"],
               ["crossbody-bag", "canvas-tote", "beanie"]],
    "smart": [["steel-watch", "silver-chain-bracelet", "dress-watch"],
              ["silver-ring", "signet-ring", "gold-band-ring"],
              ["leather-belt", "pocket-square", "leather-briefcase"]],
}
EXTRAS = {k: [x for g in groups for x in g] for k, groups in EXTRA_GROUPS.items()}
CUFFLINKS = "cufflinks"  # (with a shirt, in a smart look)


def phrase(accessory_id: str) -> str:
    """How a catalogue accessory is said: "a silver ring"."""
    a = accessories.by_id(accessory_id)
    if a is None:
        raise KeyError(f"accessory {accessory_id!r} is not in the catalogue")
    return a.phrase


# Jeans only come in jeans' colours, and nothing else is "denim blue".
DENIM_SHADES = {"denim blue", "black", "charcoal", "navy", "mid-grey", "light denim", "white"}
DENIM_ONLY = {"denim blue", "light denim"}  # (washes of denim: not for chinos or joggers)
# Shoes only come in their usual colours (no white boots).
SHOE_SHADES = {"boots": {"black", "brown", "tan", "navy", "chocolate"},
               "flats": {"black", "navy", "beige", "tan", "brown", "stone"},
               "trainers": {"white", "black", "navy", "light grey", "stone"}}
# Pieces the user was already offered in earlier try-ons go down the list by this much (a new
# garment gets new looks where good ones are left; the user saw the same jeans for every shirt).
SEEN_LEAD, SEEN_OTHER = 0.6, 0.25
LOOKS = 5  # looks offered (besides the garment with plain basics)
DISTINCT = 22  # colour difference (Lab) that makes two looks' lead pieces look different
NEEDS = {"top": ("bottom", "shoes"), "bottom": ("top", "shoes"), "dress": ("shoes",), "shoes": ("top", "bottom")}


# ---------------------------------------------------------------- colour maths


def lab(hex_colour: str) -> tuple[float, float, float]:
    h = hex_colour.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def chroma(c: tuple[float, float, float]) -> float:
    return math.hypot(c[1], c[2])


def hue_gap(c1, c2) -> float:
    d = abs(math.degrees(math.atan2(c1[2], c1[1])) - math.degrees(math.atan2(c2[2], c2[1]))) % 360
    return min(d, 360 - d)


def delta_e(c1, c2) -> float:
    return math.dist(c1, c2)


def colour_name(hex_colour: str) -> str:
    c = lab(hex_colour)
    return min(COLOUR_NAMES, key=lambda n: delta_e(c, lab(COLOUR_NAMES[n])))


@dataclass(frozen=True)
class Colour:
    name: str
    hex: str
    neutral: bool

    @property
    def lab(self):
        return lab(self.hex)


def harmony(a: Colour, b: Colour) -> float:
    """How well two garment colours go together, about 0..1."""
    la, lb = a.lab, b.lab
    if a.neutral or b.neutral or chroma(la) < 15 or chroma(lb) < 15:
        score = 0.75
    else:
        gap = hue_gap(la, lb)
        if gap < 30:
            score = 0.55  # tonal
        elif gap < 75:
            score = 0.6  # analogous
        elif gap < 140:
            score = 0.25  # a quarter turn apart: clashes
        else:
            score = 0.7 - (0.25 if min(chroma(la), chroma(lb)) > 45 else 0)  # complements, best muted
    d_light = abs(la[0] - lb[0])
    score += 0.12 * min(1.0, d_light / 30)
    if d_light < 6:
        score -= 0.15  # same lightness: the pieces blur together
    return score


# ---------------------------------------------------------------- looks


@dataclass
class Piece:
    slot: str
    item: Item
    colour: Colour

    @property
    def label(self) -> str:
        return f"{self.colour.name} {noun(self.item)}"


@dataclass
class Look:
    n: int
    title: str
    reason: str
    pieces: list[Piece]
    score: float
    formality: float = field(default=1.0)
    extras: list[str] = field(default_factory=list)  # accessories to finish it with, as said
    extra_ids: list[str] = field(default_factory=list)  # the same, as accessory catalogue ids
    picked_by: str = "rules"  # "ai": the local model chose its lead piece and said why

    @property
    def key(self) -> str:
        """Identifies what is worn (garments and colours), so a built look is reused only if unchanged."""
        import hashlib

        spec = "|".join(f"{p.slot}:{p.item.id}:{p.colour.hex}" for p in self.pieces)
        return hashlib.sha1(spec.encode()).hexdigest()[:10]


def _candidates(slot: str, items: list[Item], body: str) -> list[Piece]:
    out = []
    for it in items:
        if SLOTS[it.category] != slot or body not in it.fits:
            continue
        for name, hexc, neutral, slots in SHADES:
            denim = it.pattern == "denim"
            if (name in DENIM_ONLY and not denim) or (denim and name not in DENIM_SHADES):
                continue
            if slot in slots and (slot != "shoes" or name in SHOE_SHADES.get(it.kind, {name})):
                out.append(Piece(slot, it, Colour(name, hexc, neutral)))
    return out


def suits(item: Item, style: str) -> float:
    """How well a piece goes in a look of `style`: 1 of it, 0 fine, below 0 wrong for it."""
    own = style_of(item)
    if style == "sport":
        if own == "sport" or "athleisure" in item.tags:
            return 1.0
        if own == "smart" or item.kind in ("shirt", "boots") or "sandals" in item.tags:
            return -1.0  # (a dress shirt, polished shoes, boots or sandals with track pants)
        return 0.0 if item.kind in ("trainers", "t-shirt", "sweater") else -0.4
    if style == "smart":
        return 1.0 if own == "smart" else -1.0 if own == "sport" or "sandals" in item.tags else 0.0
    return -0.5 if own == "smart" and item.kind != "shirt" else 0.0  # (casual: a shirt goes, dress shoes less)


def short_legs(item: Item) -> bool:
    """Shorts, or trousers cut to three-quarter length."""
    return item.kind == "shorts" or (item.kind == "trousers" and "three-quarter" in item.tags)


def clashes(main: Item, pieces: list[Piece]) -> bool:
    """A combination nobody wears, or that can't be shown: boots with shorts, tall boots under
    full-length trousers (they poke through in 3D)."""
    items = [main, *(p.item for p in pieces)]
    bottom = next((i for i in items if i.category == "bottoms"), None)
    shoes = next((i for i in items if i.category == "shoes"), None)
    if bottom is None or shoes is None:
        return False
    return (shoes.kind == "boots" and short_legs(bottom)) or (
        "calf-high" in shoes.shape and bottom.kind == "trousers" and not short_legs(bottom))


def _score(main: Item, mc: Colour, pattern: str, pieces: list[Piece], skin: Colour | None,
           style: str | None = None) -> float:
    score = 0.0
    formality = STYLE_FORMALITY.get(style or "", main.formality)
    for p in pieces:
        score += harmony(mc, p.colour)
        if pattern == "patterned" and not p.colour.neutral:
            score -= 1.2  # a print wants plain, neutral partners (more than variety's slack: REPEAT_SLACK)
        score -= 0.2 * abs(formality - p.item.formality)
        if style:
            score += 0.6 * suits(p.item, style)
    for p, q in zip(pieces, pieces[1:]):
        score += 0.5 * harmony(p.colour, q.colour)
        score -= 0.1 * abs(p.item.formality - q.item.formality)
    by_slot = {p.slot: p for p in pieces}
    if skin is not None and "top" in by_slot:
        top = by_slot["top"].colour
        if abs(top.lab[0] - skin.lab[0]) < 12 or delta_e(top.lab, skin.lab) < 20:
            score -= 0.25  # washes out next to the face
    bottom_item = by_slot["bottom"].item if "bottom" in by_slot else main if main.category == "bottoms" else None
    shoes_item = by_slot["shoes"].item if "shoes" in by_slot else main if main.category == "shoes" else None
    if bottom_item is not None and shoes_item is not None:
        if shoes_item.kind == "boots" and short_legs(bottom_item):
            score -= 2  # nobody wears boots with shorts (football shorts and brown boots came up)
        if "sport" in bottom_item.tags and (shoes_item.kind == "boots" or "sandals" in shoes_item.tags):
            score -= 1  # sports shorts and joggers want trainers
    dressy = main.kind == "dress" or (bottom_item is not None and bottom_item.kind == "skirt")
    if dressy and shoes_item is not None and shoes_item.kind == "trainers":
        score -= 2  # trainers and sports socks under a maxi dress or a skirt: flats, heels or boots
    if "shoes" in by_slot and "bottom" in by_slot:
        if "calf-high" in by_slot["shoes"].item.shape and by_slot["bottom"].item.kind == "trousers":
            score -= 2  # tall boots poke through full-length trousers in 3D: only with shorts and skirts
        if by_slot["shoes"].colour.lab[0] <= by_slot["bottom"].colour.lab[0] + 10:
            score += 0.1  # shoes no lighter than the trousers read as one line
    return score


def noun(item: Item) -> str:
    """What a piece is called in a sentence: by its kind, and a three-quarter-length pair (cut at
    mid-calf) is 3/4 shorts, not trousers."""
    return "3/4 shorts" if item.kind == "trousers" and "three-quarter" in item.tags else NOUNS[item.kind]


def _reason(main: Item, mc: Colour, main_name: str, pieces: list[Piece], vibe: str) -> str:
    first = pieces[0]
    noun_, plural = noun(first.item), first.item.kind in PLURAL
    lead = f"{first.colour.name.capitalize()} {noun_}"
    main_noun = noun(main)
    darker = first.colour.lab[0] < mc.lab[0] - 8
    lighter = first.colour.lab[0] > mc.lab[0] + 8
    if first.colour.neutral:
        verb = ("ground" if plural else "grounds") if darker else ("lift" if plural else "lifts") if lighter else (
            "sit with" if plural else "sits with")
        text = f"{lead} {verb} the {main_name} {main_noun}"
    else:
        gap = hue_gap(first.colour.lab, mc.lab)
        how = "an opposite on the colour wheel, so both stand out" if gap >= 140 else "a close neighbour on the colour wheel"
        text = f"{lead} {'are' if plural else 'is'} {how}"
    if len(pieces) > 1:
        last = pieces[-1]
        verb = "keep" if last.item.kind in PLURAL else "keeps"
        text += f"; {last.label} {verb} it {vibe.lower()}."
    else:
        text += f", {vibe.lower()}."
    return text


@dataclass
class Option:
    """A candidate for the piece next to the photographed garment (its bottoms, or top, or shoes),
    as the rules rank it, for the local model to choose among."""
    key: str  # "<item id>:<colour hex>"
    piece: Piece
    score: float  # its best look's

    @property
    def name(self) -> str:
        """As worn, without the garment's own colour: "mid-grey slim jeans" (not "black slim jeans",
        dyed mid-grey)."""
        it = self.piece.item
        words = [w for w in it.name.split() if w.lower() not in it.colour.lower().split()] or [noun(it)]
        return f"{self.piece.colour.name} {' '.join(words).lower()}"


def _ranked(main: Item, colour_hex: str | None, pattern: str | None, body: str, skin_hex: str | None,
            items: list[Item], style: str | None, seen: frozenset[str] = frozenset()):
    """Every combination of pieces around `main`, scored, best first; with the style, the garment's
    colour and which pools offer a choice. None if a piece is missing."""
    style = style if style in STYLE_FORMALITY else style_of(main)
    slot = SLOTS[main.category]
    hexc = colour_hex or "#808080"
    mc = Colour(colour_name(hexc), hexc, chroma(lab(hexc)) < 15)
    skin = Colour("skin", skin_hex, False) if skin_hex else None
    pools = [_candidates(s, items, body) for s in NEEDS[slot]]
    # Pieces wrong for the style are left out where any fit it (with track pants, once the sporty
    # tops had each led a look, the next "different garment" was a dress shirt).
    pools = [[p for p in pool if suits(p.item, style) >= 0] or pool for pool in pools]
    if any(not p for p in pools):
        return None
    scored = []
    for combo in product(*pools):
        pieces = list(combo)
        s = _score(main, mc, pattern or "plain", pieces, skin, style)
        if seen:
            s -= SEEN_LEAD * (lead_key(pieces[0]) in seen) + SEEN_OTHER * sum(lead_key(p) in seen for p in pieces[1:])
        scored.append((s, pieces))
    scored.sort(key=lambda x: -x[0])
    scored = [x for x in scored if not clashes(main, x[1])] or scored  # (never offered while others go)
    return style, mc, scored, [len({p.item.id for p in pool}) > 1 for pool in pools]


def lead_key(p: Piece) -> str:
    return f"{p.item.id}:{p.colour.hex}"


PER_GARMENT = 3  # a shortlist has at most this many colours of one garment while others are left (eight tees)


def options(main: Item, colour_hex: str | None, pattern: str | None, body: str, skin_hex: str | None,
            items: list[Item], style: str | None = None, count: int = 12,
            seen: frozenset[str] = frozenset()) -> tuple[str, list[Option]]:
    """The best `count` candidates for the piece next to the garment, best first, each a different
    colour from the others (and a different garment, where there is a choice): any three of them
    make three different looks. With a key that changes when they do."""
    import hashlib

    r = _ranked(main, colour_hex, pattern, body, skin_hex, items, style, seen)
    if r is None:
        return "", []
    style_, _, scored, choice = r
    out: list[Option] = []
    for cap in (1, PER_GARMENT, count):  # (each garment once; then up to PER_GARMENT; then any)
        for s, pieces in scored:
            lead = pieces[0]
            if any(o.key == lead_key(lead) for o in out):
                continue
            if any(delta_e(lead.colour.lab, o.piece.colour.lab) < DISTINCT for o in out):
                continue
            if choice[0] and sum(o.piece.item.id == lead.item.id for o in out) >= cap:
                continue
            out.append(Option(lead_key(lead), lead, round(s, 3)))
            if len(out) == count:
                break
        if len(out) == count:
            break
    out.sort(key=lambda o: -o.score)  # (best first, the second pass's too)
    key = hashlib.sha1(f"{LOOKS}|{style_}|{main.id}|{colour_hex}|{pattern}|{'|'.join(o.key for o in out)}".encode()).hexdigest()[:12]
    return key, out


def suggest(main: Item, colour_hex: str | None, pattern: str | None, body: str, skin_hex: str | None,
            items: list[Item], count: int = LOOKS, style: str | None = None, picked: dict | None = None,
            seen: frozenset[str] = frozenset()) -> list[Look]:
    """The best `count` looks around `main` (in colour_hex), different from each other. style: what
    the photographed garment is for ("sport", "casual", "smart"; else the library garment's own).
    picked: the local model's choice among options() ({"key", "leads", "reasons", "source"}, from
    ai/outfits.py): its looks, in its order, if made from the same options; else the rules'."""
    r = _ranked(main, colour_hex, pattern, body, skin_hex, items, style, seen)
    if r is None:
        return []
    style, mc, scored, choice = r
    leads = (picked or {}).get("leads")
    if leads:
        key, opts = options(main, colour_hex, pattern, body, skin_hex, items, style, seen=seen)
        if picked.get("key") == key:
            leads, reasons = balance(leads, picked.get("reasons") or [], opts)
            return _looks(main, mc, style, _chosen_for(leads, scored, choice), {**picked, "leads": leads, "reasons": reasons})
    return _looks(main, mc, style, _chosen(scored, choice, count), None)


def balance(leads: list[str], reasons: list, opts: list[Option]) -> tuple[list[str], list]:
    """The model's lead pieces with no garment in more than its share of the looks (it took the
    shortlist's first five: five tees in five colours, with sweaters left): the extra ones give way
    to the shortlist's best of the other garments (with the rules' reason). In the model's order."""
    item_of = {o.key: o.piece.item.id for o in opts}
    garments = set(item_of.values())
    cap = max(2, -(-len(leads) // max(1, len(garments))))
    keep, said, dropped = [], [], []
    count: dict[str, int] = {}
    for i, k in enumerate(leads):
        g = item_of.get(k, k.split(":")[0])
        if count.get(g, 0) >= cap:
            dropped.append((k, reasons[i] if i < len(reasons) else None))
            continue
        count[g] = count.get(g, 0) + 1
        keep.append(k)
        said.append(reasons[i] if i < len(reasons) else None)
    for o in opts:  # (best first)
        if len(keep) >= len(leads):
            break
        g = o.piece.item.id
        if o.key in keep or count.get(g, 0) >= cap:
            continue
        count[g] = count.get(g, 0) + 1
        keep.append(o.key)
        said.append(None)
    for k, r in dropped:  # (too few others to fill with: the model's own, after all)
        if len(keep) >= len(leads):
            break
        keep.append(k)
        said.append(r)
    return keep, said


REPEAT_SLACK = 1.0  # how much worse (stylist score) a look may be to repeat fewer pieces of the looks before


def _chosen_for(leads: list[str], scored, choice) -> list[tuple[float, list[Piece]]]:
    """For each lead piece in turn, its best look whose other pieces repeat the least of the looks
    before (stone trainers in four looks): a colour seen before counts 1, a garment seen before a
    half; among the looks within REPEAT_SLACK of its best."""
    chosen: list[tuple[float, list[Piece]]] = []
    for lead in leads:
        mine = [(s, pieces) for s, pieces in scored if lead_key(pieces[0]) == lead]
        if not mine:
            continue

        def repeats(pieces):  # (a colour, even of the only shoes there are: black trainers in five looks)
            return sum(sum(p.colour.name == c[1][k].colour.name for c in chosen)
                       + 0.5 * many * sum(p.item.id == c[1][k].item.id for c in chosen)
                       for k, (p, many) in enumerate(zip(pieces, choice)) if k)

        near = [x for x in mine if x[0] >= mine[0][0] - REPEAT_SLACK]
        chosen.append(min(near, key=lambda x: (repeats(x[1]), -x[0])))
    return chosen


POOR = 1.2  # a look this far below the best isn't offered for variety's sake: a garment again, in a new colour


def _chosen(scored, choice, count: int) -> list[tuple[float, list[Piece]]]:
    # Different looks: each added piece is a different garment in each look where there is a choice
    # (the same joggers came in all three, in three colours), and the piece next to the photographed
    # garment a different colour.
    chosen: list[tuple[float, list[Piece]]] = []
    floor = scored[0][0] - POOR if scored else 0.0
    for s, pieces in scored:
        if s < floor:
            break  # (far worse than the best: a teal sweater with a pink print; a repeat below instead)
        lead = pieces[0]
        if any(delta_e(lead.colour.lab, c[1][0].colour.lab) < DISTINCT for c in chosen):
            continue
        if any(many and any(p.item.id == c[1][k].item.id or (k and p.colour.name == c[1][k].colour.name)
                            for c in chosen)
               for k, (p, many) in enumerate(zip(pieces, choice))):
            continue  # (nor the other pieces' colours: black shoes in two looks)
        chosen.append((s, pieces))
        if len(chosen) == count:
            break
    if len(chosen) < count:  # a small library: allow repeats of the same garments in new colours
        for s, pieces in scored:
            if all(pieces is not c[1] for c in chosen) and all(
                delta_e(pieces[0].colour.lab, c[1][0].colour.lab) >= DISTINCT / 2 for c in chosen
            ):
                chosen.append((s, pieces))
            if len(chosen) == count:
                break
    return chosen


def _looks(main: Item, mc: Colour, style: str, chosen, picked: dict | None) -> list[Look]:
    looks = []
    main_name = mc.name
    main_f = STYLE_FORMALITY.get(style, main.formality)
    reasons = (picked or {}).get("reasons") or []
    for n, (s, pieces) in enumerate(chosen, 1):
        f = (main_f + sum(p.item.formality for p in pieces)) / (1 + len(pieces))
        vibe = "Sporty" if style == "sport" and any(suits(p.item, "sport") > 0 for p in pieces) else VIBES[min(2, round(f))]
        groups = EXTRA_GROUPS.get(style, EXTRA_GROUPS["casual"])
        # three groups a look, in turn (wrist, ring, the rest), each its own pick
        pick = [g[(n - 1) % len(g)] for g in (groups[(n - 1 + k) % len(groups)] for k in range(3))]
        if style == "smart" and main.kind == "shirt" and n == 1:
            pick[-1] = CUFFLINKS
        said = reasons[n - 1] if n - 1 < len(reasons) else None
        looks.append(Look(n=n, title=vibe, reason=said or _reason(main, mc, main_name, pieces, vibe), pieces=pieces,
                          score=round(s, 3), formality=round(f, 2), extras=[phrase(i) for i in pick],
                          extra_ids=pick, picked_by="ai" if said else "rules"))
    return looks


def piece_reasons(look: Look) -> list[str]:
    """Why each piece of a look goes, in the order of its pieces (said in the bubble when the piece
    is tapped on the avatar): the one next to the garment, the AI's reason (or the rules'); each
    other (the shoes), how it goes with that one."""
    if not look.pieces:
        return []
    first = look.pieces[0]
    out = [look.reason if look.picked_by == "ai" else look.reason.split(";")[0].rstrip(".") + "."]
    for p in look.pieces[1:]:
        plural = p.item.kind in PLURAL
        they, verb = ("they", "") if plural else ("it", "s")
        d = p.colour.lab[0] - first.colour.lab[0]
        how = (f"darker, {they} ground{verb} the outfit" if d < -10 else
               f"lighter, {they} lift{verb} it at the feet" if d > 10 else
               f"just as deep, {they} carr{'y' if plural else 'ies'} the line down to the floor")
        name, with_ = Option(lead_key(p), p, 0.0).name, Option(lead_key(first), first, 0.0).name
        out.append(f"{name[:1].upper()}{name[1:]} with the {with_}: {how}, and keep{verb} it {look.title.lower()}.")
    return out
