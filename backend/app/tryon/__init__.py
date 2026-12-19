"""Try-on: a photo of a garment in a store → the user's avatar wearing the closest 3D garment.

The job (run in the background after upload):
1. recognise the garment in the photo (recognise.py): kind, colour, cut-out;
2. keep only the cut-out (the store photo may show other people), delete the photo;
3. choose the library garment of that kind that best matches the cut;
4. rebuild the user's avatar in Blender, reusing its saved body fit, wearing that garment dyed to
   the photo's colour, with plain defaults for the rest of the outfit.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

import json
import struct

import cv2
import numpy as np
from sqlmodel import Session, select

from .. import garments as library
from ..garments import accessories as catalogue
from ..garments import wardrobe
from ..ai import accessories as ai_accessories
from ..ai import garment_attributes
from ..ai import outfits as ai_outfits
from ..avatar import detect, makehuman
from ..config import get_settings
from ..db import get_engine
from ..models import Avatar, SavedLook, TryOn
from . import fashion, recognise, stylist

log = logging.getLogger(__name__)

# The rest of the outfit while trying on one garment: plain, neutral pieces from the library.
DEFAULTS = {
    "female": {"top": "white-crew-tee", "bottom": "denim-shorts", "shoes": "blue-trainers"},
    "male": {"top": "white-tee-men", "bottom": "grey-wool-trousers", "shoes": "blue-trainers"},
}
# Shoes the basics wear with a dress or a skirt: trainers and sports socks are for trousers and shorts.
DRESSY_SHOES = {"female": "black-ballet-flats", "male": "brown-ankle-boots"}


class TryOnError(RuntimeError):
    """A problem the user can act on; the message is shown to them."""


def tryon_dir(user_id: int, tryon_id: int) -> Path:
    return get_settings().data_path / "tryons" / str(user_id) / str(tryon_id)


def avatar_ready(av: Avatar | None) -> bool:
    """Try-on needs an approved MakeHuman avatar (its saved fit is reused)."""
    return bool(av and av.status == "approved" and (av.shape_params or {}).get("makehuman"))


def avaturn_source(av: Avatar) -> Path | None:
    """The user's Avaturn export the avatar is made from, if it was imported from Avaturn."""
    p = av.shape_params or {}
    rel = p.get("avaturn_glb") or p.get("head_glb")
    return get_settings().data_path / rel if rel else None


def avaturn_body_source(av: Avatar) -> Path | None:
    """The user's avatar exported from Avaturn without clothes, if they gave it at import."""
    rel = (av.shape_params or {}).get("avaturn_body_glb")
    return get_settings().data_path / rel if rel else None


def not_ready_reason(av: Avatar | None) -> str:
    """Why garments can't be tried on the user's avatar yet (shown to them)."""
    return "Create and approve your avatar first, then try garments on it."


# With CLOTH_DRAPE on, garments that hang loose get a short cloth simulation in Blender (folds,
# sleeves settling on the arms); trousers, shorts and shoes stay as fitted (draped trouser hems
# catch on the shoes).
DRAPED = {"t-shirt", "long-sleeve tee", "polo", "shirt", "sweater", "tank top", "dress", "skirt"}

# Untucked, an Avaturn piece of these kinds hangs this far (m) below the waistband: Avaturn's tops
# end at the belt, which on a shirt looks tucked in.
# Tees too: Avaturn's ended level with the waistband, and the user wanted them longer (over it).
UNTUCKED_HANG = {"shirt": 0.12, "t-shirt": 0.05, "long-sleeve tee": 0.05, "polo": 0.05, "tank top": 0.05}

# Tops that can be tucked into the bottom (a sweater or hoodie isn't).
TUCKABLE = {"t-shirt", "long-sleeve tee", "polo", "shirt", "tank top"}

# Tops with long sleeves: a piece of the user's Avaturn outfits of these kinds is worn with its
# sleeves down to the wrist (an Avaturn shirt can come with them rolled up), or rolled up on request.
ROLLABLE = {"long-sleeve tee", "shirt", "sweater"}

# How long a photographed bottom's legs are (see recognise.LENGTHS), as the avatar's build takes it.
LEG_LENGTHS = {"full", "three-quarter", "shorts"}

# Library textures that are a print (not just the cloth's weave): smoothed before dyeing to a plain colour.
WOVEN = {"plain", "knit", "denim", "textured", ""}


def outfit(main: library.Item, body: str, colour_hex: str | None, pattern: str | None = "plain",
           look: stylist.Look | None = None, own_clothes: bool = False, tucked: bool = False,
           rolled: bool = False, length: str | None = None, hems: str | None = None,
           print_file: str | None = None, print_m: float | None = None, fit: str | None = None,
           stripes: list | None = None, cords: str | None = None, waist: str | None = None,
           trims: dict | None = None) -> list[dict]:
    """The garments to wear: the tried-on one (dyed to the photo's colour) plus either a stylist
    look's pieces (each dyed to its colour) or plain defaults. own_clothes: the avatar is dressed
    already (an Avaturn avatar keeps its own clothes where nothing replaces them): no defaults.
    tucked: the top is tucked into the bottom (else a shirt hangs over it). rolled: a long-sleeved
    top's sleeves are rolled up (else they reach the wrist). length: the photographed bottom's leg
    length ("full", "three-quarter", "shorts"): a piece of the user's Avaturn outfits is worn that
    long (its legs lengthened or cut). hems: "gathered" ankles (a drawstring's: cargo, joggers) are
    gathered in on it too. print_file, print_m: the photo's print as cloth (a swatch print_m metres
    across): the tried-on Avaturn piece is printed with it, not dyed one colour. fit ("wide",
    "straight"): a bottom's legs are let out to it (and "open" hems let out a jogger's cuffs).
    stripes [(hex, metres), ...]: side stripes down its legs. cords: its drawstring's colour.
    waist "drawstring": an elastic waist, worn at the waist (the Avaturn piece's comes up to it).
    trims {"neck": hex, "cuffs": hex}: a printed top's neckband and cuffs, one colour."""
    items = {i.id: i for i in library.load_catalogue()}
    slot = recognise.SLOTS[main.category]
    wear: dict[str, tuple[library.Item, str | None, bool]] = {
        slot: (main, colour_hex, smoothed(main, pattern))}
    if look is not None:
        for piece in look.pieces:
            wear[piece.slot] = (piece.item, piece.colour.hex, piece.item.pattern not in WOVEN)
    elif own_clothes:
        pass
    elif slot == "dress":
        wear["shoes"] = (items[DRESSY_SHOES[body]], None, False)
    else:
        if main.kind == "skirt":
            wear["shoes"] = (items[DRESSY_SHOES[body]], None, False)
        for s in ("top", "bottom", "shoes"):
            wear.setdefault(s, (items[DEFAULTS[body][s]], None, False))
    out = []
    for s, (it, colour, flatten) in wear.items():
        g = {"slot": s, "asset": it.asset}
        if it.avaturn and s == "top" and not tucked and it.kind in UNTUCKED_HANG:
            g["hang"] = UNTUCKED_HANG[it.kind]
        if it.avaturn and s == "top" and "layered" in it.tags and colour:
            g["layers"] = "outer"  # a tee over a long-sleeved top, worn as a plain tee: the top under it goes
        if it.avaturn and s == "top" and it.kind in ROLLABLE:
            g["sleeves"] = "rolled" if rolled else "full"
        if it.avaturn and s == "bottom" and it is main and length in LEG_LENGTHS:
            g["length"] = length
        if it.avaturn and s == "bottom" and it is main and hems in ("gathered", "open"):
            g["hems"] = hems
        if it.avaturn and s == "bottom" and it is main and fit in ("wide", "straight") and hems != "gathered":
            g["fit"] = fit
        if it.avaturn and s == "bottom" and it is main and stripes:
            g["stripes"] = [list(x) for x in stripes]
        if it.avaturn and s == "bottom" and it is main and cords:
            g["cords"] = cords
        if it.avaturn and s == "shoes" and "socks" in it.tags:
            g["socks"] = True  # (worn with socks up the shin: full-length legs go down over them to the ankle)
        if it.avaturn and s == "bottom" and ((it is main and waist == "drawstring") or "joggers" in it.tags):
            g["waist"] = "drawstring"  # (worn at the waist, and never with a belt)
        if it.avaturn and it is main and print_file and print_m:
            g["print"], g["print_m"] = print_file, print_m
            if trims and s == "top":
                g["trims"] = trims
        if not it.avaturn:  # (an Avaturn piece is worn as Avaturn made it)
            if it.kind in DRAPED and get_settings().cloth_drape:
                g["drape"] = True
            if s in ("top", "dress"):  # (the avatar's build makes a collar stand)
                g["collar"] = "collar" in it.shape
            if it.kind == "tank top" and "thin straps" not in it.shape:
                g["straps"] = "narrow"  # (the keyhole tank's straps sat out at the ends of the shoulders)
        if colour:
            g["colour_hex"] = colour
            g["flatten"] = flatten
        out.append(g)
    return out


def smoothed(item: library.Item, photo_pattern: str | None) -> bool:
    """Whether the tried-on garment's own print is smoothed away when it is dyed: for a plain photo,
    and always on a piece of the user's Avaturn outfits (a graphic tee's graphic is never the
    photo's; the photo's print goes on over it). A library garment keeps its own for a patterned
    photo (stripes for stripes): only Avaturn pieces take the photo's print."""
    return item.pattern not in WOVEN and (photo_pattern == "plain" or item.avaturn)


def worn_name(item: library.Item, dyed: bool, photo_pattern: str | None) -> str:
    """The library garment's name as worn: it was dyed to the photo's colour (and its print smoothed
    away), so "Grey henley polo" becomes "Henley polo" and "Blue graphic tee" a T-shirt."""
    if not dyed:
        return item.name
    flattened = smoothed(item, photo_pattern)
    drop = {item.colour.lower()} | ({item.pattern.lower(), "graphic", "print"} if flattened else set())
    words = [w for w in item.name.split() if w.lower() not in drop] or item.name.split()
    name = " ".join(words)
    if name.lower() == "tee":
        return "T-shirt"
    return name[:1].upper() + name[1:]


def item(garment_id: str | None) -> library.Item | None:
    """A garment by id: the catalogue's, or a piece of a known Avaturn outfit."""
    return next((i for i in (*library.load_catalogue(), *wardrobe.all_pieces()) if i.id == garment_id), None)


def looks_for(t: TryOn, av: Avatar | None) -> list[stylist.Look]:
    """The stylist's looks around a finished try-on's garment ([] if there is nothing to build on).
    Around a piece of the user's Avaturn outfits, the looks are made of their other pieces (the
    MakeHuman garments and Avaturn's can't be worn together)."""
    args = _stylist_args(t, av)
    if args is None:
        return []
    d = t.details or {}
    return stylist.suggest(*args, style=d.get("style"), picked=d.get("looks_ai"), seen=seen_pieces(t))


SEEN_TRY_ONS = 8  # earlier try-ons whose suggestions a new one steers away from


def seen_pieces(t: TryOn) -> frozenset[str]:
    """The pieces (stylist.lead_key) the user was offered in try-ons before this one, as recorded
    when its looks were first chosen (so they don't change when the user makes more)."""
    return frozenset((t.details or {}).get("seen", {}).get("pieces") or [])


def seen_accessories(t: TryOn) -> frozenset[str]:
    return frozenset((t.details or {}).get("seen", {}).get("accessories") or [])


def seen_before(t: TryOn) -> dict:
    """What the user's last SEEN_TRY_ONS try-ons before this one offered: their looks' pieces and
    accessories. A new garment's looks then go to other pieces where good ones are left."""
    pieces, accessories = [], []
    with Session(get_engine()) as session:
        rows = session.exec(select(TryOn).where(TryOn.user_id == t.user_id, TryOn.id < (t.id or 0),
                                                TryOn.status == "ready")
                            .order_by(TryOn.id.desc()).limit(SEEN_TRY_ONS)).all()  # type: ignore[union-attr]
        for prev in rows:
            av = session.get(Avatar, prev.avatar_id) if prev.avatar_id else None
            try:
                for lk in looks_for(prev, av):
                    pieces += [stylist.lead_key(p) for p in lk.pieces]
            except Exception:  # noqa: BLE001 (a garment no longer known: nothing to steer from)
                continue
            for v in ((prev.details or {}).get("look_accessories") or {}).get("by_look", {}).values():
                accessories += [a["id"] for a in v.get("items") or []]
    return {"pieces": sorted(set(pieces)), "accessories": sorted(set(accessories)),
            "from": sorted(r.id for r in rows)}


def _stylist_args(t: TryOn, av: Avatar | None) -> tuple | None:
    if not t.garment_id or av is None:
        return None
    main = item(t.garment_id)
    if main is None:
        return None
    items = wardrobe.pieces(av) if main.avaturn else library.load_catalogue()
    p = av.shape_params or {}
    return main, t.colour_hex, t.pattern, av.body_type or "male", p.get("skin_tone") or av.skin_tone, items


def shortlist_key(t: TryOn, av: Avatar | None) -> str:
    """The key of the stylist's shortlist for the piece next to the garment (stylist.options)."""
    args = _stylist_args(t, av)
    return stylist.options(*args, style=(t.details or {}).get("style"), seen=seen_pieces(t))[0] if args else ""


def measured_colours(palette: list | None) -> list[str]:
    """The names of the colours measured in the photo (a tenth of it or more) that a model-written
    reason may name; a very pale one may be called white too (stripes of #c6c8d2 read as white)."""
    out = []
    for h, share in palette or []:
        if share >= 0.1:
            out.append(stylist.colour_name(h))
            if stylist.lab(h)[0] >= 78:
                out.append("white")
    return list(dict.fromkeys(out))


def choose_looks(t: TryOn, av: Avatar | None, cutout: np.ndarray | None) -> dict | None:
    """The local model's choice of the looks' lead pieces (ai/outfits.py), for details["looks_ai"]."""
    args = _stylist_args(t, av)
    if args is None:
        return None
    d = t.details if t.details is not None else {}
    if "seen" not in d:  # (recorded once, the first time its looks are chosen)
        d["seen"] = seen_before(t)
        t.details = d
    key, opts = stylist.options(*args, style=d.get("style"), seen=seen_pieces(t))
    return ai_outfits.choose(cutout, d.get("attributes") or {}, t.colour_hex, key, opts,
                             measured=measured_colours(d.get("palette")))


def needs_looks(t: TryOn, av: Avatar | None) -> bool:
    """A ready try-on whose looks the model hasn't chosen from the stylist's shortlist as it is now
    (made before it did, or its wardrobe changed since); not one kept or expired."""
    d = t.details or {}
    if t.status != "ready" or d.get("kept") or d.get("expired") or not t.garment_id:
        return False
    if not (tryon_dir(t.user_id, t.id) / "garment.webp").exists():  # type: ignore[arg-type]
        return False
    return (d.get("looks_ai") or {}).get("key") != shortlist_key(t, av)


BASICS_KEY = "basics"  # (plain basics, in the accessories picked per look)


def basics_pieces(t: TryOn, av: Avatar | None) -> list[dict]:
    """What plain basics wear next to the garment, for the accessories: the default pieces (white
    tee, trousers or shorts, trainers; flats with a dress or skirt). An Avaturn avatar keeps its own
    clothes there: none named."""
    main = item(t.garment_id)
    if av is None or main is None or avaturn_source(av) is not None:
        return []
    out = []
    for g in outfit(main, av.body_type or "male", t.colour_hex, t.pattern, None):
        it = next((i for i in library.load_catalogue() if i.asset == g["asset"]), None)
        if it is None or it.id == main.id:
            continue
        hexc = stylist.COLOUR_NAMES.get(it.colour)
        out.append({"slot": g["slot"], "name": it.name[len(it.colour) + 1:] if it.name.lower().startswith(it.colour)
                    else it.name, "colour": it.colour, "hex": hexc, "tags": list(it.tags), "formality": it.formality})
    return out


def _looks_for_accessories(looks: list[stylist.Look], basics: list[dict] | None = None) -> list[dict]:
    return ([{"key": BASICS_KEY, "n": 0, "pieces": basics}] if basics is not None else []) + [
        {"key": lk.key, "n": lk.n, "pieces": [
        {"slot": p.slot, "name": stylist.Option(stylist.lead_key(p), p, 0.0).name[len(p.colour.name) + 1:],
         "colour": p.colour.name, "hex": p.colour.hex, "tags": list(p.item.tags),
         "formality": p.item.formality} for p in lk.pieces]} for lk in looks]


def needs_look_accessories(t: TryOn, av: Avatar | None) -> bool:
    """A ready try-on whose looks the AI hasn't picked accessories for (as they are now). Every
    avatar gets them, listed with each look; only Avaturn avatars wear them in 3D (worn_accessories)."""
    d = t.details or {}
    if t.status != "ready" or d.get("kept") or d.get("expired") or not t.garment_id:
        return False
    if not (tryon_dir(t.user_id, t.id) / "garment.webp").exists():  # type: ignore[arg-type]
        return False
    got = d.get("look_accessories") or {}
    by = got.get("by_look") or {}
    return got.get("version") != ai_accessories.LOOKS_VERSION or BASICS_KEY not in by or any(
        lk.key not in by for lk in looks_for(t, av))


def choose_look_accessories(tryon_id: int) -> bool:
    """Have the model pick each look's accessories (ai/accessories.for_looks). True if done."""
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        av = session.get(Avatar, t.avatar_id) if t and t.avatar_id else None
        if t is None or not needs_look_accessories(t, av):
            return False
        d = t.details or {}
        cut = _load_cutout(tryon_dir(t.user_id, t.id) / "garment.webp")  # type: ignore[arg-type]
        main = item(t.garment_id)
        attrs = {**(d.get("attributes") or {}), "label": f"{t.label or ''} {main.name if main else ''}"}
        got = ai_accessories.for_looks(cut, attrs, t.colour_hex, d.get("style"),
                                       _looks_for_accessories(looks_for(t, av), basics_pieces(t, av)),
                                       measured=measured_colours(d.get("palette")),
                                       body=av.body_type if av else None, seen=seen_accessories(t))
        t.details = {**d, "look_accessories": got}
        t.version += 1
        session.add(t)
        session.commit()
        log.info("try-on %s: accessories for %d looks by %s", tryon_id, len(got["by_look"]), got.get("source"))
        return True


def choose_looks_again(tryon_id: int) -> bool:
    """Have the model choose a try-on's looks from its kept cut-out (see needs_looks). True if done."""
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        av = session.get(Avatar, t.avatar_id) if t and t.avatar_id else None
        if t is None or not needs_looks(t, av):
            return False
        cut = _load_cutout(tryon_dir(t.user_id, t.id) / "garment.webp")  # type: ignore[arg-type]
        got = choose_looks(t, av, cut)
        if got is None:
            return False
        t.details = {**(t.details or {}), "looks_ai": got}  # (and "seen", if choose_looks recorded it)
        t.version += 1
        session.add(t)
        session.commit()
        log.info("try-on %s: looks chosen by %s", tryon_id, got.get("source"))
        return True


def tucked(t: TryOn) -> bool:
    """Whether the user asked for the top tucked into the bottom (untucked by default)."""
    return bool((t.details or {}).get("tucked"))


def can_tuck(item: library.Item | None) -> bool:
    """A top that can go into trousers: one of the user's Avaturn outfit pieces (worn as Avaturn
    made it, tucked into the trousers or hanging over them; the library's tops aren't tucked)."""
    return item is not None and item.avaturn and item.kind in TUCKABLE


def rolled(t: TryOn) -> bool:
    """Whether the user asked for the top's sleeves rolled up (down to the wrist by default)."""
    return bool((t.details or {}).get("rolled"))


def can_roll(item: library.Item | None) -> bool:
    """A long-sleeved top whose sleeves can be rolled up: one of the user's Avaturn outfit pieces."""
    return item is not None and item.avaturn and item.kind in ROLLABLE


def worn(t: TryOn) -> tuple[bool, bool]:
    """How the user asked for the top to be worn: (tucked in, sleeves rolled up)."""
    return tucked(t), rolled(t)


def look_accessories(t: TryOn, look: stylist.Look | None) -> list[dict] | None:
    """The accessories the AI picked for one of the stylist's looks, or plain basics (None)
    (choose_look_accessories), as recommendation items; None for one it hasn't picked for."""
    got = (((t.details or {}).get("look_accessories") or {}).get("by_look") or {}).get(
        BASICS_KEY if look is None else look.key)
    return got["items"] if got else None


def worn_accessories(t: TryOn, av: Avatar | None, look: stylist.Look | None = None) -> list[dict]:
    """The accessories the avatar wears in `look`: those the AI picked for it (or, with plain
    basics, for the garment) that FitVerse models (watch, bracelet or ring;
    ml/blender/accessories_3d.py), as {"id", ...their model}. Only Avaturn avatars wear them."""
    if av is None or avaturn_source(av) is None:
        return []
    out = []
    items = look_accessories(t, look)
    for a in items if items is not None else ((t.details or {}).get("accessories") or {}).get("items") or []:
        acc = catalogue.by_id(a.get("id", ""))
        if acc is not None and acc.asset == catalogue.MODELLED and acc.model:
            out.append(dict(acc.model, id=acc.id))
    return out


def accessories_in(glb: Path) -> list[str]:
    """The accessories a built model was asked to wear, as it records them (the scene's extras);
    none for a model built without, or before they were worn."""
    try:
        with glb.open("rb") as f:
            head = f.read(20)
            if len(head) < 20 or head[:4] != b"glTF":
                return []
            size, kind = struct.unpack("<II", head[12:20])
            if kind != 0x4E4F534A:  # "JSON"
                return []
            doc = json.loads(f.read(size))
    except (OSError, ValueError):
        return []
    scenes = doc.get("scenes") or [{}]
    tag = ((scenes[doc.get("scene", 0)] or {}).get("extras") or {}).get("fitverse_accessories") or ""
    return sorted(x for x in tag.split(",") if x)


def built(folder: Path, name: str, accessories: list[dict]) -> bool:
    """Whether a look's model and picture are there, wearing `accessories` (a model built before
    the AI's picks were worn, or for other picks, is built again)."""
    glb = folder / name
    return (glb.exists() and glb.with_suffix(".png").exists()
            and accessories_in(glb) == sorted(a["id"] for a in accessories))


def look_file(look: stylist.Look | None, tuck: bool = False, roll: bool = False) -> str:
    """The model file for a look (None: the garment with plain basics), tucked in or not, sleeves
    rolled up or not."""
    return f"{f'look-{look.key}' if look else 'tryon'}{'-tucked' if tuck else ''}{'-rolled' if roll else ''}.glb"


def picture_file(look: stylist.Look | None, tuck: bool = False, roll: bool = False) -> str:
    """The full-body picture of the avatar in a look, for the look picker (rendered with the model)."""
    return Path(look_file(look, tuck, roll)).with_suffix(".png").name


# Outfit builds for try-ons run one at a time, so a look tapped while it is being prepared in the
# background is not built twice (Blender itself runs one build at a time anyway).
_building = threading.Lock()
_preparing: set[int] = set()


def preparing(tryon_id: int) -> bool:
    return tryon_id in _preparing


def wearing(t: TryOn, looks: list[stylist.Look]) -> int | None:
    """Which of `looks` the try-on's current model shows: 0 for plain basics, None if none of them."""
    name, style = Path(t.glb_path or "").name, worn(t)
    if name == look_file(None, *style):
        return 0
    return next((lk.n for lk in looks if look_file(lk, *style) == name), None)


def _dress(av: Avatar, glb: Path, garments: list[dict], tuck: bool = False,
           accessories: list[dict] | None = None) -> None:
    """Rebuild the user's avatar from its saved fit, wearing `garments` (and `accessories`, from
    worn_accessories); writes the model and its picture (same name, .png). Built under temporary
    names and then swapped in, so a model being viewed is never half-written."""
    p = av.shape_params
    part, part_png = glb.with_name(glb.stem + ".part.glb"), glb.with_name(glb.stem + ".part.png")
    # Pieces of the user's Avaturn outfits go on as Avaturn made them; MakeHuman garments are fitted.
    have = wardrobe.files(av)
    pieces = [dict(g, glb=str(have[g["asset"]])) for g in garments if g["asset"] in have]
    if pieces and len(pieces) < len(garments):
        raise TryOnError("That outfit mixes garments that can't be worn together yet.")
    try:
        makehuman.build(
            part, gender=av.body_type or "male", height_cm=float(av.height_cm or 170), girths_cm={},
            skin_hex=p.get("skin_tone") or av.skin_tone, hair_hex=p.get("hair_colour"),
            eye_colour=p.get("eye_colour"), fit=p["makehuman"], garments=None if pieces else garments,
            thumb=part_png, avaturn_glb=avaturn_source(av), avaturn_body_glb=avaturn_body_source(av),
            avaturn_pieces=pieces or None, tucked=tuck,
            avaturn_belt_glb=wardrobe.belt_file(av) if pieces and tuck and not any(
                g.get("waist") == "drawstring" for g in pieces) else None,  # (a belt on track pants: no)
            accessories=accessories or None,
        )
        if part_png.exists():
            os.replace(part_png, glb.with_suffix(".png"))
        os.replace(part, glb)
    except makehuman.MakeHumanError as e:
        # Without the bare body, the new top is joined to Avaturn's neck where its clothes end; a
        # turtleneck hides the whole neck, so there is nowhere to join it.
        if "neck ends" in str(e) and avaturn_body_source(av) is None:
            raise TryOnError("Your avatar's collar covers its neck. Update your avatar with both files from "
                             "Avaturn (also the one without clothes), then try again.") from e
        raise
    finally:
        part.unlink(missing_ok=True)
        part_png.unlink(missing_ok=True)


def _main_item(t: TryOn) -> library.Item:
    it = item(t.garment_id)
    if it is None:
        raise TryOnError("That garment isn't available any more.")
    return it


def _build(t: TryOn, av: Avatar, look: stylist.Look | None, tuck_: bool | None = None) -> float | None:
    """Make sure the model and picture for `look` (None: plain basics) exist, worn as the user asked
    (or tucked in or not as tuck_ says); returns the build time in seconds, or None if they were
    there already. Call while holding _building."""
    folder, (tuck, roll) = tryon_dir(t.user_id, t.id), worn(t)  # type: ignore[arg-type]
    tuck = tuck if tuck_ is None else tuck_
    acc = worn_accessories(t, av, look)
    if built(folder, look_file(look, tuck, roll), acc):
        return None
    if not folder.is_dir():
        raise TryOnError("This try-on was deleted.")
    t1 = time.time()
    _dress(av, folder / look_file(look, tuck, roll), worn_outfit(t, av, look), tuck, acc)
    return round(time.time() - t1, 1)


def up_to_date(t: TryOn, av: Avatar | None, look: stylist.Look | None) -> bool:
    """Whether the model and picture of `look` (None: plain basics), as the top is worn now, are
    built and wear the accessories they should."""
    return built(tryon_dir(t.user_id, t.id), look_file(look, *worn(t)), worn_accessories(t, av, look))  # type: ignore[arg-type]


def worn_outfit(t: TryOn, av: Avatar, look: stylist.Look | None) -> list[dict]:
    """The garments the avatar wears in `look` (None: plain basics), the top worn as asked."""
    tuck, roll = worn(t)
    return outfit(_main_item(t), av.body_type or "male", t.colour_hex, t.pattern, look,  # type: ignore[arg-type]
                  own_clothes=avaturn_source(av) is not None, tucked=tuck, rolled=roll, **photo_fit(t))


def saved_file(s: SavedLook, ext: str = ".glb") -> str:
    """A saved look's model (or, with ".png", picture) in its try-on's folder: the same file the
    try-on built for it."""
    return f"{f'look-{s.look_key}' if s.look_key else 'tryon'}{'-tucked' if s.tucked else ''}{'-rolled' if s.rolled else ''}{ext}"


_redressing: set[int] = set()


def redressing(saved_id: int) -> bool:
    return saved_id in _redressing


def redress_saved(saved_id: int) -> None:
    """Background job: build a saved look's model and picture again from what it was made of (its
    files went: the try-on's looks were rebuilt for a changed stylist)."""
    if saved_id in _redressing:
        return
    _redressing.add(saved_id)
    try:
        with _building, Session(get_engine()) as session:
            s = session.get(SavedLook, saved_id)
            t = session.get(TryOn, s.tryon_id) if s else None
            av = session.get(Avatar, t.avatar_id) if t and t.avatar_id else None
            if s is None or t is None or not avatar_ready(av) or not s.garments:
                return
            folder = tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
            if not folder.is_dir():
                return
            glb = folder / saved_file(s)
            acc = worn_accessories(t, av)
            if not built(folder, glb.name, acc):
                _dress(av, glb, s.garments, s.tucked, acc)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001  # shown as not available; the user can ask again
        log.exception("saved look %s: dressing again failed", saved_id)
    finally:
        _redressing.discard(saved_id)


def photo_fit(t: TryOn) -> dict:
    """What the photo says about how the garment is worn, for outfit(): its leg length, its hems,
    its print (print.png in the try-on's folder, when the photo is patterned), how loose its legs
    are, its side stripes and drawstring."""
    d = t.details or {}
    sw = tryon_dir(t.user_id, t.id) / "print.png"  # type: ignore[arg-type]
    pr = t.pattern == "patterned" and sw.exists() and d.get("print_m")
    return {"length": d.get("length"), "hems": d.get("hems"),
            "print_file": str(sw) if pr else None, "print_m": d.get("print_m") if pr else None,
            "fit": d.get("fit"), "stripes": d.get("stripes"), "cords": d.get("cords"), "waist": d.get("waist"),
            "trims": d.get("trims") if pr else None}


def _save_cutout(rgba: np.ndarray, path: Path) -> None:
    from PIL import Image

    im = Image.fromarray(rgba, "RGBA")
    im.thumbnail((512, 512))
    im.save(path, "WEBP", quality=85)


def _load_cutout(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def attributes_of(r: recognise.Recognition) -> dict:
    """The garment's attributes as structured JSON (ai/garment_attributes): the local
    vision-language model's reading, or FashionSigLIP's alone if it is off or fails."""
    return _attributes(r.cutout, r.label, r.confidence, r.colour_hex, r.palette, r.sleeves,  # type: ignore[arg-type]
                       r.pattern, r.style, r.trims is not None, r.length)


def _attributes(cutout: np.ndarray, label, confidence, colour_hex, palette, sleeves, pattern, style,
                stripes: bool, length) -> dict:
    second = None
    if palette and len(palette) > 1 and palette[1][1] >= 0.2 and stylist.delta_e(
            stylist.lab(palette[0][0]), stylist.lab(palette[1][0])) >= stylist.DISTINCT:
        second = stylist.colour_name(palette[1][0])
    fallback = garment_attributes.from_recognition(
        label, confidence, stylist.colour_name(colour_hex) if colour_hex else None, second, sleeves, pattern, style,
        has_stripes=stripes, length=length)
    return garment_attributes.describe(cutout, fallback)


def _picks(cutout: np.ndarray, attrs: dict, colour_hex: str | None, style: str | None, palette,
           body: str | None = None) -> dict:
    """The AI's accessories for the garment (ai/accessories), for her or him."""
    return ai_accessories.recommend(cutout, attrs, colour_hex, style,
                                    measured=measured_colours(palette), body=body)


def needs_picks(t: TryOn) -> bool:
    """A ready try-on made before the photo's AI analysis and accessory picks (its cut-out is kept)."""
    d = t.details or {}
    return (t.status == "ready" and "accessories" not in d and not d.get("expired")
            and (tryon_dir(t.user_id, t.id) / "garment.webp").exists())  # type: ignore[arg-type]


def analyse_again(tryon_id: int) -> bool:
    """Read the garment's attributes and pick its accessories from the kept cut-out, for a try-on
    made before both (what it was recognised as stands in where the model is off). True if done."""
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        if t is None or not needs_picks(t):
            return False
        d = dict(t.details or {})
        cut = _load_cutout(tryon_dir(t.user_id, t.id) / "garment.webp")  # type: ignore[arg-type]
        attrs = _attributes(cut, t.label, t.confidence, t.colour_hex, d.get("palette"), d.get("sleeves"), t.pattern,
                            d.get("style"), bool(d.get("trims")), d.get("length"))
        d["attributes"] = attrs
        av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
        d["accessories"] = _picks(cut, attrs, t.colour_hex, d.get("style"), d.get("palette"),
                                  av.body_type if av else None)
        t.details = d
        t.version += 1
        session.add(t)
        session.commit()
        log.info("try-on %s: analysed again, %d accessories", tryon_id, len(d["accessories"].get("items") or []))
        return True


def belt_worn(t: TryOn) -> bool:
    """Whether the model on screen shows the belt (the one accessory the avatar can wear: from the
    user's own Avaturn shirt-and-jeans export, with a tucked top, never with a drawstring waist)."""
    if not tucked(t) or not t.glb_path:
        return False
    with Session(get_engine()) as session:
        av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
    if av is None or avaturn_source(av) is None or wardrobe.belt_file(av) is None:
        return False
    looks = looks_for(t, av)
    n = wearing(t, looks)
    if n is None:
        return False
    try:
        garments = worn_outfit(t, av, looks[n - 1] if n else None)
    except TryOnError:
        return False
    return not any(g.get("waist") == "drawstring" for g in garments)


def run(tryon_id: int, box: tuple[float, float, float, float] = (0.1, 0.1, 0.9, 0.9)) -> None:
    """Background job for a new try-on (photo.jpg in its folder) or a re-run with a picked kind."""
    t0 = time.time()
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        if t is None:
            return
        folder = tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
        try:
            av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
            if not avatar_ready(av):
                raise TryOnError(not_ready_reason(av))
            if not fashion.available():
                raise TryOnError("Garment recognition is not set up on this server (see ml/README.md).")
            model = fashion.get_model()
            photo, cut = folder / "photo.jpg", folder / "garment.webp"
            details = dict(t.details or {})
            if photo.exists():
                rgb = detect.load_rgb(photo.read_bytes())
                r = recognise.recognise(model, rgb, box)
                _save_cutout(r.cutout, cut)  # type: ignore[arg-type]
                t.label, t.confidence = r.label, r.confidence
                t.colour_hex, t.pattern = r.colour_hex, r.pattern
                if not t.kind_from_user:
                    t.kind = r.kind
                details.update(length=r.length, legs_ratio=r.legs_ratio, hems=r.hems, print_m=r.swatch_m,
                               style=r.style, fit=r.fit, waist=r.waist, cords=r.cords,
                               stripes=[list(x) for x in r.stripes] if r.stripes else None, trims=r.trims)
                (folder / "print.png").unlink(missing_ok=True)
                if r.swatch is not None:
                    from PIL import Image

                    Image.fromarray(r.swatch).save(folder / "print.png")
                details.update(palette=r.palette, alternatives=r.alternatives, mask_share=r.mask_share, sleeves=r.sleeves,
                               recognise_s=round(time.time() - t0, 2))
                details["attributes"] = attributes_of(r)
                details["accessories"] = _picks(r.cutout, details["attributes"], r.colour_hex, r.style, r.palette,
                                                av.body_type if av else None)
            elif not cut.exists():
                raise TryOnError("The garment photo is gone. Please take it again.")
            if t.kind is None:
                raise TryOnError(
                    f"This looks like a {t.label}. Wearlens can't try that on yet: tops, trousers, shorts, "
                    "skirts, dresses and shoes work. If it is one of those, pick the right type below."
                )
            body = av.body_type or "male"  # type: ignore[union-attr]
            cutout = _load_cutout(cut)
            emb = recognise.photo_embedding(model, cutout)
            # A piece of the user's own Avaturn outfits, if one is of the kind: made on their body by
            # Avaturn, it fits and looks as their avatar's own clothes do
            have = wardrobe.pieces(av)  # type: ignore[arg-type]
            own = [i for i in have if i.kind == t.kind]
            if not own and t.kind == "shorts":  # (Avaturn's outfits have no shorts: trousers, cut)
                own = [i for i in have if i.kind == "trousers"]
            garment = recognise.choose(model, t.kind, own or library.load_catalogue(), body, emb,
                                       style=details.get("style"), photo_mask=cutout[..., 3] > 127)
            t.garment_id = garment.id
            t.details = details
            try:  # the model chooses what the looks pair with it (the rules' looks if it can't)
                details["looks_ai"] = choose_looks(t, av, r.cutout if photo.exists() else _load_cutout(cut))
            except Exception:  # noqa: BLE001
                log.exception("try-on %s: choosing the looks failed", tryon_id)
            glb = folder / look_file(None, *worn(t))
            t1 = time.time()
            with _building:
                # the previous garment's models (looks, tucked or not, rolled or not) no longer apply
                for old in [*folder.glob("look-*.*"), *folder.glob("tryon*.glb"), *folder.glob("tryon*.png")]:
                    old.unlink()
                t.look = None
                t.details = details  # (photo_fit reads them)
                _dress(av, glb, outfit(garment, body, t.colour_hex, t.pattern,  # type: ignore[arg-type]
                                       own_clothes=avaturn_source(av) is not None, tucked=tucked(t),
                                       rolled=rolled(t), **photo_fit(t)), tucked(t), worn_accessories(t, av))
            details.update(build_s=round(time.time() - t1, 1), total_s=round(time.time() - t0, 1))
            t.details = details
            t.glb_path = str(glb.relative_to(get_settings().data_path))
            t.status, t.error = "ready", None
            t.version += 1
        except TryOnError as e:
            t.status, t.error = "failed", str(e)
        except makehuman.MakeHumanError:
            log.exception("try-on %s: avatar build failed", tryon_id)
            t.status, t.error = "failed", "Couldn't dress your avatar this time. Please try again."
        except Exception:  # noqa: BLE001
            log.exception("try-on %s failed", tryon_id)
            t.status, t.error = "failed", "Something went wrong while trying this on. Please try again."
        finally:
            # Privacy: the store photo may show other shoppers; only the garment cut-out is kept.
            (folder / "photo.jpg").unlink(missing_ok=True)
        session.add(t)
        session.commit()
        ok = t.status == "ready"
    if ok:
        prepare_looks(tryon_id)  # so the look picker shows each outfit on the avatar straight away


def wear_look(tryon_id: int, n: int | None) -> None:
    """Background job: dress the avatar in stylist look n (None: back to plain basics). Each look is
    built once and kept, so switching back to it is instant. A failure leaves the try-on as it was."""
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        if t is None:
            return
        folder = tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
        details = dict(t.details or {})
        details.pop("pending_look", None)
        try:
            av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
            looks = looks_for(t, av)
            if n and n > len(looks):
                raise TryOnError("That look isn't available any more.")
            look = looks[n - 1] if n else None
            glb = folder / look_file(look, *worn(t))
            if not up_to_date(t, av, look):
                if not avatar_ready(av):
                    raise TryOnError(not_ready_reason(av))
                with _building:
                    took = _build(t, av, look)  # type: ignore[arg-type]
                if took is not None:
                    details[f"look_{n or 0}_build_s"] = took
            t.look = n
            t.glb_path = str(glb.relative_to(get_settings().data_path))
            t.error = None
            t.version += 1
        except TryOnError as e:
            t.error = str(e)
        except Exception:  # noqa: BLE001
            log.exception("try-on %s: look %s failed", tryon_id, n)
            t.error = "Couldn't dress your avatar in that look. Please try again."
        t.status = "ready"
        t.details = details
        session.add(t)
        session.commit()


def _tucks(t: TryOn) -> list[bool]:
    """The ways the top is judged: untucked and tucked in, for one that tucks; else as worn."""
    return [False, True] if can_tuck(item(t.garment_id)) else [tucked(t)]


def _look_pictures(t: TryOn, av: Avatar | None) -> list[tuple[int, bool, Path]]:
    """Each stylist look's picture each way the top is judged ((look, tucked in, picture)), with the
    sleeves as the user wears them."""
    folder = tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
    return [(lk.n, tk, folder / picture_file(lk, tk, rolled(t))) for lk in looks_for(t, av) for tk in _tucks(t)]


def _pictures_key(pics: list[tuple[int, bool, Path]]) -> list[str]:
    """The pictures judged, as they are (built again, with other accessories: judged again)."""
    return [f"{p.name}@{p.stat().st_mtime_ns}" if p.exists() else p.name for _, _, p in pics]


BEST_VERSION = 2  # (2: near ties settled by the stylist's colour rules)


def best_way(t: TryOn, av: Avatar | None) -> tuple[int, bool] | None:
    """(look, tucked in) the local model judged best of the finished looks (ai/outfits.best_look),
    each look scored untucked and tucked in, if it judged these pictures; else None."""
    b = (t.details or {}).get("best_look") or {}
    pics = _look_pictures(t, av)
    if b.get("v") != BEST_VERSION or b.get("key") != _pictures_key(pics) or not b.get("n") or b["n"] > len(pics):
        return None
    n, tk, _ = pics[b["n"] - 1]
    return n, tk


def best_look(t: TryOn, av: Avatar | None) -> int | None:
    """The look the local model judged best (best_way's look), or None."""
    w = best_way(t, av)
    return w[0] if w else None


def needs_best(t: TryOn, av: Avatar | None) -> bool:
    """A ready try-on whose looks are all built but not judged as they are now (not one kept)."""
    d = t.details or {}
    if t.status != "ready" or d.get("kept") or d.get("expired"):
        return False
    pics = _look_pictures(t, av)
    return len(pics) > 1 and all(p.exists() for _, _, p in pics) and best_look(t, av) is None


def judge_looks(tryon_id: int) -> bool:
    """Have the local model pick the best of a try-on's finished looks. True if judged."""
    with Session(get_engine()) as session:
        t = session.get(TryOn, tryon_id)
        av = session.get(Avatar, t.avatar_id) if t and t.avatar_id else None
        if t is None or not needs_best(t, av):
            return False
        pics = _look_pictures(t, av)
        rules = {lk.n: lk.score for lk in looks_for(t, av)}
        got = ai_outfits.best_look([p.read_bytes() for _, _, p in pics], prior=[rules.get(n, 0.0) for n, _, _ in pics])
        t.details = {**(t.details or {}), "best_look": {**got, "key": _pictures_key(pics), "v": BEST_VERSION}}
        session.add(t)
        session.commit()
        log.info("try-on %s: best look %s (%s, scores %s)", tryon_id, got.get("n"), got.get("source"), got.get("scores"))
        return True


def prepare_looks(tryon_id: int) -> None:
    """Background job: build every stylist look of a ready try-on ahead of time (model and picture),
    the one on screen first, and build again those wearing other accessories than the AI picked (or
    none: built before they were worn; for a try-on made before the picks, they're made first). A
    kept try-on: only its look. The model on screen, built again, is shown again. Stops if the
    try-on is re-run for another garment or deleted."""
    if tryon_id in _preparing:
        return
    _preparing.add(tryon_id)
    try:
        try:
            analyse_again(tryon_id)
        except Exception:  # noqa: BLE001  # (its looks are built all the same, without accessories)
            log.exception("try-on %s: analysing again failed", tryon_id)
        try:
            choose_looks_again(tryon_id)
        except Exception:  # noqa: BLE001  # (the rules' looks stand)
            log.exception("try-on %s: choosing the looks failed", tryon_id)
        try:
            choose_look_accessories(tryon_id)
        except Exception:  # noqa: BLE001  # (the looks wear the garment's accessories)
            log.exception("try-on %s: choosing the looks' accessories failed", tryon_id)
        with Session(get_engine()) as session:
            t = session.get(TryOn, tryon_id)
            first = (t.look or 0) if t else 0
            only = bool(t and (t.details or {}).get("kept"))
        for n in [first] if only else [first, *(k for k in range(stylist.LOOKS + 1) if k != first)]:
            with _building, Session(get_engine()) as session:
                t = session.get(TryOn, tryon_id)
                if t is None or t.status == "failed" or not t.garment_id:
                    return
                if (t.details or {}).get("expired") or (not only and (t.details or {}).get("kept")):
                    return  # its files expired, or the user kept one look (the others were deleted)
                if t.status == "processing" and (t.details or {}).get("pending_look") is None:
                    return  # recognising or dressing a new garment: its own run prepares the looks
                av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
                if not avatar_ready(av):
                    return
                looks = looks_for(t, av)
                if n > len(looks):
                    continue
                look = looks[n - 1] if n else None
                try:
                    took = _build(t, av, look)  # type: ignore[arg-type]
                except TryOnError:
                    return
                if took is not None:
                    log.info("try-on %s: prepared look %s in %.1fs", tryon_id, n, took)
                    if t.glb_path and Path(t.glb_path).name == look_file(look, *worn(t)):
                        t.version += 1  # (the model on screen was built again: shown again)
                        session.add(t)
                        session.commit()
        # Each look the other way too (tucked in, or not), for the model to judge both ways.
        for n in [] if only else range(1, stylist.LOOKS + 1):
            with _building, Session(get_engine()) as session:
                t = session.get(TryOn, tryon_id)
                if t is None or t.status != "ready" or not t.garment_id or (t.details or {}).get("kept"):
                    return
                av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
                if not avatar_ready(av) or len(_tucks(t)) < 2:
                    break
                looks = looks_for(t, av)
                if n > len(looks):
                    break
                try:
                    took = _build(t, av, looks[n - 1], not tucked(t))  # type: ignore[arg-type]
                except TryOnError:
                    return
                if took is not None:
                    log.info("try-on %s: prepared look %s %s in %.1fs", tryon_id, n,
                             "untucked" if tucked(t) else "tucked in", took)
        try:
            judge_looks(tryon_id)  # (all built: the model picks the best of them)
        except Exception:  # noqa: BLE001  # (no ring: nothing else depends on it)
            log.exception("try-on %s: judging the looks failed", tryon_id)
    except Exception:  # noqa: BLE001  # best effort: a look that fails here is built again when tapped
        log.exception("try-on %s: preparing looks failed", tryon_id)
    finally:
        _preparing.discard(tryon_id)


VARIANT = re.compile(r"^(look-[0-9a-f]+|tryon)(-tucked)?(-rolled)?(\.part)?\.(glb|png)$")


def variants(t: TryOn) -> list[Path]:
    """The avatar models and pictures the try-on generated (each look, tucked or not, sleeves
    rolled or not), in its folder. Not the photo's cut-out or print."""
    folder = tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
    return sorted(p for p in folder.iterdir() if p.is_file() and VARIANT.match(p.name)) if folder.is_dir() else []


def discard_variants(t: TryOn, keep: set[str]) -> tuple[list[str], list[str]]:
    """Delete the try-on's generated models and pictures except those named in `keep` (once no
    build is writing them). Returns (deleted, failed) file names; a file that can't be deleted now
    is left for the cleanup sweep."""
    deleted, failed = [], []
    with _building:
        for p in variants(t):
            if p.name in keep:
                continue
            try:
                p.unlink()
                deleted.append(p.name)
            except OSError:
                failed.append(p.name)
    return deleted, failed


def delete_files(t: TryOn) -> None:
    shutil.rmtree(tryon_dir(t.user_id, t.id), ignore_errors=True)  # type: ignore[arg-type]


def decode_check(data: bytes) -> None:
    """Reject files that aren't images before queueing the job."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None or min(arr.shape[:2]) < 64:
        raise TryOnError("That file isn't a usable photo.")
