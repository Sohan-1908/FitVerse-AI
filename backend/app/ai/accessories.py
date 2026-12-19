"""Accessories for the photographed garment, chosen from the accessory catalogue only.

1. Python scores every catalogue item against the garment (its attributes from
   garment_attributes, and the colour measured from the photo): style, formality, the metal tone
   against the garment's colour (warm colours take gold and brown, cool ones silver and black),
   a busy pattern wanting quiet accessories, and its occasions. The best three in each category
   are the candidates; a category where none suits (a ring with track pants) is left out.
2. The local vision-language model (the same Qwen3-VL as the garment analysis: one model, never
   two at once) sees the garment photo and the candidates and picks one per category, or none,
   with a one-sentence reason. Its answer is constrained to the candidates' ids, so it can only
   pick real catalogue items; reasons naming prices or currencies are dropped.
3. Without the model, or for what it leaves out, the scoring's best pick is used with a reason
   written from the same facts (source "rules").

Each recommendation: id, category, name, material, colour, reason, source; and whether the avatar
can wear it (an item with a 3D asset; the API says whether the look on screen shows it).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time

import numpy as np

from ..config import get_settings
from ..garments import accessories as catalogue_
from ..garments.accessories import Accessory
from ..tryon import stylist
from . import garment_attributes, local_model

log = logging.getLogger(__name__)

PROMPT_VERSION = 4  # (3: no sunglasses: the user found they changed the face. 4: no chains: through the top)
PER_CATEGORY = 4  # candidates the model chooses among, per category
SLOTS = ("watch", "bracelet", "ring", "earrings", "neck", "nails", "belt")  # one pick each; "neck": chain or necklace
MIN_PICKS = 3
STYLE = {"sporty": "sport", "casual": "casual", "streetwear": "casual", "smart_casual": "smart", "formal": "smart",
         "ethnic": "casual"}
FORMALITY = {"casual": 0, "semi_formal": 1, "formal": 2}
SMART_OCCASIONS = {"work", "dinner", "wedding"}
BOTTOMS = {"jeans", "trousers", "chinos", "joggers", "track pants", "shorts", "skirt"}
TUCKS = {"shirt", "blouse", "polo shirt", "t-shirt"}
NO_MONEY = re.compile(r"[$€£₹¥]|\b(price|cost|cheap|expensive|brand|buy|stock)\b", re.I)


def slot_of(a: Accessory) -> str | None:
    if a.category in ("necklace", "chain"):
        return "neck"
    return a.category if a.category in SLOTS else None


def nail_colour(a: Accessory, hexes: list[str]) -> float:
    """How well a nail polish goes with the clothes' colours (stylist.harmony, about -0.5..+0.5):
    a neutral nude or clear goes with anything; a red with a pink top clashes."""
    if not a.hex or not hexes:
        return 0.0
    nail = stylist.Colour(a.colour, a.hex, stylist.chroma(stylist.lab(a.hex)) < 15)
    worst = min(stylist.harmony(nail, stylist.Colour("", h, stylist.chroma(stylist.lab(h)) < 15)) for h in hexes)
    return round(1.2 * (worst - 0.6), 2)


def warmth(hex_colour: str | None) -> str:
    """The garment colour's family for metals: "warm", "cool" or "neutral" (greys, black, white)."""
    if not hex_colour:
        return "neutral"
    L, a, b = stylist.lab(hex_colour)
    if stylist.chroma((L, a, b)) < 12:
        return "neutral"
    return "warm" if b > 6 and a > -6 else "cool"


def profile(attrs: dict, colour_hex: str | None, style_hint: str | None) -> dict:
    """What the scoring needs from the garment."""
    style = STYLE.get(attrs.get("style") or "", style_hint if style_hint in ("sport", "casual", "smart") else "casual")
    formality = FORMALITY.get(attrs.get("formality") or "")
    if formality is None:
        formality = {"sport": 0, "casual": 0, "smart": 1}[style]
    return {"style": style, "formality": formality, "warmth": warmth(colour_hex), "hex": colour_hex,
            "busy": (attrs.get("pattern") or "unknown") not in ("solid", "unknown"),
            "occasions": set(attrs.get("occasions") or []), "category": attrs.get("category") or "unknown"}


def score(a: Accessory, p: dict) -> float:
    s = 2.0 if p["style"] in a.styles else -3.0
    lo, hi = a.formality
    s -= 1.5 * max(0, lo - p["formality"], p["formality"] - hi)
    tone = {"warm": {"gold": 1.0, "brown": 1.0, "silver": 0.0, "black": 0.3},
            "cool": {"silver": 1.0, "black": 0.6, "gold": -0.5, "brown": 0.0},
            "neutral": {"silver": 0.8, "black": 0.8, "gold": 0.4, "brown": 0.4}}[p["warmth"]]
    s += tone.get(a.tone, 0.0)
    if p["busy"] and (a.tone == "colour" or a.id == "beaded-bracelet") and a.category != "nails":
        s -= 1.0  # (a print wants quiet accessories)
    if a.category == "nails":
        s += 1.0 + nail_colour(a, [h for h in (p.get("hex"),) if h])  # (no metal: the colour decides)
    if p["occasions"] & SMART_OCCASIONS and "smart" in a.styles:
        s += 0.5
    if "sport" in p["occasions"] and "sport" in a.styles:
        s += 0.5
    if a.category == "belt" and p["category"] not in BOTTOMS | TUCKS:
        s -= 5.0  # (a belt goes with trousers, or a top that tucks into them)
    return round(s, 2)


def candidates(p: dict, body: str | None = None) -> dict[str, list[tuple[float, Accessory]]]:
    """The best PER_CATEGORY items of each slot that suit the garment (score > 0), for her or him."""
    out: dict[str, list[tuple[float, Accessory]]] = {}
    for a in catalogue_.catalogue():
        sl = slot_of(a)
        if sl is None or (body and body not in a.fits):
            continue
        sc = score(a, p)
        if sc > 0:
            out.setdefault(sl, []).append((sc, a))
    return {k: sorted(v, key=lambda x: -x[0])[:PER_CATEGORY] for k, v in out.items()}


def rule_reason(a: Accessory, p: dict, colour_name: str | None) -> str:
    tone = {"warm": "warm", "cool": "cool", "neutral": "neutral"}[p["warmth"]]
    look = {"sport": "sporty", "casual": "relaxed", "smart": "polished"}[p["style"]]
    metal = {"silver": "Silver tones", "gold": "Gold tones", "brown": "Brown leather", "black": "Black",
             "colour": "A soft colour"}[a.tone]
    on = f" {colour_name}" if colour_name else ""
    if a.category == "nails":
        if a.hex and stylist.chroma(stylist.lab(a.hex)) < 15:
            return f"{a.name} goes with every colour in the look and keeps the hands neat."
        return f"{a.name} picks up the{on} garment without clashing with the rest of the look."
    extra = " and stays quiet next to the pattern" if p["busy"] else ""
    return f"{metal} suit{'s' if a.tone in ('brown', 'black', 'colour') else ''} the {tone}{on} of the garment{extra}; {a.phrase} keeps the look {look}."


# Garments a reason may name only if they are in the look (the small model wrote "the blue joggers" of
# denim shorts it had misread as joggers).
GARMENT_WORDS = ("joggers", "jeans", "trousers", "pants", "chinos", "shorts", "skirt", "dress", "leggings",
                 "hoodie", "sweater", "shirt", "blouse", "polo", "tee", "t-shirt", "tank", "camisole", "boots",
                 "trainers", "sneakers", "flats", "heels")
# Words for the same garment: a reason may call a t-shirt a tee, trousers pants.
SAME_GARMENT = {"t-shirt": "tee", "trousers": "pants chinos", "trainers": "sneakers", "tank top": "camisole",
                "sweater": "jumper", "jeans": "pants", "cargo": "pants trousers", "denim shorts": "jeans",
                "long-sleeve": "tee", "henley": "polo tee shirt"}


COLOUR_WORDS = sorted({w for c in garment_attributes.COLOURS for w in c.split()} |
                      {"gold", "silver", "golden", "steel", "brass", "rose"}, key=len, reverse=True)


def grounded(reason: str, a: Accessory, garment_colours: set[str], others: list[Accessory],
             garments: str | None = None) -> bool:
    """Whether a model-written reason sticks to the facts: the colours it names are the garment's
    or the accessory's own, it names no other catalogue item, and (given `garments`, the words for
    what is worn) no garment that isn't worn."""
    low = reason.lower()
    if garments is not None:
        for w in GARMENT_WORDS:
            if re.search(rf"\b{re.escape(w)}s?\b", low) and w not in garments.lower():
                return False
    own = f"{a.name} {a.colour} {a.material} {a.phrase}".lower()
    allowed = {w for c in garment_colours for w in c.split()} | set(re.findall(r"[a-z]+", own))
    for w in COLOUR_WORDS:
        if re.search(rf"\b{w}\b", low) and w not in allowed:
            return False
    return not any(o.id != a.id and o.name.lower() in low for o in others)


def schema(cands: dict[str, list[tuple[float, Accessory]]]) -> dict:
    props = {sl: {"type": "object", "properties": {
        "id": {"type": "string", "enum": [a.id for _, a in v] + ["none"]},
        "reason": {"type": "string", "maxLength": 220}}, "required": ["id", "reason"]} for sl, v in cands.items()}
    return {"type": "object", "properties": props, "required": list(props)}


SYSTEM = (
    "You are a menswear and womenswear stylist. You see one garment and, for each accessory category, a short "
    "list of catalogue items. For each category pick the one item that best complements this garment's colour, "
    "pattern, style and formality, or \"none\" if none of them suits it. Only use the ids given. For each pick write "
    "one short sentence (at most 25 words) on why it works with this garment, naming the garment's colour or "
    "pattern as given. Talk about this item and the garment only: not about the other accessories. Do not "
    "mention brands, prices or any item that is not in the list."
)


def _cache_file(key: str):
    d = get_settings().data_path / "cache" / "accessories"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"


def _item(a: Accessory, reason: str, source: str) -> dict:
    return {"id": a.id, "category": a.category, "name": a.name, "material": a.material, "colour": a.colour,
            "reason": reason, "source": source, "has_3d": a.asset is not None}


def recommend(cutout_rgba: np.ndarray | None, attrs: dict, colour_hex: str | None, style_hint: str | None = None,
              measured: list[str] | None = None, body: str | None = None) -> dict:
    """{"items": [...], "source": ..., "timings": ...}: one accessory per suitable category, each a
    catalogue item. `measured`: the names of the colours measured in the photo (a reason may name
    those). Never raises."""
    t0 = time.time()
    p = profile(attrs, colour_hex, style_hint)
    cands = candidates(p, body)
    colour_name = attrs.get("primary_colour") if attrs.get("primary_colour") not in (None, "unknown") else (
        stylist.colour_name(colour_hex) if colour_hex else None)
    picks: dict[str, tuple[Accessory, str, str]] = {}
    note, timings, model_used = None, None, False
    invalid: set[str] = set()
    if cands and cutout_rgba is not None and local_model.available():
        try:
            jpeg = garment_attributes._image(cutout_rgba)
            facts = {k: attrs.get(k) for k in garment_attributes.FIELDS}
            key = f"{hashlib.sha256(jpeg).hexdigest()}|{json.dumps(facts, sort_keys=True)}|{colour_hex}|{style_hint}|{measured}|{body}|" \
                  f"{catalogue_.version()}|{PROMPT_VERSION}|{local_model.name()}"
            cache = _cache_file(key)
            if cache.exists():
                return json.loads(cache.read_text(encoding="utf-8"))
            lists = "\n".join(f"{sl}: " + "; ".join(f"{a.id} = {a.name} ({a.material}, {a.colour})" for _, a in v)
                              for sl, v in cands.items())
            text = (f"Garment: {json.dumps(facts)}. Measured main colour: {colour_name or 'unknown'}.\n"
                    f"Catalogue items by category:\n{lists}")
            raw, timings = local_model.chat_json(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": [local_model.image_part(jpeg), {"type": "text", "text": text}]}],
                schema(cands), max_tokens=600, temperature=0.2)
            timings.pop("text", None)
            model_used = True
            for sl, v in cands.items():
                ans = raw.get(sl) if isinstance(raw.get(sl), dict) else {}
                a = next((a for _, a in v if a.id == ans.get("id")), None)
                reason = " ".join(str(ans.get("reason") or "").split())
                if a is None:
                    if ans.get("id") != "none":
                        invalid.add(sl)  # (not one of its candidates: the scoring's pick stands in)
                    continue
                colours = {c for c in (colour_name, attrs.get("primary_colour"), attrs.get("secondary_colour"),
                                       *(measured or [])) if c and c != "unknown"}
                if not reason or NO_MONEY.search(reason) or not grounded(reason, a, colours, list(catalogue_.catalogue())):
                    reason = rule_reason(a, p, colour_name)
                    picks[sl] = (a, reason, "rules")
                else:
                    picks[sl] = (a, reason, local_model.name())
        except Exception as e:  # noqa: BLE001 (fall back to the scoring's own picks)
            log.warning("accessories: local model failed (%s); using the scoring's picks", e)
            note = f"local model failed: {str(e)[:200]}"
    elif not local_model.available():
        note = "local model off or not set up"
    # The scoring's best where the model gave nothing, until there are at least MIN_PICKS (or, without
    # the model, every category that suits).
    for sl, v in sorted(cands.items(), key=lambda kv: -kv[1][0][0]):
        if sl in picks:
            continue
        if model_used and len(picks) >= MIN_PICKS and sl not in invalid:
            continue
        a = v[0][1]
        picks[sl] = (a, rule_reason(a, p, colour_name), "rules")
    order = {sl: i for i, sl in enumerate(SLOTS)}
    items = [_item(a, r, src) for sl, (a, r, src) in sorted(picks.items(), key=lambda kv: order[kv[0]])]
    out = {"items": items, "source": local_model.name() if model_used else "rules", "profile": {
        k: (sorted(v) if isinstance(v, set) else v) for k, v in p.items()}}
    if note:
        out["note"] = note
    if timings:
        out["timings"] = {**timings, "total_s": round(time.time() - t0, 2)}
    if model_used:
        _cache_file(key).write_text(json.dumps(out), encoding="utf-8")
    return out


# ---------------------------------------------------------------- accessories for each look
#
# The avatar wears accessories in every look, and each look has its own: the local model sees the
# garment and, for each look, what goes with it (trousers or shorts, shoes) and a short list per
# category scored for that look (sports trousers or shorts take a sports watch and a wristband;
# brown or tan shoes take brown leather and gold, black or cool ones silver and black). It picks a
# watch, a bracelet and a ring for each look (no chains: they came out through the top), with a reason each; no two looks
# wear the same set, and none of them is in more than two looks where there are others. Only accessories FitVerse models in 3D (worn on the avatar).

LOOKS_VERSION = 6  # (2: variety. 3: casual bottoms, casual looks. 4: no chains or necklaces. 5: more of them,
# a woman's or a man's, and steering from those the user's earlier try-ons had. 6: plain basics as a look too;
# her earrings, necklace and nail polish)
SEEN = 0.5  # an accessory an earlier try-on had goes down each look's list by this much
WORN_SLOTS = ("watch", "bracelet", "ring")  # (no chains or necklaces: they came out through the top)
# Her looks are also finished with earrings, a necklace and nail polish: named with the look, not
# modelled (the avatar doesn't wear them in 3D). Asked of the model in a second short call, so each
# prompt stays well inside its context.
HER_SLOTS = ("earrings", "neck", "nails")
OPTIONAL: set[str] = set()  # (categories a look may go without)
MAX_REPEAT = 2  # looks one accessory is worn in, where there are others

LOOKS_SYSTEM = (
    "You are a menswear and womenswear stylist. You see one garment a shopper photographed. It is worn in several "
    "looks, each with other trousers or shorts and shoes. For each look pick the accessories that suit that whole "
    "look: its trousers or shorts and shoes as well as the garment (metals and leather that go with the shoes, "
    "sporty ones with sportswear; earrings and a necklace in the same metal as the watch; a nail polish whose colour "
    "goes with the clothes' colours), one per category from that look's list. Give each look different "
    "accessories from the others. For each pick write one short sentence (at most 18 words) on why it suits that "
    "look, naming only colours and pieces that are in that look. Only use the ids given. Do not mention brands, "
    "prices or anything not in the lists."
)


def look_profile(p: dict, look: dict) -> dict:
    """The garment's profile for one look: sportswear makes it sporty, smart trousers smarter, and
    the shoes' colour says which metals and leathers go."""
    pieces = look.get("pieces") or []
    bottom = next((x for x in pieces if x.get("slot") == "bottom"), None)
    shoes = next((x for x in pieces if x.get("slot") == "shoes"), None)
    q = dict(p)
    if bottom and "sport" in (bottom.get("tags") or []):
        q["style"] = "sport"
    elif bottom and (bottom.get("formality") or 0) >= 2:
        q["style"] = "smart"
    elif bottom and (bottom.get("formality") or 0) == 0:
        q["style"] = "casual"  # (a smart-casual tee with jeans or cargo shorts: a casual look, chains and all)
    if bottom:
        q["formality"] = round((p["formality"] + (bottom.get("formality") or 0)) / 2)
    q["shoes"] = warmth(shoes.get("hex")) if shoes else "neutral"
    q["hexes"] = [h for h in (p.get("hex"), *(x.get("hex") for x in pieces if x.get("slot") != "shoes")) if h]
    return q


def look_score(a: Accessory, p: dict, q: dict) -> float:
    """How well an accessory goes in a look: as the look has it (or as the garment has it, a little
    less: a leather watch still goes with joggers), and with the shoes."""
    s = max(score(a, q), score(a, p) - 0.75)
    if a.category == "nails":  # (with the whole look's colours: a red polish with a pink skirt clashes)
        return round(s - nail_colour(a, [p["hex"]] if p.get("hex") else []) + nail_colour(a, q.get("hexes") or []), 2)
    if q["shoes"] == "warm" and a.tone in ("brown", "gold"):
        s += 1.1  # (brown or tan shoes: brown leather, gold; more than a cool garment's pull to silver)
    elif q["shoes"] != "warm" and a.tone in ("silver", "black"):
        s += 0.3
    return round(s, 2)


def look_slots(body: str | None) -> tuple[tuple[str, ...], ...]:
    """The groups of slots each look is finished with, one model call each."""
    return (WORN_SLOTS, HER_SLOTS) if body == "female" else (WORN_SLOTS,)


def look_candidates(p: dict, look: dict, body: str | None = None,
                    seen: frozenset[str] = frozenset()) -> dict[str, list[tuple[float, Accessory]]]:
    """The best PER_CATEGORY accessories of each slot for one look (for her or him; those the
    user's earlier try-ons had a little lower): worn (modelled) watches, bracelets and rings, and
    for her named earrings, necklaces and nail polish."""
    q = look_profile(p, look)
    out: dict[str, list[tuple[float, Accessory]]] = {}
    slots = {sl for group in look_slots(body) for sl in group}
    for a in catalogue_.catalogue():
        sl = slot_of(a)
        if sl not in slots or (body and body not in a.fits):
            continue
        if sl in WORN_SLOTS and a.asset != catalogue_.MODELLED:
            continue
        sc = look_score(a, p, q) - (SEEN if a.id in seen else 0.0)
        if sc > 0:
            out.setdefault(sl, []).append((sc, a))
    return {k: sorted(v, key=lambda x: -x[0])[:PER_CATEGORY] for k, v in out.items()}


def looks_schema(cands: list[dict[str, list[tuple[float, Accessory]]]]) -> dict:
    props = {}
    for i, c in enumerate(cands, 1):
        props[f"look{i}"] = {"type": "object", "properties": {
            sl: {"type": "object", "properties": {
                "id": {"type": "string", "enum": [a.id for _, a in v] + (["none"] if sl in OPTIONAL else [])},
                "reason": {"type": "string", "maxLength": 140}}, "required": ["id", "reason"]}
            for sl, v in c.items()}, "required": list(c)}
    return {"type": "object", "properties": props, "required": list(props)}


def for_looks(cutout_rgba: np.ndarray | None, attrs: dict, colour_hex: str | None, style_hint: str | None,
              looks: list[dict], measured: list[str] | None = None, body: str | None = None,
              seen: frozenset[str] | None = None) -> dict:
    """{"by_look": {look key: {"n", "items": [...]}}, "source", ...}: the accessories each look
    wears. looks: [{"key", "n", "pieces": [{"slot", "name", "colour", "hex", "tags", "formality"}]}].
    Without the model, or for what it gets wrong, each look's best scoring ones, none twice the
    same set. Never raises."""
    t0 = time.time()
    p = profile(attrs, colour_hex, style_hint)
    cands = [look_candidates(p, lk, body, seen or frozenset()) for lk in looks]
    colour_name = attrs.get("primary_colour") if attrs.get("primary_colour") not in (None, "unknown") else (
        stylist.colour_name(colour_hex) if colour_hex else None)
    garment_colours = {c for c in (colour_name, attrs.get("primary_colour"), attrs.get("secondary_colour"),
                                   *(measured or [])) if c and c != "unknown"}
    raw: dict[str, dict] = {}
    note, timings, model_used = None, None, False
    if looks and any(cands) and cutout_rgba is not None and local_model.available():
        try:
            jpeg = garment_attributes._image(cutout_rgba)
            facts = {k: attrs.get(k) for k in garment_attributes.FIELDS}
            for group in look_slots(body):
                part = [{sl: v for sl, v in c.items() if sl in group} for c in cands]
                if not any(part):
                    continue
                lines = []
                for i, (lk, c) in enumerate(zip(looks, part), 1):
                    worn = ", ".join(f"{x['colour']} {x['name']}" for x in lk.get("pieces") or []) or "the garment alone"
                    lines.append(f"look{i}: worn with {worn}.\n" + "\n".join(
                        f"  {sl}{' (or none)' if sl in OPTIONAL else ''}: " + "; ".join(
                            f"{a.id} = {a.name} ({a.material}, {a.colour})" for _, a in v) for sl, v in c.items()))
                text = (f"Garment: {json.dumps(facts)}. Measured main colour: {colour_name or 'unknown'}.\n"
                        + "\n".join(lines))
                key = f"looks|{hashlib.sha256(jpeg).hexdigest()}|{text}|{catalogue_.version()}|{LOOKS_VERSION}|{local_model.name()}"
                cache = _cache_file(key)
                if cache.exists():
                    got = json.loads(cache.read_text(encoding="utf-8"))
                else:
                    got, t = local_model.chat_json(
                        [{"role": "system", "content": LOOKS_SYSTEM},
                         {"role": "user", "content": [local_model.image_part(jpeg), {"type": "text", "text": text}]}],
                        looks_schema(part), max_tokens=90 * len(group) * len(looks), temperature=0.2)
                    t.pop("text", None)
                    timings = {k: round((timings or {}).get(k, 0) + v, 2) if isinstance(v, (int, float)) else v
                               for k, v in t.items()}
                    cache.write_text(json.dumps(got), encoding="utf-8")
                for k, v in (got or {}).items():
                    if isinstance(v, dict):
                        raw.setdefault(k, {}).update(v)
                model_used = True
        except Exception as e:  # noqa: BLE001 (the scoring's picks stand)
            log.warning("accessories: picking for the looks failed (%s); using the scoring's picks", e)
            note = f"local model failed: {str(e)[:200]}"
    elif not local_model.available():
        note = "local model off or not set up"
    everything = list(catalogue_.catalogue())
    order = {sl: i for i, sl in enumerate(SLOTS)}
    profiles = [look_profile(p, lk) for lk in looks]
    chosen: list[dict[str, tuple[Accessory, str, str]]] = []
    for i, (lk, c, q) in enumerate(zip(looks, cands, profiles), 1):
        ans = raw.get(f"look{i}") if isinstance(raw.get(f"look{i}"), dict) else {}
        colours = garment_colours | {x.get("colour") for x in lk.get("pieces") or [] if x.get("colour")}
        picks: dict[str, tuple[Accessory, str, str]] = {}
        for sl, v in c.items():
            got = ans.get(sl) if isinstance(ans.get(sl), dict) else {}
            a = next((a for _, a in v if a.id == got.get("id")), None)
            reason = " ".join(str(got.get("reason") or "").split())
            garments = " ".join([str(attrs.get("category") or ""), str(attrs.get("label") or ""),
                                 *(str(x.get("name") or "") for x in lk.get("pieces") or [])]).lower()
            garments += " " + " ".join(v for k, v in SAME_GARMENT.items() if k in garments)
            if a is not None and reason and not NO_MONEY.search(reason) and grounded(reason, a, colours, everything,
                                                                                      garments):
                picks[sl] = (a, reason, local_model.name())
            else:  # (not one of its list, or a reason off the facts: the scoring's best)
                a = a or v[0][1]
                picks[sl] = (a, rule_reason(a, q, colour_name), "rules")
        chosen.append(picks)
    # Variety: the small model gives most looks the same ring and bracelet. No accessory in more
    # than MAX_REPEAT looks where the look's list has another not worn as often; no two looks the
    # same set. A swapped-in piece gets the scoring's reason.
    used: dict[str, int] = {}
    sets: list[frozenset] = []
    for picks, c, q in zip(chosen, cands, profiles):
        for sl in sorted(picks, key=lambda k: order[k]):
            a = picks[sl][0]
            if used.get(a.id, 0) >= MAX_REPEAT:
                other = min((b for _, b in c[sl] if used.get(b.id, 0) < used[a.id]),
                            key=lambda b: used.get(b.id, 0), default=None)
                if other is not None:
                    picks[sl] = (other, rule_reason(other, q, colour_name), "rules")
        if frozenset(x[0].id for x in picks.values()) in sets:
            for sl in sorted(picks, key=lambda k: order[k]):
                for _, b in c[sl]:
                    trial = frozenset(x[0].id for k, x in picks.items() if k != sl) | {b.id}
                    if b.id != picks[sl][0].id and trial not in sets:
                        picks[sl] = (b, rule_reason(b, q, colour_name), "rules")
                        break
                else:
                    continue
                break
        sets.append(frozenset(x[0].id for x in picks.values()))
        for x in picks.values():
            used[x[0].id] = used.get(x[0].id, 0) + 1
    by_look = {lk["key"]: {"n": lk.get("n", i), "items": [
        _item(a, r, src) for sl, (a, r, src) in sorted(picks.items(), key=lambda kv: order[kv[0]])]}
        for i, (lk, picks) in enumerate(zip(looks, chosen), 1)}
    out = {"by_look": by_look, "source": local_model.name() if model_used else "rules", "version": LOOKS_VERSION}
    if note:
        out["note"] = note
    if timings:
        out["timings"] = {**timings, "total_s": round(time.time() - t0, 2)}
    return out
