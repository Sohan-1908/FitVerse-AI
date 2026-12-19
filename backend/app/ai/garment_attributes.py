"""The photographed garment's attributes as structured JSON, read by a local vision-language model.

Qwen3-VL-2B (Apache-2.0), run locally (see local_model.py), looks at the garment's cut-out and
fills a fixed form: category, colours, sleeves, collar, pattern, fabric, fit, style, formality and
occasions. Each answer must be one of a fixed list of values (llama.cpp turns the schema into a
grammar), so the model can't make up attributes, and "unknown" is always allowed. Each value's
confidence is the model's own probability for it, from the log-probabilities of the tokens it
wrote (among the values the form allows; asked to rate itself, it said 0.95 for everything).
Below `SURE` the value is reported as "unknown".

Where FashionSigLIP read the same thing (the category, sleeves, pattern, style), the two are
compared and `agrees` says where they do. The try-on itself still uses FashionSigLIP's reading.

Without the model (switched off, not installed, failed), `from_recognition` gives the same form
from FashionSigLIP's reading alone: what it can't tell is "unknown". Answers are cached by the
cut-out's bytes, so the same photo is never analysed twice.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time

import numpy as np

from ..config import get_settings
from . import local_model

log = logging.getLogger(__name__)

PROMPT_VERSION = 4
SURE = 0.5  # below this probability, an attribute is "unknown"
SIDE = 512  # longest side of the image the model sees (more costs time and GPU memory)

COLOURS = ["black", "charcoal", "grey", "light grey", "white", "cream", "beige", "brown", "tan", "navy", "blue",
           "denim blue", "sky blue", "teal", "green", "olive", "sage", "mustard", "yellow", "orange", "rust", "red",
           "maroon", "burgundy", "pink", "blush", "purple", "lilac", "multicolour"]
CHOICES: dict[str, list[str]] = {
    "category": ["t-shirt", "long-sleeve t-shirt", "polo shirt", "shirt", "blouse", "sweater", "hoodie", "sweatshirt",
                 "tank top", "jacket", "coat", "blazer", "jeans", "trousers", "chinos", "joggers", "track pants",
                 "shorts", "skirt", "dress", "sneakers", "boots", "formal shoes", "sandals", "other"],
    "primary_colour": COLOURS,
    "secondary_colour": ["none", *COLOURS],
    "sleeves": ["sleeveless", "short_sleeve", "three_quarter_sleeve", "full_sleeve", "not_applicable"],
    # tops: cropped, hip or longline; bottoms: shorts to full length; dresses and skirts: mini to maxi
    "length": ["cropped", "hip_length", "longline", "shorts", "knee_length", "three_quarter", "ankle_length",
               "full_length", "mini", "midi", "maxi", "not_applicable"],
    "collar": ["crew_neck", "v_neck", "scoop_neck", "polo_collar", "spread_collar", "button_down_collar",
               "mandarin_collar", "hood", "turtleneck", "lapel", "not_applicable"],
    "pattern": ["solid", "striped", "checked", "printed", "graphic", "floral", "camouflage", "colour_block", "other"],
    "fabric": ["cotton_jersey", "cotton_woven", "denim", "knit", "fleece", "linen", "wool", "silk_satin", "leather",
               "synthetic"],
    "fit": ["slim", "regular", "relaxed", "oversized"],
    "style": ["casual", "smart_casual", "formal", "sporty", "streetwear", "ethnic"],
    "formality": ["casual", "semi_formal", "formal"],
}
OCCASIONS = ["casual", "college", "work", "dinner", "party", "wedding", "sport", "travel", "lounge"]
FIELDS = [*CHOICES, "occasions"]


def schema() -> dict:
    """The form the model fills: each attribute its likeliest value from its list (how likely
    decides whether it is reported, or "unknown")."""
    props: dict = {k: {"type": "string", "enum": list(v)} for k, v in CHOICES.items()}
    props["occasions"] = {"type": "array", "items": {"type": "string", "enum": OCCASIONS}, "maxItems": 3}
    return {"type": "object", "properties": props, "required": FIELDS}


SYSTEM = (
    "You are a fashion assistant describing one garment from a product photo. Fill every field with what "
    "you see in the photo. "
    "category: a t-shirt is knitted with no collar or buttons; a polo shirt is knitted with a soft collar and "
    "two or three buttons at the neck; a shirt is woven with a collar and buttons all the way down; joggers "
    "and track pants are soft sports trousers. "
    "length: for tops cropped, hip_length or longline; for trousers and shorts shorts, knee_length, "
    "three_quarter, ankle_length or full_length; for dresses and skirts mini, midi or maxi; for shoes "
    "not_applicable. sleeves and collar: not_applicable for trousers, skirts and shoes. "
    "fabric: cotton_jersey is the soft knit of t-shirts, cotton_woven the crisp cloth of shirts. "
    "occasions: up to three it suits best."
)

# What FashionSigLIP's labels and readings are in this form's terms.
SIGLIP_CATEGORY = {
    "t-shirt": "t-shirt", "long-sleeved t-shirt": "long-sleeve t-shirt", "polo shirt": "polo shirt",
    "button-up shirt": "shirt", "dress shirt": "shirt", "flannel shirt": "shirt", "blouse": "blouse",
    "sweater": "sweater", "hoodie": "hoodie", "sweatshirt": "sweatshirt", "tank top": "tank top",
    "camisole": "tank top", "jeans": "jeans", "trousers": "trousers", "leggings": "trousers", "shorts": "shorts",
    "skirt": "skirt", "dress": "dress", "boots": "boots", "flat shoes": "formal shoes", "sandals": "sandals",
    "high heels": "formal shoes", "sneakers": "sneakers", "jacket": "jacket", "coat": "coat", "blazer": "blazer",
}
SIGLIP_SLEEVES = {"long": "full_sleeve", "short": "short_sleeve", "none": "sleeveless"}
SIGLIP_STYLE = {"sport": "sporty", "casual": "casual", "smart": "smart_casual"}
SIGLIP_LENGTH = {"full": "full_length", "three-quarter": "three_quarter", "shorts": "shorts"}
# Categories read as the same garment family, for agreement (a sweatshirt is not wrong for a hoodie).
FAMILY = {"t-shirt": "tee", "long-sleeve t-shirt": "tee", "polo shirt": "tee", "shirt": "shirt", "blouse": "shirt",
          "sweater": "sweat", "hoodie": "sweat", "sweatshirt": "sweat", "jeans": "trousers", "trousers": "trousers",
          "chinos": "trousers", "joggers": "trousers", "track pants": "trousers", "jacket": "jacket",
          "coat": "jacket", "blazer": "jacket", "sneakers": "shoes", "boots": "shoes", "formal shoes": "shoes",
          "sandals": "shoes"}

# Styles read as the same, for agreement (FashionSigLIP knows only sport, casual and smart).
STYLE_FAMILY = {"casual": "casual", "streetwear": "casual", "sporty": "sport", "smart_casual": "smart",
                "formal": "smart"}


def _image(cutout_rgba: np.ndarray) -> bytes:
    """The cut-out on white, at most SIDE px, as JPEG."""
    from PIL import Image

    img = Image.fromarray(cutout_rgba)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    img.thumbnail((SIDE, SIDE))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _cache_file(jpeg: bytes):
    key = hashlib.sha256(jpeg + f"|{PROMPT_VERSION}|{local_model.name()}".encode()).hexdigest()[:32]
    d = get_settings().data_path / "cache" / "garment-attributes"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _value_probability(text: str, toks: list, starts: list[int], a: int, b: int, targets: list[str]) -> float | None:
    """The probability of the string text[a:b] (a value, without its quotes) among `targets` (the
    values allowed there): llama.cpp reports each token's probability before the JSON grammar, so
    at each token of the value it is renormalised over the alternatives that still spell an
    allowed value."""
    import math

    ends = [t + '"' for t in targets]
    prefix, p = "", 1.0
    for (tok, lp, alts), st in zip(toks, starts):
        if st + len(tok) <= a or st > b:
            continue
        pre = text[st:a] if st < a else ""  # (the token can start with the opening quote)

        def fits(c: str) -> bool:
            if pre:
                if not c.startswith(pre):
                    return pre.startswith(c)  # (part of the quote: commits to nothing)
                c = c[len(pre):]
            s = prefix + c
            return any(e.startswith(s) or s.startswith(e) for e in ends)

        mass = sum(math.exp(l) for c, l in alts if fits(c))
        if not any(c == tok for c, _ in alts):
            mass += math.exp(lp)
        if mass <= 0:
            return None
        p *= math.exp(lp) / mass
        prefix += tok[len(pre):] if pre else tok
        if len(prefix) > b - a:
            break  # (this token closed the value)
    return p


def probabilities(tokens_lp: list) -> dict[str, float]:
    """Each field's probability, among the values the form allows there, from the tokens the model
    wrote (with their alternatives). For occasions, the mean of its items'."""
    import re

    text = "".join(t[0] for t in tokens_lp)
    starts, pos = [], 0
    for t in tokens_lp:
        starts.append(pos)
        pos += len(t[0])
    out: dict[str, float] = {}
    for k in FIELDS:
        m = re.search(rf'"{re.escape(k)}"\s*:\s*(\[[^\]]*\]|"[^"]*")', text)
        if not m:
            continue
        if k == "occasions":
            ps = []
            for i in re.finditer(r'"([^"]*)"', text[m.start(1):m.end(1)]):
                x = _value_probability(text, tokens_lp, starts, m.start(1) + i.start(1), m.start(1) + i.end(1), OCCASIONS)
                if x is not None:
                    ps.append(x)
            if ps:
                out[k] = round(sum(ps) / len(ps), 3)
            continue
        x = _value_probability(text, tokens_lp, starts, m.start(1) + 1, m.end(1) - 1, CHOICES[k])
        if x is not None:
            out[k] = round(x, 3)
    return out


def tidy(raw: dict, probs: dict[str, float]) -> dict:
    """The model's form as the app's: {field: value}, a value with probability under SURE (or not
    in its list) "unknown", and the probabilities beside them (None: not measured)."""
    out: dict = {}
    conf: dict = {}
    for k in FIELDS:
        v = raw.get(k)
        c = probs.get(k)
        low = c is not None and c < SURE
        if k == "occasions":
            v = [] if low else list(dict.fromkeys(o for o in (v if isinstance(v, list) else []) if o in OCCASIONS))
        elif v not in CHOICES[k] or low:
            v = "unknown"
        out[k] = None if v == "none" else v
        conf[k] = c
    out["confidence"] = conf
    return out


# Categories with sleeves and a neckline.
TOPS = {"t-shirt", "long-sleeve t-shirt", "polo shirt", "shirt", "blouse", "sweater", "hoodie", "sweatshirt",
        "tank top", "jacket", "coat", "blazer", "dress"}


UPPER_LENGTHS = {"cropped", "hip_length", "longline"}
LOWER_LENGTHS = {"shorts", "knee_length", "three_quarter", "ankle_length", "full_length"}
DRESS_LENGTHS = {"mini", "midi", "maxi"}
BOTTOMS = {"jeans", "trousers", "chinos", "joggers", "track pants", "shorts", "skirt"}
SHOES = {"sneakers", "boots", "formal shoes", "sandals"}


def consistent(out: dict) -> dict:
    """Drop the answers that contradict the garment's category (a t-shirt's length read as
    "shorts", a crew neck as "not_applicable"): made "unknown", listed in out["contradicted"]."""
    cat = out.get("category")
    if cat in (None, "unknown", "other"):
        return out
    bad = []

    def allowed(field: str, ok: set[str]) -> None:
        if out.get(field) not in ("unknown", None, *ok):
            bad.append(field)
            out[field] = "unknown"

    if cat in TOPS - {"dress"}:
        allowed("length", UPPER_LENGTHS)
        allowed("sleeves", set(CHOICES["sleeves"]) - {"not_applicable"})
        allowed("collar", set(CHOICES["collar"]) - {"not_applicable"})
    elif cat == "dress":
        allowed("length", DRESS_LENGTHS | {"knee_length"})
    elif cat == "skirt":
        allowed("length", DRESS_LENGTHS | {"knee_length"})
        allowed("sleeves", {"not_applicable"})
        allowed("collar", {"not_applicable"})
    elif cat in BOTTOMS:
        allowed("length", LOWER_LENGTHS)
        allowed("sleeves", {"not_applicable"})
        allowed("collar", {"not_applicable"})
    elif cat in SHOES:
        allowed("length", {"not_applicable"})
        allowed("sleeves", {"not_applicable"})
        allowed("collar", {"not_applicable"})
    if bad:
        out["contradicted"] = bad
    return out


def from_recognition(label: str | None, confidence: float | None, colour_name: str | None,
                     second_colour: str | None, sleeves: str | None, pattern: str | None, style: str | None,
                     has_stripes: bool = False, length: str | None = None) -> dict:
    """The same form from FashionSigLIP's reading alone (no confidences where it gives none)."""
    out = {k: "unknown" for k in CHOICES}
    out["occasions"] = []
    conf: dict = {k: None for k in FIELDS}
    if label in SIGLIP_CATEGORY:
        out["category"], conf["category"] = SIGLIP_CATEGORY[label], confidence
    if colour_name:
        out["primary_colour"] = colour_name if colour_name in COLOURS else "unknown"
    out["secondary_colour"] = second_colour if second_colour in COLOURS else None
    if sleeves in SIGLIP_SLEEVES:
        out["sleeves"] = SIGLIP_SLEEVES[sleeves]
    elif out["category"] not in ("unknown", *TOPS):
        out["sleeves"] = out["collar"] = "not_applicable"
    if length in SIGLIP_LENGTH:
        out["length"] = SIGLIP_LENGTH[length]
    if pattern == "plain":
        out["pattern"] = "solid"
    elif has_stripes:
        out["pattern"] = "striped"
    if style in SIGLIP_STYLE:
        out["style"] = SIGLIP_STYLE[style]
    out["confidence"] = conf
    return out


def agreement(vlm: dict, siglip: dict) -> dict:
    """Where both read an attribute (neither "unknown"), whether they agree."""
    out = {}
    for k in ("category", "sleeves", "length", "pattern", "style"):
        a, b = vlm.get(k), siglip.get(k)
        if a in (None, "unknown") or b in (None, "unknown"):
            continue
        if k == "category":
            out[k] = FAMILY.get(a, a) == FAMILY.get(b, b)
        elif k == "style":
            out[k] = STYLE_FAMILY.get(a, a) == STYLE_FAMILY.get(b, b)
        else:
            out[k] = a == b
    return out


# Categories that are never sportswear: the local model's "sporty" on them is a misreading.
NOT_SPORTY = {"skirt", "dress", "shirt", "blouse", "polo shirt", "formal shoes", "blazer", "coat"}


def reconcile(vlm: dict, fallback: dict) -> dict:
    """The local model's reading, checked against FashionSigLIP's. Where they disagree on what the
    garment is (the 2B model calls skirts, shorts and wool trousers "joggers"), its style,
    formality and occasions were read for the wrong garment: FashionSigLIP's category and style
    stand instead (it is right far more often on the kind, and the photo's outline backs it). A
    sporty reading of a garment that is never sportswear goes too."""
    out = dict(vlm)
    if (vlm.get("agrees") or {}).get("category") is False and fallback.get("category") not in (None, "unknown"):
        out.update(category=fallback["category"], style=fallback.get("style") or "unknown",
                   occasions=[], reconciled=True)
        if "formality" in out:
            out["formality"] = fallback.get("formality") or "unknown"
    if out.get("style") == "sporty" and out.get("category") in NOT_SPORTY:
        out["style"], out["reconciled"] = "casual", True
    return out


def describe(cutout_rgba: np.ndarray, fallback: dict) -> dict:
    """The garment's attributes: the local model's reading where it can give one (cached), else
    `fallback` (from_recognition). Never raises: a model failure is recorded, not shown as an error."""
    t0 = time.time()
    if not local_model.available():
        return {**fallback, "source": "fashion-siglip", "note": "local model off or not set up"}
    try:
        jpeg = _image(cutout_rgba)
        cache = _cache_file(jpeg)
        if cache.exists():
            out = json.loads(cache.read_text(encoding="utf-8"))
            return reconcile({**out, "agrees": agreement(out, fallback)}, fallback)
        raw, timings = local_model.chat_json(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": [local_model.image_part(jpeg), {"type": "text", "text": "Describe this garment."}]}],
            schema(), max_tokens=400, temperature=0.0, logprobs=True)
        timings.pop("text", None)
        out = consistent(tidy(raw, probabilities(timings.pop("tokens_lp", []))))
        out.update(source=local_model.name(), agrees=agreement(out, fallback),
                   timings={**timings, "total_s": round(time.time() - t0, 2)})
        cache.write_text(json.dumps(out), encoding="utf-8")
        return reconcile(out, fallback)
    except Exception as e:  # noqa: BLE001 (any failure: fall back, the try-on goes on)
        log.warning("garment attributes: local model failed (%s); using FashionSigLIP's reading", e)
        return {**fallback, "source": "fashion-siglip", "note": f"local model failed: {str(e)[:200]}"}
