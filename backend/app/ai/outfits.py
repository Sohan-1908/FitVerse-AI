"""The local model chooses what each of the stylist's looks pairs with the photographed garment.

1. The stylist's rules rank every outfit around the garment and shortlist the piece next to it
   (bottoms for a top, a top for bottoms, shoes for a dress): up to six, each a different colour
   (and garment, where there is a choice), so any three make three different looks
   (stylist.options).
2. The local vision-language model (the same Qwen3-VL as the garment analysis) sees the garment
   photo and the shortlist and picks three, best first, each with a one-sentence reason. Its answer
   is constrained to the shortlist's ids; a reason naming a colour that neither has, another
   option or a price is replaced by the rules' own.
3. Without the model, or for a pick it gets wrong (not on the list, twice), the rules' next best
   stands in.

The choice is stored with the try-on (details["looks_ai"]) with the shortlist's key, so the looks
stay as they are until the shortlist changes (another garment, another wardrobe).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time

import numpy as np

from ..config import get_settings
from ..tryon.stylist import LOOKS, Option
from . import garment_attributes, local_model
from .accessories import COLOUR_WORDS, NO_MONEY

log = logging.getLogger(__name__)

PROMPT_VERSION = 3  # (2: options named as worn, without the garment's own colour; 3: five looks)
COUNT = {3: "three", 4: "four", 5: "five", 6: "six"}[LOOKS]
ORDER = ("first", "second", "third", "fourth", "fifth", "sixth")[:LOOKS]
WHAT = {"bottom": "trousers, jeans or shorts", "top": "tops", "shoes": "shoes"}

SYSTEM = (
    "You are a menswear and womenswear stylist. You see one garment a shopper photographed and a short list of "
    "{what} to wear with it. Pick the {count} that go best with this garment's colour, pattern, style and "
    "formality, best first, {count} different ones, using only the ids given. For each write one short sentence "
    "(at most 25 words) on why it works with this garment, naming the garment's colour or pattern as given. Talk "
    "about that piece and the garment only. Do not mention brands, prices or anything not in the list."
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def ids(opts: list[Option]) -> list[str]:
    """A readable id for each option ("mid-grey-denim-shorts"), unique."""
    out: list[str] = []
    for o in opts:
        base = _slug(o.name)
        i, x = 1, base
        while x in out:
            i += 1
            x = f"{base}-{i}"
        out.append(x)
    return out


def schema(names: list[str]) -> dict:
    one = {"type": "object", "properties": {"id": {"type": "string", "enum": names},
                                            "reason": {"type": "string", "maxLength": 220}},
           "required": ["id", "reason"]}
    return {"type": "object", "properties": {k: one for k in ORDER}, "required": list(ORDER)}


def grounded(reason: str, opt: Option, garment_colours: set[str], others: list[Option]) -> bool:
    """Whether a model-written reason sticks to the facts: the colours it names are the garment's or
    the piece's own, and it names no other option."""
    low = reason.lower()
    own = f"{opt.name} {opt.piece.item.name}".lower()
    allowed = {w for c in garment_colours for w in c.split()} | set(re.findall(r"[a-z]+", own))
    for w in COLOUR_WORDS:
        if re.search(rf"\b{w}\b", low) and w not in allowed:
            return False
    return not any(o.key != opt.key and o.name.lower() in low and o.name.lower() not in own for o in others)


def _cache_file(key: str):
    d = get_settings().data_path / "cache" / "outfits"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"


def choose(cutout_rgba: np.ndarray | None, attrs: dict, colour_hex: str | None, key: str, opts: list[Option],
           measured: list[str] | None = None) -> dict:
    """{"key", "leads": [option keys, best first], "reasons": [the model's, or None: the rules' stand],
    "source", ...}: the looks' lead pieces from the shortlist. Never raises."""
    t0 = time.time()
    if len(opts) <= LOOKS:  # (nothing to choose)
        return {"key": key, "leads": None, "reasons": None, "source": "rules", "note": "too few options to choose"}
    names = ids(opts)
    by = dict(zip(names, opts))
    colour = attrs.get("primary_colour") if attrs.get("primary_colour") not in (None, "unknown") else None
    colours = {c for c in (colour, attrs.get("secondary_colour"), *(measured or [])) if c and c not in ("unknown", "none")}
    note = None
    if cutout_rgba is not None and local_model.available():
        try:
            jpeg = garment_attributes._image(cutout_rgba)
            facts = {k: attrs.get(k) for k in garment_attributes.FIELDS}
            ck = f"{hashlib.sha256(jpeg).hexdigest()}|{json.dumps(facts, sort_keys=True)}|{colour_hex}|{measured}|" \
                 f"{key}|{PROMPT_VERSION}|{local_model.name()}"
            cache = _cache_file(ck)
            if cache.exists():
                return json.loads(cache.read_text(encoding="utf-8"))
            what = WHAT.get(opts[0].piece.slot, "pieces")
            lines = "\n".join(f"{n} = {o.name}" for n, o in by.items())
            text = (f"Garment: {json.dumps(facts)}. Measured colours: {', '.join(sorted(colours)) or 'unknown'}.\n"
                    f"{what.capitalize()} to choose from:\n{lines}")
            raw, timings = local_model.chat_json(
                [{"role": "system", "content": SYSTEM.format(what=what, count=COUNT)},
                 {"role": "user", "content": [local_model.image_part(jpeg), {"type": "text", "text": text}]}],
                schema(names), max_tokens=400, temperature=0.2)
            timings.pop("text", None)
            leads, reasons, dropped = [], [], []
            for k in ORDER:
                ans = raw.get(k) if isinstance(raw.get(k), dict) else {}
                o = by.get(ans.get("id"))
                if o is None or o.key in leads:
                    continue  # (not on the list, or picked twice: the rules' next best stands in)
                reason = " ".join(str(ans.get("reason") or "").split())
                ok = reason and not NO_MONEY.search(reason) and grounded(reason, o, colours, opts)
                leads.append(o.key)
                reasons.append(reason if ok else None)
                if not ok:
                    dropped.append(reason)  # (kept to see why: a colour neither has, another option…)
            for o in opts:  # (fill up from the rules' order)
                if len(leads) >= LOOKS:
                    break
                if o.key not in leads:
                    leads.append(o.key)
                    reasons.append(None)
            out = {"key": key, "leads": leads, "reasons": reasons, "source": local_model.name(),
                   "options": [o.name for o in opts], "dropped": dropped, "timings": {**timings, "total_s": round(time.time() - t0, 2)}}
            _cache_file(ck).write_text(json.dumps(out), encoding="utf-8")
            return out
        except Exception as e:  # noqa: BLE001 (the rules' looks stand)
            log.warning("outfits: local model failed (%s); using the rules' looks", e)
            note = f"local model failed: {str(e)[:200]}"
    else:
        note = "local model off or not set up" if cutout_rgba is not None else "no photo"
    return {"key": key, "leads": None, "reasons": None, "source": "rules", "note": note}


# ---------------------------------------------------------------- the best of the finished looks
#
# Once every look is built, the local model sees each one on the user's avatar (its picture), one at
# a time, and scores how good it looks from 1 to 9. Shown side by side, it picked whichever stood in
# the middle (the same place both times round, a different look each time), so each is scored on
# its own. The score is read from the model's probabilities for each digit, not only the digit it
# wrote (an expected score: two looks it would both call "7" still differ). The best scorer wins; a
# near tie (within 0.1) goes to the one ranked higher among the shortlist (the lower look number).

JUDGE_VERSION = 3  # (3: each look scored on its own)
DIGITS = [str(i) for i in range(1, 10)]
JUDGE = (
    "You are a strict fashion stylist. The image shows a person wearing one outfit: a top they photographed "
    "in a shop, with trousers or shorts and shoes chosen to go with it. Score how good the whole outfit looks "
    "on this person from 1 (poor) to 9 (excellent): do the colours go together, are the proportions "
    "flattering, is the style coherent? Use the whole scale. Then one short sentence (at most 20 words) on why."
)


def on_grey(png: bytes) -> bytes:
    """A look picture (a transparent PNG) on the viewer's grey, as JPEG."""
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(png)).convert("RGBA")
    out = Image.new("RGB", im.size, (133, 133, 133))
    out.paste(im, (0, 0), im)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def expected_score(tokens_lp: list, said: str) -> float:
    """The score as the model weighs it: each digit's probability where it wrote the score, times the
    digit (the digit it wrote, if no probabilities came back)."""
    import math

    for tok, lp0, alts in tokens_lp:
        if tok.strip() in DIGITS:
            ps: dict[str, float] = {}
            for t, lp in alts or [(tok, lp0)]:  # (the alternatives include the digit it wrote)
                d = t.strip()
                if d in DIGITS:
                    ps[d] = ps.get(d, 0.0) + math.exp(lp)
            total = sum(ps.values())
            return sum(int(d) * p for d, p in ps.items()) / total if total else float(said)
    return float(said)


TIE = 0.35  # judge scores this close to the top are a tie (a 2B model's scores sit within a point)


def settle(scores: list[float], prior: list[float] | None) -> int:
    """The best look (1-based): the judge's top score; a near tie (within TIE) goes to the look the
    stylist's colour rules score higher (prior), else to the first of them (the AI's first pick)."""
    top = max(scores)
    near = [i for i, x in enumerate(scores) if x >= top - TIE]
    if prior and len(prior) == len(scores):
        return max(near, key=lambda i: (prior[i], -i)) + 1
    return near[0] + 1


def best_look(pictures: list[bytes], prior: list[float] | None = None) -> dict:
    """{"n": the best look (1-based, in the order given), "reason", "source", "scores"}. Without the
    model, or if it fails, look 1 (the model's first pick from the shortlist). prior: the stylist's
    score of each, to settle near ties (settle). Never raises."""
    t0 = time.time()
    n = len(pictures)
    if n < 2:
        return {"n": 1 if n else None, "reason": None, "source": "rules", "note": "nothing to compare"}
    if not local_model.available():
        return {"n": 1, "reason": None, "source": "rules", "note": "local model off or not set up"}
    try:
        key = hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in pictures)).hexdigest()
        cache = _cache_file(f"best|{key}|{JUDGE_VERSION}|{local_model.name()}")
        if cache.exists():
            got = json.loads(cache.read_text(encoding="utf-8"))
            n = settle(got["scores"], prior)
            return {**got, "n": n, "reason": (got.get("reasons") or [None] * n)[n - 1] or got.get("reason")}
        schema = {"type": "object", "properties": {"score": {"type": "string", "enum": DIGITS},
                                                   "reason": {"type": "string", "maxLength": 180}},
                  "required": ["score", "reason"]}
        scores, reasons = [], []
        for png in pictures:
            text, info = local_model.chat(
                [{"role": "system", "content": JUDGE},
                 {"role": "user", "content": [local_model.image_part(on_grey(png)), {"type": "text", "text": "Score this outfit."}]}],
                schema=schema, max_tokens=120, temperature=0.0, logprobs=True)
            raw = json.loads(text)
            scores.append(round(expected_score(info.get("tokens_lp") or [], str(raw.get("score") or "5")), 3))
            r = " ".join(str(raw.get("reason") or "").split())
            if r and not r.endswith((".", "!")) and ". " in r:
                r = r[:r.rindex(". ") + 1]  # (cut off at the length limit: up to its last whole sentence)
            reasons.append(r if r and not NO_MONEY.search(r) else None)
        best = settle(scores, prior)
        out = {"n": best, "reason": reasons[best - 1], "source": local_model.name(), "scores": scores,
               "reasons": reasons, "total_s": round(time.time() - t0, 2)}
        cache.write_text(json.dumps(out), encoding="utf-8")
        return out
    except Exception as e:  # noqa: BLE001 (the shortlist's first pick stands)
        log.warning("outfits: judging the looks failed (%s); look 1 stands", e)
        return {"n": 1, "reason": None, "source": "rules", "note": f"local model failed: {str(e)[:200]}"}
