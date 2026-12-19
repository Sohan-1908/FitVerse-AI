"""The user's Avaturn outfits: their avatar exported from Avaturn in other outfits, offered for
try-ons as Avaturn made them on their body.

Avaturn's garments keep their meshes on every body, so an outfit is recognised by the number of
points in its outfit mesh (and its shoes by theirs): avaturn_outfits.json says what pieces each
known outfit has and what they are. Pieces become catalogue items (ids "avaturn-<outfit>-<slot>",
"avaturn-shoes-<shoes>"), chosen for a photo of their kind ahead of the MakeHuman garments and
dyed to its colour (ml/blender/avaturn_avatar.py: wear_pieces). They need the user's bare body
(given at import), which goes under whatever they wear. The files are the user's likeness: they
stay in the avatar's folder, "outfits/".
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..avatar import avaturn
from ..config import get_settings
from . import Item

DESCRIBED = Path(__file__).with_name("avaturn_outfits.json")
FOLDER = "outfits"


@lru_cache
def described() -> dict:
    return json.loads(DESCRIBED.read_text(encoding="utf-8"))


def _item(id_: str, asset: str, category: str, d: dict) -> Item:
    return Item(id=id_, asset=asset, category=category, fits=["male"], body="male", author="Avaturn",
                license="Avaturn", **d)


@lru_cache
def all_pieces() -> tuple[Item, ...]:
    """Every piece of every known Avaturn outfit (whoever has them)."""
    d = described()
    out = []
    for look, o in d["outfits"].items():
        for slot, piece in o["pieces"].items():
            out.append(_item(f"avaturn-{look}-{slot}", f"avaturn:{look}:{slot}",
                             "tops" if slot == "top" else "bottoms", piece))
    for shoes, piece in d["shoes"].items():
        out.append(_item(f"avaturn-shoes-{shoes}", f"avaturn:{shoes}:shoes", "shoes", piece))
    return tuple(out)


def signature(data: bytes) -> tuple[int | None, int | None]:
    """(points in the outfit mesh, points in the shoes) of an Avaturn export."""
    g = avaturn.read_gltf(data)
    acc = g.get("accessors", [])
    sizes = {}
    for m in g.get("meshes", []):
        name = (m.get("name") or "").lower()
        n = sum(acc[p["attributes"]["POSITION"]].get("count", 0) for p in m.get("primitives", [])
                if "POSITION" in p.get("attributes", {}))
        for k in ("avaturn_look", "avaturn_shoes"):
            if name.startswith(k):
                sizes[k] = sizes.get(k, 0) + n
    return sizes.get("avaturn_look"), sizes.get("avaturn_shoes")


def outfits(av) -> list[dict]:
    """The outfits the user gave for this avatar: {"file", "look", "shoes", "name"}."""
    return list((av.shape_params or {}).get("outfits") or [])


def files(av) -> dict[str, Path]:
    """Piece (its asset, "avaturn:<outfit>:<slot>") → the export to take it from, for every piece this
    avatar can wear. None without the user's bare body (the pieces need it under them)."""
    p = av.shape_params or {}
    if not p.get("avaturn_body_glb"):
        return {}
    data = get_settings().data_path
    out: dict[str, Path] = {}
    for o in outfits(av):
        path = data / o["file"]
        if not path.exists():
            continue
        for it in all_pieces():
            _, key, slot = it.asset.split(":")
            if (slot == "shoes" and str(o.get("shoes")) == key) or (slot != "shoes" and str(o.get("look")) == key):
                out.setdefault(it.asset, path)
    return out


def belt_file(av) -> Path | None:
    """One of the user's exports of an outfit with a belt (avaturn_outfits.json's "belt"), for a top
    tucked into trousers that have none; None if they gave none (or no bare body)."""
    if not (av.shape_params or {}).get("avaturn_body_glb"):
        return None
    d = described()["outfits"]
    data = get_settings().data_path
    for o in outfits(av):
        if d.get(str(o.get("look")), {}).get("belt") and (data / o["file"]).exists():
            return data / o["file"]
    return None


def pieces(av) -> list[Item]:
    """The pieces this avatar can wear, as catalogue items."""
    have = files(av)
    return [it for it in all_pieces() if it.asset in have]


def add(av, folder: Path, data: bytes) -> dict:
    """Keep one of the user's Avaturn exports of this avatar in another outfit. Returns what it is
    ({"name", "pieces": [names], "known": bool}); the avatar's shape_params gain it (the caller
    saves). Raises avaturn.AvaturnError for a file that isn't this avatar dressed."""
    info = avaturn.inspect(data)
    if not avaturn.dressed(info):
        raise avaturn.AvaturnError("That avatar has no clothes on: export it from Avaturn wearing the outfit.")
    if not info.get("skinned"):
        raise avaturn.AvaturnError("That file has no skeleton: export it from Avaturn as it is.")
    if av.height_cm and abs(info["height_m"] * 100 - float(av.height_cm)) > 5:
        raise avaturn.AvaturnError("That isn't the same avatar (its height differs): export this avatar in the outfit.")
    look, shoes = signature(data)
    d = described()
    o = d["outfits"].get(str(look))
    name = o["name"] if o else "An outfit Wearlens doesn't know yet"
    names = [p["name"] for p in (o or {}).get("pieces", {}).values()]
    if str(shoes) in d["shoes"]:
        names.append(d["shoes"][str(shoes)]["name"])
    dest = folder / FOLDER / f"{look}-{shoes}.glb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    p = dict(av.shape_params or {})
    rel = str(dest.relative_to(get_settings().data_path))
    p["outfits"] = [x for x in outfits(av) if x.get("file") != rel] + [{"file": rel, "look": look, "shoes": shoes, "name": name}]
    av.shape_params = p
    return {"name": name, "pieces": names, "known": bool(o)}
