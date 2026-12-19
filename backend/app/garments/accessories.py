"""The accessory catalogue (accessories.json): the only accessories FitVerse recommends.

Generic items (no brands, prices or stock), each with its category, material, colour tone, the
styles and formality it suits, and its 3D asset if the avatar can wear it (only the belt can: the
belt of the user's own Avaturn shirt-and-jeans export, see wardrobe.belt_file).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

FILE = Path(__file__).with_name("accessories.json")
CATEGORIES = ("watch", "bracelet", "ring", "necklace", "chain", "earrings", "nails", "belt", "cap", "bag", "other")
BELT_ASSET = "avaturn-belt"
MODELLED = "fitverse"  # an asset FitVerse models and fits to the avatar (ml/blender/accessories_3d.py)


class Accessory(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,60}$")
    category: Literal[CATEGORIES]  # type: ignore[valid-type]
    name: str
    phrase: str  # as said in a sentence: "a silver ring"
    material: str
    colour: str
    tone: Literal["silver", "gold", "black", "brown", "colour"]
    styles: list[Literal["sport", "casual", "smart"]] = Field(min_length=1)
    formality: tuple[int, int]
    asset: str | None = None  # the 3D model the avatar can wear; None: named only
    model: dict | None = None  # how it is modelled and fitted ("fitverse" assets: ml/blender/accessories_3d.py)
    fits: list[Literal["male", "female"]] = ["male", "female"]  # whose looks it is offered for
    hex: str | None = Field(default=None, pattern=r"^#[0-9a-f]{6}$")  # its colour, where it is one colour (nail polish)


@lru_cache
def catalogue() -> tuple[Accessory, ...]:
    d = json.loads(FILE.read_text(encoding="utf-8"))
    items = tuple(Accessory(**x) for x in d["items"])
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate accessory ids in accessories.json")
    return items


@lru_cache
def version() -> int:
    return int(json.loads(FILE.read_text(encoding="utf-8")).get("version", 1))


def by_id(id_: str) -> Accessory | None:
    return next((a for a in catalogue() if a.id == id_), None)
