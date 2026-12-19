"""Matching a photo's style: track pants read as sport, their side stripes and drawstring, and the
stylist's sporty looks around them."""

import numpy as np

from app.garments import Item
from app.tryon import recognise, stylist


def item(id_, kind, category, formality=0, tags=(), colour="#222222", shape="a garment"):
    return Item(id=id_, kind=kind, category=category, formality=formality, name=id_, shape=shape,
                fits=["male"], body="male", colour=colour, tags=list(tags), asset=f"{id_}.mhclo")


JOGGERS = item("joggers", "trousers", "bottoms", tags=["sport"], shape="joggers")
SUIT = item("suit-trousers", "trousers", "bottoms", formality=2, shape="suit trousers")
WARDROBE = [
    JOGGERS, SUIT,
    item("jersey", "t-shirt", "tops", tags=["sport"], colour="#f0f0f0"),
    item("hoodie", "sweater", "tops", tags=["athleisure"], colour="#1c1c1c"),
    item("dress-shirt", "shirt", "tops", formality=2, colour="#f4f4f2"),
    item("oxford-shirt", "shirt", "tops", formality=2, colour="#26314f"),
    item("runners", "trainers", "shoes", tags=["sport", "running"], colour="#f2f2f2"),
    item("brogues", "boots", "shoes", formality=2, colour="#3a2418"),
]


def legs(stripe=None, cords=None, h=300, w=200):
    """A photo of grey trousers on a pale wall: two legs, a stripe down the outside of each."""
    img = np.full((h, w, 3), (150, 176, 140), np.uint8)  # (a green hedge behind)
    fg = np.zeros((h, w), bool)
    fg[20:280, 40:96] = fg[20:280, 104:160] = True
    fg[20:80, 40:160] = True
    img[fg] = (168, 157, 167)
    if stripe:
        img[60:280, 156:160] = img[60:280, 40:44] = stripe
    if cords:
        img[24:70, 96:99] = img[24:70, 102:105] = cords
    cloth = fg & (np.abs(img.astype(int) - (168, 157, 167)).sum(axis=2) < 10)
    return img, fg, cloth


def test_side_stripes_down_track_pants():
    img, fg, cloth = legs(stripe=(232, 232, 236))
    found = recognise.side_stripes(img, fg, cloth)
    assert found and len(found) == 1
    colour, metres = found[0]
    assert stripe_close(colour, "#e8e8ec") and 0.01 < metres < 0.03
    img, fg, cloth = legs()
    assert recognise.side_stripes(img, fg, cloth) is None  # plain legs have none


def stripe_close(a, b):
    return all(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) < 14 for i in (1, 3, 5))


def test_cord_colour_at_the_waist():
    img, fg, cloth = legs(cords=(240, 236, 238))
    assert stripe_close(recognise.cord_colour(img, cloth, fg), "#f0ecee")
    img, fg, cloth = legs()
    assert recognise.cord_colour(img, cloth, fg) is None


def test_style_of_library_pieces():
    assert recognise.style_of(JOGGERS) == "sport"
    assert recognise.style_of(SUIT) == "smart"
    assert recognise.style_of(WARDROBE[3]) == "casual"  # (athleisure goes with sport, but isn't it)


def test_track_pants_are_made_from_joggers_not_suit_trousers():
    assert recognise.choose(None, "trousers", WARDROBE, "male", None, style="sport") is JOGGERS
    assert recognise.choose(None, "trousers", WARDROBE, "male", None, style="smart") is SUIT
    # A style no piece has: any of the kind.
    assert recognise.choose(None, "trousers", [SUIT], "male", None, style="sport") is SUIT


def test_track_pants_get_sporty_looks_and_accessories():
    looks = stylist.suggest(JOGGERS, "#a89da7", "plain", "male", "#b07a5a", WARDROBE, style="sport")
    assert len(looks) == stylist.LOOKS
    for lk in looks:
        ids = {p.item.id for p in lk.pieces}
        assert not ids & {"dress-shirt", "oxford-shirt", "brogues"}  # (no dress shirt or polished shoes)
        assert "runners" in ids
        assert lk.title == "Sporty"
        assert len(lk.extras) == 3 and set(lk.extra_ids) <= set(stylist.EXTRAS["sport"])
        assert not {"polished cufflinks", "a silver ring"} & set(lk.extras)
    assert len({tuple(lk.extras) for lk in looks[:3]}) == 3  # different accessories in each of the first three


def test_suit_trousers_keep_smart_looks():
    looks = stylist.suggest(SUIT, "#333333", "plain", "male", "#b07a5a", WARDROBE)
    for lk in looks:
        assert lk.title != "Sporty" and set(lk.extra_ids) <= set(stylist.EXTRAS["smart"])
        assert not {p.item.id for p in lk.pieces} & {"jersey", "runners"}


CASUAL_WARDROBE = [
    item("slim-jeans", "trousers", "bottoms", tags=["casual"]), item("loose-jeans", "trousers", "bottoms", tags=["casual"]),
    item("cargo", "trousers", "bottoms", tags=["casual"]), JOGGERS,
    item("white-trainers", "trainers", "shoes", tags=["casual"]), item("striped-trainers", "trainers", "shoes"),
    item("boots", "boots", "shoes", tags=["casual"]), item("slides", "flats", "shoes", tags=["casual", "sandals"]),
]
for it in CASUAL_WARDROBE[:2]:
    it.pattern = "denim"
TEE = item("tee", "t-shirt", "tops", tags=["casual"])


def test_each_look_has_its_own_garments_and_colours():
    looks = stylist.suggest(TEE, "#283252", "plain", "male", "#b07a5a", CASUAL_WARDROBE, style="casual")
    assert len(looks) == stylist.LOOKS
    top3 = looks[:3]  # (five looks from four bottoms and four shoes: some repeat after the first three)
    for slot in (0, 1):  # the same joggers came in all three looks, in three colours
        assert len({lk.pieces[slot].item.id for lk in top3}) == 3
    assert len({lk.pieces[1].colour.name for lk in top3}) == 3  # (black shoes twice)
    for lk in looks:
        bottom = lk.pieces[0]
        assert (bottom.colour.name == "denim blue") <= (bottom.item.pattern == "denim")  # no denim-blue joggers
        if bottom.item.pattern == "denim":
            assert bottom.colour.name in stylist.DENIM_SHADES


def test_casual_looks_are_finished_with_jewellery():
    looks = stylist.suggest(TEE, "#283252", "plain", "male", "#b07a5a", CASUAL_WARDROBE, style="casual")
    extras = [x for lk in looks[:3] for x in lk.extras]
    assert len(extras) == len(set(extras)) == 9  # three each, none twice in the first three
    for word in ("bracelet", "ring"):
        assert any(word in x for x in extras), word


def test_no_sandals_in_smart_looks():
    shirt = item("shirt", "shirt", "tops", formality=2)
    looks = stylist.suggest(shirt, "#f4f4f2", "plain", "male", "#b07a5a", CASUAL_WARDROBE + [SUIT])
    assert looks and all(lk.pieces[1].item.id != "slides" for lk in looks)


def test_three_quarter_cargos_are_called_3_4_shorts():
    from app import tryon
    cargo = next((i for i in tryon.wardrobe.all_pieces() if "three-quarter" in i.tags), None)
    if cargo is None:
        import pytest
        pytest.skip("no Avaturn outfits on this machine")
    assert "3/4" in cargo.name and stylist.noun(cargo) == "3/4 shorts"
    assert tryon.worn_name(cargo, True, "plain") == "3/4 cargo shorts"


def test_no_boots_with_shorts():
    shorts = item("football-shorts", "shorts", "bottoms", tags=["sport", "shorts"])
    wardrobe = [shorts, item("cargo", "trousers", "bottoms", tags=["casual"]),
                item("boots", "boots", "shoes", tags=["boots"]), item("runners", "trainers", "shoes", tags=["sport"]),
                item("white-trainers", "trainers", "shoes", tags=["casual"])]
    for lk in stylist.suggest(TEE, "#283252", "plain", "male", "#b07a5a", wardrobe, style="casual"):
        kinds = {p.item.kind for p in lk.pieces}
        assert not ("shorts" in kinds and "boots" in kinds)
    assert stylist.clashes(shorts, [stylist.Piece("shoes", wardrobe[2], stylist.Colour("tan", "#a0784a", True))])


def test_each_look_gets_its_own_accessories_sporty_ones_with_sportswear():
    from app.ai import accessories as ai

    def look(n, bottom_tags, shoes_hex):
        return {"key": f"k{n}", "n": n, "pieces": [
            {"slot": "bottom", "name": "shorts", "colour": "black", "hex": "#202020", "tags": bottom_tags, "formality": 0},
            {"slot": "shoes", "name": "trainers", "colour": "x", "hex": shoes_hex, "tags": [], "formality": 0}]}

    looks = [look(1, ["casual"], "#8a5a30"), look(2, ["sport", "shorts"], "#202840"), look(3, ["casual"], "#202020")]
    got = ai.for_looks(None, {"style": "casual"}, "#283252", "casual", looks)["by_look"]
    sets = [frozenset(a["id"] for a in got[k]["items"]) for k in ("k1", "k2", "k3")]
    assert len(set(sets)) == 3  # (no two looks the same)
    sport = {a["id"] for a in got["k2"]["items"]}
    assert sport & {"sports-watch", "fitness-band", "silicone-wristband"}
    assert any(ai.catalogue_.by_id(x["id"]).tone in ("brown", "gold") for x in got["k1"]["items"])  # (brown shoes)


def test_a_model_that_repeats_itself_is_varied(monkeypatch, client):
    import numpy as np

    from app.ai import accessories as ai, local_model

    def look(n):
        return {"key": f"k{n}", "n": n, "pieces": [
            {"slot": "bottom", "name": "jeans", "colour": "black", "hex": "#202020", "tags": ["casual"], "formality": 0},
            {"slot": "shoes", "name": "trainers", "colour": "white", "hex": "#f0f0f0", "tags": [], "formality": 0}]}

    looks = [look(n) for n in range(1, 6)]
    cands = [ai.look_candidates(ai.profile({"style": "casual"}, "#283252", "casual"), lk) for lk in looks]

    def same(messages, schema, **kw):  # (the first of each list, for every look)
        return {f"look{i}": {sl: {"id": v[0][1].id, "reason": "Goes with the black jeans."} for sl, v in c.items()}
                for i, c in enumerate(cands, 1)}, {}

    monkeypatch.setattr(local_model, "available", lambda: True)
    monkeypatch.setattr(local_model, "name", lambda: "fake-vlm")
    monkeypatch.setattr(local_model, "chat_json", same)
    got = ai.for_looks(np.zeros((16, 16, 4), np.uint8), {"style": "casual"}, "#283252", "casual", looks)
    items = [[a["id"] for a in v["items"]] for v in got["by_look"].values()]
    assert len({frozenset(x) for x in items}) == 5
    assert all(len(x) == 3 for x in items)  # (a watch, a bracelet and a ring each)
    counts = {i: sum(i in x for x in items) for x in items for i in x}
    assert max(counts.values()) <= ai.MAX_REPEAT + 1  # (a category with fewer pieces than it needs)


def test_no_chains_or_necklaces_worn_and_none_for_him():
    from app.garments import accessories as catalogue

    # (worn in 3D they came out through the neck of the top: her looks name a necklace, unworn)
    neck = [a for a in catalogue.catalogue() if a.category in ("chain", "necklace")]
    assert neck and all(a.asset is None and a.fits == ["female"] for a in neck)
    assert all(catalogue.by_id(i) is not None for g in stylist.EXTRA_GROUPS.values() for grp in g for i in grp
               if i != stylist.CUFFLINKS)


def test_a_photo_is_matched_by_its_outline():
    import numpy as np

    mini = np.zeros((100, 200), bool)
    mini[10:90, 20:180] = True  # (wide and short)
    knee = np.zeros((200, 200), bool)
    for y in range(10, 190):  # (taller, flaring to the hem)
        w = 50 + (y - 10) // 3
        knee[y, 100 - w:100 + w] = True
    photo = np.zeros((180, 170), bool)
    for y in range(5, 175):
        w = 45 + (y - 5) // 3
        photo[y, 85 - w:85 + w] = True
    assert recognise.outline_match(photo, knee) > recognise.outline_match(photo, mini) + 0.2
    assert recognise.outline_match(np.zeros((5, 5), bool), knee) == 0.0
