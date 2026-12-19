"""The stylist's rules: what it suggests around a photographed garment."""

import pytest

from app.garments import load_catalogue
from app.tryon import stylist

ITEMS = load_catalogue()
BY_ID = {i.id: i for i in ITEMS}


def looks(main_id, colour="#4a181b", pattern="plain", body="male", skin="#b07a5a"):
    return stylist.suggest(BY_ID[main_id], colour, pattern, body, skin, ITEMS)


def test_colour_names():
    assert stylist.colour_name("#4a181b") == "maroon"
    assert stylist.colour_name("#f4f4f2") == "white"
    assert stylist.colour_name("#26314f") == "navy"


def test_harmony_rules():
    def c(hexc, neutral=False):
        return stylist.Colour("x", hexc, neutral)

    navy, maroon = c("#25304d", True), c("#4a181b")
    # A neutral partner with some light/dark contrast beats one at the same lightness.
    assert stylist.harmony(maroon, c("#c4ae8a", True)) > stylist.harmony(maroon, c("#3b1a1c", True))
    # Hues a quarter turn apart clash; complements and neighbours do better.
    red, green, orange = c("#b8322f"), c("#3f8a3a"), c("#c8742a")
    assert stylist.hue_gap(red.lab, green.lab) > 75
    assert stylist.harmony(red, green) < stylist.harmony(red, orange)
    assert stylist.harmony(maroon, navy) > 0.6


@pytest.mark.parametrize(
    "main_id, body, slots",
    [
        ("striped-button-shirt", "male", ["bottom", "shoes"]),
        ("white-crew-tee", "female", ["bottom", "shoes"]),
        ("grey-wool-trousers", "male", ["top", "shoes"]),
        ("lace-hem-skirt", "female", ["top", "shoes"]),
        ("black-shift-dress", "female", ["shoes"]),
        ("brown-ankle-boots", "male", ["top", "bottom"]),
    ],
)
def test_three_different_looks_that_complete_the_outfit(main_id, body, slots):
    ls = looks(main_id, body=body)
    assert 3 <= len(ls) <= stylist.LOOKS and [lk.n for lk in ls] == list(range(1, len(ls) + 1))
    for lk in ls:
        assert [p.slot for p in lk.pieces] == slots
        assert all(body in p.item.fits for p in lk.pieces)  # only garments made for the user's body
        assert lk.title in stylist.VIBES and lk.reason.endswith(".")
    # The piece next to the photographed garment differs between looks.
    leads = [lk.pieces[0].colour for lk in ls]
    assert all(stylist.delta_e(a.lab, b.lab) >= stylist.DISTINCT / 2 for i, a in enumerate(leads) for b in leads[i + 1:])
    assert len({lk.key for lk in ls}) == len(ls)


def test_a_print_gets_plain_neutral_partners():
    for lk in looks("lace-hem-skirt", colour="#d04a6a", pattern="patterned", body="female"):
        assert all(p.colour.neutral for p in lk.pieces)


def test_formality_follows_the_garment():
    smart = looks("striped-button-shirt")  # a smart shirt: wool trousers first, cargo pants at most once
    assert smart[0].pieces[0].item.id != "olive-cargo-pants"
    assert sum(lk.pieces[0].item.id == "olive-cargo-pants" for lk in smart) <= 1
    casual = looks("white-tee-men", colour="#f2f2f0")
    assert all(lk.title == "Casual" for lk in casual)


def test_shoes_come_in_their_usual_colours_and_tall_boots_avoid_trousers():
    seen = [lk for main in ("striped-button-shirt", "white-tee-men", "grey-henley-polo")
            for colour in ("#4a181b", "#f2f2f0", "#2f5fb0") for lk in looks(main, colour=colour)]
    for lk in seen:
        shoes = next(p for p in lk.pieces if p.slot == "shoes")
        assert shoes.colour.name in stylist.SHOE_SHADES[shoes.item.kind]
        bottom = next(p for p in lk.pieces if p.slot == "bottom")
        assert not ("calf-high" in shoes.item.shape and bottom.item.kind == "trousers")


def test_a_top_near_the_face_does_not_match_the_skin():
    # Beige trousers photographed: the stylist adds a top; for skin close to cream/beige it avoids those.
    for lk in looks("grey-wool-trousers", colour="#3b3e45", skin="#e6d6be"):
        top = lk.pieces[0].colour
        assert stylist.delta_e(top.lab, stylist.lab("#e6d6be")) >= 20


def test_reason_mentions_the_pieces():
    lk = looks("striped-button-shirt")[0]
    assert "maroon shirt" in lk.reason and lk.pieces[-1].label in lk.reason


def test_look_key_changes_with_what_is_worn():
    lk = looks("striped-button-shirt")[0]
    same = looks("striped-button-shirt")[0]
    assert lk.key == same.key
    lk.pieces[0] = stylist.Piece(lk.pieces[0].slot, lk.pieces[0].item, stylist.Colour("black", "#1d1e22", True))
    assert lk.key != same.key
