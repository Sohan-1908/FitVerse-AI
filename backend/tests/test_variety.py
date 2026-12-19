"""A new garment gets new looks: pieces the user's earlier try-ons offered go down the list."""

from tests.test_tryons import FakeModel, approved_avatar, fakes, garment_photo, jpeg  # noqa: F401


def _try_on(client, rgb):
    r = client.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo(rgb)), "image/jpeg")},
                    data={"box": "0.1,0.1,0.9,0.9"})
    return r.json()["id"]


def _leads(client, tid):
    looks = client.get(f"/api/tryons/{tid}/looks").json()["looks"]
    return [(lk["pieces"][0]["name"], lk["pieces"][0]["colour_name"]) for lk in looks]


def test_two_navy_tees_get_different_trousers(logged_in, fakes):  # noqa: F811
    approved_avatar()
    fakes["model"] = FakeModel("t-shirt")
    first = _leads(logged_in, _try_on(logged_in, (40, 50, 82)))
    second = _leads(logged_in, _try_on(logged_in, (42, 52, 86)))  # (much the same navy)
    assert len(first) >= 3 and len(second) >= 3
    assert len(set(first) & set(second)) <= 1, (first, second)
    # the first try-on's looks stay as they were
    assert _leads(logged_in, 1) == first if first else True


def test_what_was_seen_is_kept_with_the_try_on(logged_in, fakes):  # noqa: F811
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import TryOn

    approved_avatar()
    fakes["model"] = FakeModel("t-shirt")
    a = _try_on(logged_in, (40, 50, 82))
    b = _try_on(logged_in, (200, 40, 40))
    with Session(get_engine()) as s:
        assert s.get(TryOn, a).details["seen"]["pieces"] == []
        seen = s.get(TryOn, b).details["seen"]
    assert seen["from"] == [a] and seen["pieces"]


def test_the_models_five_tees_give_way_to_the_sweaters():
    from app.garments import load_catalogue
    from app.tryon import stylist

    every = load_catalogue()
    trousers = next(g for g in every if g.id == "grey-wool-trousers")
    args = (trousers, "#d8c39a", "plain", "male", "#b98463", every)
    key, opts = stylist.options(*args, style="casual")
    by = {}
    for o in opts:
        by.setdefault(o.piece.item.id, []).append(o.key)
    assert len(by) >= 2
    first = max(by, key=lambda g: len(by[g]))
    leads = (by[first] * 5)[:5] if len(by[first]) >= 5 else by[first] + [o.key for o in opts if o.key not in by[first]][:5 - len(by[first])]
    picked = {"key": key, "leads": leads, "reasons": [f"Reason {i}." for i in range(5)], "source": "test"}
    looks = stylist.suggest(*args, style="casual", picked=picked)
    kinds = [lk.pieces[0].item.id for lk in looks]
    assert len(looks) == 5 and max(kinds.count(k) for k in set(kinds)) <= 3, kinds
    assert len({(lk.pieces[0].item.id, lk.pieces[0].colour.name) for lk in looks}) == 5
    assert looks[0].reason == "Reason 0." and looks[0].picked_by == "ai"


def test_the_only_shoes_there_are_come_in_different_colours():
    from app.garments import load_catalogue
    from app.tryon import stylist

    every = load_catalogue()
    tank = next(g for g in every if g.id == "giraffe-keyhole-tank")
    args = (tank, "#b25d8f", "floral", "female", "#d9a98a", every)
    key, opts = stylist.options(*args, style="casual")
    picked = {"key": key, "leads": [o.key for o in opts[:5]], "reasons": [], "source": "test"}
    looks = stylist.suggest(*args, style="casual", picked=picked)
    shoes = [(lk.pieces[1].item.id, lk.pieces[1].colour.name) for lk in looks]
    assert len(set(shoes)) >= 4, shoes  # (not black trainers in every look)
