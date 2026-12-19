"""The local model choosing what the stylist's looks pair with the photographed garment (ai/outfits.py)."""

import numpy as np
import pytest

from app.ai import local_model, outfits
from app.tryon import stylist
from tests.test_style import CASUAL_WARDROBE, TEE

CUTOUT = np.zeros((64, 48, 4), np.uint8)
CUTOUT[8:56, 8:40] = (40, 50, 82, 255)
ATTRS = {"category": "t-shirt", "primary_colour": "navy", "secondary_colour": None, "pattern": "solid"}
ARGS = (TEE, "#283252", "plain", "male", "#b07a5a", CASUAL_WARDROBE)


@pytest.fixture()
def fake_vlm(client, monkeypatch):
    calls = {"n": 0, "answer": None, "fail": False}
    monkeypatch.setattr(local_model, "available", lambda: True)
    monkeypatch.setattr(local_model, "name", lambda: "fake-vlm")

    def chat_json(messages, schema, **kw):
        calls["n"] += 1
        calls["text"] = messages[1]["content"][1]["text"]
        if calls["fail"]:
            raise local_model.LocalModelError("server crashed")
        return calls["answer"](schema), {"start_s": 0.0, "answer_s": 0.1, "tokens": 10, "tokens_lp": []}

    monkeypatch.setattr(local_model, "chat_json", chat_json)
    return calls


def test_options_are_distinct_bottoms_best_first():
    key, opts = stylist.options(*ARGS, style="casual")
    assert key and stylist.LOOKS < len(opts) <= 12
    assert all(o.piece.slot == "bottom" for o in opts)
    assert len({o.key for o in opts}) == len(opts)
    assert [o.score for o in opts] == sorted((o.score for o in opts), reverse=True)
    assert key == stylist.options(*ARGS, style="casual")[0]  # (the same shortlist, the same key)


def test_the_model_picks_the_looks_in_its_order(fake_vlm):
    key, opts = stylist.options(*ARGS, style="casual")
    names = outfits.ids(opts)
    # it prefers the rules' last three, the last first; one reason names a colour neither has
    fake_vlm["answer"] = lambda s: {
        "first": {"id": names[-1], "reason": f"The {opts[-1].piece.colour.name} keeps the navy tee easy."},
        "second": {"id": names[-2], "reason": "Bright orange piping echoes the tee."},
        "third": {"id": names[-3], "reason": "Calm with the navy tee."}}
    got = outfits.choose(CUTOUT, ATTRS, "#283252", key, opts, measured=["navy"])
    assert got["source"] == "fake-vlm" and got["leads"][:3] == [opts[-1].key, opts[-2].key, opts[-3].key]
    assert len(got["leads"]) == stylist.LOOKS and got["reasons"][3:] == [None] * (stylist.LOOKS - 3)  # (the rest: the rules' order)
    assert got["reasons"][0].startswith("The ") and got["reasons"][1] is None and got["reasons"][2]
    assert "Trousers, jeans or shorts to choose from" in fake_vlm["text"]
    looks = stylist.suggest(*ARGS, style="casual", picked=got)
    leads = [stylist.lead_key(lk.pieces[0]) for lk in looks]
    assert leads[:3] == got["leads"][:3]  # (the model's, in its order; the rest balanced across garments)
    assert leads == stylist.balance(got["leads"], got["reasons"], opts)[0]
    assert [lk.picked_by for lk in looks][:3] == ["ai", "rules", "ai"]
    assert looks[0].reason == got["reasons"][0]
    shoes = [lk.pieces[1].item.id for lk in looks]
    assert len(set(shoes[:3])) == 3  # (still different shoes in the first three; four pairs for five looks)
    n = fake_vlm["n"]
    assert outfits.choose(CUTOUT, ATTRS, "#283252", key, opts, measured=["navy"]) == got and fake_vlm["n"] == n


def test_a_repeated_or_unknown_pick_is_filled_from_the_rules(fake_vlm):
    key, opts = stylist.options(*ARGS, style="casual")
    names = outfits.ids(opts)
    fake_vlm["answer"] = lambda s: {"first": {"id": names[2], "reason": "Navy and grey sit well."},
                                    "second": {"id": names[2], "reason": "Again."},
                                    "third": {"id": "pink-tutu", "reason": "Fun."}}
    got = outfits.choose(CUTOUT, ATTRS, "#283252", key, opts)
    assert got["leads"][:3] == [opts[2].key, opts[0].key, opts[1].key] and set(got["reasons"][1:]) == {None}


def test_without_the_model_or_with_a_stale_choice_the_rules_stand(fake_vlm, monkeypatch):
    key, opts = stylist.options(*ARGS, style="casual")
    plain = stylist.suggest(*ARGS, style="casual")
    fake_vlm["fail"] = True
    got = outfits.choose(CUTOUT, ATTRS, "#283252", key, opts)
    assert got["leads"] is None and "server crashed" in got["note"]
    monkeypatch.setattr(local_model, "available", lambda: False)
    assert outfits.choose(CUTOUT, ATTRS, "#283252", key, opts)["source"] == "rules"
    stale = {"key": "an-older-shortlist", "leads": [opts[-1].key], "reasons": ["Old."]}
    again = stylist.suggest(*ARGS, style="casual", picked=stale)
    assert [lk.pieces for lk in again] == [lk.pieces for lk in plain]
    assert all(lk.picked_by == "rules" for lk in again)


def _png(colour) -> bytes:
    import io

    from PIL import Image

    im = Image.new("RGBA", (36, 64), (0, 0, 0, 0))
    im.paste(Image.new("RGBA", (20, 50), (*colour, 255)), (8, 8))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


LOOKS = [_png((200, 0, 0)), _png((0, 160, 0)), _png((0, 0, 200))]


def scoring(monkeypatch, fake_vlm, dists):
    """The model scoring each look in turn: dists[i] = {digit: probability} where it writes the score."""
    import json
    import math

    it = iter(dists)

    def chat(messages, schema=None, logprobs=False, **kw):
        fake_vlm["n"] += 1
        if fake_vlm["fail"]:
            raise local_model.LocalModelError("server crashed")
        d = next(it)
        said = max(d, key=d.get)
        lp = [('{"', 0.0, []), ("score", 0.0, []), ('":"', 0.0, []),
              (said, math.log(d[said]), [(k, math.log(v)) for k, v in d.items()])]
        return json.dumps({"score": said, "reason": f"Scored {said}."}), {"tokens_lp": lp}

    monkeypatch.setattr(local_model, "chat", chat)


def test_expected_score_weighs_each_digit():
    lp = [('{"score":"', 0.0, []), ("7", -0.1, [("7", -0.1), ("8", -2.4), ("x", -1.0)])]
    p7, p8 = 0.904837, 0.090718
    assert abs(outfits.expected_score(lp, "7") - (7 * p7 + 8 * p8) / (p7 + p8)) < 1e-4
    assert outfits.expected_score([], "6") == 6.0


def test_each_finished_look_is_scored_on_its_own(fake_vlm, monkeypatch):
    # All three "7" as written, but look 3 leans to 8: it is the best.
    scoring(monkeypatch, fake_vlm, [{"7": 0.8, "6": 0.2}, {"7": 0.9, "6": 0.1}, {"7": 0.6, "8": 0.4}])
    got = outfits.best_look(LOOKS)
    assert got["n"] == 3 and got["reason"] == "Scored 7." and fake_vlm["n"] == 3
    assert got["scores"][2] > got["scores"][1] > got["scores"][0]
    assert outfits.best_look(LOOKS) == got and fake_vlm["n"] == 3  # (cached)


def test_a_near_tie_goes_to_the_shortlists_first(fake_vlm, monkeypatch):
    scoring(monkeypatch, fake_vlm, [{"7": 0.5, "8": 0.5}, {"7": 0.45, "8": 0.55}, {"6": 1.0}])
    assert outfits.best_look(LOOKS[::-1])["n"] == 1  # (7.5 against 7.55)


def test_a_near_tie_goes_to_the_better_colours_a_clear_win_stands(fake_vlm, monkeypatch):
    scoring(monkeypatch, fake_vlm, [{"5": 0.3, "6": 0.7}, {"6": 1.0}, {"5": 1.0}])
    # 5.7, 6, 5: looks 1 and 2 tie; the stylist likes look 1's colours more; look 3's don't count
    assert outfits.settle([5.7, 6.0, 5.0], [2.0, 1.0, 9.0]) == 1
    assert outfits.settle([5.0, 6.0, 5.0], [2.0, 1.0, 9.0]) == 2  # (a clear win)
    assert outfits.best_look(LOOKS[:3], prior=[2.0, 1.0, 9.0])["n"] == 1


def test_without_the_model_look_1_stands(fake_vlm, monkeypatch):
    scoring(monkeypatch, fake_vlm, [])
    fake_vlm["fail"] = True
    assert outfits.best_look([LOOKS[1], LOOKS[0]])["n"] == 1
    monkeypatch.setattr(local_model, "available", lambda: False)
    assert outfits.best_look(LOOKS)["source"] == "rules"
