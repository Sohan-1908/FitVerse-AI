"""End-to-end test run: a man's and a woman's test account, each with a random built-in avatar, try
on every photo in data/qa/photos (man-*.jpg / woman-*.jpg) through the app's own API, one after
another, waiting each time for the looks, their accessories and the AI's best-look judgement.

    backend/.venv/Scripts/python scripts/qa/run_test_accounts.py [http://127.0.0.1:8000]

Needs the backend running (and Blender, the local model). Accounts and their random passwords are
kept in data/qa/accounts.json (data/ is not committed); results in data/qa/results.json.
"""

import json
import secrets
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
QA = ROOT / "data" / "qa"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

PEOPLE = {
    "man": {"email": "qa.man@example.com", "name": "QA Man", "gender": "male", "height": 178,
            "girths": {"chest": 100, "waist": 86, "hip": 98}, "skin": "#b98463", "hair": "#2a1d16", "eyes": "brown"},
    "woman": {"email": "qa.woman@example.com", "name": "QA Woman", "gender": "female", "height": 165,
              "girths": {"chest": 90, "waist": 72, "hip": 99}, "skin": "#d9a98a", "hair": "#4a2e1c", "eyes": "green"},
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def session_for(who: str, accounts: dict) -> requests.Session:
    p = PEOPLE[who]
    acc = accounts.setdefault(who, {"email": p["email"], "password": secrets.token_urlsafe(12)})
    s = requests.Session()
    r = s.post(f"{BASE}/api/auth/login", json={"email": acc["email"], "password": acc["password"]})
    if r.status_code == 401:
        r = s.post(f"{BASE}/api/auth/register", json={"email": acc["email"], "password": acc["password"], "name": p["name"]})
    r.raise_for_status()
    acc["user_id"] = r.json()["id"]
    for c in s.cookies:  # (the session cookie is https-only; this talks to the server on this machine)
        c.secure = False
    return s


def ensure_avatar(who: str, user_id: int) -> int:
    """A random built-in (MakeHuman) body for the account, built and approved as the app does."""
    from sqlmodel import Session, select

    from app.avatar import makehuman
    from app.avatar.build import avatar_dir
    from app.db import get_engine
    from app.models import Avatar

    p = PEOPLE[who]
    with Session(get_engine()) as s:
        av = s.exec(select(Avatar).where(Avatar.user_id == user_id)).first()
        if av and av.status == "approved":
            return av.id  # type: ignore[return-value]
        av = av or Avatar(user_id=user_id, status="processing", pipeline="makehuman", height_cm=p["height"],
                    body_type=p["gender"], skin_tone=p["skin"])
        s.add(av)
        s.commit()
        s.refresh(av)
        folder = avatar_dir(user_id, av.id)  # type: ignore[arg-type]
        folder.mkdir(parents=True, exist_ok=True)
        glb = folder / "avatar.glb"
        log(who, "building the avatar")
        fit = makehuman.build(glb, gender=p["gender"], height_cm=p["height"], girths_cm=p["girths"],
                              skin_hex=p["skin"], hair_hex=p["hair"], eye_colour=p["eyes"], thumb=folder / "avatar.png")
        from app.config import get_settings

        av.shape_params = {"makehuman": {k: fit[k] for k in ("weight_macro", "height_macro", "targets", "girths_cm", "outfit")
                                         if k in fit},
                           "skin_tone": p["skin"], "hair_colour": p["hair"], "eye_colour": p["eyes"], "engine": "makehuman",
                           "made_for": "QA test run (random body)"}
        av.glb_path = str(glb.relative_to(get_settings().data_path))
        av.status, av.is_active = "approved", True
        from datetime import datetime, timezone

        av.approved_at = datetime.now(timezone.utc)
        s.add(av)
        s.commit()
        return av.id  # type: ignore[return-value]


def call(s: requests.Session, method: str, url: str, **kw) -> requests.Response:
    """A request that waits out a busy server (it builds models while it answers)."""
    for attempt in range(30):
        try:
            r = s.request(method, f"{BASE}{url}", timeout=120, **kw)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            log("  (server busy, again:", type(e).__name__, ")")
            time.sleep(10)
    raise RuntimeError(f"{method} {url}: no answer")


def post_photo(s: requests.Session, photo: Path) -> int:
    box = json.loads(photo.with_suffix(".box.json").read_text())
    with photo.open("rb") as f:
        r = s.post(f"{BASE}/api/tryons", files={"photo": (photo.name, f, "image/jpeg")},
                   data={"box": ",".join(f"{b:.3f}" for b in box)}, timeout=300)
    r.raise_for_status()
    return r.json()["id"]


def try_on(s: requests.Session, photo: Path, tid: int) -> dict:
    t0 = time.time()
    while True:
        t = call(s, "GET", f"/api/tryons/{tid}").json()
        if t["status"] in ("ready", "failed"):
            break
        if time.time() - t0 > 1800:
            raise TimeoutError(f"try-on {tid} still {t['status']}")
        time.sleep(5)
    log(photo.stem, "try-on", tid, t["status"], t.get("label"), t.get("garment_name"), t.get("error") or "")
    out = {"photo": photo.name, "id": tid, "try_on": t, "looks": None}
    if t["status"] != "ready":
        return out
    while True:  # every look built, its accessories picked, the best judged
        lk = call(s, "GET", f"/api/tryons/{tid}/looks").json()
        done = not lk["preparing"] and all(x["ready"] for x in lk["looks"]) and any(x["best"] for x in lk["looks"])
        if done or time.time() - t0 > 3600:
            break
        time.sleep(15)
    looks = []
    for x in lk["looks"]:  # wear each to see its accessories as the panel shows them
        on = call(s, "POST", f"/api/tryons/{tid}/looks/{x['n']}").json()
        looks.append({**x, "accessories": on.get("accessories") or []})
    call(s, "POST", f"/api/tryons/{tid}/looks/0")
    out["looks"] = {**lk, "looks": looks}
    out["basics_accessories"] = call(s, "GET", f"/api/tryons/{tid}").json().get("accessories")
    log(photo.stem, "looks", [f"{x['n']}:{x['pieces'][0]['colour_name']} {x['pieces'][0]['name']}" for x in looks],
        "best", [x["n"] for x in looks if x["best"]], f"{round(time.time() - t0)} s")
    return out


def main():
    QA.mkdir(parents=True, exist_ok=True)
    acc_file, res_file = QA / "accounts.json", QA / "results.json"
    accounts = json.loads(acc_file.read_text()) if acc_file.exists() else {}
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    for who in ("man", "woman"):
        s = session_for(who, accounts)
        acc_file.write_text(json.dumps(accounts, indent=1))
        accounts[who]["avatar_id"] = ensure_avatar(who, accounts[who]["user_id"])
        acc_file.write_text(json.dumps(accounts, indent=1))
        mine = results.setdefault(who, [])
        for photo in sorted((QA / "photos").glob(f"{who}-*.jpg")):
            rec = next((r for r in mine if r["photo"] == photo.name), None)
            if rec and "try_on" in rec:
                continue  # (done)
            if rec is None:  # posted once, then followed to the end (a pending one is picked up again)
                rec = {"photo": photo.name, "id": post_photo(s, photo), "pending": True}
                mine.append(rec)
                res_file.write_text(json.dumps(results, indent=1))
            try:
                done = try_on(s, photo, rec["id"])
            except Exception as e:  # noqa: BLE001
                log(photo.stem, "FAILED", e)
                done = {"photo": photo.name, "id": rec["id"], "error": str(e), "try_on": None}
            rec.clear()
            rec.update(done)
            res_file.write_text(json.dumps(results, indent=1))
    log("done")


if __name__ == "__main__":
    main()
