"""Garment catalogue: seeded from catalogue.json, rendered on the MakeHuman base body by headless
Blender (ml/blender/render_garments.py).

Renders live in <data>/garments/<id>/:
    model.glb   the base body as a plain mannequin, wearing the garment
    thumb.webp  a close-up product shot
    info.json   what was built (asset, body, size, timings); a changed asset or body rebuilds it

Build the missing ones with `python -m app.garments` (from backend/), or let the API do it in the
background at startup when Blender and MPFB are installed.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlmodel import Session, select

from ..avatar import makehuman
from ..config import REPO_DIR, get_settings
from ..models import Garment

log = logging.getLogger(__name__)

CATALOGUE = Path(__file__).with_name("catalogue.json")
SCRIPT = REPO_DIR / "ml" / "blender" / "render_garments.py"
OUTLINE_SCRIPT = REPO_DIR / "ml" / "blender" / "garment_masks.py"
CATEGORIES = ("tops", "bottoms", "dresses", "shoes")
KINDS = ("t-shirt", "long-sleeve tee", "polo", "shirt", "sweater", "tank top", "trousers", "shorts", "skirt",
         "dress", "boots", "flats", "trainers")


class Item(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,60}$")
    kind: Literal[KINDS]  # type: ignore[valid-type]  # what a photographed garment is recognised as (see app/tryon/recognise.py)
    shape: str  # the cut, without colour, e.g. "a sleeveless tank top"; used to pick among items of a kind
    formality: Literal[0, 1, 2] = 1  # 0 casual, 1 smart-casual, 2 smart (the stylist keeps a look consistent)
    name: str
    category: Literal["tops", "bottoms", "dresses", "shoes"]
    fits: list[Literal["male", "female"]] = Field(min_length=1)
    body: Literal["male", "female"]
    colour: str = ""
    pattern: str = ""  # the 3D garment's own texture: anything but "plain" is smoothed when dyed plain
    tags: list[str] = []
    # ":top": the upper piece of a two-piece outfit; "@shorts": trousers cut into shorts above the
    # knee (ml/blender/make_avatar.add_garment); "avaturn:<outfit>:<slot>": a piece of one of
    # Avaturn's own outfits, from the user's export of their avatar in it (see wardrobe.py)
    asset: str = Field(pattern=r"^([A-Za-z0-9_.-]+(:top|@shorts)?|avaturn:[0-9]+:(top|bottom|shoes))$")
    author: str = ""
    license: Literal["CC0", "Avaturn"] = "CC0"  # only CC0 assets ship in the catalogue; Avaturn's stay the user's

    @property
    def avaturn(self) -> bool:
        """A piece of an Avaturn outfit the user gave (worn as Avaturn made it, not a MakeHuman asset)."""
        return self.asset.startswith("avaturn:")
    pack: str = ""


def load_catalogue(path: Path = CATALOGUE) -> list[Item]:
    items = [Item(**d) for d in json.loads(path.read_text(encoding="utf-8"))["items"]]
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate garment ids in catalogue.json")
    return items


def seed(session: Session, items: list[Item] | None = None) -> int:
    """Make the Garment table match the catalogue file (add, update, remove)."""
    items = load_catalogue() if items is None else items
    keep = set()
    for n, it in enumerate(items):
        g = session.get(Garment, it.id) or Garment(id=it.id, name=it.name, asset=it.asset)
        for k, v in it.model_dump().items():
            setattr(g, k, v)
        g.sort = n
        session.add(g)
        keep.add(it.id)
    for g in session.exec(select(Garment)).all():
        if g.id not in keep:
            session.delete(g)
    session.commit()
    return len(items)


# ---------------------------------------------------------------- renders on disk


def garments_dir() -> Path:
    d = get_settings().data_path / "garments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def info(garment_id: str) -> dict | None:
    f = garments_dir() / garment_id / "info.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_built(g: Garment | Item) -> bool:
    d = garments_dir() / g.id
    i = info(g.id)
    return bool(
        i and i.get("asset") == g.asset and i.get("body") == g.body
        and (d / "model.glb").exists() and (d / "thumb.webp").exists()
    )


class BuildError(RuntimeError):
    pass


def build(items: list[Item], *, full_view: bool = False, timeout: float = 1800) -> list[dict]:
    """Render items with Blender (one process for all). Returns one report per item."""
    exe = makehuman.blender_exe()
    if exe is None or not makehuman.available():
        raise BuildError("Blender with the MakeHuman add-on is not set up (see ml/README.md)")
    out = garments_dir()
    job = {"out_dir": str(out), "full_view": full_view,
           "items": [{"id": i.id, "asset": i.asset, "body": i.body} for i in items]}
    env = {**os.environ, "BLENDER_USER_RESOURCES": str(makehuman.user_resources())}
    with tempfile.TemporaryDirectory(prefix="fv-garments-") as tmp:
        params = Path(tmp) / "job.json"
        params.write_text(json.dumps(job), encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(exe), "-b", "--python", str(SCRIPT), "--", str(params)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, env=env, cwd=tmp,
            )
        except subprocess.TimeoutExpired as e:
            raise BuildError(f"Blender took longer than {timeout:.0f}s") from e
    reports = [json.loads(ln[5:]) for ln in proc.stdout.splitlines() if ln.startswith("ITEM ")]
    if not reports:
        log.error("Garment build produced no results (exit %s):\n%s\n%s",
                  proc.returncode, proc.stdout[-3000:], proc.stderr[-2000:])
        raise BuildError(f"Blender exited with code {proc.returncode}")
    by_id = {i.id: i for i in items}
    for r in reports:
        it = by_id.get(r["id"])
        if not it or not r.get("ok"):
            log.error("Garment %s failed: %s", r.get("id"), r.get("error"))
            continue
        d = out / it.id
        png = d / "thumb.png"
        if png.exists():
            _to_webp(png, d / "thumb.webp")
        r.update(asset=it.asset, body=it.body, built_at=int(time.time()))
        (d / "info.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    try:
        build_outlines([r["id"] for r in reports if r.get("ok")])
    except Exception:  # noqa: BLE001  (the garments are built; matching falls back to their descriptions)
        log.exception("Garment outlines failed")
    return reports


def outline(garment_id: str):
    """The garment's front outline (mask.png, from build_outlines) as a boolean array, or None."""
    f = garments_dir() / garment_id / "mask.png"
    if not f.exists():
        return None
    key = (garment_id, f.stat().st_mtime_ns)
    if key not in _outlines:
        import numpy as np
        from PIL import Image

        with Image.open(f) as im:
            _outlines[key] = np.array(im.convert("RGBA"))[..., 3] > 127
    return _outlines[key]


_outlines: dict = {}


def build_outlines(ids: list[str] | None = None, timeout: float = 600) -> bool:
    """Render the front outline of built garments (ml/blender/garment_masks.py): all of `ids`, or
    those without one. Used to match a photo's cut-out to the garment of its cut. True if run."""
    exe = makehuman.blender_exe()
    if ids is None:
        ids = [i.id for i in load_catalogue() if is_built(i) and not (garments_dir() / i.id / "mask.png").exists()]
    if exe is None or not ids:
        return False
    try:
        proc = subprocess.run([str(exe), "-b", "--factory-startup", "-P", str(OUTLINE_SCRIPT), "--", str(garments_dir()), *ids],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        log.error("Garment outlines took longer than %.0fs", timeout)
        return False
    if proc.returncode != 0:
        log.error("Garment outlines failed (exit %s):\n%s", proc.returncode, proc.stderr[-2000:])
    return True


def _to_webp(png: Path, webp: Path) -> None:
    from PIL import Image

    with Image.open(png) as im:
        im.save(webp, "WEBP", quality=85, method=6)
    png.unlink()


def build_missing() -> list[dict]:
    items = [i for i in load_catalogue() if not is_built(i)]
    if not items:
        build_outlines()  # (built before garments had outlines)
        return []
    log.info("Rendering %d catalogue garments with Blender...", len(items))
    return build(items)


_bg_lock = threading.Lock()
state = {"building": False, "error": None}


def build_missing_in_background() -> bool:
    """Start rendering missing catalogue items in a thread. False if nothing to do / not possible."""
    if not makehuman.available() or not any(not is_built(i) for i in load_catalogue()):
        return False
    if not _bg_lock.acquire(blocking=False):
        return False

    def run():
        state.update(building=True, error=None)
        try:
            reports = build_missing()
            failed = [r["id"] for r in reports if not r.get("ok")]
            if failed:
                state["error"] = "Some garments failed to render: " + ", ".join(failed)
        except Exception as e:  # noqa: BLE001  (log it; the API keeps serving)
            log.exception("Garment build failed")
            state["error"] = str(e)
        finally:
            state["building"] = False
            _bg_lock.release()

    threading.Thread(target=run, name="garment-build", daemon=True).start()
    return True
