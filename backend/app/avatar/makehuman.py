"""Realistic avatar body from MakeHuman, built by headless Blender (ml/blender/make_avatar.py).

The API process never imports Blender: it writes a small JSON job, runs Blender as a subprocess
and reads back one "RESULT {...}" line. If Blender or the MakeHuman add-on is missing, the build
falls back to the simple procedural body (mesh.py).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

from ..config import REPO_DIR, get_settings

log = logging.getLogger(__name__)

SCRIPT = REPO_DIR / "ml" / "blender" / "make_avatar.py"
WINDOWS_BLENDER = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
EYE_COLOURS = {"blue", "bluegreen", "brown", "brownlight", "deepblue", "green", "grey", "ice", "lightblue"}


class MakeHumanError(RuntimeError):
    pass


# Blender builds are CPU-heavy (~1 GB RAM each): run them one at a time.
_one_at_a_time = threading.Lock()


@lru_cache
def blender_exe() -> Path | None:
    """The configured Blender, else one on PATH, else the newest standard Windows install."""
    s = get_settings().blender_exe
    if s:
        return Path(s) if Path(s).exists() else None
    found = shutil.which("blender")
    if found:
        return Path(found)
    if WINDOWS_BLENDER.exists():
        exes = sorted(WINDOWS_BLENDER.glob("Blender */blender.exe"), key=lambda p: p.parent.name)
        if exes:
            return exes[-1]
    return None


def user_resources() -> Path:
    return get_settings().makehuman_path


def available() -> bool:
    """Blender is installed and the project-local profile has the MPFB add-on and its assets."""
    ext = user_resources() / "extensions"
    return (
        get_settings().avatar_engine != "basic"
        and blender_exe() is not None
        and SCRIPT.exists()
        and (ext / "user_default" / "mpfb").is_dir()
        and (ext / ".user" / "user_default" / "mpfb" / "data" / "skins").is_dir()
    )


def build(out_glb: Path, *, gender: str, height_cm: float, girths_cm: dict[str, float],
          skin_hex: str | None, hair_hex: str | None, eye_colour: str | None = None,
          garments: list[dict] | None = None, fit: dict | None = None, thumb: Path | None = None,
          avaturn_glb: Path | None = None, avaturn_body_glb: Path | None = None,
          avaturn_pieces: list[dict] | None = None, tucked: bool | None = None,
          avaturn_belt_glb: Path | None = None, accessories: list[dict] | None = None,
          timeout: float = 240) -> dict:
    """Write the avatar GLB to out_glb. Returns the fit report from Blender.

    garments: what to wear instead of the default outfit, e.g. [{"slot": "top", "asset": ...,
    "colour_hex": "#2b3a63"}] (try-on). fit: a fit solved before ("weight_macro", "height_macro",
    "targets"), so a try-on rebuilds the same body without measuring again. thumb: also render a
    full-body picture (PNG, transparent background) there. avaturn_glb: the user's avatar exported
    from Avaturn: the model is that avatar, its clothes swapped for `garments` (see
    ml/blender/avaturn_avatar.py); it stands with a little idle motion if the file has Avaturn's
    idle clip. avaturn_body_glb: the same avatar exported without clothes, if given: garments are
    then fitted to the user's own body. avaturn_pieces: instead of garments, pieces of the user's
    other Avaturn outfits ({"slot", "glb": that export, "colour_hex", "flatten"}), worn as Avaturn
    made them over the bare body. tucked: the top tucked into the bottom (True) or worn over it
    (False); None: as the garments come. avaturn_belt_glb: an export of the user's whose outfit has a
    belt: a top tucked into pieces' trousers without one wears it."""
    exe = blender_exe()
    if exe is None:
        raise MakeHumanError("Blender not found")
    job = {
        "out": str(out_glb),
        "gender": "female" if gender == "female" else "male",
        "height_cm": float(height_cm),
        "girths_cm": {k: float(v) for k, v in girths_cm.items() if v},
        "skin_hex": skin_hex,
        "hair_hex": hair_hex,
        "eye_colour": eye_colour if eye_colour in EYE_COLOURS else "brown",
    }
    if garments:
        job["garments"] = garments
    if fit:
        job["fit"] = fit
    if thumb:
        job["thumb"] = str(thumb)
    if avaturn_glb:
        job["avaturn_glb"] = str(avaturn_glb)
    if avaturn_body_glb:
        job["avaturn_body_glb"] = str(avaturn_body_glb)
    if avaturn_pieces:
        job["avaturn_pieces"] = avaturn_pieces
    if tucked is not None:
        job["tucked"] = bool(tucked)
    if avaturn_belt_glb:
        job["avaturn_belt_glb"] = str(avaturn_belt_glb)
    if accessories:  # (Avaturn avatars: modelled and fitted by ml/blender/accessories_3d.py)
        job["accessories"] = accessories
    env = {**os.environ, "BLENDER_USER_RESOURCES": str(user_resources())}
    with _one_at_a_time, tempfile.TemporaryDirectory(prefix="fv-mh-") as tmp:
        params = Path(tmp) / "job.json"
        params.write_text(json.dumps(job), encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(exe), "-b", "--python", str(SCRIPT), "--", str(params)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, env=env, cwd=tmp,
            )
        except subprocess.TimeoutExpired as e:
            raise MakeHumanError(f"Blender took longer than {timeout:.0f}s") from e
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    if not lines:
        log.error("Blender produced no result (exit %s):\n%s\n%s", proc.returncode, proc.stdout[-3000:], proc.stderr[-2000:])
        raise MakeHumanError(f"Blender exited with code {proc.returncode}")
    result = json.loads(lines[-1][len("RESULT "):])
    if not result.get("ok"):
        log.error("MakeHuman build failed: %s\n%s", result.get("error"), proc.stdout[-3000:])
        raise MakeHumanError(result.get("error") or "unknown error")
    if not out_glb.exists():
        raise MakeHumanError("Blender reported success but wrote no file")
    return result
