"""Build one look of a try-on into a scratch file, to check a change to the avatar build without
touching the try-on's own models.

    backend/.venv/Scripts/python scripts/qa/build_look.py <tryon id> <look: 0 for basics, 1-5> <out.glb>

Writes out.glb and its picture out.png.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import app.main  # noqa: E402,F401  (settings, models)
from sqlmodel import Session  # noqa: E402

from app import tryon  # noqa: E402
from app.db import get_engine  # noqa: E402
from app.models import Avatar, TryOn  # noqa: E402


def main():
    tid, n, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]).resolve()
    with Session(get_engine()) as s:
        t = s.get(TryOn, tid)
        av = s.get(Avatar, t.avatar_id)
        looks = tryon.looks_for(t, av)
        look = looks[n - 1] if n else None
        tuck, _ = tryon.worn(t)
        garments = tryon.worn_outfit(t, av, look)
        print("garments:", [(g["slot"], g.get("asset"), g.get("colour_hex")) for g in garments])
        tryon._dress(av, out, garments, tuck, tryon.worn_accessories(t, av, look))
    print("built", out)


if __name__ == "__main__":
    main()
