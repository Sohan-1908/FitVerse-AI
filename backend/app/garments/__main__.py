"""Render catalogue garments: python -m app.garments [--all] [--full-view] [id ...]  (run from backend/)

With no ids it renders the items that have no up-to-date render; --all re-renders everything.
--full-view also writes full.png (whole body, front) next to each item, for checking the fit.
"""

import argparse
import logging
import sys

from . import build, is_built, load_catalogue


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m app.garments")
    ap.add_argument("ids", nargs="*", help="only these garment ids")
    ap.add_argument("--all", action="store_true", help="re-render even if up to date")
    ap.add_argument("--full-view", action="store_true", help="also save a whole-body check image")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    items = load_catalogue()
    unknown = set(a.ids) - {i.id for i in items}
    if unknown:
        print("Unknown garment ids:", ", ".join(sorted(unknown)), file=sys.stderr)
        return 2
    todo = [i for i in items if (not a.ids or i.id in a.ids) and (a.all or a.ids or not is_built(i))]
    if not todo:
        print("All", len(items), "garments are already rendered.")
        return 0
    print(f"Rendering {len(todo)} garment(s) on the base body...", flush=True)
    reports = build(todo, full_view=a.full_view)
    for r in reports:
        print(("ok  " if r.get("ok") else "FAIL"), r["id"], r.get("error") or f"{r.get('glb_kb')} KB, {r.get('seconds')} s")
    return 0 if reports and all(r.get("ok") for r in reports) and len(reports) == len(todo) else 1


sys.exit(main())
