"""Deletes try-ons' temporary files once they expire: temp_ttl_hours (12) after the try-on is made.

Temporary: everything a try-on generates in its folder, data/tryons/<user>/<id>/ (the avatar
variants it built, look-*.glb / tryon*.glb, their pictures, half-written .part files), the photo's
cut-out (garment.webp) and print (print.png), and the analysis caches (data/cache/...).
Permanent: the user's account, their avatars and Avaturn files (data/avatars, never touched here),
the shared garment renders (data/garments, never touched), and looks the user saved.

A try-on that expires
- with no saved look: its folder and its database row are deleted;
- with saved looks: only what the saved looks don't need is deleted. A saved look keeps its recipe
  (the garments and colours, in the database) and the cut-out's print, so it can be rebuilt; its
  model and picture are kept for temp_ttl_hours after they were last built, then deleted too (the
  Looks page rebuilds them, see tryon.redress_saved). The row stays, marked expired.

The sweep runs in the background every cleanup_every_min minutes, whether anyone is signed in or
not, and once at startup. A file that can't be deleted (open in another program on Windows) is
left for the next sweep; a try-on being recognised or built is skipped until it's done. Only
paths inside data/tryons/<user>/<id> of a row of that user are deleted (or, for a folder with no
row at all, digits-only folders under data/tryons older than the TTL).
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlmodel import Session, select

from ..config import get_settings
from ..db import get_engine
from ..models import SavedLook, TryOn

log = logging.getLogger(__name__)

KEEP_FOR_SAVED = ("garment.webp", "print.png")  # what rebuilds a saved look (the print is dyed onto it)
CACHES = ("garment-attributes", "accessories")


@dataclass
class Report:
    deleted_tryons: list[int] = field(default_factory=list)
    trimmed_tryons: list[int] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)


def utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)  # (SQLite drops the zone: stored as UTC)


def expiry(t: TryOn) -> datetime:
    ttl = timedelta(hours=get_settings().temp_ttl_hours)
    return utc(t.expires_at) if t.expires_at else utc(t.created_at) + ttl


def _root() -> Path:
    return (get_settings().data_path / "tryons").resolve()


def _folder(t: TryOn) -> Path | None:
    """The try-on's folder, if it is where it should be (inside data/tryons/<its user>/<its id>)."""
    from . import tryon_dir

    f = tryon_dir(t.user_id, t.id).resolve()  # type: ignore[arg-type]
    root = _root()
    if f.parent.parent != root or f.parent.name != str(t.user_id) or f.name != str(t.id):
        return None
    return f


def _unlink(p: Path, r: Report) -> bool:
    try:
        p.unlink(missing_ok=True)
        r.deleted_files.append(str(p))
        return True
    except OSError as e:  # (in use: next sweep)
        r.failed.append(f"{p}: {e}")
        return False


def _busy(t: TryOn) -> bool:
    from . import preparing

    return t.status == "processing" or preparing(t.id)  # type: ignore[arg-type]


def sweep(now: datetime | None = None) -> Report:
    """Delete what has expired by `now` (default: the current time). Safe to run at any time."""
    from . import saved_file

    now = utc(now or datetime.now(timezone.utc))
    ttl = timedelta(hours=get_settings().temp_ttl_hours)
    r = Report()
    with Session(get_engine()) as session:
        for t in session.exec(select(TryOn)).all():
            if expiry(t) > now:
                continue
            if _busy(t):
                r.skipped.append(t.id)  # type: ignore[arg-type]
                continue
            folder = _folder(t)
            saved = session.exec(select(SavedLook).where(SavedLook.tryon_id == t.id,
                                                         SavedLook.user_id == t.user_id)).all()
            if not saved:
                if folder is not None and folder.exists():
                    try:
                        shutil.rmtree(folder)
                    except OSError as e:
                        r.failed.append(f"{folder}: {e}")
                        continue  # (keep the row, so the next sweep finds the folder again)
                session.delete(t)
                session.commit()
                r.deleted_tryons.append(t.id)  # type: ignore[arg-type]
                continue
            # Saved looks: keep the recipe's files; their models and pictures until they are old.
            keep = set(KEEP_FOR_SAVED)
            for s in saved:
                for ext in (".glb", ".png"):
                    keep.add(saved_file(s, ext))
            trimmed = False
            if folder is not None and folder.is_dir():
                for p in folder.iterdir():
                    if not p.is_file():
                        continue
                    if p.name in KEEP_FOR_SAVED:
                        continue
                    old = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc) + ttl <= now
                    if p.name in keep and not old:
                        continue
                    trimmed |= _unlink(p, r)
            d = dict(t.details or {})
            if not d.get("expired") or trimmed:
                d["expired"] = True
                t.details = d
                if t.glb_path and not Path(t.glb_path).exists():
                    t.glb_path = None
                session.add(t)
                session.commit()
                r.trimmed_tryons.append(t.id)  # type: ignore[arg-type]
        known = {(str(t.user_id), str(t.id)) for t in session.exec(select(TryOn)).all()}
    # Folders with no try-on (left by a crash), and old cached analyses.
    root = _root()
    if root.is_dir():
        for user in root.iterdir():
            if not (user.is_dir() and user.name.isdigit()):
                continue
            for f in user.iterdir():
                if not (f.is_dir() and f.name.isdigit()) or (user.name, f.name) in known:
                    continue
                if datetime.fromtimestamp(f.stat().st_mtime, timezone.utc) + ttl > now:
                    continue  # (a try-on being made, not yet committed)
                try:
                    shutil.rmtree(f)
                    r.deleted_files.append(str(f))
                except OSError as e:
                    r.failed.append(f"{f}: {e}")
    for name in CACHES:
        d = get_settings().data_path / "cache" / name
        if d.is_dir():
            for p in d.glob("*.json"):
                if datetime.fromtimestamp(p.stat().st_mtime, timezone.utc) + ttl <= now:
                    _unlink(p, r)
    if r.deleted_tryons or r.trimmed_tryons or r.failed:
        log.info("cleanup: deleted try-ons %s, trimmed %s, %d files, %d failed (retried next sweep)",
                 r.deleted_tryons, r.trimmed_tryons, len(r.deleted_files), len(r.failed))
    return r


def date_old_rows(now: datetime | None = None) -> int:
    """Give try-ons made before expiry existed (no expires_at) temp_ttl_hours from now, rather than
    deleting them all at the first sweep; returns how many."""
    now = utc(now or datetime.now(timezone.utc))
    ttl = timedelta(hours=get_settings().temp_ttl_hours)
    with Session(get_engine()) as session:
        rows = session.exec(select(TryOn).where(TryOn.expires_at == None)).all()  # noqa: E711
        for t in rows:
            t.expires_at = max(utc(t.created_at) + ttl, now + ttl)
            session.add(t)
        session.commit()
    if rows:
        log.info("cleanup: %d older try-ons expire in %s hours", len(rows), get_settings().temp_ttl_hours)
    return len(rows)


_stop = threading.Event()
_thread: threading.Thread | None = None


def start() -> None:
    """Sweep now and every cleanup_every_min minutes, in a background thread."""
    global _thread
    if get_settings().cleanup_every_min <= 0 or (_thread is not None and _thread.is_alive()):
        return  # (0: switched off)
    _stop.clear()
    date_old_rows()

    def loop() -> None:
        while not _stop.is_set():
            try:
                sweep()
            except Exception:  # noqa: BLE001 (never stop sweeping)
                log.exception("cleanup sweep failed; retrying next time")
            _stop.wait(max(10.0, get_settings().cleanup_every_min * 60))

    _thread = threading.Thread(target=loop, name="tryon-cleanup", daemon=True)
    _thread.start()


def stop() -> None:
    _stop.set()
