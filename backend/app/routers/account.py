"""Your data: what FitVerse keeps about the user, a copy of it to download, and deleting it all."""

import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from .. import tryon
from ..avatar.build import avatar_dir, captures_dir
from ..config import get_settings
from ..db import get_session
from ..models import Avatar, Consent, SavedLook, TryOn, User
from ..security import clear_session_cookie, current_user

router = APIRouter(prefix="/api/account", tags=["account"])

CONFIRM = "DELETE"  # typed by the user to delete their account


class ConsentOut(BaseModel):
    kind: str
    granted: bool
    created_at: datetime


class AccountOut(BaseModel):
    email: str
    name: str | None
    created_at: datetime
    avatars: int
    tryons: int
    saved_looks: int
    stored_mb: float  # files kept for the user (avatars, outfit exports, try-on models and photos)
    consents: list[ConsentOut]


def _folders(user: User, avatars: list[Avatar]) -> list[Path]:
    d = get_settings().data_path
    return [d / "avatars" / str(user.id), d / "tryons" / str(user.id), *(captures_dir(a.id) for a in avatars)]  # type: ignore[arg-type]


def _size(folders: list[Path]) -> int:
    return sum(f.stat().st_size for p in folders if p.is_dir() for f in p.rglob("*") if f.is_file())


def _rows(session: Session, model, user: User) -> list:
    return list(session.exec(select(model).where(model.user_id == user.id)).all())


@router.get("", response_model=AccountOut)
def account(user: User = Depends(current_user), session: Session = Depends(get_session)):
    """What is kept about the user, and what they agreed to."""
    avatars = _rows(session, Avatar, user)
    return AccountOut(
        email=user.email, name=user.name, created_at=user.created_at, avatars=len(avatars),
        tryons=len(_rows(session, TryOn, user)), saved_looks=len(_rows(session, SavedLook, user)),
        stored_mb=round(_size(_folders(user, avatars)) / 1e6, 1),
        consents=[ConsentOut(kind=c.kind, granted=c.granted, created_at=c.created_at)
                  for c in sorted(_rows(session, Consent, user), key=lambda c: c.created_at)],
    )


def _plain(row) -> dict:
    return json.loads(row.model_dump_json(exclude={"password_hash"}))


@router.get("/export")
def export(background: BackgroundTasks, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """A zip of the user's data: their account, consents, avatars, try-ons and saved looks (as
    JSON), their avatar files and Avaturn exports, each try-on's garment photo and the model it
    shows, and their saved looks' models and pictures. (Not every look the stylist built: those are
    made again from the rest.)"""
    avatars = _rows(session, Avatar, user)
    tryons, saved = _rows(session, TryOn, user), _rows(session, SavedLook, user)
    data = {
        "account": _plain(user), "consents": [_plain(c) for c in _rows(session, Consent, user)],
        "avatars": [_plain(a) for a in avatars], "tryons": [_plain(t) for t in tryons],
        "saved_looks": [_plain(s) for s in saved], "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    root = get_settings().data_path
    fd, name = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("fitverse-data.json", json.dumps(data, indent=2, default=str))
        mine = root / "avatars" / str(user.id)
        if mine.is_dir():
            for f in mine.rglob("*"):
                if f.is_file():
                    z.write(f, Path("avatars") / f.relative_to(mine))
        for t in tryons:
            folder = tryon.tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
            keep = {"garment.webp"} | ({Path(t.glb_path).name} if t.glb_path else set())
            keep |= {tryon.saved_file(s, e) for s in saved if s.tryon_id == t.id for e in (".glb", ".png")}
            for n in sorted(keep):
                if (folder / n).is_file():
                    z.write(folder / n, Path("tryons") / str(t.id) / n)
    background.add_task(os.remove, name)
    return FileResponse(name, media_type="application/zip", filename="fitverse-data.zip")


class DeleteIn(BaseModel):
    confirm: str


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(body: DeleteIn, response: Response, user: User = Depends(current_user),
                   session: Session = Depends(get_session)):
    """Delete the account and everything kept for it: avatars and their files (photos, Avaturn
    exports), try-ons and their models, saved looks and consents. It can't be undone."""
    if body.confirm != CONFIRM:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f'Type "{CONFIRM}" to confirm')
    avatars = _rows(session, Avatar, user)
    if any(a.status == "processing" for a in avatars) or any(t.status == "processing" for t in _rows(session, TryOn, user)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Something is still being built: try again in a minute")
    for p in _folders(user, avatars):
        shutil.rmtree(p, ignore_errors=True)
    for a in avatars:  # (the database removes the rest with the account)
        shutil.rmtree(avatar_dir(user.id, a.id), ignore_errors=True)  # type: ignore[arg-type]
    session.delete(user)
    session.commit()
    clear_session_cookie(response)
