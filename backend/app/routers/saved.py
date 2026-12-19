"""Compare & save: outfits the user keeps from their try-ons, to see again on a later visit and
compare side by side."""

from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import Session, col, select

from .. import tryon
from ..tryon import stylist
from ..config import get_settings
from ..db import get_session
from ..models import Avatar, SavedLook, TryOn, User
from ..security import current_user
from .avatars import stamp
from .tryons import LookPiece, TryOnOut, _own, worn_name

router = APIRouter(prefix="/api/saved", tags=["saved looks"])

MAX_SAVED = 60  # a user's saved looks (each is a 2-3 MB model kept on disk)


class SavedOut(BaseModel):
    id: int
    tryon_id: int
    title: str  # Sporty | Casual | Smart-casual | Smart | Basics
    garment_name: str
    pieces: list[LookPiece]  # what goes with the garment
    extras: list[str]  # accessories to finish it with
    tucked: bool
    rolled: bool
    created_at: datetime
    available: bool  # its model and picture are there to show
    building: bool  # being dressed again (its files had gone)
    picture_url: str | None
    model_url: str | None
    photo_url: str | None  # the photographed garment

    @classmethod
    def of(cls, s: SavedLook, t: TryOn) -> "SavedOut":
        folder = tryon.tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
        glb, png = folder / tryon.saved_file(s), folder / tryon.saved_file(s, ".png")
        ok = glb.exists() and png.exists()
        base = f"/api/saved/{s.id}"
        v = int(glb.stat().st_mtime) if ok else 0
        return cls(
            id=s.id, tryon_id=s.tryon_id, title=s.title, garment_name=s.garment_name,  # type: ignore[arg-type]
            pieces=[LookPiece(**p) for p in s.pieces], extras=list(s.extras), tucked=s.tucked, rolled=s.rolled,
            created_at=s.created_at, available=ok, building=tryon.redressing(s.id),  # type: ignore[arg-type]
            picture_url=f"{base}/picture.png?v={v}" if ok else None,
            model_url=f"{base}/model.glb?v={v}" if ok else None,
            photo_url=f"/api/tryons/{t.id}/garment.webp?v={stamp(t)}" if (folder / "garment.webp").exists() else None,
        )


class SaveIn(BaseModel):
    tryon_id: int


def _mine(session: Session, user: User, saved_id: int) -> tuple[SavedLook, TryOn]:
    s = session.get(SavedLook, saved_id)
    t = session.get(TryOn, s.tryon_id) if s else None
    if not s or not t or s.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Saved look not found")
    return s, t


@router.post("", response_model=SavedOut, status_code=status.HTTP_201_CREATED)
def save(body: SaveIn, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Save what the try-on's avatar is wearing now (the garment in a stylist look or with plain
    basics, the top tucked or not, sleeves rolled or not). Saving it again returns the same one."""
    t = _own(session, user, body.tryon_id)
    return SavedOut.of(_save_worn(session, user, t), t)


class KeepOut(BaseModel):
    saved: SavedOut
    deleted: list[str]  # the other looks' models and pictures, deleted
    failed: list[str]  # files that couldn't be deleted now (the cleanup sweep retries them)


@router.post("/keep", response_model=KeepOut)
def keep(body: SaveIn, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """The user likes what the avatar wears now best: save it (as POST /api/saved), and delete the
    try-on's other generated looks (their models and pictures). Kept: this look, any other look the
    user saved, the photo's cut-out and print. The user's avatar and its Avaturn files are elsewhere
    (data/avatars) and never touched. The front end asks the user to confirm first."""
    t = _own(session, user, body.tryon_id)
    if tryon.preparing(t.id):  # type: ignore[arg-type]
        raise HTTPException(status.HTTP_409_CONFLICT, "Still dressing the other looks: try again in a moment")
    s = _save_worn(session, user, t)
    d = dict(t.details or {})
    d["kept"] = s.id
    t.details = d
    session.add(t)
    session.commit()
    names = {tryon.saved_file(x, ext) for x in session.exec(select(SavedLook).where(SavedLook.tryon_id == t.id)).all()
             for ext in (".glb", ".png")}
    if t.glb_path:
        names |= {Path(t.glb_path).name, Path(t.glb_path).with_suffix(".png").name}
    deleted, failed = tryon.discard_variants(t, names)
    return KeepOut(saved=SavedOut.of(s, t), deleted=deleted, failed=failed)


def _save_worn(session: Session, user: User, t: TryOn) -> SavedLook:
    if t.status != "ready" or not t.glb_path or not t.garment_id:
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait until the try-on is ready")
    av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
    looks = tryon.looks_for(t, av)
    n = tryon.wearing(t, looks)
    if n is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This look has changed since: pick it again to save it")
    look = looks[n - 1] if n else None
    tuck, roll = tryon.worn(t)
    key = look.key if look else None
    same = session.exec(select(SavedLook).where(
        SavedLook.user_id == user.id, SavedLook.tryon_id == t.id, SavedLook.look_key == key,
        SavedLook.tucked == tuck, SavedLook.rolled == roll)).first()
    if same:
        return same
    if len(session.exec(select(SavedLook.id).where(SavedLook.user_id == user.id)).all()) >= MAX_SAVED:
        raise HTTPException(status.HTTP_409_CONFLICT, f"You can keep up to {MAX_SAVED} looks: delete one first")
    main = tryon.item(t.garment_id)
    s = SavedLook(
        user_id=user.id, tryon_id=t.id, look_key=key, tucked=tuck, rolled=roll,  # type: ignore[arg-type]
        title=look.title if look else "Basics",
        garment_name=worn_name(main, bool(t.colour_hex), t.pattern) if main else (t.label or "Garment"),
        pieces=[{"slot": p.slot, "name": worn_name(p.item, True, "plain"), "colour_name": p.colour.name,
                 "colour_hex": p.colour.hex, "reason": r} for p, r in zip(look.pieces, stylist.piece_reasons(look))]
        if look else [],
        extras=list(look.extras) if look else [],
        garments=tryon.worn_outfit(t, av, look) if av else [],
    )
    session.add(s)
    session.commit()
    session.refresh(s)
    return s


@router.get("", response_model=list[SavedOut])
def list_saved(user: User = Depends(current_user), session: Session = Depends(get_session)):
    """The user's saved looks, newest first."""
    rows = session.exec(select(SavedLook, TryOn).join(TryOn, col(TryOn.id) == SavedLook.tryon_id)
                        .where(SavedLook.user_id == user.id).order_by(col(SavedLook.created_at).desc())).all()
    return [SavedOut.of(s, t) for s, t in rows]


def _file(t: TryOn, name: str, media_type: str) -> FileResponse:
    path = tryon.tryon_dir(t.user_id, t.id) / name  # type: ignore[arg-type]
    if not path.resolve().is_relative_to(get_settings().data_path) or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not available")
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=86400"})


@router.get("/{saved_id}/model.glb")
def saved_model(saved_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    s, t = _mine(session, user, saved_id)
    return _file(t, tryon.saved_file(s), "model/gltf-binary")


@router.get("/{saved_id}/picture.png")
def saved_picture(saved_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    s, t = _mine(session, user, saved_id)
    return _file(t, tryon.saved_file(s, ".png"), "image/png")


@router.post("/{saved_id}/redress", response_model=SavedOut, status_code=status.HTTP_202_ACCEPTED)
def redress(saved_id: int, background: BackgroundTasks, user: User = Depends(current_user),
            session: Session = Depends(get_session)):
    """Dress the avatar in a saved look again when its model has gone (in the background)."""
    s, t = _mine(session, user, saved_id)
    out = SavedOut.of(s, t)
    if not out.available and not out.building:
        if not s.garments:
            raise HTTPException(status.HTTP_409_CONFLICT, "This look can't be made again")
        background.add_task(tryon.redress_saved, s.id)  # type: ignore[arg-type]
        out.building = True
    return out


@router.post("/{saved_id}/wear", response_model=TryOnOut)
def wear(saved_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Show a saved look on its try-on again (its page then opens wearing it)."""
    s, t = _mine(session, user, saved_id)
    if t.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait until the try-on is ready")
    folder = tryon.tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
    glb = folder / tryon.saved_file(s)
    if not glb.exists():
        raise HTTPException(status.HTTP_409_CONFLICT, "Dress it again first")
    t.details = {**(t.details or {}), "tucked": s.tucked, "rolled": s.rolled}
    looks = tryon.looks_for(t, session.get(Avatar, t.avatar_id) if t.avatar_id else None)
    n = next((lk.n for lk in looks if lk.key == s.look_key), None) if s.look_key else None
    t.look = n  # (None for basics, or a look the stylist no longer offers: shown all the same)
    t.glb_path = str(glb.relative_to(get_settings().data_path))
    t.version += 1
    session.add(t)
    session.commit()
    session.refresh(t)
    return TryOnOut.of(t)


@router.delete("/{saved_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_saved(saved_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Forget a saved look (its model stays with its try-on, which may still show it)."""
    s, _ = _mine(session, user, saved_id)
    session.delete(s)
    session.commit()

