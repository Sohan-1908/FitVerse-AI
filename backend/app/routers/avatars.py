import shutil
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from ..avatar import avaturn, build
from ..config import get_settings
from ..db import get_session
from ..models import Avatar, Consent, User
from ..security import current_user


def stamp(row) -> str:
    """What a file's URL carries so the browser's copy is never another's: the row's version, and
    when it was made (SQLite gives a deleted newest try-on's number to the next one: the new one's
    model.glb?v=2 was the deleted one's, kept a day by the browser, so a new T-shirt showed the
    deleted track pants)."""
    return f"{row.version}.{int(row.created_at.timestamp())}"


router = APIRouter(prefix="/api/avatars", tags=["avatars"])

MAX_BYTES = 12 * 1024 * 1024
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"RIFF")  # jpeg, png, webp


class AvatarOut(BaseModel):
    id: int
    status: str
    is_active: bool
    height_cm: float | None
    body_type: str | None
    skin_tone: str | None
    error: str | None
    measurements_cm: dict | None
    warnings: list[str]
    model_url: str | None
    created_at: datetime
    source: str  # "avaturn": uploaded from avaturn.me; "capture": built here from photos
    outfit_colours: dict[str, str] = {}  # what the avatar wears as it is: {"top": "#8b8b8c", ...}

    @classmethod
    def of(cls, a: Avatar) -> "AvatarOut":
        p = a.shape_params or {}
        return cls(
            id=a.id,  # type: ignore[arg-type]
            status=a.status,
            is_active=a.is_active,
            height_cm=a.height_cm,
            body_type=a.body_type,
            skin_tone=a.skin_tone,
            error=a.error,
            measurements_cm=p.get("measurements_cm"),
            warnings=p.get("warnings", []),
            model_url=f"/api/avatars/{a.id}/model.glb?v={stamp(a)}" if a.glb_path else None,
            created_at=a.created_at,
            source="avaturn" if a.pipeline == "avaturn" else "capture",
            outfit_colours=p.get("outfit_colours") or {},
        )


def _own(session: Session, user: User, avatar_id: int) -> Avatar:
    a = session.get(Avatar, avatar_id)
    if not a or a.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Avatar not found")
    return a


async def _read_image(f: UploadFile | None, label: str, required: bool) -> bytes | None:
    if f is None or not f.filename:
        if required:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"The {label} photo is missing.")
        return None
    data = await f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"The {label} photo is larger than 12 MB.")
    if not data.startswith(IMAGE_MAGIC):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"The {label} photo must be a JPEG, PNG or WebP image.")
    return data


@router.post("", response_model=AvatarOut, status_code=status.HTTP_202_ACCEPTED)
async def create_avatar(
    background: BackgroundTasks,
    height_cm: float = Form(..., ge=100, le=230),
    consent: bool = Form(...),
    body_type: Literal["male", "female"] = Form("male"),
    face: UploadFile = File(...),
    front: UploadFile = File(...),
    side: UploadFile | None = File(None),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    if not consent:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Consent is required to process your photos.")
    busy = session.exec(select(Avatar).where(Avatar.user_id == user.id, Avatar.status == "processing")).first()
    if busy:
        raise HTTPException(status.HTTP_409_CONFLICT, "An avatar is already being built. Please wait for it to finish.")

    photos = {
        "face": await _read_image(face, "face", True),
        "front": await _read_image(front, "front", True),
        "side": await _read_image(side, "side", False),
    }
    session.add(Consent(user_id=user.id, kind="avatar_capture"))  # type: ignore[arg-type]
    av = Avatar(user_id=user.id, height_cm=height_cm, body_type=body_type, status="processing")  # type: ignore[arg-type]
    session.add(av)
    session.commit()
    session.refresh(av)

    d = build.captures_dir(av.id)  # type: ignore[arg-type]
    d.mkdir(parents=True, exist_ok=True)
    for name, data in photos.items():
        if data:
            (d / f"{name}.jpg").write_bytes(data)  # detect.load_rgb sniffs the real format
    background.add_task(build.run, av.id)
    return AvatarOut.of(av)


@router.post("/import", response_model=AvatarOut, status_code=status.HTTP_202_ACCEPTED)
async def import_avatar(
    background: BackgroundTasks,
    model: UploadFile = File(...),
    body: UploadFile | None = File(None),
    consent: bool = Form(...),
    body_type: Literal["male", "female"] = Form("male"),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    """An avatar made on avaturn.me and exported as GLB. The file is kept on this server and the
    FitVerse avatar is built from it in the background (see app/avatar/avaturn.py); then it waits
    for the user's approval in "review". body: optionally, the same avatar exported without clothes
    (garments are then fitted to the user's own body); the two files may come in either order."""
    if not consent:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Consent is required to store your avatar.")
    data = await model.read(avaturn.MAX_BYTES + 1)
    body_data = await body.read(avaturn.MAX_BYTES + 1) if body is not None else None
    try:
        info = avaturn.inspect(data)
        if body_data is not None:
            data, info, body_data = avaturn.pair(data, info, body_data)
    except avaturn.AvaturnError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from None
    session.add(Consent(user_id=user.id, kind="avatar_import"))  # type: ignore[arg-type]
    busy = session.exec(select(Avatar).where(Avatar.user_id == user.id, Avatar.status == "processing")).first()
    if busy:
        raise HTTPException(status.HTTP_409_CONFLICT, "An avatar is already being built. Please wait for it to finish.")
    av = Avatar(user_id=user.id, pipeline="avaturn", status="processing", body_type=body_type,  # type: ignore[arg-type]
                height_cm=round(info["height_m"] * 100, 1), shape_params={"avaturn": info})
    session.add(av)
    session.commit()
    session.refresh(av)
    folder = build.avatar_dir(user.id, av.id)  # type: ignore[arg-type]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "avaturn.glb").write_bytes(data)
    if body_data is not None:
        (folder / avaturn.BODY_FILE).write_bytes(body_data)
    background.add_task(avaturn.build_avatar, av.id)  # type: ignore[arg-type]
    return AvatarOut.of(av)


class OutfitOut(BaseModel):
    name: str
    pieces: list[str]  # what of it can be tried on, e.g. ["White button-up shirt", "White trainers"]
    known: bool  # an outfit FitVerse knows (its pieces are described); others are kept unused


class OutfitsOut(BaseModel):
    added: list[OutfitOut]
    outfits: list[str]  # every outfit the avatar now has


@router.post("/{avatar_id}/outfits", response_model=OutfitsOut)
async def add_outfits(avatar_id: int, files: list[UploadFile] = File(...), user: User = Depends(current_user),
                      session: Session = Depends(get_session)):
    """The user's avatar exported from Avaturn in other outfits (one GLB each): their pieces become
    garments to try on, worn as Avaturn made them on this body (see app/garments/wardrobe.py). Needs
    an avatar imported from Avaturn with its file without clothes."""
    from ..garments import wardrobe

    av = _own(session, user, avatar_id)
    if av.pipeline != "avaturn" or not (av.shape_params or {}).get("avaturn_body_glb"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Outfits need an avatar imported from Avaturn "
                            "with both files (also the one without clothes).")
    folder = build.avatar_dir(user.id, av.id)  # type: ignore[arg-type]
    added = []
    for f in files:
        data = await f.read(avaturn.MAX_BYTES + 1)
        try:
            added.append(OutfitOut(**wardrobe.add(av, folder, data)))
        except avaturn.AvaturnError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"{f.filename}: {e}") from None
    av.version += 1
    session.add(av)
    session.commit()
    return OutfitsOut(added=added, outfits=[o["name"] for o in wardrobe.outfits(av)])


@router.get("", response_model=list[AvatarOut])
def list_avatars(user: User = Depends(current_user), session: Session = Depends(get_session)):
    rows = session.exec(select(Avatar).where(Avatar.user_id == user.id).order_by(Avatar.created_at.desc())).all()  # type: ignore[attr-defined]
    return [AvatarOut.of(a) for a in rows]


@router.get("/active", response_model=AvatarOut)
def active_avatar(user: User = Depends(current_user), session: Session = Depends(get_session)):
    a = session.exec(select(Avatar).where(Avatar.user_id == user.id, Avatar.is_active == True)).first()  # noqa: E712
    if not a:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No saved avatar yet")
    return AvatarOut.of(a)


@router.get("/{avatar_id}", response_model=AvatarOut)
def get_avatar(avatar_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    return AvatarOut.of(_own(session, user, avatar_id))


@router.get("/{avatar_id}/model.glb")
def avatar_model(avatar_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    a = _own(session, user, avatar_id)
    if not a.glb_path:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Avatar model not ready")
    path = (get_settings().data_path / a.glb_path).resolve()
    if not path.is_relative_to(get_settings().data_path) or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Avatar model missing")
    return FileResponse(path, media_type="model/gltf-binary", headers={"Cache-Control": "private, max-age=86400"})


@router.post("/{avatar_id}/approve", response_model=AvatarOut)
def approve_avatar(avatar_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    a = _own(session, user, avatar_id)
    if a.status not in ("review", "approved"):
        raise HTTPException(status.HTTP_409_CONFLICT, "This avatar is not ready to approve")
    for other in session.exec(select(Avatar).where(Avatar.user_id == user.id, Avatar.is_active == True)).all():  # noqa: E712
        other.is_active = False
        session.add(other)
    a.status, a.is_active, a.approved_at = "approved", True, datetime.now(UTC)
    session.add(a)
    session.commit()
    session.refresh(a)
    return AvatarOut.of(a)


@router.delete("/{avatar_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_avatar(avatar_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    a = _own(session, user, avatar_id)
    if a.status == "processing":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for processing to finish before deleting")
    shutil.rmtree(build.avatar_dir(user.id, a.id), ignore_errors=True)  # type: ignore[arg-type]
    session.delete(a)
    session.commit()
