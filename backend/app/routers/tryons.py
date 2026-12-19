from datetime import datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from .. import tryon
from ..config import get_settings
from ..ai import accessories as ai_accessories
from ..garments import accessories as catalogue
from ..db import get_engine, get_session
from ..models import Avatar, SavedLook, TryOn, User, now
from ..security import current_user
from ..tryon import cleanup, stylist
from ..tryon.recognise import KIND_LABELS
from .avatars import IMAGE_MAGIC, MAX_BYTES, stamp

router = APIRouter(prefix="/api/tryons", tags=["try-on"])


class KindOption(BaseModel):
    kind: str
    label: str


worn_name = tryon.worn_name  # kept here for existing imports


class TryOnOut(BaseModel):
    id: int
    status: str
    error: str | None
    label: str | None  # what the photo looked like, e.g. "hoodie"
    kind: str | None
    kind_label: str | None
    kind_from_user: bool
    confidence: float | None
    colour_hex: str | None
    pattern: str | None
    printed: bool  # the photo's print is on the garment (else a patterned photo's garment is one colour)
    garment_name: str | None
    model_url: str | None
    photo_url: str | None
    created_at: datetime
    look: int | None  # stylist look being worn; None: plain basics
    tucked: bool  # the top is tucked into the bottom (untucked by default)
    can_tuck: bool  # the garment is a top that tucks in, or a bottom
    rolled: bool  # the top's sleeves are rolled up (down to the wrist by default)
    can_roll: bool  # the garment is a long-sleeved top whose sleeves roll up
    pending_look: int | None  # look being built right now (status "processing")
    # The garment's attributes as structured JSON (category, colours, sleeves, collar, pattern,
    # fabric, fit, style, formality, occasions, their confidences and where they came from)
    attributes: dict | None = None
    # Accessories for the garment, from the accessory catalogue: {id, category, name, material, colour,
    # reason, source, has_3d, on_avatar}; on_avatar: the model on screen shows it
    accessories: list[dict] = []
    kept: bool = False  # the user kept one look; the others' files were deleted
    expires_at: datetime | None = None  # when its generated files are deleted (saved looks are kept)
    expired: bool = False  # they were

    @classmethod
    def of(cls, t: TryOn) -> "TryOnOut":
        item = tryon.item(t.garment_id)
        base = f"/api/tryons/{t.id}"
        has_photo = (tryon.tryon_dir(t.user_id, t.id) / "garment.webp").exists()  # type: ignore[arg-type]
        return cls(
            id=t.id,  # type: ignore[arg-type]
            status=t.status, error=t.error, label=t.label, kind=t.kind,
            kind_label=KIND_LABELS.get(t.kind or ""), kind_from_user=t.kind_from_user,
            confidence=t.confidence, colour_hex=t.colour_hex, pattern=t.pattern,
            printed=bool(tryon.photo_fit(t).get("print_file")),
            garment_name=worn_name(item, bool(t.colour_hex), t.pattern) if item else None,
            model_url=f"{base}/model.glb?v={stamp(t)}-{written(get_settings().data_path / t.glb_path)}"
            if t.status == "ready" and t.glb_path else None,
            photo_url=f"{base}/garment.webp?v={stamp(t)}" if has_photo else None,
            created_at=t.created_at,
            look=t.look,
            tucked=tryon.tucked(t),
            can_tuck=tryon.can_tuck(item),
            rolled=tryon.rolled(t),
            can_roll=tryon.can_roll(item),
            pending_look=(t.details or {}).get("pending_look") if t.status == "processing" else None,
            attributes=(t.details or {}).get("attributes"),
            accessories=accessories_of(t),
            kept=bool((t.details or {}).get("kept")), expires_at=cleanup.expiry(t),
            expired=bool((t.details or {}).get("expired")),
        )


class Kinds(BaseModel):
    kinds: list[KindOption]


class PickKind(BaseModel):
    kind: str = Field(pattern=r"^[a-z -]{2,20}$")


def _own(session: Session, user: User, tryon_id: int) -> TryOn:
    t = session.get(TryOn, tryon_id)
    if not t or t.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Try-on not found")
    return t


def _box(box: str) -> tuple[float, float, float, float]:
    try:
        x0, y0, x1, y1 = (float(v) for v in box.split(","))
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "box must be x0,y0,x1,y1") from None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and (x1 - x0) * (y1 - y0) >= 0.05):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "box must be fractions of the photo, x0 < x1, y0 < y1")
    return x0, y0, x1, y1


@router.get("/kinds", response_model=Kinds)
def kinds(tryon_id: int | None = None, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Garment types that can be tried on (for "not right? it's a …"): with a try-on, only those its
    avatar can wear (a garment of the kind made for its body, or a piece of its own Avaturn
    outfits): no dresses, skirts, camisoles or ballet flats for a man's avatar."""
    labels = dict(KIND_LABELS)
    if tryon_id is None:
        return Kinds(kinds=[KindOption(kind=k, label=v) for k, v in labels.items()])
    t = _own(session, user, tryon_id)
    av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
    if av is None:
        return Kinds(kinds=[KindOption(kind=k, label=v) for k, v in labels.items()])
    body = av.body_type or "male"
    allowed = {i.kind for i in tryon.library.load_catalogue() if body in i.fits} | {i.kind for i in tryon.wardrobe.pieces(av)}
    if body == "male":
        labels["tank top"] = "Tank top"  # (not "cami")
    return Kinds(kinds=[KindOption(kind=k, label=v) for k, v in labels.items() if k in allowed])


@router.post("", response_model=TryOnOut, status_code=status.HTTP_202_ACCEPTED)
async def create_tryon(
    background: BackgroundTasks,
    photo: UploadFile = File(...),
    box: str = Form("0.1,0.1,0.9,0.9"),  # where the garment is: the capture screen's guide box
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    guide = _box(box)
    data = await photo.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "The photo is larger than 12 MB.")
    if not data.startswith(IMAGE_MAGIC):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The photo must be a JPEG, PNG or WebP image.")
    try:
        tryon.decode_check(data)
    except tryon.TryOnError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from None
    av = session.exec(select(Avatar).where(Avatar.user_id == user.id, Avatar.is_active == True)).first()  # noqa: E712
    if not tryon.avatar_ready(av):
        raise HTTPException(status.HTTP_409_CONFLICT, tryon.not_ready_reason(av))
    made = now()
    t = TryOn(user_id=user.id, avatar_id=av.id, created_at=made,  # type: ignore[arg-type, union-attr]
              expires_at=made + timedelta(hours=get_settings().temp_ttl_hours))
    session.add(t)
    session.commit()
    session.refresh(t)
    folder = tryon.tryon_dir(user.id, t.id)  # type: ignore[arg-type]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "photo.jpg").write_bytes(data)  # deleted by the job; only the garment cut-out is kept
    background.add_task(tryon.run, t.id, guide)  # type: ignore[arg-type]
    return TryOnOut.of(t)


@router.get("", response_model=list[TryOnOut])
def list_tryons(user: User = Depends(current_user), session: Session = Depends(get_session)):
    q = select(TryOn).where(TryOn.user_id == user.id).order_by(col(TryOn.id).desc()).limit(30)
    return [TryOnOut.of(t) for t in session.exec(q).all()]


@router.get("/{tryon_id}", response_model=TryOnOut)
def get_tryon(tryon_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    return TryOnOut.of(_own(session, user, tryon_id))


@router.post("/{tryon_id}/kind", response_model=TryOnOut, status_code=status.HTTP_202_ACCEPTED)
def pick_kind(tryon_id: int, body: PickKind, background: BackgroundTasks,
              user: User = Depends(current_user), session: Session = Depends(get_session)):
    """The recognised type was wrong: dress the avatar again as the type the user picked."""
    t = _own(session, user, tryon_id)
    if body.kind not in KIND_LABELS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown garment type")
    if t.status == "processing":
        raise HTTPException(status.HTTP_409_CONFLICT, "Still working on this one")
    t.kind, t.kind_from_user, t.status, t.error = body.kind, True, "processing", None
    session.add(t)
    session.commit()
    session.refresh(t)
    background.add_task(tryon.run, t.id)  # type: ignore[arg-type]
    return TryOnOut.of(t)


def _file(t: TryOn, name: str, media_type: str) -> FileResponse:
    path = tryon.tryon_dir(t.user_id, t.id) / name  # type: ignore[arg-type]
    if not path.resolve().is_relative_to(get_settings().data_path) or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not ready")
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=86400"})


@router.get("/{tryon_id}/model.glb")
def tryon_model(tryon_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    t = _own(session, user, tryon_id)
    if t.status != "ready" or not t.glb_path:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not ready")
    return _file(t, Path(t.glb_path).name, "model/gltf-binary")


class LookPiece(BaseModel):
    slot: str
    name: str  # e.g. "Wool trousers"
    colour_name: str  # e.g. "charcoal"
    colour_hex: str
    reason: str = ""  # why it goes (the bubble when it is tapped on the avatar)


class LookOut(BaseModel):
    n: int
    title: str  # Sporty | Casual | Smart-casual | Smart
    reason: str
    pieces: list[LookPiece]
    extras: list[str] = []  # accessories to finish it with, e.g. "a sports watch"
    picked_by: str = "rules"  # "ai": the local model chose what it pairs with the garment, and said why
    best: bool = False  # the look the local model judged best of the finished looks (the green ring)
    ready: bool  # already built: wearing it is instant
    picture_url: str | None  # the avatar wearing it (full body, transparent PNG), once built


class Looks(BaseModel):
    looks: list[LookOut]
    wearing: int | None  # look shown now; 0: plain basics; None: an older look that has changed since
    basics_picture_url: str | None  # the avatar in the garment with plain basics
    preparing: bool  # looks are being built in the background: ask again for their pictures
    best_tucked: bool | None = None  # the AI's best look is best with the top tucked in (None: not judged so)
    others: int = 0  # generated models deleted if the user keeps the one worn now (not saved looks')


def accessories_of(t: TryOn) -> list[dict]:
    """The try-on's recommended accessories, each saying whether the avatar on screen wears it (a
    modelled one: as the model records; the belt: with a tucked top) and, if not, why."""
    d = t.details or {}
    items = (d.get("accessories") or {}).get("items") or []
    # (a look, or plain basics, the AI picked accessories for: those, and the garment's belt)
    if (d.get("look_accessories") or {}).get("version") == ai_accessories.LOOKS_VERSION:
        for got in ((d.get("look_accessories") or {}).get("by_look") or {}).values():
            if got.get("n") == (t.look or 0):
                own = got.get("items") or []
                worn_now = set(tryon.accessories_in(get_settings().data_path / t.glb_path)) if t.glb_path else set()
                if {a["id"] for a in own} == worn_now or not worn_now:
                    items = own + [a for a in items if a.get("category") == "belt"]
                break
    belt, worn, avaturn = None, None, None
    out = []
    for a in items:
        on, note = False, "No 3D model: not shown on the avatar"
        acc = catalogue.by_id(a.get("id", ""))
        if acc is None:
            continue  # (taken out of the catalogue since it was picked: sunglasses)
        if acc is not None and acc.asset == catalogue.MODELLED:
            if worn is None:
                worn = set(tryon.accessories_in(get_settings().data_path / t.glb_path)) if t.glb_path else set()
                with Session(get_engine()) as s:
                    av = s.get(Avatar, t.avatar_id) if t.avatar_id else None
                    avaturn = av is not None and tryon.avaturn_source(av) is not None
            on = acc.id in worn
            note = "Being put on your avatar…" if avaturn else "Worn by avatars made on Avaturn"
        elif a.get("has_3d"):
            belt = tryon.belt_worn(t) if belt is None else belt
            on, note = belt, "Worn with the top tucked in"
        out.append({**a, "has_3d": acc is not None and acc.asset is not None, "on_avatar": on,
                    "note": None if on else note})
    return out


def written(f: Path) -> int:
    """When a file was last written (ms), for its address: browsers keep files a day, and a model
    rebuilt under the same version number (two version bumps at once) was shown as it had been."""
    try:
        return f.stat().st_mtime_ns // 1_000_000
    except OSError:
        return 0


@router.get("/{tryon_id}/looks", response_model=Looks)
def list_looks(tryon_id: int, background: BackgroundTasks, user: User = Depends(current_user),
               session: Session = Depends(get_session)):
    """Complete the look: the stylist's outfits around the tried-on garment, each with a picture of
    the avatar wearing it once built. Missing ones are built in the background."""
    t = _own(session, user, tryon_id)
    av = session.get(Avatar, t.avatar_id) if t.avatar_id else None
    if t.status == "failed" or not t.garment_id:
        return Looks(looks=[], wearing=None, basics_picture_url=None, preparing=False)
    folder = tryon.tryon_dir(t.user_id, t.id)  # type: ignore[arg-type]
    looks = tryon.looks_for(t, av)
    way = tryon.best_way(t, av) if not (t.details or {}).get("kept") else None  # (one look kept: no choice)
    best = way[0] if way else None

    def picture(n: int, look) -> str | None:
        name = tryon.picture_file(look, *tryon.worn(t))
        f = folder / name
        return f"/api/tryons/{t.id}/looks/{n}/picture.png?v={f.stem}-{stamp(t)}-{written(f)}" if f.exists() else None

    out = [
        LookOut(
            n=lk.n, title=lk.title, reason=lk.reason, extras=lk.extras, picked_by=lk.picked_by, best=lk.n == best, ready=(folder / tryon.look_file(lk, *tryon.worn(t))).exists(),
            pieces=[LookPiece(slot=p.slot, name=worn_name(p.item, True, "plain"), colour_name=p.colour.name,
                              colour_hex=p.colour.hex, reason=r) for p, r in zip(lk.pieces, stylist.piece_reasons(lk))],
            picture_url=picture(lk.n, lk),
        )
        for lk in looks
    ]
    basics = picture(0, None)
    # (also: a look wearing other accessories than the AI picked, or built before they were worn;
    # a try-on made before the picks)
    missing = (basics is None or any(lk.picture_url is None for lk in out) or tryon.needs_picks(t)
               or tryon.needs_looks(t, av) or tryon.needs_best(t, av) or tryon.needs_look_accessories(t, av)
               or not tryon.up_to_date(t, av, None) or any(not tryon.up_to_date(t, av, lk) for lk in looks))
    if (t.details or {}).get("expired"):
        missing = False  # (its files expired: built again only when tapped)
    elif (t.details or {}).get("kept"):  # the user kept one look: only that one, wearing its accessories
        on = next((lk for lk in looks if lk.n == t.look), None)
        missing = not tryon.up_to_date(t, av, on)
    if missing and t.status != "failed" and not tryon.preparing(t.id):  # type: ignore[arg-type]
        background.add_task(tryon.prepare_looks, t.id)  # type: ignore[arg-type]
    keep = {tryon.saved_file(x) for x in session.exec(select(SavedLook).where(SavedLook.tryon_id == t.id)).all()}
    keep.add(Path(t.glb_path).name if t.glb_path else "")
    others = sum(1 for p in tryon.variants(t) if p.suffix == ".glb" and ".part" not in p.name and p.name not in keep)
    return Looks(looks=out, wearing=tryon.wearing(t, looks), basics_picture_url=basics, preparing=missing,
                 others=others, best_tucked=way[1] if way and tryon.can_tuck(tryon.item(t.garment_id)) else None)


@router.get("/{tryon_id}/looks/{n}/picture.png")
def look_picture(tryon_id: int, n: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    """The avatar wearing look n (0: the garment with plain basics)."""
    t = _own(session, user, tryon_id)
    looks = tryon.looks_for(t, session.get(Avatar, t.avatar_id) if t.avatar_id else None)
    if not 0 <= n <= len(looks):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such look")
    return _file(t, tryon.picture_file(looks[n - 1] if n else None, *tryon.worn(t)), "image/png")


@router.post("/{tryon_id}/looks/{n}", response_model=TryOnOut, status_code=status.HTTP_202_ACCEPTED)
def wear_look(tryon_id: int, n: int, background: BackgroundTasks,
              user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Dress the avatar in look n (0: back to the garment with plain basics)."""
    t = _own(session, user, tryon_id)
    if t.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait until the try-on is ready")
    if not 0 <= n <= tryon.stylist.LOOKS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such look")
    look = n or None
    looks = tryon.looks_for(t, session.get(Avatar, t.avatar_id) if t.avatar_id else None)
    if look and look > len(looks):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such look")
    built = tryon.tryon_dir(t.user_id, t.id) / tryon.look_file(looks[look - 1] if look else None,  # type: ignore[arg-type]
                                                              *tryon.worn(t))
    if built.exists():
        tryon.wear_look(t.id, look)  # type: ignore[arg-type]  # built before: just switch
        session.refresh(t)
        return TryOnOut.of(t)
    t.status, t.error = "processing", None
    t.details = {**(t.details or {}), "pending_look": n}
    session.add(t)
    session.commit()
    session.refresh(t)
    background.add_task(tryon.wear_look, t.id, look)  # type: ignore[arg-type]
    return TryOnOut.of(t)


class TuckIn(BaseModel):
    tucked: bool


class SleevesIn(BaseModel):
    rolled: bool


def _restyle(t: TryOn, change: dict, session: Session, background: BackgroundTasks) -> TryOnOut:
    """Wear the top another way (`change`: tucked, rolled). The look being worn is dressed again
    that way (kept, so switching back is instant); the other looks follow when picked."""
    t.details = {**(t.details or {}), **change}
    looks = tryon.looks_for(t, session.get(Avatar, t.avatar_id) if t.avatar_id else None)
    look = t.look if t.look and t.look <= len(looks) else None
    if (tryon.tryon_dir(t.user_id, t.id) / tryon.look_file(looks[look - 1] if look else None, *tryon.worn(t))).exists():  # type: ignore[arg-type]
        session.add(t)
        session.commit()
        tryon.wear_look(t.id, look)  # type: ignore[arg-type]  # built before: just switch
        session.refresh(t)
        return TryOnOut.of(t)
    t.status, t.error = "processing", None
    t.details = {**t.details, "pending_look": look or 0}
    session.add(t)
    session.commit()
    session.refresh(t)
    background.add_task(tryon.wear_look, t.id, look)  # type: ignore[arg-type]
    return TryOnOut.of(t)


@router.post("/{tryon_id}/tuck", response_model=TryOnOut, status_code=status.HTTP_202_ACCEPTED)
def tuck(tryon_id: int, body: TuckIn, background: BackgroundTasks,
         user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Tuck the top into the bottom, or wear it over (the default)."""
    t = _own(session, user, tryon_id)
    if t.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait until the try-on is ready")
    if not tryon.can_tuck(tryon.item(t.garment_id)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "This garment isn't tucked in or out")
    return _restyle(t, {"tucked": body.tucked}, session, background)


@router.post("/{tryon_id}/sleeves", response_model=TryOnOut, status_code=status.HTTP_202_ACCEPTED)
def sleeves(tryon_id: int, body: SleevesIn, background: BackgroundTasks,
            user: User = Depends(current_user), session: Session = Depends(get_session)):
    """Roll the top's sleeves up, or wear them down to the wrist (the default)."""
    t = _own(session, user, tryon_id)
    if t.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait until the try-on is ready")
    if not tryon.can_roll(tryon.item(t.garment_id)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "This garment's sleeves don't roll up")
    return _restyle(t, {"rolled": body.rolled}, session, background)


@router.get("/{tryon_id}/garment.webp")
def tryon_photo(tryon_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    return _file(_own(session, user, tryon_id), "garment.webp", "image/webp")


@router.delete("/{tryon_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_tryon(tryon_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)):
    t = _own(session, user, tryon_id)
    if t.status == "processing":
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for it to finish before deleting")
    tryon.delete_files(t)
    session.delete(t)
    session.commit()
