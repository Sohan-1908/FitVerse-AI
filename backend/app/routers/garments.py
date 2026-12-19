from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from .. import garments
from ..db import get_session
from ..models import Garment, User
from ..security import current_user

router = APIRouter(prefix="/api/garments", tags=["garments"])


class GarmentOut(BaseModel):
    id: str
    name: str
    category: str
    fits: list[str]
    colour: str
    pattern: str
    tags: list[str]
    author: str
    license: str
    ready: bool
    thumb_url: str | None
    model_url: str | None

    @classmethod
    def of(cls, g: Garment) -> "GarmentOut":
        ready = garments.is_built(g)
        v = (garments.info(g.id) or {}).get("built_at", 0) if ready else 0
        base = f"/api/garments/{g.id}"
        return cls(
            id=g.id, name=g.name, category=g.category, fits=list(g.fits), colour=g.colour,
            pattern=g.pattern, tags=list(g.tags), author=g.author, license=g.license, ready=ready,
            thumb_url=f"{base}/thumb.webp?v={v}" if ready else None,
            model_url=f"{base}/model.glb?v={v}" if ready else None,
        )


class CatalogueOut(BaseModel):
    items: list[GarmentOut]
    building: bool
    error: str | None


@router.get("", response_model=CatalogueOut)
def list_garments(
    category: str | None = Query(None, pattern="^(tops|bottoms|dresses|shoes)$"),
    fits: str | None = Query(None, pattern="^(male|female)$"),
    _: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    q = select(Garment).order_by(Garment.sort)  # type: ignore[arg-type]
    if category:
        q = q.where(Garment.category == category)
    items = [g for g in session.exec(q).all() if not fits or fits in g.fits]
    return CatalogueOut(items=[GarmentOut.of(g) for g in items], building=garments.state["building"],
                        error=garments.state["error"])


def _get(session: Session, garment_id: str) -> Garment:
    g = session.get(Garment, garment_id)
    if not g:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Garment not found")
    return g


@router.get("/{garment_id}", response_model=GarmentOut)
def get_garment(garment_id: str, _: User = Depends(current_user), session: Session = Depends(get_session)):
    return GarmentOut.of(_get(session, garment_id))


def _file(session: Session, garment_id: str, name: str, media_type: str) -> FileResponse:
    g = _get(session, garment_id)
    path = garments.garments_dir() / g.id / name  # g.id comes from the database, not the URL
    if not garments.is_built(g) or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Garment render not ready")
    # URLs carry ?v=<build time>, so a rebuilt render gets a new URL and caching is safe.
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=604800"})


@router.get("/{garment_id}/model.glb")
def garment_model(garment_id: str, _: User = Depends(current_user), session: Session = Depends(get_session)):
    return _file(session, garment_id, "model.glb", "model/gltf-binary")


@router.get("/{garment_id}/thumb.webp")
def garment_thumb(garment_id: str, _: User = Depends(current_user), session: Session = Depends(get_session)):
    return _file(session, garment_id, "thumb.webp", "image/webp")
