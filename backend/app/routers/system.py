from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlmodel import Session

from .. import __version__
from ..avatar import makehuman
from ..tryon import fashion
from ..config import get_settings
from ..db import get_session

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health(session: Session = Depends(get_session)):
    try:
        session.exec(text("SELECT 1"))  # type: ignore[call-overload]
        db = "ok"
    except Exception:  # noqa: BLE001
        db = "error"
    return {
        "status": "ok",
        "version": __version__,
        "database": db,
        "google_sign_in": bool(get_settings().google_client_id),
        "avatar_engine": "makehuman" if makehuman.available() else "basic",
        "garment_recognition": fashion.available(),
    }


@router.get("/config")
def public_config():
    """Values the browser needs. Only public, non-secret settings belong here."""
    return {"google_client_id": get_settings().google_client_id or None}
