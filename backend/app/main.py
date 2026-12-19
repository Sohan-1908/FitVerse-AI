from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from . import __version__
from .config import get_settings
from .db import init_db
from .routers import account, auth, avatars, garments, saved, system, tryons


def _fail_interrupted_builds() -> None:
    """Builds run in-process; any still 'processing' at startup were cut off by a restart."""
    import shutil

    from sqlmodel import Session, select

    from .avatar.build import captures_dir
    from .db import get_engine
    from .models import Avatar

    with Session(get_engine()) as s:
        for a in s.exec(select(Avatar).where(Avatar.status == "processing")).all():
            a.status, a.error = "failed", "Processing was interrupted. Please capture again."
            shutil.rmtree(captures_dir(a.id), ignore_errors=True)  # type: ignore[arg-type]
            s.add(a)
        from .models import TryOn

        for t in s.exec(select(TryOn).where(TryOn.status == "processing")).all():
            t.status, t.error = "failed", "Processing was interrupted. Please try again."
            s.add(t)
        s.commit()


def _seed_catalogue() -> None:
    """Sync the garment table with catalogue.json, then render any garments not yet rendered."""
    from sqlmodel import Session

    from . import garments
    from .db import get_engine

    with Session(get_engine()) as s:
        garments.seed(s)
    if get_settings().garments_autobuild:
        garments.build_missing_in_background()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    _fail_interrupted_builds()
    _seed_catalogue()
    from .tryon import cleanup

    cleanup.start()  # (try-ons' temporary files expire temp_ttl_hours after they are made)
    yield
    cleanup.stop()


_docs = get_settings().api_docs
app = FastAPI(title="Wearlens API", version=__version__, lifespan=lifespan,
              docs_url="/docs" if _docs else None, redoc_url=None, openapi_url="/openapi.json" if _docs else None)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    return response

app.include_router(system.router)
app.include_router(auth.router)
app.include_router(avatars.router)
app.include_router(garments.router)
app.include_router(tryons.router)
app.include_router(saved.router)
app.include_router(account.router)


# The built website, when there is one (online: scripts/serve.ps1 builds it). Any path that isn't
# the API gets the file of that name, else the app's page (its own router then shows the screen).
@app.get("/{path:path}", include_in_schema=False)
def website(path: str):
    dist = get_settings().backend_path(get_settings().frontend_dist)
    if path == "api" or path.startswith("api/") or not (dist / "index.html").is_file():
        raise HTTPException(404, "Not Found")
    f = (dist / path).resolve()
    if path and f.is_file() and f.is_relative_to(dist):
        # (built files carry a hash in their name: cached for good; the rest checked each visit)
        cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return FileResponse(f, headers={"Cache-Control": cache})
    return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
