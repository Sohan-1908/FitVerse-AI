from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, EmailStr, Field
from sqlmodel import Session, select

from .. import ratelimit
from ..config import get_settings
from ..db import get_session
from ..models import User
from ..security import (
    clear_session_cookie,
    current_user,
    hash_password,
    set_session_cookie,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])


class UserOut(BaseModel):
    id: int
    email: str
    name: str | None
    has_password: bool
    has_google: bool

    @classmethod
    def of(cls, u: User) -> "UserOut":
        return cls(
            id=u.id,  # type: ignore[arg-type]
            email=u.email,
            name=u.name,
            has_password=u.password_hash is not None,
            has_google=u.google_sub is not None,
        )


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)
    name: str | None = Field(default=None, max_length=100)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class GoogleIn(BaseModel):
    credential: str


def _norm(email: str) -> str:
    return email.strip().lower()


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterIn, request: Request, response: Response, session: Session = Depends(get_session)):
    email = _norm(body.email)
    ip = "ip:" + ratelimit.client_ip(request)
    ratelimit.check(ip)
    if session.exec(select(User).where(User.email == email)).first():
        ratelimit.failed(ip)  # (probing which emails have accounts counts as a failed attempt)
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(email=email, name=(body.name or "").strip() or None, password_hash=hash_password(body.password))
    session.add(user)
    session.commit()
    session.refresh(user)
    set_session_cookie(response, user.id)  # type: ignore[arg-type]
    return UserOut.of(user)


@router.post("/login", response_model=UserOut)
def login(body: LoginIn, request: Request, response: Response, session: Session = Depends(get_session)):
    keys = ("email:" + _norm(body.email), "ip:" + ratelimit.client_ip(request))
    ratelimit.check(*keys)
    user = session.exec(select(User).where(User.email == _norm(body.email))).first()
    if not user or not verify_password(body.password, user.password_hash):
        ratelimit.failed(*keys)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password")
    set_session_cookie(response, user.id)  # type: ignore[arg-type]
    return UserOut.of(user)


@router.post("/google", response_model=UserOut)
def google_login(body: GoogleIn, response: Response, session: Session = Depends(get_session)):
    client_id = get_settings().google_client_id
    if not client_id:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Google sign-in is not configured")

    # Imported lazily so the API starts even if google-auth has issues.
    from google.auth.transport import requests as g_requests
    from google.oauth2 import id_token

    try:
        info = id_token.verify_oauth2_token(body.credential, g_requests.Request(), client_id)
    except ValueError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid Google credential") from e
    if not info.get("email_verified"):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Google email is not verified")

    sub, email = info["sub"], _norm(info["email"])
    user = session.exec(select(User).where(User.google_sub == sub)).first()
    if not user:
        # Link to an existing email/password account with the same verified email.
        user = session.exec(select(User).where(User.email == email)).first()
        if user:
            user.google_sub = sub
        else:
            user = User(email=email, name=info.get("name"), google_sub=sub)
        session.add(user)
        session.commit()
        session.refresh(user)
    set_session_cookie(response, user.id)  # type: ignore[arg-type]
    return UserOut.of(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response):
    clear_session_cookie(response)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return UserOut.of(user)
