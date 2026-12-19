from datetime import UTC, datetime

from sqlmodel import JSON, Column, Field, SQLModel


def now() -> datetime:
    return datetime.now(UTC)


class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True)
    name: str | None = None
    password_hash: str | None = None  # null for Google-only accounts
    google_sub: str | None = Field(default=None, index=True, unique=True)
    created_at: datetime = Field(default_factory=now)


class Consent(SQLModel, table=True):
    """Records what the user agreed to (e.g. processing face/body photos)."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True, ondelete="CASCADE")
    kind: str  # e.g. "avatar_capture"
    granted: bool = True
    created_at: datetime = Field(default_factory=now)


class Avatar(SQLModel, table=True):
    """One avatar build. The user's active (approved) avatar is reused on every visit."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True, ondelete="CASCADE")
    status: str = "processing"  # processing | review | approved | failed
    pipeline: str = "landmarks-basebody"  # which avatar engine produced it: "makehuman" | "basic"
    height_cm: float | None = None
    body_type: str | None = None  # "male" | "female": picks the MakeHuman base body
    glb_path: str | None = None  # relative to the data directory
    shape_params: dict = Field(default_factory=dict, sa_column=Column(JSON))
    skin_tone: str | None = None  # hex colour
    error: str | None = None  # user-facing reason when status == failed
    version: int = 1
    is_active: bool = False
    created_at: datetime = Field(default_factory=now)
    approved_at: datetime | None = None


class Garment(SQLModel, table=True):
    """A catalogue item. Seeded from app/garments/catalogue.json at startup; its renders (a GLB on
    the base body and a thumbnail) live in <data>/garments/<id>/ and are built by headless Blender."""

    id: str = Field(primary_key=True)  # stable slug, e.g. "black-shift-dress"
    name: str
    category: str = Field(index=True)  # tops | bottoms | dresses | shoes
    kind: str = ""  # t-shirt, polo, sweater, ... (what a photo is recognised as)
    shape: str = ""  # colour-free description of the cut
    formality: int = 1  # 0 casual, 1 smart-casual, 2 smart
    fits: list = Field(default_factory=list, sa_column=Column(JSON))  # body types offered: "male", "female"
    body: str = "female"  # base body it is rendered on
    colour: str = ""
    pattern: str = ""
    tags: list = Field(default_factory=list, sa_column=Column(JSON))
    asset: str  # MakeHuman clothes folder (MPFB data/clothes/<asset>)
    author: str = ""
    license: str = "CC0"
    pack: str = ""  # MakeHuman asset pack it came from
    sort: int = 0


class TryOn(SQLModel, table=True):
    """One photographed garment tried on the user's avatar."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True, ondelete="CASCADE")
    avatar_id: int | None = Field(default=None, foreign_key="avatar.id", ondelete="SET NULL")
    status: str = "processing"  # processing | ready | failed
    label: str | None = None  # what the photo was recognised as, e.g. "hoodie"
    kind: str | None = None  # library kind used (recognised, or picked by the user)
    kind_from_user: bool = False
    confidence: float | None = None
    colour_hex: str | None = None
    pattern: str | None = None
    garment_id: str | None = None  # library garment worn
    look: int | None = None  # stylist look being worn (1..3); None: the tried-on garment with plain basics
    glb_path: str | None = None  # relative to the data directory
    details: dict = Field(default_factory=dict, sa_column=Column(JSON))  # palette, alternatives, timings
    error: str | None = None
    version: int = 1
    created_at: datetime = Field(default_factory=now)
    # When its generated files (models, pictures, the photo's cut-out) are deleted: created_at +
    # temp_ttl_hours. Saved looks keep their recipe, the cut-out and the print (tryon/cleanup.py).
    expires_at: datetime | None = Field(default=None, index=True)


class SavedLook(SQLModel, table=True):
    """An outfit the user saved from a try-on, to see again on a later visit and compare. It keeps
    what it was made of, so it can be dressed again even after the stylist's looks change."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True, ondelete="CASCADE")
    tryon_id: int = Field(foreign_key="tryon.id", index=True, ondelete="CASCADE")
    look_key: str | None = None  # the stylist look's key; None: the garment with plain basics
    tucked: bool = False
    rolled: bool = False
    title: str = ""  # Sporty | Casual | Smart-casual | Smart | Basics
    garment_name: str = ""  # the tried-on garment, e.g. "Light grey track pants"
    pieces: list = Field(default_factory=list, sa_column=Column(JSON))  # [{slot, name, colour_name, colour_hex}]
    extras: list = Field(default_factory=list, sa_column=Column(JSON))  # accessories said with it
    garments: list = Field(default_factory=list, sa_column=Column(JSON))  # the build's outfit, to dress it again
    created_at: datetime = Field(default_factory=now)
