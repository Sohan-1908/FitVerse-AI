import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    secret_key: str = ""
    google_client_id: str = ""
    data_dir: Path = Path("../data")
    session_days: int = 14
    cookie_name: str = "fv_session"
    cookie_secure: bool = True  # browsers treat http://localhost as secure, so this works in dev too
    # Avatar body: "makehuman" (realistic, needs Blender + MPFB, see ml/README.md) or "basic" (procedural).
    avatar_engine: str = "makehuman"
    blender_exe: str = ""  # empty = find it (PATH, then the standard Windows install folder)
    makehuman_dir: Path = Path("../ml/makehuman/blender_user")  # Blender profile holding MPFB + assets
    # Render catalogue garments that have no render yet, in the background at startup (needs Blender + MPFB).
    garments_autobuild: bool = True
    # Marqo-FashionSigLIP ONNX files that recognise photographed garments (relative to backend/).
    fashion_model_dir: Path = Path("../ml/models/fashion-siglip")
    # Experimental: settle loose garments (tops, dresses, skirts) with Blender's cloth simulation.
    # Off: on MakeHuman garments it fixed some waistbands but crumpled hems resting on trousers.
    cloth_drape: bool = False
    # Local open-weight model (Qwen3-VL, Apache-2.0) run by llama.cpp's llama-server (MIT), for
    # garment attributes. "auto": used when its files are there; "off": never (recognition falls
    # back to FashionSigLIP alone). See ml/README.md.
    local_model: str = "auto"
    # Another machine you control already running llama-server (e.g. http://192.168.1.20:8081).
    # Empty: the backend starts its own on this machine when needed and stops it when idle.
    local_model_url: str = ""
    llama_server_exe: Path = Path("../ml/vendor/llama.cpp/llama-server.exe")
    vlm_model_file: Path = Path("../ml/models/qwen3-vl/Qwen3VL-2B-Instruct-Q4_K_M.gguf")
    vlm_mmproj_file: Path = Path("../ml/models/qwen3-vl/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf")
    local_model_port: int = 8081
    local_model_gpu_layers: int = 99  # layers on the GPU; 0 = CPU only
    local_model_context: int = 4096
    local_model_idle_s: int = 120  # stop the server (freeing GPU memory) after this long unused
    local_model_timeout_s: int = 180  # one request, including starting the server

    # Try-ons' generated files (avatar variants, pictures, the photo's cut-out) are deleted this long
    # after the try-on is made; saved looks keep what rebuilds them. Checked every cleanup_every_min
    # (0: never; the tests sweep by hand).
    temp_ttl_hours: float = 12.0
    cleanup_every_min: float = 10.0

    # Online: the backend also serves the built website (`npm run build` in frontend/) from here,
    # so the site and its API share one address (one port for the tunnel, the cookie same-origin).
    frontend_dist: Path = Path("../frontend/dist")
    api_docs: bool = True  # /docs and /openapi.json (scripts/serve.ps1 turns them off online)
    # Wrong passwords allowed per email, and per address, in login_window_min before a pause.
    login_attempts: int = 10
    login_window_min: float = 15.0

    def backend_path(self, p: Path) -> Path:
        """A setting's path, relative to backend/ unless absolute."""
        return (p if p.is_absolute() else BACKEND_DIR / p).resolve()

    @property
    def fashion_model_path(self) -> Path:
        p = self.fashion_model_dir
        return (p if p.is_absolute() else BACKEND_DIR / p).resolve()

    @property
    def makehuman_path(self) -> Path:
        p = self.makehuman_dir
        return (p if p.is_absolute() else BACKEND_DIR / p).resolve()

    @property
    def data_path(self) -> Path:
        p = self.data_dir if self.data_dir.is_absolute() else (BACKEND_DIR / self.data_dir)
        p = p.resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def database_url(self) -> str:
        return f"sqlite:///{(self.data_path / 'fitverse.db').as_posix()}"

    def signing_key(self) -> str:
        if self.secret_key:
            return self.secret_key
        f = self.data_path / "secret_key"
        if not f.exists():
            f.write_text(secrets.token_urlsafe(48))
        return f.read_text().strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()
