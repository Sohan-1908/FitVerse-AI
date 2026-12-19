"""A locally hosted open-weight model, reached over llama.cpp's OpenAI-compatible HTTP API.

By default the backend runs llama.cpp's `llama-server` (MIT) itself, on this machine, only when a
request needs it, and stops it after `local_model_idle_s` unused, so the model's GPU memory is free
again for Blender. One model at a time: never two loaded together on a 4 GB GPU. With
`local_model_url` set it uses a server already running elsewhere (another machine the user
controls) and starts nothing.

Nothing here calls a paid or external service. Swapping models means changing the files in the
settings (any GGUF chat model, with its `mmproj` file for images).
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from ..config import get_settings

log = logging.getLogger(__name__)


class LocalModelError(RuntimeError):
    """The model couldn't answer (not set up, failed to start, timed out, bad answer)."""


def _remote() -> str:
    return get_settings().local_model_url.rstrip("/")


def files() -> tuple[Path, Path, Path]:
    s = get_settings()
    return s.backend_path(s.llama_server_exe), s.backend_path(s.vlm_model_file), s.backend_path(s.vlm_mmproj_file)


def available() -> bool:
    """Whether the model can be used: switched on, and either a server URL or the files here."""
    s = get_settings()
    if s.local_model.lower() == "off":
        return False
    return bool(_remote()) or all(p.exists() for p in files())


def name() -> str:
    """The model's file name (or the remote server), for records and cache keys."""
    return _remote() or files()[1].name


class _Server:
    """The llama-server process this backend started, if any."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.last_used = 0.0
        self.busy = 0
        self.watcher: threading.Thread | None = None

    @property
    def url(self) -> str:
        return _remote() or f"http://127.0.0.1:{get_settings().local_model_port}"

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, timeout: float) -> None:
        """Start the server and wait until its model is loaded (llama-server's /health says ok)."""
        s = get_settings()
        exe, model, mmproj = files()
        missing = [str(p) for p in (exe, model, mmproj) if not p.exists()]
        if missing:
            raise LocalModelError(f"local model files missing: {', '.join(missing)}")
        logs = s.data_path / "logs"
        logs.mkdir(exist_ok=True)
        args = [str(exe), "-m", str(model), "--mmproj", str(mmproj), "--host", "127.0.0.1",
                "--port", str(s.local_model_port), "-ngl", str(s.local_model_gpu_layers),
                "-c", str(s.local_model_context), "-np", "1", "--no-webui"]
        with open(logs / "llama-server.log", "ab") as out:
            self.proc = subprocess.Popen(
                args, stdout=out, stderr=subprocess.STDOUT, cwd=str(exe.parent),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
        log.info("local model: started llama-server (pid %s) with %s", self.proc.pid, model.name)
        end = time.time() + timeout
        while time.time() < end:
            if not self.running():
                raise LocalModelError("llama-server stopped while loading (see data/logs/llama-server.log)")
            try:
                if requests.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self.stop()
        raise LocalModelError("llama-server didn't load the model in time")

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
            log.info("local model: stopped llama-server")

    def watch(self) -> None:
        """Stop the server once it has been unused for local_model_idle_s."""
        while True:
            time.sleep(5)
            with self.lock:
                if not self.running():
                    self.watcher = None
                    return
                if self.busy == 0 and time.time() - self.last_used > get_settings().local_model_idle_s:
                    self.stop()
                    self.watcher = None
                    return

    def acquire(self, timeout: float) -> str:
        """The server's URL, starting it here first if needed."""
        with self.lock:
            self.busy += 1
            try:
                if not _remote() and not self.running():
                    self.start(timeout)
                    if self.watcher is None:
                        self.watcher = threading.Thread(target=self.watch, daemon=True, name="llama-idle")
                        self.watcher.start()
            except Exception:
                self.busy -= 1
                raise
            return self.url

    def release(self) -> None:
        with self.lock:
            self.busy -= 1
            self.last_used = time.time()


_server = _Server()
atexit.register(_server.stop)


def stop() -> None:
    """Stop the server this backend started (frees its GPU memory now)."""
    with _server.lock:
        _server.stop()


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


TOP_LOGPROBS = 20  # alternatives reported per token (the model's own, before the JSON grammar)


def chat(messages: list[dict], schema: dict | None = None, max_tokens: int = 512,
         temperature: float = 0.1, logprobs: bool = False) -> tuple[str, dict]:
    """The model's reply to `messages` (OpenAI chat format; images as image_part). With `schema`
    the reply is constrained to JSON of that shape (llama.cpp turns it into a grammar). Returns
    (text, info: seconds waited to start, seconds answering, tokens; with logprobs, "tokens_lp":
    each generated token and its log-probability)."""
    if not available():
        raise LocalModelError("local model is off or not set up")
    timeout = get_settings().local_model_timeout_s
    t0 = time.time()
    url = _server.acquire(timeout)
    started = time.time() - t0
    try:
        body: dict = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = TOP_LOGPROBS
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        t1 = time.time()
        try:
            r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=timeout)
        except requests.RequestException as e:
            raise LocalModelError(f"local model request failed: {e}") from e
        if r.status_code != 200:
            raise LocalModelError(f"local model answered {r.status_code}: {r.text[:300]}")
        d = r.json()
        try:
            text = d["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LocalModelError("local model gave no answer") from e
        usage = d.get("usage") or {}
        info = {"start_s": round(started, 2), "answer_s": round(time.time() - t1, 2),
                "prompt_tokens": usage.get("prompt_tokens"), "tokens": usage.get("completion_tokens")}
        if logprobs:
            lp = ((d["choices"][0].get("logprobs") or {}).get("content")) or []
            info["tokens_lp"] = [(x.get("token", ""), float(x.get("logprob", 0.0)),
                                  [(c.get("token", ""), float(c.get("logprob", -99.0))) for c in x.get("top_logprobs") or []])
                                 for x in lp]
        return text, info
    finally:
        _server.release()


def chat_json(messages: list[dict], schema: dict, **kw) -> tuple[dict, dict]:
    text, timings = chat(messages, schema=schema, **kw)
    timings["text"] = text
    try:
        return json.loads(text), timings
    except json.JSONDecodeError as e:
        raise LocalModelError("local model's answer wasn't JSON") from e
