# Putting FitVerse online

One Docker image holds the website, the API and the whole avatar pipeline: headless Blender 5.3.1,
MPFB 2.0.18, the MakeHuman CC0 assets and Marqo-FashionSigLIP. It runs on CPU only; no GPU is
needed. Every download is pinned and checked against a SHA-256 at build time, and the Python
packages come from `backend/requirements.lock` (exact versions that passed the tests).

## What the server needs

| | Minimum | Better |
|---|---|---|
| CPU | 4 cores (x86-64) | 8 cores |
| RAM | 8 GB | 16 GB |
| Disk | 20 GB (image 6.4 GB unpacked, 2.3 GB download, + data) | 40 GB |

Measured on 4 cores with no GPU: avatar from photos about 8 s; try-on 12–20 s for a top or
trousers, about 60 s for a dress, and about 30 s for the first one after a restart (models
loading); a catalogue garment about 33 s to render. Blender jobs run **one at a time**, so 4 cores
handle roughly 1–4 try-ons a minute and further visitors wait in line. That's fine for testing and
a small launch, not for a busy store (see *Limits* below).

## Test it free in GitHub Codespaces

On GitHub: **Code → Codespaces → Create codespace on main**. The terminal builds and starts
FitVerse (about 10 minutes the first time) and prints an `https://…app.github.dev` address. Open it
in any browser signed in to GitHub, phone included. It's private to your GitHub account. Free
accounts get 120 core-hours a month (60 hours on the default 2-core machine). **Stop** the codespace
when you're done, and delete it when you've finished testing, because its ~12 GB of disk counts
against the free 15 GB-month of storage.

## Deploy on a server (VPS) with your own domain

1. Get an **x86-64** Linux server with Ubuntu 24.04 (for example Hetzner CCX23, DigitalOcean, or
   AWS c7i.xlarge; not an ARM server, because the Blender build is x86-64 only). Point a domain's
   DNS `A` record at the server's IP. To test without a domain, use `<ip-with-dashes>.sslip.io`
   (e.g. `203-0-113-7.sslip.io`), which already points at that IP.
2. Install Docker, get the repository onto the server (it's private, so sign in first with
   `gh auth login`, then `gh repo clone Sohan-1908/FitVerse-AI`), then in its folder:
   ```bash
   echo "SITE_DOMAIN=fitverse.example.com" > .env
   docker compose up -d --build
   ```
   Compose reads `SITE_DOMAIN` from `.env` for every later command too (`logs`, `restart`,
   `down`). The first build downloads about 1.3 GB and takes a few minutes. Caddy gets the HTTPS
   certificate by itself (ports 80 and 443 must be open).
3. Open `https://fitverse.example.com`. On the first start the app renders the garment catalogue in
   the background (about 18 minutes on 4 cores). Try-ons still work meanwhile, just slower (28 s
   instead of 19 s in testing). Restarting the container during this render starts it over.
4. On a phone: open the site, then use *Add to Home screen* (or *Install app* on Android). That's the
   app. HTTPS is required for the camera and for installing it.

Settings go in `backend/.env` (copied from `backend/.env.example`). Online you'll usually only set
`GOOGLE_CLIENT_ID` (add `https://<your domain>` to its authorised JavaScript origins). The session
signing key is generated once into the data volume. Set `SECRET_KEY` to manage it yourself.

### With a Cloudflare tunnel instead (no open ports)

Run just the app container (`docker compose up -d app`, or `docker run -v fitverse-data:/data
fitverse`) and point `cloudflared tunnel --url http://localhost:8000` at it. This is what
`scripts/serve.ps1` does on Windows. In that case don't publish port 8000 to the internet: the
login rate limit trusts Cloudflare's `CF-Connecting-IP` header, which a visitor could fake if they
reached the app directly. The bundled Caddy setup strips that header for the same reason.

## Data, backups, updates

- Everything users create (database, avatars, try-ons, saved looks, garment renders) is in the
  `fitverse-data` volume (`/data` in the container). Back it up, for example nightly:
  ```bash
  docker run --rm -v fitverse_fitverse-data:/data -v "$PWD":/backup debian tar czf /backup/fitverse-data.tgz -C /data .
  ```
  It holds personal data (avatars are made from people's photos). Keep backups private.
- Update: `git pull && docker compose up -d --build`. The data volume is kept.
- Logs: `docker compose logs -f app`. Health: `https://<domain>/api/health` should show
  `"avatar_engine": "makehuman"` and `"garment_recognition": true`.

## Limits to know before a real launch

- **One server, one worker.** Blender jobs run inside the API process, one at a time, and the
  database is SQLite. Don't add uvicorn workers or replicas: jobs would run in parallel and run out
  of memory, and SQLite doesn't share across machines. Growing past one server needs a job queue
  with separate Blender workers and Postgres.
- **The Avaturn import works on Linux** (tested end to end in a Codespace with a real Avaturn
  export). The collar rebuilt round an Avaturn neck can still look uneven on some avatars.
- **Garment colour is often taken from the background.** On mannequin photos it picked the
  mannequin's grey (striped shirt read as plain grey). Garment type is reliable (31/33 in testing).
- **Licences.** Blender and MPFB are GPL-3.0. Running them on your own server is fine. If you
  publish the image itself, you must also offer their source. The MakeHuman assets are CC0;
  FashionSigLIP is Apache-2.0. See `docs/LICENSES.md`.
- The optional Qwen3-VL model (`LOCAL_MODEL`) is off in the image.
- onnxruntime's usage telemetry to Microsoft is switched off (`ORT_DISABLE_TELEMETRY=1`, set in the
  image and by `app/tryon/fashion.py`).
