# Wearlens (FitVerse AI)

A virtual dressing room for shopping in a store. You make a 3D avatar of yourself **once**, then
photograph any garment in the store and see your avatar wearing it, in its colour, with outfit
and accessory suggestions you can like, compare and keep.

## How it works

1. **Avatar:** you make your avatar on [avaturn.me](https://avaturn.me/) from selfies and upload the
   two files it exports. About a minute later it's your avatar, reused on every visit.
2. **Capture:** you photograph a garment with your phone (or upload a photo).
3. **Recognise:** the app cuts the garment out of the photo, works out what it is (shirt, jeans,
   dress, trainers…), its colour and whether it's plain or printed.
4. **Try on:** headless Blender puts the closest 3D garment from the library on your avatar, dyed
   to the photo's colour (about 20 seconds).
5. **Looks:** a stylist suggests five outfits around it, with accessories, each with a short reason.
   Like the ones you want and compare them side by side in the Looks tab.

Everything runs on the CPU (no GPU needed) and uses free, open-source tools and CC0 assets. The
details are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

| Layer | Tools |
|---|---|
| Frontend | React + TypeScript + Vite, React Router, Three.js / React Three Fiber |
| Backend | Python 3.12, FastAPI, SQLModel + SQLite, argon2 passwords, JWT session cookie, optional Google sign-in |
| Recognition | Marqo-FashionSigLIP (ONNX, CPU), OpenCV |
| 3D | Headless Blender 5.3 with MPFB2 and the MakeHuman CC0 assets |
| Optional | Qwen3-VL-2B through llama.cpp, to rank looks and write their reasons (`LOCAL_MODEL`) |

## Try it free (GitHub Codespaces)

On GitHub: **Code → Codespaces → Create codespace on main**. The terminal builds and starts the app
(about 10 minutes the first time) and prints an `https://…app.github.dev` address to open. Stop the
codespace when you're done: free accounts get a limited number of hours a month.

## Run it on a server (Docker)

One image holds the website, the API and the whole Blender pipeline. On a Linux server (4 cores,
8 GB RAM, x86-64) with a domain pointed at it:

```bash
echo "SITE_DOMAIN=fitverse.example.com" > .env
docker compose up -d --build
```

Caddy gets the HTTPS certificate by itself. See [docs/DEPLOY.md](docs/DEPLOY.md) for server size,
backups, updates and the current limits.

## Run it locally (Windows)

Needs Node 20+ and Python 3.12. Then once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Install Blender, MPFB2, the MakeHuman assets and the recognition model as described in
[ml/README.md](ml/README.md) (on Linux too: it lists the system packages). Then start both servers:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
```

Open http://localhost:5173. Browsers only allow the camera over HTTPS on other addresses, so to
test on a phone run `npm run dev:https` in `frontend/` and open `https://<laptop-LAN-IP>:5173`
(accept the self-signed certificate once). `scripts\serve.ps1` puts the laptop's copy online through
a Cloudflare tunnel.

**Settings** go in `backend/.env` (copy `backend/.env.example`). The main ones:
`GOOGLE_CLIENT_ID` for Google sign-in (add your site's address to its authorised JavaScript
origins), `LOCAL_MODEL` (`auto` or `off`), and `GARMENTS_AUTOBUILD=false` to skip rendering the
garment library at startup.

## Project layout

```
frontend/   React app (the dev server proxies /api to the backend)
backend/    FastAPI app and its tests
ml/         The Blender pipeline (ml/blender/) and its setup notes; models and Blender add-ons are
            downloaded here, git-ignored
data/       Runtime data: database, avatars, try-ons, garment renders (git-ignored, never commit)
docs/       How it works, deployment, design history, licence register
scripts/    Windows setup/dev/serve scripts, the Codespaces start script, logo generator, qa/ test runs
deploy/     Caddy config for the Docker setup
```

## Tests

```bash
cd backend && .venv/bin/python -m pytest -q          # Windows: .\.venv\Scripts\python -m pytest -q
cd frontend && npm run lint && npm run build
```

GitHub Actions runs both on every pull request and every push to main.

## Known limits

- The 3D garment is the closest one in the library (33 garments), not a copy of the photographed
  one. Stripes are copied; other prints come out in the main colour.
- The colour is sometimes taken from the background (a mannequin's grey) instead of the garment.
- On Avaturn avatars the collar rebuilt round the neck can look uneven.
- One Blender job runs at a time, so on a small server visitors queue for their try-ons.

## Privacy

Face and body data are sensitive. Avaturn handles the selfies; Wearlens only gets the avatar files
you upload. Store photos may show other shoppers, so they're deleted as soon as the garment is cut
out. Everything else stays in `data/` on the machine or server running the app and is never used
for training. The "Your data" page (click your name in the top bar) shows what is kept, downloads a
copy (`GET /api/account/export`) and deletes the account with every file (`DELETE /api/account`).
Model and asset licences are in [docs/LICENSES.md](docs/LICENSES.md).
