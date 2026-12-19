# FitVerse AI — audit against the free-first stylist specification (2026-12-11)

Checked by reading the code (backend, Blender pipeline, frontend), the licence register
(`docs/LICENSES.md`) and the machine itself. Nothing was changed for this audit.

**Machine:** NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM (driver 610.78) · 16 GB RAM ·
Intel Core i5-13420H · 76 GB free on C:.

## 1. Features that already work

| Area | What exists | Where |
|---|---|---|
| Avatar | Avaturn avatar made on avaturn.me (free web app), exported GLB uploaded once, saved and reused every session; arms lowered, idle motion kept; the user's own Avaturn outfit exports become try-on pieces | `avatar/avaturn.py`, `garments/wardrobe.py`, `routers/avatars.py` |
| Capture | Photo or camera capture with a guide box; GrabCut cut-out (OpenCV, no model) | `pages/CaptureGarment.tsx`, `tryon/recognise.py` |
| Garment recognition | Marqo-FashionSigLIP (ONNX, CPU, Apache-2.0, already installed): kind (with a confidence and the user can correct it), sleeve length, leg length, style (sport/casual/smart), fit, waist, hems, printed or plain; colours by k-means in Lab (main colour + palette); stripes, prints, side stripes, drawstring colour and a striped top's neckband and cuff colours read from the photo | `tryon/recognise.py`, `tryon/fashion.py` |
| Try-on on the avatar | The closest 3D garment of that kind, from the user's own Avaturn outfits first, dyed to the photo's colour and printed with its stripes/print, built on the saved avatar in headless Blender; tuck in/out, sleeves full/rolled | `tryon/__init__.py`, `ml/blender/avaturn_avatar.py` |
| Recommendations | Rule-based, explainable compatibility scoring in Python: colour harmony (Lab), contrast, print → plain partners, formality, style, skin tone; three distinct looks plus "basics", no duplicate pieces or repeated colours where avoidable; each look rebuilt on the same avatar with the same photographed garment | `tryon/stylist.py` |
| Explanations | A one-line reason per look, written from templates from the chosen pieces only (cannot invent products) | `stylist._reason` |
| UI | Try-on page: cut-out of the garment, kind + confidence + "not right?" picker, colour, the 3D avatar (rotate, zoom, close-ups), look strip to switch looks, reasons, accessories in words, save look; saved looks page with compare; account export/delete | `pages/TryOnPage.tsx`, `pages/LooksPage.tsx`, `pages/AccountPage.tsx` |
| Viewer | Three.js / React Three Fiber, #858585 grey studio, three-point lighting (key, fill, rim) riding with the camera, ground shadow only | `components/AvatarViewer.tsx` |
| Engineering | FastAPI + SQLModel (SQLite), settings from `backend/.env`, no secrets in the frontend, models loaded lazily and cached, recognition results stored per try-on, 111 backend tests | `config.py`, `tests/` |

## 2. Missing compared with the specification

1. **Vision-language garment analysis (Qwen3-VL)** — not integrated. Missing attributes: collar
   type, fabric appearance, formality level, occasions, a named secondary colour; per-attribute
   confidence (today only the kind has one; other attributes are left empty when unclear, which
   is the "unknown" behaviour the spec asks for, but not reported as such).
2. **Structured JSON output** in the spec's shape — the data exists in `TryOn.details`, but not as
   one documented JSON with confidences.
3. **Local LLM stylist (Qwen3)** — not integrated; reasons are templates.
4. **Accessories as real items** — sunglasses, watches, rings, bracelets are named in words only
   ("Finish it with a silver ring…"). They are not catalogue items and not worn by the avatar. By
   the spec's rule ("retrieve from an actual catalogue, never invent"), this is the biggest gap.
5. **3D accessories on the avatar** — none (only the belt from the user's own shirt-and-jeans
   outfit, used with tucked trousers).
6. **Embedding-based compatibility** — FashionSigLIP is used to recognise and match, not to score
   how pieces go together.
7. **Original photo** — deliberately deleted after the cut-out is made (shop photos often show other
   people); the cut-out (the photo's own pixels, background removed) is kept and shown. The spec
   asks to keep the original: this needs your decision (privacy vs. completeness).
8. **"3D stand-in" labelling** — the page does not say plainly that the 3D garment is a library
   garment matched and dyed to the photo, not a reconstruction of it.
9. **Test matrix** — only the striped T-shirt (and earlier tees, track pants, cargos) have been
   tested end to end. The red full-sleeve shirt, black hoodie, blue jeans and beige trousers need
   your photos.

## 3. Incorrect or incomplete AI integrations

- Accessory suggestions are generic phrases, not catalogue items (see 2.4).
- FashionCLIP is still listed as "⚠️ review" in `LICENSES.md`; it is not used.
- The garment shown in 3D is the closest library garment, dyed and printed — honest, but the UI
  wording should say so (2.8).
- Confidence is reported for the kind only.

## 4. Paid API dependencies

**None found.** No Gemini, OpenAI, Anthropic, Replicate or other paid inference calls, and no API
keys in the code or frontend.

- Google sign-in is optional and free (an OAuth client ID).
- **Avaturn:** the app does not call Avaturn. The user makes the avatar on avaturn.me and uploads
  the GLB. Avaturn's embedded creator / developer SDK is a paid plan, and it is not used. Avaturn's
  terms (commercial use, likeness, data retention) are still unread: ❓ before any release.

## 5–7. Proposed free models and dependencies, licences, memory

| Component | Purpose | Licence | Commercial | Size / memory | Status |
|---|---|---|---|---|---|
| llama.cpp `llama-server` (prebuilt Windows CUDA build) | Runs GGUF models locally as an HTTP server: one model at a time, unloaded when idle; the same URL can point at another machine you control | MIT | ✅ | binary a few hundred MB | Not downloaded |
| Qwen3-VL-2B-Instruct (GGUF, Q4_K_M + vision projector) | Garment attributes as JSON; can also write the stylist's text, so only **one** model is needed | Apache-2.0 | ✅ | ≈1–2 GB files; expected to fit 4 GB VRAM, **not yet measured** | Not downloaded |
| Qwen3-4B-Instruct-2507 (GGUF Q4_K_M) | Optional better stylist text | Apache-2.0 | ✅ | ≈2.5 GB file; fits 4 GB VRAM with a short context or offloads to CPU, **not yet measured** | Optional, later |
| Marqo-FashionSigLIP (already installed) | Embedding compatibility between pieces | Apache-2.0 | ✅ | runs on CPU now | Reuse; no new download |
| MODA (HopitAI) checkpoints | Possible upgrade of the embedding model | MIT on the HF model cards | ✅ | ≈0.2–0.8 GB | Evaluate only if SigLIP is not good enough |
| FashionCLIP (patrickjohncyh) | Alternative embeddings | `license: mit` on the model card (CLIP base) | ✅ | ≈0.6 GB | Not needed: FashionSigLIP already covers it |

Licences above are from the model cards and listings found on 2026-12-11; each one's LICENSE file
is to be checked again on the official repository at download time and entered in `LICENSES.md`.
No new Python package is needed: the backend talks to `llama-server` over HTTP with `requests`.

## 8. What cannot be done automatically with current assets

- **A true 3D copy of the photographed garment.** There is no free tool that turns one photo into
  an accurate, fitted, rigged 3D garment on a 4 GB laptop. Today's approach (closest real 3D
  garment, dyed, with the photo's print and trims) is the honest practical option; it will be
  labelled as such. Research directions (image-to-sewing-pattern, then simulate in Blender) exist,
  but their licences and hardware needs must be checked one by one before any use.
- **3D accessories** need assets. Free option: model simple ones ourselves in Blender (watch,
  bracelet, ring, sunglasses, chain) — our own work, no licence questions — and attach them to the
  Avaturn skeleton (wrist, finger, head, neck bones).
- **Product variety** is limited to what exists in 3D: the user's own Avaturn outfit exports
  (8 outfits, 7 pairs of shoes) and 24 MakeHuman CC0 garments, dyed to colours. "Beige chinos" is a
  dyed trouser, not a separate chino model.

## 9. Stages and complexity

| Stage | Work | Complexity |
|---|---|---|
| 1 | Local model runner (`llama-server`) behind a small, swappable client; Qwen3-VL-2B garment attributes as JSON with confidences and "unknown"; cached per try-on; falls back to today's SigLIP recognition when the model is off or fails; measured time and VRAM | Medium |
| 2 | Grounded stylist text: the model gets only the chosen pieces and may only talk about them; its answer is checked and the template reason is used if it fails | Medium |
| 3 | Accessory catalogue and 3D accessories: model watch, bracelet, ring, sunglasses in Blender; attach to bones; the recommender picks them from the catalogue by style, formality and colour | High |
| 4 | Embedding compatibility term (FashionSigLIP), occasion/formality filters; try-on page shows the attributes, the "3D stand-in" label, and each look's accessories | Medium |
| 5 | Test matrix with the five garments; check every look and option | Medium (needs your photos) |

## 10. Anything requiring paid infrastructure

Nothing in the plan. The only paid path nearby is Avaturn's developer SDK (embedding the avatar
creator in the app), which is not used and not needed: the GLB upload stays.
