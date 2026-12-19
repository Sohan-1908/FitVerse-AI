# Licence register

FitVerse AI is a portfolio project that may become commercial later. Every model, dataset,
library and 3D asset must be listed here **before** it is used, with its licence and whether it
is safe for commercial use. Anything marked ❌ may only be used behind an optional, clearly
labelled "research" switch and must never ship in a commercial build.

| Component | Used for | Licence | Commercial OK? | Notes |
|---|---|---|---|---|
| React, Vite, React Router | Frontend | MIT | ✅ | |
| Three.js, React Three Fiber, drei | 3D viewer | MIT | ✅ | |
| MediaPipe Tasks (JS + Python) | Pose / face landmarks | Apache-2.0 | ✅ | |
| MediaPipe `pose_landmarker_*.task` models | Body landmarks | Apache-2.0 (Google model card) | ✅ | Re-check model card before release |
| MediaPipe `face_landmarker.task` model | Face landmarks | Apache-2.0 (Google model card) | ✅ | Re-check model card before release |
| FastAPI, Uvicorn, SQLModel, Pydantic | Backend | MIT / BSD | ✅ | |
| argon2-cffi, PyJWT, google-auth | Auth | MIT / Apache-2.0 | ✅ | |
| PyTorch | Optional research env (`ml/feasibility`), not used by the app | BSD-3 | ✅ | |
| OpenCV | Image processing | Apache-2.0 | ✅ | |
| NumPy | Geometry / image maths | BSD-3 | ✅ | |
| trimesh | Avatar mesh building + GLB export | MIT | ✅ | |
| Pillow | Image decoding / EXIF rotation | MIT-CMU (HPND) | ✅ | |
| python-multipart | Photo uploads | Apache-2.0 | ✅ | |
| MakeHuman system assets (base mesh, targets, skins, hair, eyes, eyebrows, eyelashes, clothes, shoes) | The avatar body and default outfit (`ml/blender/make_avatar.py`); the trainers and three long-sleeve tops of the garment library (the shirt or tee of the outfits `male_casualsuit02`, `male_casualsuit03`, `female_elegantsuit01`) | CC0 1.0 | ✅ | Downloaded by each developer into `ml/makehuman/` (git-ignored). Exported GLBs contain these assets, which CC0 allows without conditions |
| MPFB2 (MakeHuman plugin for Blender) v2.0.18 | Builds the avatar inside headless Blender | GPL-3.0-or-later | ✅ | Runs as a separate program; our code only starts Blender with a script and reads the GLB it writes, so the GPL does not extend to the app or to the avatars it outputs. If we ever ship MPFB itself, ship its source and licence with it |
| Blender | Headless 3D tool that runs MPFB | GPL-2.0-or-later | ✅ | Installed separately by each developer; not bundled. Output files are not covered by Blender's licence |
| MakeHuman community clothes packs shirts01, pants01, skirts01, dress01, shoes01 (2024 CC0 editions) | The 20 catalogue garments (`backend/app/garments/catalogue.json`) and their renders | CC0 1.0 (every item checked in each pack's `packs/*.json`) | ✅ | From `files.makehumancommunity.org/asset_packs/<pack>/<pack>_cc0.zip`, installed into `ml/makehuman/` (git-ignored). Authors credited per item in the catalogue and the app: MargaretToigo, Cortu, Joel Palmius, Elvaerwyn, namuhekam, culturalibre, frankyaye. One item in shoes01 is CC-BY (`culturalibre_heroine_boots_4`); it is not used |
| Marqo-FashionSigLIP (ONNX export) | Recognising the type of a photographed garment, and matching it to the closest library garment (`backend/app/tryon/`) | Apache-2.0 | ✅ | From `huggingface.co/Marqo/marqo-fashionSigLIP` (`onnx/vision_model.onnx`, `onnx/text_model.onnx`, `tokenizer.json`), downloaded into `ml/models/fashion-siglip/` (git-ignored). Fine-tuned from Google's ViT-B-16-SigLIP (Apache-2.0). Runs on the CPU; photos never leave the machine |
| ONNX Runtime | Runs the recognition model | MIT | ✅ | |
| Qwen3-VL-2B-Instruct (GGUF: `Qwen3VL-2B-Instruct-Q4_K_M.gguf` 1,107,409,952 bytes, sha256 `089d75c5…dca6c2ae`; `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` 445,053,216 bytes, sha256 `f9a68fab…e6725f9c82`) | Garment analysis (`backend/app/ai/garment_attributes.py`) and accessory picks with their reasons (`backend/app/ai/accessories.py`) | Apache-2.0 (Hugging Face licence tag of `Qwen/Qwen3-VL-2B-Instruct-GGUF`, not gated) | ✅ | Downloaded into `ml/models/qwen3-vl/` (git-ignored; checksums matched Hugging Face's). Runs locally; the garment photo never leaves the machine. Optional: without it the app uses FashionSigLIP's reading and rule-based accessory reasons |
| llama.cpp (release b13171, `llama-b13171-bin-win-vulkan-x64.zip`) | `llama-server`, which runs Qwen3-VL on the GPU (Vulkan) | MIT | ✅ | Unpacked into `ml/vendor/llama.cpp/` (git-ignored), started by the backend only when needed. Bundles `libomp.dll` (LLVM OpenMP: Apache-2.0 with LLVM exceptions, `LICENSE-LLVM-OpenMP` included) |
| Accessory catalogue (`backend/app/garments/accessories.json`) | The 30 accessories FitVerse recommends | Ours | ✅ | Generic items written for FitVerse: no brands, products, prices or images |
| Avaturn (avaturn.me), used by the user, not by the app | The user may make their avatar there and upload the exported GLB | Avaturn's own terms of use and privacy policy | ❓ | Not integrated: FitVerse only receives the GLB file. Read Avaturn's terms (commercial use, likeness, data retention) before relying on it in a release; the developer SDK/API is a paid plan |
| Hugging Face `tokenizers` | Text tokenizer for the recognition model | Apache-2.0 | ✅ | |
| Accessory 3D models (watches, bracelets, rings, chains, necklaces) | Worn on the avatar's looks | Ours | ✅ | Generated in Blender by our own code (`ml/blender/accessories_3d.py`), fitted to each avatar; no downloaded assets |
| Avatar body mesh (fallback) | Generated procedurally by our own code (`backend/app/avatar/mesh.py`) when Blender is missing | Ours | ✅ | |
| Face geometry | MediaPipe face-mesh topology (468 points) from the user's own photo | Apache-2.0 | ✅ | |

**Dev/test only (never shipped):** scikit-image (BSD-3, in the optional `ml/.venv`) and its bundled NASA
"astronaut" portrait (public domain) are used only as a local test image.

## Candidates under evaluation (not yet used)

| Component | Purpose | Licence | Commercial OK? |
|---|---|---|---|
| SMPL / SMPL-X body model | Research body reconstruction (option A) | Non-commercial research licence | ❌ |
| FLAME head model | Research face reconstruction (option A) | Non-commercial research licence | ❌ |
| HMR 2.0 / 4DHumans, SMPLer-X | Body-mesh regression | Code MIT/other, but depend on SMPL | ❌ (via SMPL) |
| DECA / EMOCA / MICA | Face reconstruction | Non-commercial | ❌ |
| FashionCLIP / CLIP | Garment matching (Phase 4) | Check per checkpoint | ⚠️ review |
