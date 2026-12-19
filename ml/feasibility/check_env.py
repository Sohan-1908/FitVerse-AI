"""Phase 0 feasibility test for the FitVerse AI avatar pipeline.

Checks, on this machine:
  1. GPU: CUDA availability, VRAM, a quick fp16 benchmark and peak memory.
  2. MediaPipe Pose (heavy) + Face Landmarker: load time and inference time.
  3. Body proportions from pose world landmarks (the core of the commercially safe
     "landmarks + base body" avatar option). Optionally scaled by real height.
  4. Skin tone estimated from cheek/forehead pixels.

Usage (from the repo root):
  ml/.venv/Scripts/python ml/feasibility/check_env.py                       # GPU + model load only
  ml/.venv/Scripts/python ml/feasibility/check_env.py --image me.jpg --height 175

Use a full-body, front-facing photo in even lighting. Outputs go to ml/feasibility/out/
(git-ignored). Nothing leaves your machine except the one-time model downloads from
Google's official MediaPipe model bucket.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = Path(__file__).resolve().parent / "out"

MODEL_URLS = {
    "pose_landmarker_heavy.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

# MediaPipe Pose landmark indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
# Face mesh points on cheeks and forehead used to sample skin colour
SKIN_POINTS = [50, 280, 151, 101, 330]


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def ensure_model(name: str) -> Path:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / name
    if not path.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return path


def check_gpu() -> dict:
    section("GPU")
    import torch

    info: dict = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        print("CUDA not available - ML will run on CPU (slow for 3D reconstruction).")
        return info
    dev = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    info.update(
        device=dev.name,
        cuda=torch.version.cuda,
        vram_total_gb=round(total / 1e9, 2),
        vram_free_gb=round(free / 1e9, 2),
    )
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    info["fp16_tflops"] = round(20 * 2 * 4096**3 / dt / 1e12, 1)
    info["benchmark_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del a, b
    torch.cuda.empty_cache()
    for k, v in info.items():
        print(f"{k:>24}: {v}")
    return info


def load_landmarkers():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    section("MediaPipe models")
    t = time.perf_counter()
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model("pose_landmarker_heavy.task"))),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
    )
    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model("face_landmarker.task"))),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
    )
    load_s = round(time.perf_counter() - t, 2)
    print(f"mediapipe {mp.__version__}: pose(heavy) + face landmarker loaded in {load_s}s")
    return pose, face, {"mediapipe": mp.__version__, "load_s": load_s}


def dist(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) ** 0.5


def body_proportions(world, height_cm: float | None) -> dict:
    """Rough body measurements from 3D world landmarks (metres, hip-centred)."""
    w = world
    m = {
        "shoulder_width": dist(w[L_SH], w[R_SH]),
        "hip_width": dist(w[L_HIP], w[R_HIP]),
        "torso_length": (dist(w[L_SH], w[L_HIP]) + dist(w[R_SH], w[R_HIP])) / 2,
        "upper_arm": (dist(w[L_SH], w[L_EL]) + dist(w[R_SH], w[R_EL])) / 2,
        "forearm": (dist(w[L_EL], w[L_WR]) + dist(w[R_EL], w[R_WR])) / 2,
        "thigh": (dist(w[L_HIP], w[L_KN]) + dist(w[R_HIP], w[R_KN])) / 2,
        "shin": (dist(w[L_KN], w[L_AN]) + dist(w[R_KN], w[R_AN])) / 2,
    }
    # Nose-to-ankle span is roughly 0.87 of standing height (head top is above the nose).
    ankle_y = (w[L_AN].y + w[R_AN].y) / 2
    span = abs(ankle_y - w[NOSE].y)
    est_height_m = span / 0.87 if span else None
    out: dict = {"raw_m": {k: round(v, 3) for k, v in m.items()}, "estimated_height_m": est_height_m}
    if height_cm and est_height_m:
        scale = (height_cm / 100) / est_height_m
        out["scaled_cm"] = {k: round(v * scale * 100, 1) for k, v in m.items()}
        out["scale_factor"] = round(scale, 3)
    out["ratios"] = {
        "shoulder_to_hip": round(m["shoulder_width"] / m["hip_width"], 3) if m["hip_width"] else None,
        "leg_to_torso": round((m["thigh"] + m["shin"]) / m["torso_length"], 3) if m["torso_length"] else None,
    }
    return out


def skin_tone(rgb, face_lms) -> dict:
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    r = max(3, int(min(h, w) * 0.01))
    samples = []
    for i in SKIN_POINTS:
        x, y = int(face_lms[i].x * w), int(face_lms[i].y * h)
        patch = rgb[max(0, y - r) : y + r, max(0, x - r) : x + r].reshape(-1, 3)
        if len(patch):
            samples.append(patch)
    px = np.concatenate(samples).astype(np.uint8)
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    # Drop the brightest/darkest 15% (specular highlights, shadows) before taking the median.
    lo, hi = np.percentile(lab[:, 0], [15, 85])
    keep = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    med = np.median(keep if len(keep) else lab, axis=0).astype(np.uint8)
    rgb_med = cv2.cvtColor(med.reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
    return {
        "hex": "#{:02x}{:02x}{:02x}".format(*rgb_med),
        "lab": [int(v) for v in med],
        "pixels_sampled": int(len(px)),
    }


def analyse_image(path: Path, height_cm: float | None, pose, face) -> dict:
    import cv2
    import mediapipe as mp

    section(f"Image: {path.name}")
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise SystemExit(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result: dict = {"image_size": [rgb.shape[1], rgb.shape[0]]}

    t = time.perf_counter()
    pr = pose.detect(img)
    result["pose_ms"] = round((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    fr = face.detect(img)
    result["face_ms"] = round((time.perf_counter() - t) * 1000)

    annotated = bgr.copy()
    if pr.pose_landmarks:
        lms = pr.pose_landmarks[0]
        vis = [p.visibility or 0 for p in lms]
        result["pose_landmarks_visible"] = sum(v > 0.5 for v in vis)
        result["full_body_visible"] = all(vis[i] > 0.5 for i in (NOSE, L_SH, R_SH, L_HIP, R_HIP, L_AN, R_AN))
        result["body"] = body_proportions(pr.pose_world_landmarks[0], height_cm)
        for p in lms:
            cv2.circle(annotated, (int(p.x * bgr.shape[1]), int(p.y * bgr.shape[0])), 4, (255, 156, 124), -1)
    else:
        result["pose_landmarks_visible"] = 0
        print("No person detected.")

    if fr.face_landmarks:
        result["face_landmarks"] = len(fr.face_landmarks[0])
        result["skin_tone"] = skin_tone(rgb, fr.face_landmarks[0])
        for p in fr.face_landmarks[0][::8]:
            cv2.circle(annotated, (int(p.x * bgr.shape[1]), int(p.y * bgr.shape[0])), 1, (255, 140, 180), -1)
    else:
        result["face_landmarks"] = 0
        print("No face detected (use a closer, front-facing photo for skin tone and face shape).")

    OUT.mkdir(parents=True, exist_ok=True)
    out_img = OUT / f"{path.stem}_landmarks.jpg"
    cv2.imwrite(str(out_img), annotated)
    result["annotated_image"] = str(out_img)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, action="append", help="full-body or face photo (repeatable)")
    ap.add_argument("--height", type=float, help="your real height in cm, to scale measurements")
    args = ap.parse_args()

    report: dict = {"gpu": check_gpu()}
    pose, face, report["mediapipe"] = load_landmarkers()
    report["images"] = [analyse_image(p, args.height, pose, face) for p in (args.image or [])]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    section("Done")
    print(f"report: {OUT / 'report.json'}")
    if not args.image:
        print("Next: re-run with --image <full-body photo> --height <cm> to test body proportions and skin tone.")


if __name__ == "__main__":
    main()
