"""
Add synthetic camera motion to a video (pan + shake + zoom).

Used for the headline robustness experiment: image-plane features (optical flow /
2D pose) are contaminated by this induced motion, while world-grounded features
(with camera estimation) should be near-invariant. Deterministic per output path.

    python -m research.wg_violence.add_camera_motion --in clip.mp4 --out clip_cam.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np


def _seed(name: str) -> np.random.RandomState:
    return np.random.RandomState(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))


def _motion_blur(img: np.ndarray, dx: float, dy: float, max_k: int = 15) -> np.ndarray:
    """Directional blur along the camera displacement (dx,dy) in pixels —
    approximates real handheld motion blur, which affine warps alone lack."""
    mag = math.hypot(dx, dy)
    k = int(min(max_k, max(1, round(mag))))
    if k < 3:
        return img
    kern = np.zeros((k, k), dtype=np.float32)
    cx = (k - 1) / 2
    ux, uy = (dx / mag, dy / mag) if mag > 0 else (1.0, 0.0)
    for t in np.linspace(-cx, cx, k * 2):
        x, y = int(round(cx + ux * t)), int(round(cx + uy * t))
        if 0 <= x < k and 0 <= y < k:
            kern[y, x] = 1.0
    kern /= max(kern.sum(), 1.0)
    return cv2.filter2D(img, -1, kern)


def add_camera_motion(in_path: str, out_path: str,
                      pan=0.06, zoom=0.08, shake=0.010, period=90,
                      blur=False) -> bool:
    """Warp each frame by a smooth pan+zoom plus per-frame jitter.

    pan/zoom/shake are fractions of frame size. period ~ frames per oscillation.
    blur=True adds directional motion blur proportional to per-frame camera
    displacement (realistic handheld; affine warp alone is too clean).
    """
    cap = cv2.VideoCapture(in_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if n <= 0 or w <= 0:
        cap.release()
        return False

    rng = _seed(Path(out_path).name)
    jitter = rng.uniform(-1, 1, size=(n + 2, 2))
    # smooth the jitter a little so it looks like handheld shake, not noise
    k = np.ones(5) / 5
    jitter[:, 0] = np.convolve(jitter[:, 0], k, mode="same")
    jitter[:, 1] = np.convolve(jitter[:, 1], k, mode="same")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    phase = rng.uniform(0, 2 * math.pi, size=3)

    i = 0
    prev_tx = prev_ty = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / max(period, 1)
        tx = pan * w * math.sin(2 * math.pi * t + phase[0]) + shake * w * jitter[i, 0]
        ty = pan * h * math.sin(2 * math.pi * t * 0.7 + phase[1]) + shake * h * jitter[i, 1]
        s = 1.0 + zoom * math.sin(2 * math.pi * t * 0.5 + phase[2])
        cx, cy = w / 2, h / 2
        M = np.array([[s, 0, tx + cx - s * cx],
                      [0, s, ty + cy - s * cy]], dtype=np.float32)
        warped = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if blur:
            warped = _motion_blur(warped, tx - prev_tx, ty - prev_ty)
        prev_tx, prev_ty = tx, ty
        writer.write(warped)
        i += 1

    cap.release()
    writer.release()
    return True


def perturb_list(list_path: str, out_dir: str, out_list: str,
                 pan=0.06, zoom=0.08, shake=0.010, blur=False) -> None:
    """Batch mode: {clip_id: src_path} -> perturbed copies + output mapping.
    Resumable (skips existing outputs)."""
    import json
    src_map = json.loads(Path(list_path).read_text())
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_map = {}
    for i, (cid, src) in enumerate(sorted(src_map.items()), 1):
        safe = cid.replace("/", "__")
        dst = out_dir_p / f"{safe}.mp4"
        if not dst.exists():
            ok = add_camera_motion(src, str(dst), pan=pan, zoom=zoom, shake=shake, blur=blur)
            if not ok:
                print(f"  FAILED {cid}", flush=True)
                continue
        out_map[cid] = str(dst)
        if i % 20 == 0 or i == len(src_map):
            print(f"  [{i}/{len(src_map)}] perturbed", flush=True)
    Path(out_list).write_text(json.dumps(out_map, indent=1))
    print(f"PERTURB_DONE -> {out_list} ({len(out_map)} clips)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help="single input video")
    ap.add_argument("--out", help="single output video")
    ap.add_argument("--list", help="batch: {clip_id: path} json")
    ap.add_argument("--out-dir", help="batch: output dir for perturbed videos")
    ap.add_argument("--out-list", help="batch: output mapping json")
    ap.add_argument("--pan", type=float, default=0.06)
    ap.add_argument("--zoom", type=float, default=0.08)
    ap.add_argument("--shake", type=float, default=0.010)
    ap.add_argument("--blur", action="store_true", help="add directional motion blur")
    args = ap.parse_args()
    if args.list:
        perturb_list(args.list, args.out_dir, args.out_list,
                     pan=args.pan, zoom=args.zoom, shake=args.shake, blur=args.blur)
    else:
        ok = add_camera_motion(args.inp, args.out, pan=args.pan, zoom=args.zoom,
                               shake=args.shake, blur=args.blur)
        print(f"{'wrote' if ok else 'FAILED'} {args.out}")


if __name__ == "__main__":
    main()
