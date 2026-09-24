"""
Headline experiment (WG side): are world-grounded features robust to camera motion?

For each clip we compute WG features three ways:
  orig            : original clip, static camera
  pert_corrected  : + synthetic camera motion, camera ESTIMATED (SimpleVO) & removed
  pert_uncorrected: + synthetic camera motion, NO estimation (control)

Claim: drift(orig -> pert_corrected) << drift(orig -> pert_uncorrected), i.e.
camera estimation restores invariance. Perturbed videos are also saved so the 2D
baseline can be measured on them (base env) for the full WG-vs-2D comparison.

    conda activate gvhmr && cd ~/Documents/cvpr/GVHMR
    python tools/violence/exp_camera_robustness.py --clips <c1> <c2> ... --out outputs/cam_robust.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_multi import build_model, extract_video, make_smplx_cache
from hmr4d.utils.preproc import Extractor, VitPoseExtractor

# Root of this repository, so `wg_violence` is importable from the GVHMR env.
# Override with the WGVD_ROOT environment variable.
PROJECT = os.environ.get("WGVD_ROOT", str(Path(__file__).resolve().parents[1]))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
from research.wg_violence.add_camera_motion import add_camera_motion  # noqa: E402


def rel_drift(orig: np.ndarray, other: np.ndarray) -> float:
    """Median per-feature relative change (robust to scale)."""
    denom = np.abs(orig) + 1.0
    return float(np.median(np.abs(other - orig) / denom))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/cam_robust.json")
    ap.add_argument("--pert-dir", default="outputs/perturbed")
    ap.add_argument("--bm", default="inputs/checkpoints/body_models")
    args = ap.parse_args()

    Path(args.pert_dir).mkdir(parents=True, exist_ok=True)
    model, _ = build_model()
    vitpose, feat = VitPoseExtractor(), Extractor()
    smplx_cache = make_smplx_cache(args.bm)

    results = []
    for clip in args.clips:
        name = Path(clip).stem
        pert = str(Path(args.pert_dir) / f"{name}_cam.mp4")
        add_camera_motion(clip, pert)
        try:
            f_orig, _, n0 = extract_video(clip, model, vitpose, feat, smplx_cache, static_cam=True)
            f_corr, _, n1 = extract_video(pert, model, vitpose, feat, smplx_cache, static_cam=False)
            f_unc,  _, n2 = extract_video(pert, model, vitpose, feat, smplx_cache, static_cam=True)
        except Exception as e:
            print(f"  {name}: FAILED {type(e).__name__}: {e}")
            continue
        if not (f_orig and f_corr and f_unc):
            print(f"  {name}: a track failed (n={n0},{n1},{n2}); skipping")
            continue
        vo, vc, vu = f_orig.vector(), f_corr.vector(), f_unc.vector()
        d_corr = rel_drift(vo, vc)
        d_unc = rel_drift(vo, vu)
        print(f"  {name:22s} drift corrected={d_corr:.3f}  uncorrected={d_unc:.3f}  "
              f"({'ROBUST' if d_corr < d_unc else 'no gain'})")
        results.append({"clip": name, "perturbed": pert,
                        "drift_corrected": d_corr, "drift_uncorrected": d_unc,
                        "orig": vo.tolist(), "corrected": vc.tolist(), "uncorrected": vu.tolist()})

    if results:
        dc = np.mean([r["drift_corrected"] for r in results])
        du = np.mean([r["drift_uncorrected"] for r in results])
        print(f"\nMEAN drift: corrected={dc:.3f}  uncorrected={du:.3f}  "
              f"=> camera estimation cuts drift {du/max(dc,1e-6):.1f}x")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
