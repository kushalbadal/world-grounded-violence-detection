"""
Bridge: GVHMR output -> world-frame 3D joints -> world-grounded features.

GVHMR's demo saves `hmr4d_results.pt` containing `smpl_params_global` (SMPL-X
pose/shape/translation in the gravity-aligned world frame). This module forwards
those params through the SMPL-X body model to obtain world-frame 3D joints, then
calls wg_features.extract().

Run inside the `gvhmr` conda env (needs smplx + the SMPL-X body model).

Single-person now (matches GVHMR's demo). MULTI-PERSON (the paper's core, and the
feasibility gate's key question) is the documented extension below: run GVHMR per
YOLO+ByteTrack track and pass the list of per-person joint trajectories — they are
already in one shared world frame, so wg_features handles the rest unchanged.

    conda activate gvhmr
    python gvhmr_runner.py --results outputs/.../hmr4d_results.pt \
        --smplx ~/Documents/cvpr/GVHMR/inputs/checkpoints/body_models/smplx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# SMPL 24-joint subset produced by SMPL-X's first 24 body joints (pelvis..wrists),
# which matches the indices in wg_features.J.
from .wg_features import extract, WGFeatures


def smplx_params_to_world_joints(smpl_params_global: dict, smplx_model) -> np.ndarray:
    """Forward SMPL-X global params -> (T, J, 3) world-frame joints (meters, y-up).

    smpl_params_global keys (GVHMR): global_orient, body_pose, betas, transl
    (transl already places the person in the world frame).
    """
    import torch
    with torch.no_grad():
        out = smplx_model(
            global_orient=_t(smpl_params_global["global_orient"]),
            body_pose=_t(smpl_params_global["body_pose"]),
            betas=_t(smpl_params_global["betas"]),
            transl=_t(smpl_params_global["transl"]),
        )
        joints = out.joints.cpu().numpy()      # (T, Jx, 3), SMPL-X joint set
    return joints[:, :24, :]                    # first 24 ~ SMPL body joints


def _t(x):
    import torch
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    return x if x.ndim == 2 or x.ndim == 1 or x.ndim == 3 else x


def load_smplx(smplx_dir: str, n_frames: int):
    import torch
    import smplx as smplx_lib
    model = smplx_lib.create(
        model_path=smplx_dir, model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True, batch_size=n_frames,
    )
    return model.eval()


def features_from_results(results_path: str, smplx_dir: str, fps: float = 30.0) -> WGFeatures:
    """Single-person: GVHMR results file -> WGFeatures."""
    import torch
    pred = torch.load(results_path, map_location="cpu")
    gp = pred["smpl_params_global"]
    n = len(gp["transl"])
    smplx_model = load_smplx(smplx_dir, n)
    joints = smplx_params_to_world_joints(gp, smplx_model)   # (T,24,3)
    return extract([joints], fps=fps)


# ── MULTI-PERSON extension (paper core) ────────────────────────────────────
# To handle the ≥2 people in a violent scene:
#   1. Track people across frames (YOLOv8 + ByteTrack) -> per-track bbox sequences.
#   2. Run GVHMR preprocessing/prediction per track -> per-track smpl_params_global.
#      All tracks share the SAME camera/world estimate, so their trajectories live
#      in ONE gravity-aligned world frame (this is exactly why GVHMR helps here).
#   3. Convert each track to joints (this module) -> list[(T,24,3)].
#   4. extract(list_of_tracks) -> interaction features unchanged.
# The feasibility gate tells us how well GVHMR + tracking recovers multiple people
# on real clips before we build the full per-track pipeline.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="hmr4d_results.pt from GVHMR demo")
    ap.add_argument("--smplx", required=True, help="dir containing SMPLX_NEUTRAL.npz")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    feats = features_from_results(args.results, args.smplx, args.fps)
    print("World-grounded features:")
    for k, v in feats.to_dict().items():
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
