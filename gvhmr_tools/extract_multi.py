"""
Multi-person world-grounded feature extraction for violence detection.

GVHMR's demo models a single (top) track. Violence is interactional, so we run
recovery for the top-K tracks and express them in ONE shared, gravity-aligned
world frame (GVHMR uses the same camera estimate for all), then compute
world-grounded interaction features (proximity, closing velocity, contact, plus
per-person limb kinematics / falls).

Run in the `gvhmr` env, from the GVHMR repo root:

    python tools/violence/extract_multi.py --video <path> [--out <feats.pt>] [--k 4]

Design notes:
- Tracks come from the same YOLO tracker GVHMR uses; we take the top-K by size
  and interpolate/smooth each exactly like get_one_track.
- Static camera by default (-s equivalent); all tracks share K and cam_angvel.
- If no usable track is found, returns n_tracks=0 so the caller can fall back to
  2D/appearance features (the tracking-failure case seen on some non-violent CCTV).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import initialize_config_module, compose
import hydra

from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F401  (registers model/gvhmr/gvhmr_pl_demo)
from hmr4d.utils.preproc import Extractor, VitPoseExtractor, SimpleVO
from hmr4d.utils.preproc.tracker import Tracker

# ── perf: cache the decoded video across get_batch calls ──────────────────
# get_batch() re-reads the FULL video from disk on every call (once per track
# for ViTPose and again per track for HMR2 features). A 1-entry memo keyed by
# (path, scale) makes all calls within a clip reuse one decode.
from hmr4d.utils.preproc import vitfeat_extractor as _vfe

_orig_read_video_np = _vfe.read_video_np
_VIDEO_CACHE: dict = {}


def _cached_read_video_np(path, scale=1.0, **kw):
    key = (str(path), scale)
    if _VIDEO_CACHE.get("key") != key:
        _VIDEO_CACHE["key"] = key
        _VIDEO_CACHE["val"] = _orig_read_video_np(path, scale=scale, **kw)
    return _VIDEO_CACHE["val"]


_vfe.read_video_np = _cached_read_video_np
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.seq_utils import (
    get_frame_id_list_from_mask, linear_interpolate_frame_ids,
    frame_id_to_mask, rearrange_by_mask,
)
from hmr4d.utils.net_utils import moving_average_smooth
from hmr4d.utils.video_io_utils import get_video_lwh

# world-grounded features live in the violence project
# Root of this repository, so `wg_violence` is importable from the GVHMR env.
# Override with the WGVD_ROOT environment variable.
PROJECT = os.environ.get("WGVD_ROOT", str(Path(__file__).resolve().parents[1]))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
from research.wg_violence.wg_features import extract as extract_wg  # noqa: E402


def get_top_k_tracks(tracker, video_path, L, k=4, min_frac=0.2, verbose=True):
    """Return a list of (L,4) interpolated+smoothed bbx_xyxy tensors for the
    top-k tracks by size, keeping only tracks seen in >= min_frac of frames."""
    history = tracker.track(video_path)
    id_to_frame_ids, id_to_bbx_xyxys, id_sorted = tracker.sort_track_length(history, video_path)
    if verbose:
        fr = [(int(t), round(len(id_to_frame_ids[t]) / L, 2)) for t in id_sorted[:8]]
        print(f"  [tracks] {len(id_sorted)} raw tracks; top coverage (id,frac): {fr}")
    tracks = []
    for tid in id_sorted[:k]:
        frame_ids = torch.tensor(id_to_frame_ids[tid])
        if len(frame_ids) < int(min_frac * L):
            continue
        bbx = torch.tensor(id_to_bbx_xyxys[tid])
        mask = frame_id_to_mask(frame_ids, L)
        bbx_full = rearrange_by_mask(bbx, mask)                       # (L,4), 0 for missing
        bbx_full = linear_interpolate_frame_ids(bbx_full, get_frame_id_list_from_mask(~mask))
        bbx_full = moving_average_smooth(bbx_full, window_size=5, dim=0)
        bbx_full = moving_average_smooth(bbx_full, window_size=5, dim=0)
        tracks.append(bbx_full)
    return tracks


def build_model():
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=["video_name=_mp", "static_cam=True"])
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    return model.eval().cuda(), cfg


@torch.no_grad()
def extract_video(video_path, model, vitpose, feat, smplx_cache, static_cam=True, k=4,
                  tracker=None):
    """Video -> (WGFeatures, list of per-track world joints (L,24,3), n_tracks).

    static_cam=True assumes a fixed camera. static_cam=False estimates camera
    motion via SimpleVO and removes it — required for the camera-robustness
    experiment so induced camera motion is not mistaken for person motion.
    Pass a shared `tracker` to avoid reloading YOLO weights per clip."""
    L, W, H = get_video_lwh(video_path)
    own_tracker = tracker is None
    if own_tracker:
        tracker = Tracker()
    tracks = get_top_k_tracks(tracker, video_path, L, k=k)
    if own_tracker:
        del tracker
    if not tracks:
        return None, [], 0

    K_fullimg = estimate_K(W, H).repeat(L, 1, 1)
    if static_cam:
        R_w2c = torch.eye(3).repeat(L, 1, 1)
    else:
        vo = SimpleVO(video_path, scale=0.5, step=8, method="sift", f_mm=None)
        traj = vo.compute()                                # (L,4,4) numpy
        R_w2c = torch.from_numpy(traj[:, :3, :3]).float()
    cam_angvel = compute_cam_angvel(R_w2c)

    smplx_model = smplx_cache(L)
    joints_list = []
    for bbx_xyxy in tracks:
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        kp2d = vitpose.extract(video_path, bbx_xys)
        f_imgseq = feat.extract_video_features(video_path, bbx_xys)
        data = {
            "length": torch.tensor(L), "bbx_xys": bbx_xys, "kp2d": kp2d,
            "K_fullimg": K_fullimg, "cam_angvel": cam_angvel, "f_imgseq": f_imgseq,
        }
        pred = model.predict(data, static_cam=static_cam)
        gp = {kk: vv.cpu().float() for kk, vv in pred["smpl_params_global"].items()}
        out = smplx_model(global_orient=gp["global_orient"], body_pose=gp["body_pose"],
                          betas=gp["betas"], transl=gp["transl"])
        joints_list.append(out.joints.cpu().numpy()[:, :24, :])

    feats = extract_wg(joints_list, fps=30.0)
    return feats, joints_list, len(joints_list)


def make_smplx_cache(bm_dir):
    """Return a function L -> cached SMPLX model with batch_size L (per unique L)."""
    import smplx
    cache = {}
    def get(L):
        if L not in cache:
            cache[L] = smplx.create(model_path=bm_dir, model_type="smplx",
                                    gender="neutral", use_pca=False, batch_size=L).eval()
        return cache[L]
    return get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None, help="save features+joints .pt here")
    ap.add_argument("--k", type=int, default=4, help="max people to model")
    ap.add_argument("--bm", default="inputs/checkpoints/body_models",
                    help="dir containing smplx/SMPLX_NEUTRAL.npz")
    args = ap.parse_args()

    model, _ = build_model()
    vitpose = VitPoseExtractor()
    feat = Extractor()
    smplx_cache = make_smplx_cache(args.bm)

    feats, joints, n = extract_video(args.video, model, vitpose, feat, smplx_cache, k=args.k)
    print(f"\n=== {Path(args.video).name}: {n} people modeled ===")
    if feats is None:
        print("  no usable track -> caller should fall back to 2D/appearance features")
        return
    for kk, vv in feats.to_dict().items():
        print(f"  {kk:22s} {vv:.3f}" if isinstance(vv, float) else f"  {kk:22s} {vv}")

    if args.out:
        torch.save({"features": feats.to_dict(),
                    "feature_vector": feats.vector(),
                    "joints": joints, "n_tracks": n,
                    "video": str(args.video)}, args.out)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
