"""
Visual output of the WG pipeline: video frames + recovered 3D bodies.

For a clip, runs the same pipeline as extract_multi (top-2 tracks, GVHMR per
track) but also keeps the CAMERA-frame joints, projects them onto the frames,
and renders a two-row composite:
  row 1: real video frames with projected per-person skeletons overlaid
  row 2: the recovered world-frame 3D skeletons at the same instants (3D view)

    python tools/violence/viz_overlay.py --video <path> --out <png> [--label "..."]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_multi import build_model, get_top_k_tracks, make_smplx_cache
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F401
from hmr4d.utils.preproc import Extractor, VitPoseExtractor
from hmr4d.utils.preproc.tracker import Tracker
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.video_io_utils import get_video_lwh, read_video_np

# SMPL kinematic tree (24 joints)
BONES = [(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),
         (9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),
         (19,21),(20,22),(21,23)]
COLORS = [(214, 120, 42), (52, 104, 235), (90, 175, 27), (164, 123, 232)]  # BGR per person
COLORS_MPL = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]


@torch.no_grad()
def run(video_path, out_png, label="", args_k=2):
    model, _ = build_model()
    vitpose, feat = VitPoseExtractor(), Extractor()
    smplx_cache = make_smplx_cache("inputs/checkpoints/body_models")
    tracker = Tracker()

    L, W, H = get_video_lwh(video_path)
    tracks = get_top_k_tracks(tracker, video_path, L, k=args_k)
    assert tracks, "no tracks"
    K_full = estimate_K(W, H).repeat(L, 1, 1)
    cam_angvel = compute_cam_angvel(torch.eye(3).repeat(L, 1, 1))
    smplx = smplx_cache(L)

    j2d_list, j3dw_list = [], []
    for bbx_xyxy in tracks:
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        data = {"length": torch.tensor(L), "bbx_xys": bbx_xys,
                "kp2d": vitpose.extract(video_path, bbx_xys),
                "K_fullimg": K_full, "cam_angvel": cam_angvel,
                "f_imgseq": feat.extract_video_features(video_path, bbx_xys)}
        pred = model.predict(data, static_cam=True)
        for src, dst in [("smpl_params_incam", j2d_list), ("smpl_params_global", j3dw_list)]:
            gp = {k: v.cpu().float() for k, v in pred[src].items()}
            out = smplx(global_orient=gp["global_orient"], body_pose=gp["body_pose"],
                        betas=gp["betas"], transl=gp["transl"])
            J = out.joints.cpu().numpy()[:, :24, :]
            if src == "smpl_params_incam":
                Km = K_full[0].numpy()
                uv = J @ Km.T
                dst.append(uv[..., :2] / np.clip(uv[..., 2:3], 1e-6, None))
            else:
                dst.append(J)

    frames = read_video_np(video_path)
    ts = [int(r * (L - 1)) for r in (0.05, 0.35, 0.65, 0.95)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 5.6))
    for i, t in enumerate(ts):
        # row 1: frame + projected skeletons
        ax = fig.add_subplot(2, 4, i + 1)
        img = frames[t].copy()
        for pi, j2d in enumerate(j2d_list):
            for a, b in BONES:
                pa, pb = j2d[t, a], j2d[t, b]
                if np.isfinite(pa).all() and np.isfinite(pb).all():
                    cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)),
                             COLORS[pi % 4], 2, cv2.LINE_AA)
            for a in range(24):
                p = j2d[t, a]
                if np.isfinite(p).all():
                    cv2.circle(img, tuple(p.astype(int)), 2, (255, 255, 255), -1)
        ax.imshow(img[..., ::-1] if img.shape[-1] == 3 else img)
        ax.set_title(f"t = {t/30:.1f}s", fontsize=9)
        ax.axis("off")

        # row 2: world-frame 3D skeletons
        ax3 = fig.add_subplot(2, 4, 4 + i + 1, projection="3d")
        for pi, j3 in enumerate(j3dw_list):
            J = j3[t]
            for a, b in BONES:
                ax3.plot(*zip(J[a][[0, 2, 1]], J[b][[0, 2, 1]]),
                         color=COLORS_MPL[pi % 4], lw=1.6)
        allj = np.concatenate([j3[t] for j3 in j3dw_list])
        cx, cz = allj[:, 0].mean(), allj[:, 2].mean()
        ax3.set_xlim(cx - 1.3, cx + 1.3)
        ax3.set_ylim(cz - 1.3, cz + 1.3)
        ax3.set_zlim(0, 2.0)
        ax3.view_init(elev=12, azim=-70)
        ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
        ax3.set_box_aspect((1.3, 1.3, 1.0))
        if i == 0:
            ax3.set_zlabel("up (m)", fontsize=7)

    fig.suptitle(f"{Path(video_path).stem}   {label}", fontsize=11)
    fig.text(0.02, 0.72, "input video +\nprojected 3D bodies", fontsize=8,
             rotation=90, va="center")
    fig.text(0.02, 0.28, "recovered world-frame\n3D motion (metric)", fontsize=8,
             rotation=90, va="center")
    fig.tight_layout(rect=(0.03, 0, 1, 0.96))
    fig.savefig(out_png, dpi=150)
    print("wrote", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--k", type=int, default=2)
    args = ap.parse_args()
    run(args.video, args.out, args.label, args_k=args.k)
