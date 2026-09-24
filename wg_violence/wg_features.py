"""
World-grounded interaction features for violence detection.

Input: per-person 3D joint trajectories in a SHARED, gravity-aligned world frame
(meters, y-up), as recovered by GVHMR. Output: a metric, camera-motion-invariant
feature vector describing the interaction. This is the scientific core of the
paper; it is pure NumPy and unit-testable with synthetic trajectories (no GVHMR
or GPU needed) — see selftest.py.

Joint convention: SMPL 24-joint order by default (configurable). Trajectories are
arrays of shape (T, J, 3). Camera motion does not appear here by construction:
everything is defined in the world frame.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

# SMPL 24-joint indices we use.
J = dict(pelvis=0, l_hip=1, r_hip=2, l_knee=4, r_knee=5, l_ankle=7, r_ankle=8,
         neck=12, head=15, l_shoulder=16, r_shoulder=17, l_elbow=18, r_elbow=19,
         l_wrist=20, r_wrist=21)
WRISTS = [J["l_wrist"], J["r_wrist"]]
ANKLES = [J["l_ankle"], J["r_ankle"]]


@dataclass
class WGFeatures:
    # Proximity (metric, world-frame)
    min_distance_m: float = 999.0        # closest torso-torso distance over clip
    contact_time_s: float = 0.0          # seconds within contact threshold
    mean_distance_m: float = 999.0
    # Approach dynamics
    max_closing_speed: float = 0.0       # fastest rate of distance decrease (m/s)
    approach_ratio: float = 0.0          # fraction of time distance is decreasing
    # Limb kinematics (per-person, aggregated)
    max_wrist_speed: float = 0.0         # m/s  (punches)
    max_wrist_accel: float = 0.0         # m/s^2 (strikes)
    max_ankle_speed: float = 0.0         # m/s  (kicks)
    # Posture relative to gravity
    max_torso_tilt_deg: float = 0.0      # torso angle from vertical
    max_root_height_drop: float = 0.0    # meters the pelvis falls (falls/takedowns)
    # Global motion
    max_person_displacement: float = 0.0 # world-frame travel of any person (m)
    mean_speed: float = 0.0
    n_people: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def vector(self) -> np.ndarray:
        d = self.to_dict()
        return np.array([float(d[k]) for k in d], dtype=np.float32)


def _speed(traj: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame speed (m/s) of a (T,3) point trajectory."""
    if len(traj) < 2:
        return np.zeros(len(traj))
    v = np.linalg.norm(np.diff(traj, axis=0), axis=1) * fps
    return np.concatenate([[0.0], v])


def _torso_center(person: np.ndarray) -> np.ndarray:
    """(T,3) torso center = mean of shoulders and hips."""
    idx = [J["l_shoulder"], J["r_shoulder"], J["l_hip"], J["r_hip"]]
    return person[:, idx, :].mean(axis=1)


def extract(person_trajs: list[np.ndarray], fps: float = 30.0,
            contact_thresh_m: float = 0.6) -> WGFeatures:
    """Compute world-grounded features from per-person joint trajectories.

    person_trajs: list of (T, J, 3) world-frame joint arrays (meters, y-up).
    """
    f = WGFeatures(n_people=len(person_trajs))
    if not person_trajs:
        return f

    # ── Per-person kinematics ──────────────────────────────────────────
    wrist_speeds, ankle_speeds, displacements, mean_speeds = [], [], [], []
    torso_tilts, root_drops = [], []
    for p in person_trajs:
        T = len(p)
        if T < 2:
            continue
        for w in WRISTS:
            s = _speed(p[:, w, :], fps)
            wrist_speeds.append(s.max())
            if len(s) > 1:
                f.max_wrist_accel = max(f.max_wrist_accel,
                                        float(np.abs(np.diff(s)).max() * fps))
        for a in ANKLES:
            ankle_speeds.append(_speed(p[:, a, :], fps).max())

        pelvis = p[:, J["pelvis"], :]
        pelvis_speed = _speed(pelvis, fps)
        mean_speeds.append(float(pelvis_speed.mean()))
        displacements.append(float(np.linalg.norm(pelvis[-1] - pelvis[0])))

        # torso tilt from vertical (y-up): angle of (neck - pelvis) vs +y
        torso_vec = p[:, J["neck"], :] - pelvis
        norm = np.linalg.norm(torso_vec, axis=1) + 1e-8
        cos_up = torso_vec[:, 1] / norm
        tilt = np.degrees(np.arccos(np.clip(cos_up, -1, 1)))
        torso_tilts.append(float(np.nanmax(tilt)))

        # root height drop: max fall in pelvis y
        y = pelvis[:, 1]
        root_drops.append(float(np.maximum.accumulate(y).max() - y.min()
                                if len(y) else 0.0))

    f.max_wrist_speed = float(max(wrist_speeds) if wrist_speeds else 0.0)
    f.max_ankle_speed = float(max(ankle_speeds) if ankle_speeds else 0.0)
    f.max_person_displacement = float(max(displacements) if displacements else 0.0)
    f.mean_speed = float(np.mean(mean_speeds) if mean_speeds else 0.0)
    f.max_torso_tilt_deg = float(max(torso_tilts) if torso_tilts else 0.0)
    f.max_root_height_drop = float(max(root_drops) if root_drops else 0.0)

    # ── Pairwise interaction (needs >= 2 people) ───────────────────────
    if len(person_trajs) >= 2:
        centers = [_torso_center(p) for p in person_trajs]
        Tmin = min(len(c) for c in centers)
        best_min, all_dists = 999.0, []
        contact_frames = 0
        max_closing = 0.0
        approach_frames = total_frames = 0

        for i in range(len(centers)):
            for k in range(i + 1, len(centers)):
                a, b = centers[i][:Tmin], centers[k][:Tmin]
                d = np.linalg.norm(a - b, axis=1)          # (Tmin,) metric distance
                all_dists.append(d)
                best_min = min(best_min, float(d.min()))
                contact_frames = max(contact_frames, int((d < contact_thresh_m).sum()))
                if len(d) > 1:
                    dd = np.diff(d) * fps                   # d(distance)/dt (m/s)
                    max_closing = max(max_closing, float(-dd.min()))  # fastest closing
                    approach_frames += int((dd < 0).sum())
                    total_frames += len(dd)

        f.min_distance_m = best_min
        f.contact_time_s = contact_frames / fps
        f.mean_distance_m = float(np.mean([d.mean() for d in all_dists])) if all_dists else 999.0
        f.max_closing_speed = max_closing
        f.approach_ratio = (approach_frames / total_frames) if total_frames else 0.0

    # Cap "no interaction" distance sentinels at 10 m so single-person clips
    # read as "far apart" rather than an out-of-distribution 999 that wrecks
    # linear models across datasets with different single-person rates.
    f.min_distance_m = min(f.min_distance_m, 10.0)
    f.mean_distance_m = min(f.mean_distance_m, 10.0)

    return f
