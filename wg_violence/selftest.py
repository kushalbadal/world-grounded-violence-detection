"""
Offline unit test of world-grounded features — no GVHMR, no GPU, no SMPLX.

Builds synthetic per-person joint trajectories for a "fight" (two people approach,
fast wrist strikes, one falls) and a "calm" scene (two people stand apart, slow),
and asserts the metric features separate them in the expected directions. This
validates the feature logic (the paper's core) independently of the 3D backbone.

    python -m research.wg_violence.selftest
"""

from __future__ import annotations

import numpy as np

from .wg_features import extract, J

T, FPS = 60, 30.0
NJ = 24


def _rest_person(center_xz=(0.0, 0.0), height=1.7):
    """A single static, upright SMPL-like skeleton at a location (T,24,3), y-up."""
    cx, cz = center_xz
    p = np.zeros((NJ, 3), dtype=np.float32)
    p[J["pelvis"]]    = [cx, 0.9, cz]
    p[J["neck"]]      = [cx, 1.5, cz]
    p[J["head"]]      = [cx, 1.65, cz]
    p[J["l_shoulder"]]= [cx - 0.2, 1.45, cz]
    p[J["r_shoulder"]]= [cx + 0.2, 1.45, cz]
    p[J["l_hip"]]     = [cx - 0.1, 0.9, cz]
    p[J["r_hip"]]     = [cx + 0.1, 0.9, cz]
    p[J["l_wrist"]]   = [cx - 0.25, 1.0, cz]
    p[J["r_wrist"]]   = [cx + 0.25, 1.0, cz]
    p[J["l_ankle"]]   = [cx - 0.1, 0.05, cz]
    p[J["r_ankle"]]   = [cx + 0.1, 0.05, cz]
    p[J["l_elbow"]]   = [cx - 0.25, 1.2, cz]
    p[J["r_elbow"]]   = [cx + 0.25, 1.2, cz]
    return np.tile(p, (T, 1, 1))


def make_calm():
    """Two people 3 m apart, standing still."""
    a = _rest_person((-1.5, 0))
    b = _rest_person((1.5, 0))
    return [a, b]


def make_fight():
    """Two people approach to contact; fast right-wrist strikes; one falls."""
    a = _rest_person((-1.5, 0))
    b = _rest_person((1.5, 0))
    for t in range(T):
        f = t / (T - 1)
        # approach completes by f=0.6 (reach +/-0.2 m -> 0.4 m apart), then hold;
        # fall happens later (f>0.85) so contact is established before the takedown.
        approach = min(f / 0.6, 1.0)
        ax = -1.5 + 1.3 * approach
        bx = 1.5 - 1.3 * approach
        a[t, :, 0] += (ax - (-1.5))
        b[t, :, 0] += (bx - 1.5)
        # fast oscillating right-wrist strikes (punches)
        strike = 0.35 * np.sin(t * 1.5)
        a[t, J["r_wrist"]] = [ax + 0.25 + strike, 1.2, 0.0]
        b[t, J["r_wrist"]] = [bx - 0.25 - strike, 1.2, 0.0]
        # person b is taken down late in the clip (pelvis drops)
        if f > 0.85:
            drop = (f - 0.85) / 0.15 * 0.5
            b[t, :, 1] -= drop
    return [a, b]


def main() -> int:
    calm = extract(make_calm(), fps=FPS)
    fight = extract(make_fight(), fps=FPS)

    print("feature                 calm        fight")
    for k in calm.to_dict():
        print(f"  {k:22s} {calm.to_dict()[k]:8.3f}   {fight.to_dict()[k]:8.3f}")

    checks = [
        ("fight closer",        fight.min_distance_m < calm.min_distance_m),
        ("fight has contact",   fight.contact_time_s > 0 and calm.contact_time_s == 0),
        ("fight faster wrists", fight.max_wrist_speed > 3 * (calm.max_wrist_speed + 1e-6)),
        ("fight closing speed", fight.max_closing_speed > 0.2 and calm.max_closing_speed < 0.05),
        ("fight approach>0.5",  fight.approach_ratio > 0.5),
        ("fight fall detected", fight.max_root_height_drop > 0.3 and calm.max_root_height_drop < 0.05),
        ("calm far apart",      calm.min_distance_m > 2.5),
    ]
    print()
    ok = 0
    for name, passed in checks:
        print(f"  [{'ok  ' if passed else 'FAIL'}] {name}")
        ok += passed
    print(f"\n{ok}/{len(checks)} checks passed:",
          "ALL PASS" if ok == len(checks) else "FAILURES")
    return 0 if ok == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
