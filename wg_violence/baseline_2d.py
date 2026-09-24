"""
2D-pose baseline features (the image-plane comparison).

Extracts the MARVEL 2D pose (13) + optical-flow motion (9) features — the
image-plane representation our world-grounded features are meant to beat — for
exactly the clips present in a WG dataset JSONL, so the two are compared head-to-
head on the same videos. Runs in the base env (MARVEL deps), NOT the gvhmr env.

    python -m research.wg_violence.baseline_2d \
        --wg ~/Documents/cvpr/GVHMR/outputs/wg_dataset_small.jsonl \
        --dataset-root ~/Documents/cvpr/dataset \
        --out research/data/results/baseline_2d_small.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
BACKEND = PROJECT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mpeg", ".mpg", ".mkv", ".webm"}
POSE_KEYS = ["max_velocity", "mean_velocity", "velocity_variance", "max_velocity_change",
             "max_acceleration", "mean_acceleration", "mean_body_angle", "angle_variance",
             "extended_arm_ratio", "min_person_distance", "contact_frames", "max_people",
             "mean_pose_confidence"]
MOTION_KEYS = ["max_motion", "mean_motion", "motion_variance", "high_motion_ratio",
               "max_motion_area", "mean_motion_area", "max_entropy", "mean_entropy",
               "max_motion_change"]


def label_of(path: Path) -> str | None:
    parts = {p.lower() for p in path.parts}
    if "fight" in parts:
        return "violent"
    if any(p in parts for p in ("nonfight", "non-fight", "nonviolence")):
        return "nonviolent"
    return None


def discover(root: Path) -> dict[str, Path]:
    """clip_id -> path, matching batch_extract's clip_id scheme."""
    out = {}
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
            lbl = label_of(f)
            if lbl:
                ds = f.relative_to(root).parts[0]
                out[f"{ds}/{lbl}/{f.stem}"] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wg", required=True, help="WG dataset JSONL (defines which clips)")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from app.models.marvel_pipeline import MARVELPipeline

    wg_rows = [json.loads(l) for l in Path(args.wg).read_text().splitlines() if l.strip()]
    want = {r["clip_id"]: r for r in wg_rows}
    id2path = discover(Path(args.dataset_root).expanduser())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["clip_id"] for l in out_path.read_text().splitlines() if l.strip()}

    pipe = MARVELPipeline()
    pipe.narrative_generator.load = lambda: None
    pipe.load()

    n = 0
    with out_path.open("a") as fh:
        for clip_id, r in want.items():
            if clip_id in done or clip_id not in id2path:
                continue
            path = id2path[clip_id]
            try:
                frames = pipe._sample_frames(str(path), n_frames=25)
                pose = pipe._extract_pose_features(frames)
                motion = pipe._extract_motion_features(frames)
                vec = [float(pose[k]) for k in POSE_KEYS] + [float(motion[k]) for k in MOTION_KEYS]
                vec = np.nan_to_num(np.array(vec), posinf=1e3, neginf=-1e3).tolist()
                row = {"clip_id": clip_id, "dataset": r["dataset"], "label": r["label"],
                       "feature_vector": vec}
            except Exception as e:
                row = {"clip_id": clip_id, "dataset": r["dataset"], "label": r["label"],
                       "feature_vector": None, "error": f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            n += 1
            if n % 10 == 0:
                print(f"  {n} clips done")
    print(f"wrote 2D baseline -> {out_path} ({n} new)")


if __name__ == "__main__":
    main()
