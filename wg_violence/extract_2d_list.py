"""
List-driven 2D-pose (MARVEL image-plane) feature extraction (base env).

Mirrors extract_list.py on the 2D side: same clip lists, resumable JSONL, so
2D vs WG comparisons are on identical clips (clean and perturbed).

    python -m research.wg_violence.extract_2d_list \
        --list ~/Documents/cvpr/GVHMR/outputs/exp_main/main_list.json \
        --out ~/Documents/cvpr/GVHMR/outputs/exp_main/b2_main.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))

from .baseline_2d import POSE_KEYS, MOTION_KEYS  # noqa: E402


def load_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        return [{"clip_id": k, "path": v, "dataset": k.split("/")[0],
                 "label": k.split("/")[1], "split": "test"} for k, v in data.items()]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from app.models.marvel_pipeline import MARVELPipeline

    items = load_list(Path(args.list))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            try:
                done.add(json.loads(l)["clip_id"])
            except Exception:
                pass
    todo = [it for it in items if it["clip_id"] not in done]
    print(f"{len(items)} in list; {len(done)} done; {len(todo)} to do", flush=True)

    pipe = MARVELPipeline()
    pipe.narrative_generator.load = lambda: None
    pipe.load()

    t0 = time.time()
    with out_path.open("a") as fh:
        for i, it in enumerate(todo, 1):
            try:
                frames = pipe._sample_frames(it["path"], n_frames=25)
                pose = pipe._extract_pose_features(frames)
                motion = pipe._extract_motion_features(frames)
                vec = [float(pose[k]) for k in POSE_KEYS] + [float(motion[k]) for k in MOTION_KEYS]
                vec = np.nan_to_num(np.array(vec), posinf=1e3, neginf=-1e3).tolist()
                row = {**{k: it[k] for k in ("clip_id", "dataset", "label")},
                       "split": it.get("split", ""), "feature_vector": vec}
            except Exception as e:
                row = {**{k: it[k] for k in ("clip_id", "dataset", "label")},
                       "split": it.get("split", ""), "feature_vector": None,
                       "error": f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  [{i}/{len(todo)}] {el/i:.1f}s/clip ETA {el/i*(len(todo)-i)/60:.0f}min",
                      flush=True)
    print(f"B2_LIST_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
