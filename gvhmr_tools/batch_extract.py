"""
Batch world-grounded feature extraction over the violence corpus.

Loads all models ONCE, samples N clips per (dataset, label), runs the
multi-person pipeline per clip, and appends one row per clip to a JSONL dataset.
Resumable: clips already in the output are skipped, so a multi-hour run survives
interruption. Tracking failures are recorded (n_tracks=0) so the classifier can
route them to the 2D/appearance fallback.

    conda activate gvhmr && cd ~/Documents/cvpr/GVHMR
    python tools/violence/batch_extract.py \
        --dataset-root ~/Documents/cvpr/dataset \
        --datasets RWF-2000 rlvs Hockey Movies SCFD \
        --per-class 100 --out outputs/wg_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_multi import build_model, extract_video, make_smplx_cache  # noqa: E402
from hmr4d.utils.preproc import Extractor, VitPoseExtractor  # noqa: E402

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mpeg", ".mpg", ".mkv", ".webm"}


def label_of(path: Path) -> str | None:
    parts = {p.lower() for p in path.parts}
    if "fight" in parts:
        return "violent"
    if any(p in parts for p in ("nonfight", "non-fight", "nonviolence")):
        return "nonviolent"
    return None


def discover(root: Path, datasets: list[str]) -> list[tuple[str, str, str, Path]]:
    """Return list of (dataset, label, clip_id, path)."""
    items = []
    for ds in datasets:
        ds_root = root / ds
        if not ds_root.exists():
            continue
        for f in ds_root.rglob("*"):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                lbl = label_of(f)
                if lbl:
                    items.append((ds, lbl, f"{ds}/{lbl}/{f.stem}", f))
    return items


def sample(items, per_class, datasets, seed=42):
    rng = random.Random(seed)
    chosen = []
    for ds in datasets:
        for lbl in ("violent", "nonviolent"):
            pool = [it for it in items if it[0] == ds and it[1] == lbl]
            rng.shuffle(pool)
            chosen += pool[:per_class]
    rng.shuffle(chosen)
    return chosen


def load_done(out_path: Path) -> set[str]:
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["clip_id"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["RWF-2000", "rlvs", "Hockey", "Movies", "SCFD"])
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--bm", default="inputs/checkpoints/body_models")
    ap.add_argument("--out", default="outputs/wg_dataset.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.dataset_root).expanduser()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = discover(root, args.datasets)
    chosen = sample(items, args.per_class, args.datasets, args.seed)
    done = load_done(out_path)
    todo = [c for c in chosen if c[2] not in done]
    print(f"discovered {len(items)} clips; sampled {len(chosen)}; "
          f"{len(done)} already done; {len(todo)} to do")

    print("loading models (once)...")
    model, _ = build_model()
    vitpose = VitPoseExtractor()
    feat = Extractor()
    smplx_cache = make_smplx_cache(args.bm)

    t0 = time.time()
    with out_path.open("a") as fh:
        for i, (ds, lbl, clip_id, path) in enumerate(todo, 1):
            try:
                feats, joints, n = extract_video(str(path), model, vitpose, feat,
                                                 smplx_cache, k=args.k)
                row = {
                    "clip_id": clip_id, "dataset": ds, "label": lbl,
                    "n_tracks": n,
                    "features": feats.to_dict() if feats else None,
                    "feature_vector": feats.vector().tolist() if feats else None,
                }
            except Exception as e:
                row = {"clip_id": clip_id, "dataset": ds, "label": lbl,
                       "n_tracks": 0, "features": None, "feature_vector": None,
                       "error": f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 5 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  [{i}/{len(todo)}] {clip_id} n={row['n_tracks']} "
                      f"({el/i:.1f}s/clip, ETA {el/i*(len(todo)-i)/60:.0f}min)")

    print(f"done. wrote to {out_path}")


if __name__ == "__main__":
    main()
