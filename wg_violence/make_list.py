"""
Build the deterministic clip list + train/test split for the scaled experiment.

One list, consumed by BOTH extractors (WG in the gvhmr env, 2D in the base env),
so every comparison is on identical clips. The test split additionally gets
camera-perturbed copies for the decision-level robustness experiment.

    python -m research.wg_violence.make_list \
        --dataset-root ~/Documents/cvpr/dataset \
        --datasets RWF-2000 rlvs Hockey SCFD --per-class 50 \
        --out-dir ~/Documents/cvpr/GVHMR/outputs/exp_main
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mpeg", ".mpg", ".mkv", ".webm"}


def label_of(path: Path) -> str | None:
    parts = {p.lower() for p in path.parts}
    if "fight" in parts:
        return "violent"
    if any(p in parts for p in ("nonfight", "non-fight", "nonviolence")):
        return "nonviolent"
    return None


def discover(root: Path, datasets: list[str]):
    items = []
    for ds in datasets:
        ds_root = root / ds
        if not ds_root.exists():
            continue
        for f in sorted(ds_root.rglob("*")):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                lbl = label_of(f)
                if lbl:
                    items.append({"clip_id": f"{ds}/{lbl}/{f.stem}", "path": str(f),
                                  "dataset": ds, "label": lbl})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["RWF-2000", "rlvs", "Hockey", "SCFD"])
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    items = discover(Path(args.dataset_root).expanduser(), args.datasets)
    rng = random.Random(args.seed)
    chosen, test_ids = [], set()
    for ds in args.datasets:
        for lbl in ("violent", "nonviolent"):
            pool = [it for it in items if it["dataset"] == ds and it["label"] == lbl]
            rng.shuffle(pool)
            take = pool[:args.per_class]
            chosen += take
            n_test = int(round(args.test_frac * len(take)))
            test_ids |= {it["clip_id"] for it in take[:n_test]}   # first n_test of shuffled

    for it in chosen:
        it["split"] = "test" if it["clip_id"] in test_ids else "train"
    rng.shuffle(chosen)

    (out_dir / "main_list.json").write_text(json.dumps(chosen, indent=1))
    test_map = {it["clip_id"]: it["path"] for it in chosen if it["split"] == "test"}
    (out_dir / "test_list.json").write_text(json.dumps(test_map, indent=1))

    c = Counter((it["dataset"], it["label"], it["split"]) for it in chosen)
    print(f"{len(chosen)} clips total, {len(test_map)} test")
    for k in sorted(c):
        print(f"  {k[0]:9s} {k[1]:10s} {k[2]:5s} {c[k]:3d}")
    print(f"wrote {out_dir}/main_list.json and test_list.json")


if __name__ == "__main__":
    main()
