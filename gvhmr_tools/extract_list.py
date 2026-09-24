"""
List-driven WG feature extraction (gvhmr env).

Consumes a clip list (main_list.json entries, or a {clip_id: path} map) and
appends rows to a resumable JSONL. Used for both the clean corpus and the
camera-perturbed test copies — same code path, so results are comparable.

    python tools/violence/extract_list.py --list outputs/exp_main/main_list.json \
        --out outputs/exp_main/wg_main.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_multi import build_model, extract_video, make_smplx_cache  # noqa: E402
from hmr4d.utils.preproc import Extractor, VitPoseExtractor  # noqa: E402


def load_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):   # {clip_id: path} map (perturbed lists)
        return [{"clip_id": k, "path": v, "dataset": k.split("/")[0],
                 "label": k.split("/")[1], "split": "test"} for k, v in data.items()]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--bm", default="inputs/checkpoints/body_models")
    ap.add_argument("--traj-dir", default=None,
                    help="if set, save per-clip world joint trajectories "
                         "(float16 npz: person0..personK arrays of (T,24,3)) here")
    ap.add_argument("--done-glob", default=None,
                    help="glob of OTHER jsonl files whose clip_ids to skip "
                         "(refreshed periodically — lets two workers share a list)")
    args = ap.parse_args()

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

    from hmr4d.utils.preproc.tracker import Tracker
    model, _ = build_model()
    vitpose, feat = VitPoseExtractor(), Extractor()
    smplx_cache = make_smplx_cache(args.bm)
    tracker = Tracker()          # load YOLO once per worker, not per clip

    traj_dir = None
    if args.traj_dir:
        traj_dir = Path(args.traj_dir)
        traj_dir.mkdir(parents=True, exist_ok=True)

    import glob as globmod
    import numpy as np

    done_ext: set[str] = set()

    def refresh_done_ext():
        if not args.done_glob:
            return
        for f in globmod.glob(args.done_glob):
            try:
                for l in Path(f).read_text().splitlines():
                    if l.strip():
                        try:
                            done_ext.add(json.loads(l)["clip_id"])
                        except json.JSONDecodeError:
                            pass
            except OSError:
                pass

    refresh_done_ext()

    t0 = time.time()
    n_done = 0
    with out_path.open("a") as fh:
        for i, it in enumerate(todo, 1):
            if i % 25 == 0:
                refresh_done_ext()
            if it["clip_id"] in done_ext:
                continue
            try:
                feats, joints_list, n = extract_video(it["path"], model, vitpose, feat,
                                                      smplx_cache, k=args.k, tracker=tracker)
                traj_file = None
                if traj_dir is not None and joints_list:
                    safe = it["clip_id"].replace("/", "__")
                    traj_file = str(traj_dir / f"{safe}.npz")
                    np.savez_compressed(
                        traj_file,
                        **{f"person{p}": j.astype(np.float16)
                           for p, j in enumerate(joints_list)})
                row = {**{k: it[k] for k in ("clip_id", "dataset", "label")},
                       "split": it.get("split", ""),
                       "n_tracks": n,
                       "traj_file": traj_file,
                       "feature_vector": feats.vector().tolist() if feats else None}
            except Exception as e:
                row = {**{k: it[k] for k in ("clip_id", "dataset", "label")},
                       "split": it.get("split", ""), "n_tracks": 0,
                       "feature_vector": None, "error": f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  [{i}/{len(todo)}] {el/i:.1f}s/clip ETA {el/i*(len(todo)-i)/60:.0f}min",
                      flush=True)
    print(f"WG_LIST_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
