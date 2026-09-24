"""
Train / evaluate a violence classifier on world-grounded features.

Reads the JSONL feature dataset produced by GVHMR/tools/violence/batch_extract.py
and reports in-domain accuracy (stratified CV) and, when multiple datasets are
present, a cross-dataset transfer matrix (train on one, test on another) — the
generalization result the paper argues world-grounded features improve.

Rows with n_tracks==0 (tracking failure) have no feature vector; they are
reported separately as the fallback set (in deployment they route to 2D/MARVEL
features), and excluded from the world-grounded numbers.

    python -m research.wg_violence.wg_classify outputs/wg_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: str):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    usable = [r for r in rows if r.get("feature_vector")]
    failed = [r for r in rows if not r.get("feature_vector")]
    X = np.array([r["feature_vector"] for r in usable], dtype=np.float32)
    y = np.array([1 if r["label"] == "violent" else 0 for r in usable])
    ds = np.array([r["dataset"] for r in usable])
    # sanitize non-finite (e.g. 999 sentinels are fine as features; inf/nan -> 0)
    X = np.nan_to_num(X, nan=0.0, posinf=1e3, neginf=-1e3)
    return X, y, ds, usable, failed


def in_domain_cv(X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    n_splits = min(5, np.bincount(y).min()) if np.bincount(y).min() >= 2 else 2
    cv = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return scores.mean(), scores.std()


def cross_dataset(X, y, ds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    datasets = sorted(set(ds))
    mat = {}
    for tr in datasets:
        for te in datasets:
            if tr == te:
                continue
            Xtr, ytr = X[ds == tr], y[ds == tr]
            Xte, yte = X[ds == te], y[ds == te]
            if len(set(ytr)) < 2 or len(yte) == 0:
                mat[(tr, te)] = None
                continue
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=1000, class_weight="balanced"))
            clf.fit(Xtr, ytr)
            mat[(tr, te)] = clf.score(Xte, yte)
    return datasets, mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="wg_dataset.jsonl")
    args = ap.parse_args()

    X, y, ds, usable, failed = load(args.dataset)
    print(f"loaded {len(usable)} usable clips ({int(y.sum())} violent / "
          f"{int((1-y).sum()) if y.size else 0} nonviolent), "
          f"{len(failed)} tracking-failures (fallback set)")
    by_ds = defaultdict(lambda: [0, 0])
    for r in usable:
        by_ds[r["dataset"]][0 if r["label"] == "violent" else 1] += 1
    for d, (v, nv) in sorted(by_ds.items()):
        print(f"  {d:10s} violent={v:3d} nonviolent={nv:3d}")

    if len(usable) < 4 or len(set(y)) < 2:
        print("\nnot enough labeled data yet for classification — extract more clips.")
        return

    acc, std = in_domain_cv(X, y)
    print(f"\nIn-domain (pooled) accuracy: {acc*100:.1f}% +/- {std*100:.1f}%  "
          f"[{X.shape[0]} clips, {X.shape[1]} world-grounded features]")

    if len(set(ds)) >= 2:
        datasets, mat = cross_dataset(X, y, ds)
        print("\nCross-dataset transfer (train row -> test col), accuracy:")
        hdr = "        " + "".join(f"{d[:8]:>9s}" for d in datasets)
        print(hdr)
        for tr in datasets:
            cells = "".join(
                (f"{mat[(tr,te)]*100:8.1f}%" if (tr != te and mat.get((tr,te)) is not None)
                 else ("    --   " if tr == te else "    n/a  "))
                for te in datasets)
            print(f"{tr[:8]:>8s}{cells}")


if __name__ == "__main__":
    main()
