"""
Produce the paper's result tables from the scaled experiment JSONLs.

Inputs (in one experiment dir, e.g. ~/Documents/cvpr/GVHMR/outputs/exp_main):
    wg_main.jsonl   world-grounded features, clean clips  (gvhmr side)
    b2_main.jsonl   2D image-plane features, clean clips  (MARVEL side)
    wg_pert.jsonl   WG features, camera-perturbed TEST clips     [optional]
    b2_pert.jsonl   2D features, camera-perturbed TEST clips     [optional]

Outputs (markdown to stdout):
    Coverage   — WG tracking success per dataset (fallback rate)
    Table A    — in-domain accuracy (5-fold CV): 2D vs WG vs Fusion, pooled + per dataset
    Table B    — HEADLINE: train clean-train, test clean-test vs perturbed-test;
                 accuracy and degradation Δ per feature set (paired, same clips)
    Secondary  — same with RandomForest (conclusion robust to model choice?)

    python -m research.wg_violence.exp_analysis ~/Documents/cvpr/GVHMR/outputs/exp_main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for l in path.read_text().splitlines():
        if not l.strip():
            continue
        try:
            r = json.loads(l)
            out[r["clip_id"]] = r
        except json.JSONDecodeError:
            continue
    return out


def vec(rows: dict, cid: str) -> np.ndarray | None:
    r = rows.get(cid)
    if not r or not r.get("feature_vector"):
        return None
    v = np.array(r["feature_vector"], dtype=np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=1e3, neginf=-1e3)


def make_clf(kind="lr"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)


def cv_acc(X, y, kind="lr", seed=0):
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    if len(set(y)) < 2 or len(y) < 10:
        return None, None
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    s = cross_val_score(make_clf(kind), X, y, cv=cv, scoring="accuracy")
    return s.mean(), s.std()


def md(headers, rows):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
         for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(cells)) + " |"
    return "\n".join([line(headers), "| " + " | ".join("-" * x for x in w) + " |"] +
                     [line(r) for r in rows])


def fmt(a, s=None):
    if a is None:
        return "--"
    return f"{a*100:.1f}%" + (f" ±{s*100:.0f}" if s is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    args = ap.parse_args()
    d = Path(args.exp_dir).expanduser()

    wg = load(d / "wg_main.jsonl")
    b2 = load(d / "b2_main.jsonl")
    wgp = load(d / "wg_pert.jsonl")
    b2p = load(d / "b2_pert.jsonl")

    # ── Coverage (WG tracking success) ────────────────────────────────
    print("## Coverage — WG multi-person tracking success (fallback = route to 2D)\n")
    ds_all = sorted({r["dataset"] for r in wg.values()})
    rows = []
    for ds in ds_all:
        ids = [c for c, r in wg.items() if r["dataset"] == ds]
        ok = [c for c in ids if wg[c].get("feature_vector")]
        multi = [c for c in ok if (wg[c].get("n_tracks") or 0) >= 2]
        rows.append([ds, len(ids), f"{len(ok)/len(ids)*100:.0f}%",
                     f"{len(multi)/len(ids)*100:.0f}%"])
    print(md(["dataset", "clips", "WG success", ">=2 people"], rows))

    # ── Matched clean sets ────────────────────────────────────────────
    common = sorted(c for c in wg if vec(wg, c) is not None and vec(b2, c) is not None)
    y = np.array([1 if wg[c]["label"] == "violent" else 0 for c in common])
    ds = np.array([wg[c]["dataset"] for c in common])
    split = np.array([wg[c].get("split", "") for c in common])
    Xw = np.stack([vec(wg, c) for c in common])
    X2 = np.stack([vec(b2, c) for c in common])
    Xf = np.hstack([Xw, X2])
    print(f"\nmatched clean clips (WG+2D both available): {len(common)}")

    # ── Table A: in-domain CV ─────────────────────────────────────────
    print("\n## Table A — in-domain accuracy (5-fold CV, logistic regression)\n")
    rows = []
    for name, X in [("2D image-plane", X2), ("World-grounded", Xw), ("Fusion (WG+2D)", Xf)]:
        a, s = cv_acc(X, y)
        cells = [name, X.shape[1], fmt(a, s)]
        for dname in ds_all:
            m = ds == dname
            a2, s2 = cv_acc(X[m], y[m])
            cells.append(fmt(a2))
        rows.append(cells)
    print(md(["features", "dims", "pooled"] + ds_all, rows))

    # ── Table B: camera-motion severity sweep (headline) ──────────────
    # Severities: S1 = wg_pert/b2_pert (mild), S2/S3 = *_pert_s2/_s3 (harsher).
    severities = [("S1 mild", wgp, b2p),
                  ("S2 moderate", load(d / "wg_pert_s2.jsonl"), load(d / "b2_pert_s2.jsonl")),
                  ("S3 violent", load(d / "wg_pert_s3.jsonl"), load(d / "b2_pert_s3.jsonl")),
                  ("S4 blur", load(d / "wg_pert_s4.jsonl"), load(d / "b2_pert_s4.jsonl"))]
    severities = [(n, w, b) for n, w, b in severities if w and b]

    if severities:
        test_ids = [c for i, c in enumerate(common) if split[i] == "test"]
        # paired ids must have features at EVERY available severity for both sets
        paired = [c for c in test_ids
                  if all(vec(w, c) is not None and vec(b, c) is not None
                         for _, w, b in severities)]
        tr_mask = split == "train"
        ytr = y[tr_mask]
        yte = np.array([1 if wg[c]["label"] == "violent" else 0 for c in paired])
        idx = {c: i for i, c in enumerate(common)}
        sel = [idx[c] for c in paired]

        print(f"\n## Table B — HEADLINE: accuracy vs camera-motion severity")
        print(f"(train clean n={tr_mask.sum()}; paired test n={len(paired)}; "
              f"severities: {', '.join(n for n, _, _ in severities)})\n")

        def pert_X(rows_map, cids):
            return np.stack([vec(rows_map, c) for c in cids])

        for kind, kname in [("lr", "Logistic regression"), ("rf", "RandomForest")]:
            rows = []
            for name, Xtr_full, Xc, get_p in [
                ("2D image-plane", X2[tr_mask], X2[sel],
                 lambda w, b: pert_X(b, paired)),
                ("World-grounded", Xw[tr_mask], Xw[sel],
                 lambda w, b: pert_X(w, paired)),
                ("Fusion (WG+2D)", Xf[tr_mask], np.hstack([Xw[sel], X2[sel]]),
                 lambda w, b: np.hstack([pert_X(w, paired), pert_X(b, paired)])),
            ]:
                clf = make_clf(kind).fit(Xtr_full, ytr)
                cells = [name, fmt(clf.score(Xc, yte))]
                for _, w, b in severities:
                    a = clf.score(get_p(w, b), yte)
                    cells.append(fmt(a))
                # total degradation clean -> harshest
                a_last = clf.score(get_p(severities[-1][1], severities[-1][2]), yte)
                cells.append(f"{(clf.score(Xc, yte)-a_last)*100:+.1f}pp")
                rows.append(cells)
            print(f"{kname}:\n")
            print(md(["features", "clean"] + [n for n, _, _ in severities] + ["Δ(clean→worst)"], rows))
            print()
    else:
        print("\n(no perturbed features yet — Table B pending)")


if __name__ == "__main__":
    main()
