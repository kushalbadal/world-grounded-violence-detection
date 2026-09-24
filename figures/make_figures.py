"""
Generate all paper figures from the actual experiment data (reproducible).

Outputs PDF (vector, for LaTeX) + PNG (preview) into this directory:
  fig_pipeline.pdf   — system architecture (double column, 7in)
  fig_severity.pdf   — accuracy + 2D false-alarm rate vs camera-motion severity
  fig_transfer.pdf   — cross-dataset transfer heatmaps, 2D vs WG
  fig_indomain.pdf   — in-domain accuracy grouped bars per dataset
  fig_traj.pdf       — qualitative world-frame trajectories, fight vs non-fight

    python3 make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
EXP = Path.home() / "Documents/cvpr/GVHMR/outputs/exp_main"
TRAJ = Path.home() / "Documents/cvpr/GVHMR/outputs/exp_full/traj"

# validated categorical palette (fixed order: 2D, WG, Fusion)
C2D, CWG, CFU = "#2a78d6", "#008300", "#e87ba4"
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"
DATASETS = ["Hockey", "RWF-2000", "SCFD", "rlvs"]

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.labelcolor": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png")
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")


def despine(ax, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_y:
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


# ── data loading (same conventions as exp_analysis) ────────────────────────

def load(p: Path) -> dict:
    out = {}
    if not p.exists():
        return out
    for l in p.read_text().splitlines():
        if l.strip():
            try:
                r = json.loads(l)
                out[r["clip_id"]] = r
            except json.JSONDecodeError:
                pass
    return out


def vec(rows, c):
    r = rows.get(c)
    if not r or not r.get("feature_vector"):
        return None
    return np.nan_to_num(np.array(r["feature_vector"], np.float32),
                         posinf=1e3, neginf=-1e3)


def make_clf():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


wg, b2 = load(EXP / "wg_main.jsonl"), load(EXP / "b2_main.jsonl")
SEVS = ["S1", "S2", "S3", "S4"]
wgp = {s: load(EXP / f"wg_pert{'' if s=='S1' else '_'+s.lower()}.jsonl") for s in SEVS}
b2p = {s: load(EXP / f"b2_pert{'' if s=='S1' else '_'+s.lower()}.jsonl") for s in SEVS}

common = sorted(c for c in wg if vec(wg, c) is not None and vec(b2, c) is not None)
y = np.array([1 if wg[c]["label"] == "violent" else 0 for c in common])
ds = np.array([wg[c]["dataset"] for c in common])
split = np.array([wg[c].get("split", "") for c in common])
Xw = np.stack([vec(wg, c) for c in common])
X2 = np.stack([vec(b2, c) for c in common])
Xf = np.hstack([Xw, X2])


# ── Fig: severity sweep ────────────────────────────────────────────────────

def fig_severity():
    test_ids = [c for i, c in enumerate(common) if split[i] == "test"]
    paired = [c for c in test_ids
              if all(vec(wgp[s], c) is not None and vec(b2p[s], c) is not None
                     for s in SEVS)]
    tr = split == "train"
    ytr = y[tr]
    yte = np.array([1 if wg[c]["label"] == "violent" else 0 for c in paired])
    idx = {c: i for i, c in enumerate(common)}
    sel = [idx[c] for c in paired]

    def px(m):
        return np.stack([vec(m, c) for c in paired])

    series = [
        ("2D image-plane", C2D, "o", X2[tr], X2[sel], lambda s: px(b2p[s])),
        ("World-grounded", CWG, "s", Xw[tr], Xw[sel], lambda s: px(wgp[s])),
        ("Fusion", CFU, "D", Xf[tr], np.hstack([Xw[sel], X2[sel]]),
         lambda s: np.hstack([px(wgp[s]), px(b2p[s])])),
    ]
    xs = np.arange(5)
    labels = ["clean", "S1\nmild", "S2\nmod.", "S3\nviolent", "S4\n+blur"]

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.5, 1]})

    far_2d = None
    for name, col, mk, Xtr, Xc, getp in series:
        clf = make_clf().fit(Xtr, ytr)
        accs = [clf.score(Xc, yte)] + [clf.score(getp(s), yte) for s in SEVS]
        ax.plot(xs, np.array(accs) * 100, color=col, marker=mk, lw=2,
                ms=4.5, label=name)
        ax.annotate(name, (xs[-1] + 0.08, accs[-1] * 100), color=col,
                    fontsize=7, va="center")
        if name.startswith("2D"):
            fars = []
            for Xe in [Xc] + [getp(s) for s in SEVS]:
                pred = clf.predict(Xe)
                fars.append((pred[yte == 0] == 1).mean() * 100)
            far_2d = fars

    ax.set_xticks(xs, labels)
    ax.set_ylabel("test accuracy (%)")
    ax.set_xlim(-0.3, 5.6)
    ax.set_title("(a) Accuracy under induced camera motion", loc="left")
    despine(ax)

    ax2.plot(xs, far_2d, color=C2D, marker="o", lw=2, ms=4.5)
    ax2.set_xticks(xs, labels)
    ax2.set_ylabel("2D false-alarm rate (%)")
    ax2.set_title("(b) 2D false alarms decrease", loc="left")
    ax2.annotate(f"{far_2d[0]:.0f}%", (0, far_2d[0] + 1.2), color=C2D,
                 fontsize=7, ha="center")
    ax2.annotate(f"{far_2d[-1]:.0f}%", (4, far_2d[-1] + 1.2), color=C2D,
                 fontsize=7, ha="center")
    despine(ax2)

    fig.suptitle("")
    save(fig, "fig_severity")


# ── Fig: transfer heatmaps ─────────────────────────────────────────────────

def fig_transfer():
    # sequential blue ramp (light -> dark), validated reference ramp
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list(
        "blueseq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

    mats = {}
    for label, X in [("2D image-plane", X2), ("World-grounded", Xw)]:
        M = np.full((4, 4), np.nan)
        for i, trd in enumerate(DATASETS):
            for j, ted in enumerate(DATASETS):
                if trd == ted:
                    continue
                clf = make_clf().fit(X[ds == trd], y[ds == trd])
                M[i, j] = clf.score(X[ds == ted], y[ds == ted]) * 100
        mats[label] = M

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    short = ["Hockey", "RWF", "SCFD", "RLVS"]
    for ax, (label, M) in zip(axes, mats.items()):
        im = ax.imshow(M, cmap=ramp, vmin=35, vmax=90)
        ax.set_xticks(range(4), short)
        ax.set_yticks(range(4), short)
        ax.set_xlabel("test dataset")
        if label.startswith("2D"):
            ax.set_ylabel("train dataset")
        ax.set_title(label, loc="left")
        for i in range(4):
            for j in range(4):
                if i == j:
                    ax.text(j, i, "—", ha="center", va="center", color=MUTED)
                else:
                    v = M[i, j]
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                            color="white" if v > 68 else INK, fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        # outline the real-surveillance family block (rows/cols 1..3)
        import matplotlib.patches as mp
        ax.add_patch(mp.Rectangle((0.5, 0.5), 3, 3, fill=False,
                                  edgecolor=INK, lw=1.2))
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("transfer accuracy (%)")
    cb.outline.set_visible(False)
    save(fig, "fig_transfer")


# ── Fig: in-domain grouped bars ────────────────────────────────────────────

def fig_indomain():
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    groups = [("2D image-plane", C2D, X2), ("World-grounded", CWG, Xw),
              ("Fusion", CFU, Xf)]
    cats = ["pooled"] + DATASETS
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    w = 0.26
    for gi, (name, col, X) in enumerate(groups):
        vals = []
        for cat in cats:
            m = np.ones(len(y), bool) if cat == "pooled" else (ds == cat)
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            vals.append(cross_val_score(make_clf(), X[m], y[m], cv=cv).mean() * 100)
        xs = np.arange(len(cats)) + (gi - 1) * (w + 0.02)
        bars = ax.bar(xs, vals, width=w, color=col, label=name, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}",
                    ha="center", fontsize=6, color=MUTED)
    ax.set_xticks(np.arange(len(cats)), ["pooled", "Hockey", "RWF", "SCFD", "RLVS"])
    ax.set_ylabel("5-fold CV accuracy (%)")
    ax.set_ylim(55, 100)
    ax.legend(frameon=False, ncols=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), columnspacing=1.0, handlelength=1.2)
    despine(ax)
    save(fig, "fig_indomain")


# ── Fig: qualitative world trajectories ────────────────────────────────────

def pick_clip(substr, want_two=True):
    """Deterministically pick a clip npz: first (sorted) with >=2 persons and,
    for fights, converging torso distance."""
    for f in sorted(TRAJ.glob(f"*{substr}*.npz")):
        with np.load(f) as z:
            if len(z.files) < (2 if want_two else 1):
                continue
            ppl = [z[k].astype(np.float32) for k in sorted(z.files)[:2]]
        if want_two and len(ppl) >= 2:
            t0, t1 = ppl[0][:, 0, :], ppl[1][:, 0, :]
            T = min(len(t0), len(t1))
            d = np.linalg.norm(t0[:T] - t1[:T], axis=1)
            if d[:10].mean() > 1.0 and d.min() < 0.7:      # converging pair
                return f, ppl
    # fallback: first two-person clip
    for f in sorted(TRAJ.glob(f"*{substr}*.npz")):
        with np.load(f) as z:
            ppl = [z[k].astype(np.float32) for k in sorted(z.files)[:2]]
        if len(ppl) >= 2:
            return f, ppl
    return None, None


def fig_traj():
    """Clear qualitative comparison: trajectories with direction arrows and a
    shaded contact zone on the distance panels."""
    def load_pinned(name):
        fpath = TRAJ / name
        if not fpath.exists():
            return None, None
        with np.load(fpath) as z:
            ppl = [z[k].astype(np.float32) for k in sorted(z.files)[:2]]
        return fpath, ppl
    ffile, fight = load_pinned("RWF-2000__violent__I-QiUMPTWNE_2.npz")
    nfile, calm = load_pinned("RWF-2000__nonviolent__DTq6Gu30-uA_2.npz")
    if fight is None or calm is None:
        print("traj figure: pinned clips missing, skipping")
        return

    P1C, P2C, RED = "#2a78d6", "#eb6834", "#e34948"
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6),
                             gridspec_kw={"height_ratios": [1.55, 1]})
    for col, (name, ppl) in enumerate(
            [("Violent clip", fight), ("Non-violent clip", calm)]):
        ax = axes[0, col]
        T = min(len(p) for p in ppl)
        for pi, p in enumerate(ppl[:2]):
            pel = p[:T, 0, :]
            c = [P1C, P2C][pi]
            ax.plot(pel[:, 0], pel[:, 2], color=c, lw=2.2, alpha=0.95,
                    label=f"person {pi + 1}", zorder=3)
            # direction arrows at thirds of the path
            for fr in (0.33, 0.66):
                i = int(fr * (T - 2))
                d = pel[i + 1] - pel[i]
                if np.hypot(d[0], d[2]) > 1e-4:
                    ax.annotate("", xy=(pel[i + 1, 0], pel[i + 1, 2]),
                                xytext=(pel[i, 0], pel[i, 2]),
                                arrowprops=dict(arrowstyle="-|>", color=c,
                                                lw=1.4, mutation_scale=11),
                                zorder=4)
            ax.scatter(pel[0, 0], pel[0, 2], color=c, s=34, marker="o",
                       zorder=5, edgecolor="white", linewidth=0.8)
            ax.scatter(pel[-1, 0], pel[-1, 2], color=c, s=48, marker="X",
                       zorder=5, edgecolor="white", linewidth=0.8)
        ax.set_title(f"({chr(97 + col)}) {name}: top-down world view",
                     loc="left", fontsize=8.5)
        ax.set_xlabel("x position (m)")
        if col == 0:
            ax.set_ylabel("z position (m)")
            ax.legend(frameon=False, loc="upper right", fontsize=7,
                      handlelength=1.4)
            ax.text(0.02, 0.03,
                    "circle marks start, cross marks end",
                    transform=ax.transAxes, fontsize=6.4, color=MUTED)
        ax.set_aspect("equal", adjustable="datalim")
        despine(ax, grid_y=False)
        ax.grid(color=GRID, linewidth=0.4)

        ax = axes[1, col]
        t0, t1 = ppl[0][:T, 0, :], ppl[1][:T, 0, :]
        d = np.linalg.norm(t0 - t1, axis=1)
        tt = np.arange(T) / 30.0
        ax.axhspan(0, 0.6, color=RED, alpha=0.10, zorder=1)
        ax.text(0.05, 0.30, "contact zone (below 0.6 m)", fontsize=6.6,
                color=RED, va="center")
        ax.plot(tt, d, color=INK, lw=2.2, zorder=3)
        imin = int(np.argmin(d))
        ax.scatter(tt[imin], d[imin], color=RED, s=26, zorder=4)
        ax.annotate(f"minimum {d[imin]:.2f} m", (tt[imin], d[imin]),
                    xytext=(tt[imin] + 0.35, d[imin] + 0.55), fontsize=6.8,
                    color=RED,
                    arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
        ax.set_title(f"({chr(99 + col)}) inter-person distance over time",
                     loc="left", fontsize=8.5)
        ax.set_xlabel("time (s)")
        if col == 0:
            ax.set_ylabel("distance (m)")
        ax.set_ylim(0, 3.0)
        ax.set_xlim(0, tt[-1])
        despine(ax)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_traj")
    print("  clips used:", ffile.name, "|", nfile.name)


def fig_architecture():
    """Learned dynamics model architecture (two-stream GRU)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 78)
    ax.axis("off")

    def box(x, y, w, h, text, ec, fc, fs=6.6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=INK, fontweight="bold" if bold else "normal",
                linespacing=1.25)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7, color="#666666",
                                     lw=1.0, shrinkA=1, shrinkB=1))

    GREEN, EG = "#eef7ee", CWG
    GREY, EGY = "#f0f0f0", "#888888"
    PINK, EP = "#fdf0f5", "#c9557f"

    box(2, 58, 44, 16, "per-person sequence\npose to own pelvis,\nvelocity, height\n(64 frames, 76-d)", EGY, GREY)
    box(2, 30, 44, 14, "interaction series\ndistance min and mean,\nclosing speed (64, 3-d)", EGY, GREY)
    box(56, 60, 26, 12, "shared GRU\n(2 layers, 128)", EG, GREEN)
    box(56, 44, 26, 10, "pool over\npersons", EG, GREEN)
    box(56, 29, 26, 10, "GRU (48)", EG, GREEN)
    box(56, 4, 38, 14, "classifier (MLP)\nviolence probability", EP, PINK, bold=True)
    arr(46, 66, 56, 66)
    arr(69, 60, 69, 54)
    arr(46, 37, 56, 34)
    arr(82, 49, 90, 18)
    arr(76, 29, 76, 18)
    ax.text(2, 12, "augmentation:\ngravity-axis rotation,\nmirror with joint swap,\ntemporal crop,\nperson dropout",
            fontsize=6.2, color=MUTED, va="center")
    save(fig, "fig_architecture")


# ── Fig: pipeline diagram ──────────────────────────────────────────────────

def fig_pipeline():
    """Standard left-to-right architecture diagram on a strict grid."""
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 148)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, ec, fc, bold=False, fs=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=INK, fontweight="bold" if bold else "normal",
                linespacing=1.25)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, color="#666666",
                                     lw=1.1, shrinkA=1, shrinkB=1))

    GREY, BLUE, GREEN, PINK = "#f0f0f0", "#eef4fc", "#eef7ee", "#fdf0f5"
    EGREY, EBLUE, EGREEN, EPINK = "#888888", C2D, CWG, "#c9557f"

    # column x-positions (strict grid)
    X0, X1, X2, X3, X4 = 2, 26, 56, 90, 122
    W0, W1, W2, W3, W4 = 18, 24, 28, 26, 24
    ROW_T, ROW_B = 28, 6           # top (3D) and bottom (2D) row baselines
    H = 16

    box(X0, 17, W0, H, "input\nvideo clip", EGREY, GREY)
    box(X1, 17, W1, H, "person\ndetection and\ntracking", EBLUE, BLUE)
    box(X2, ROW_T, W2, H, "per-person\nworld-grounded\nrecovery (GVHMR)", EGREEN, GREEN)
    box(X3, ROW_T + 10, W3, 10, "hand-crafted\nmetric features", EGREEN, GREEN, fs=6.8)
    box(X3, ROW_T - 4, W3, 10, "learned dynamics\nmodel (GRU)", EGREEN, GREEN, fs=6.8)
    box(X2, ROW_B, W2, H, "image-plane\nfeatures (MARVEL)", EBLUE, BLUE)
    box(X4, 14, W4, 22, "probability\nfusion\n\nviolent /\nnon-violent", EPINK, PINK, bold=True)

    arr(X0 + W0, 25, X1, 25)
    arr(X1 + W1, 29, X2, ROW_T + H / 2)             # tracking -> 3D branch
    arr(X1 + W1, 21, X2, ROW_B + H / 2)             # tracking -> 2D branch
    arr(X2 + W2, ROW_T + H / 2 + 3, X3, ROW_T + 15)  # recovery -> handcrafted
    arr(X2 + W2, ROW_T + H / 2 - 3, X3, ROW_T + 1)   # recovery -> learned
    arr(X3 + W3, ROW_T + 1, X4, 30)                  # learned -> fusion
    arr(X3 + W3, ROW_T + 15, X4 + 4, ROW_T + 15)     # handcrafted -> evidence
    ax.text(X4 + 6, ROW_T + 15, "metric evidence\n(m, m/s, s)", fontsize=6.4,
            color=CWG, va="center", style="italic")
    arr(X2 + W2, ROW_B + H / 2, X4, 20)              # 2D -> fusion
    ax.text((X2 + X4) / 2 + 6, 3, "tracking failure: route to image-plane branch only",
            fontsize=6.4, color="#777777", ha="center", style="italic")
    ax.annotate("shared gravity-aligned\nmetric world frame",
                (X2 + W2 / 2, ROW_T + H + 3.5), fontsize=6.4, color=CWG,
                ha="center", style="italic")
    save(fig, "fig_pipeline")


if __name__ == "__main__":
    fig_severity()
    fig_transfer()
    fig_indomain()
    fig_traj()
    fig_architecture()
    fig_pipeline()
    print("all figures done ->", HERE)
