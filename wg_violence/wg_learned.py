"""
Learned violence dynamics on world-grounded multi-person 3D trajectories.

Instead of 13 hand-crafted summary statistics, this model LEARNS violence
patterns from the world-frame motion itself:

  per-person stream : body pose relative to own pelvis + pelvis kinematics,
                      encoded by a shared GRU -> person embedding
  interaction stream: pairwise metric distance / closing-speed time series,
                      encoded by a small GRU -> interaction embedding
  head              : person-pooled ⊕ interaction -> MLP -> violent/not

World-frame symmetries drive the augmentation: rotation about the gravity axis
(heading is arbitrary), horizontal mirror (with left/right joint swap), temporal
crops, person dropout. Small model (~250K params) to match ~3.7K training clips.

Train (base env, no GVHMR deps — trajectories are plain npz):

    python -m research.wg_violence.wg_learned train \
        --exp ~/Documents/cvpr/GVHMR/outputs/exp_full
    python -m research.wg_violence.wg_learned eval --exp ... --ckpt ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# SMPL 24-joint layout (matches wg_features.J)
PELVIS = 0
LR_SWAP = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15,
           17, 16, 19, 18, 21, 20, 23, 22]  # left/right joint index swap
T_FIX = 64          # frames after temporal resample
K_MAX = 2           # top-2 tracks everywhere: uniform view over the mixed corpus


# ── data ───────────────────────────────────────────────────────────────────

def load_rows(exp: Path) -> list[dict]:
    rows = {}
    for p in sorted(exp.glob("wg_full_*.jsonl")):   # all workers incl. reverse (a2/b2)
        for l in p.read_text().splitlines():
            if l.strip():
                try:
                    r = json.loads(l)
                    rows[r["clip_id"]] = r
                except json.JSONDecodeError:
                    pass
    return [r for r in rows.values() if r.get("traj_file") and Path(r["traj_file"]).exists()]


def resample_T(x: np.ndarray, t_fix: int) -> np.ndarray:
    """(T,24,3) -> (t_fix,24,3) by linear index resampling."""
    T = x.shape[0]
    idx = np.linspace(0, T - 1, t_fix)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (idx - lo)[:, None, None]
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


class TrajDataset(Dataset):
    def __init__(self, rows: list[dict], train: bool, ablate: str = "none"):
        self.rows = rows
        self.train = train
        self.ablate = ablate          # none | person_only | interaction_only | no_aug

    def __len__(self):
        return len(self.rows)

    def _augment(self, ppl: np.ndarray) -> np.ndarray:
        """ppl: (K,T,24,3) world-frame."""
        K, T = ppl.shape[:2]
        # temporal crop (keep >=60% of the clip), then re-resampled later
        if T > 20:
            span = np.random.randint(int(0.6 * T), T + 1)
            start = np.random.randint(0, T - span + 1)
            ppl = ppl[:, start:start + span]
        # rotation about gravity axis (y-up): true world-frame symmetry
        th = np.random.uniform(0, 2 * np.pi)
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        ppl = ppl @ R.T
        # horizontal mirror + left/right joint swap
        if np.random.rand() < 0.5:
            ppl = ppl.copy()
            ppl[..., 0] *= -1
            ppl = ppl[:, :, LR_SWAP, :]
        # person dropout (keep >=1)
        if ppl.shape[0] > 1 and np.random.rand() < 0.15:
            keep = np.random.choice(ppl.shape[0], ppl.shape[0] - 1, replace=False)
            ppl = ppl[keep]
        # small noise
        ppl = ppl + np.random.normal(0, 0.01, ppl.shape).astype(np.float32)
        return ppl

    def __getitem__(self, i):
        r = self.rows[i]
        with np.load(r["traj_file"]) as z:
            ppl = np.stack([z[k].astype(np.float32) for k in sorted(z.files)])  # (K,T,24,3)
        if self.train and self.ablate != "no_aug":
            ppl = self._augment(ppl)
        ppl = np.stack([resample_T(p, T_FIX) for p in ppl])          # (K,T_FIX,24,3)
        K = min(ppl.shape[0], K_MAX)
        ppl = ppl[:K]

        # per-person features: pose rel. to own pelvis + pelvis vel + pelvis height
        pelvis = ppl[:, :, PELVIS:PELVIS + 1, :]                     # (K,T,1,3)
        rel = (ppl - pelvis).reshape(K, T_FIX, -1)                   # (K,T,72)
        pv = np.diff(ppl[:, :, PELVIS, :], axis=1, prepend=ppl[:, :1, PELVIS, :])  # (K,T,3)
        ph = ppl[:, :, PELVIS, 1:2]                                  # (K,T,1)
        person_feat = np.concatenate([rel, pv, ph], axis=-1).astype(np.float32)  # (K,T,76)

        # interaction stream: min/mean pairwise torso distance + closing speed
        torso = ppl[:, :, [PELVIS, 12], :].mean(axis=2)              # (K,T,3) pelvis+neck
        if K >= 2:
            d = np.linalg.norm(torso[:, None] - torso[None], axis=-1)  # (K,K,T)
            iu = np.triu_indices(K, 1)
            pd = d[iu]                                               # (P,T)
            dmin, dmean = pd.min(0), pd.mean(0)
            closing = np.diff(dmin, prepend=dmin[:1]) * -1.0
        else:
            dmin = dmean = np.full(T_FIX, 10.0, dtype=np.float32)
            closing = np.zeros(T_FIX, dtype=np.float32)
        inter = np.stack([dmin, dmean, closing], -1).astype(np.float32)  # (T,3)

        # pad persons to K_MAX
        mask = np.zeros(K_MAX, dtype=np.float32)
        mask[:K] = 1
        if K < K_MAX:
            person_feat = np.concatenate(
                [person_feat, np.zeros((K_MAX - K, T_FIX, 76), np.float32)])
        if self.ablate == "person_only":
            inter = np.zeros_like(inter)
        elif self.ablate == "interaction_only":
            person_feat = np.zeros_like(person_feat)
        y = 1.0 if r["label"] == "violent" else 0.0
        return (torch.from_numpy(person_feat), torch.from_numpy(inter),
                torch.from_numpy(mask), torch.tensor(y),
                r["dataset"], r["clip_id"])


# ── model ──────────────────────────────────────────────────────────────────

class WGLearned(nn.Module):
    def __init__(self, d_person=76, d_inter=3, h=128, hi=48):
        super().__init__()
        self.person_in = nn.Sequential(nn.LayerNorm(d_person), nn.Linear(d_person, h))
        self.person_gru = nn.GRU(h, h, num_layers=2, batch_first=True,
                                 dropout=0.2, bidirectional=False)
        self.inter_gru = nn.GRU(d_inter, hi, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 * h + hi, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1))

    def forward(self, person, inter, mask):
        B, K, T, D = person.shape
        x = self.person_in(person.view(B * K, T, D))
        _, hn = self.person_gru(x)
        emb = hn[-1].view(B, K, -1)                          # (B,K,h)
        m = mask.unsqueeze(-1)
        mean_p = (emb * m).sum(1) / m.sum(1).clamp(min=1)
        max_p = (emb + (m - 1) * 1e4).max(1).values
        _, hi_n = self.inter_gru(inter)
        z = torch.cat([mean_p, max_p, hi_n[-1]], -1)
        return self.head(z).squeeze(-1)


# ── train / eval ───────────────────────────────────────────────────────────

def apply_split_file(rows: list[dict], split_file: str | None) -> list[dict]:
    """Optional {clip_id: 'train'|'test'} map: overrides splits and restricts
    the row set to mapped clips (e.g. the official RWF-2000 train/val split)."""
    if not split_file:
        return rows
    smap = json.loads(Path(split_file).read_text())
    out = []
    for r in rows:
        if r["clip_id"] in smap:
            r = dict(r, split=smap[r["clip_id"]])
            out.append(r)
    return out


def run_train(exp: Path, epochs=80, bs=64, lr=3e-4, seed=0, ckpt="wg_learned.pt",
              split_file=None, ablate="none"):
    torch.manual_seed(seed); np.random.seed(seed)
    rows = apply_split_file(load_rows(exp), split_file)
    tr = [r for r in rows if r.get("split") == "train"]
    te = [r for r in rows if r.get("split") == "test"]
    # internal val split from train (per-dataset stratified-ish via hash)
    va = [r for r in tr if hash(r["clip_id"]) % 8 == 0]
    tr = [r for r in tr if hash(r["clip_id"]) % 8 != 0]
    print(f"clips: train={len(tr)} val={len(va)} test={len(te)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = WGLearned().to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_par/1e3:.0f}K  device={dev}")

    dl_tr = DataLoader(TrajDataset(tr, True, ablate), batch_size=bs, shuffle=True,
                       num_workers=4, drop_last=True)
    dl_va = DataLoader(TrajDataset(va, False, ablate), batch_size=bs, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss()

    best_va, best_ep = 0.0, -1
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for person, inter, mask, y, _, _ in dl_tr:
            person, inter, mask, y = (t.to(dev) for t in (person, inter, mask, y))
            opt.zero_grad()
            loss = lossf(model(person, inter, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item()
        sched.step()
        va_acc = evaluate(model, dl_va, dev)["acc"]
        if va_acc > best_va:
            best_va, best_ep = va_acc, ep
            torch.save({"model": model.state_dict()}, exp / ckpt)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  ep {ep:3d} loss {tl/len(dl_tr):.4f} val {va_acc*100:.1f}% "
                  f"(best {best_va*100:.1f}% @ {best_ep})")
    print(f"best val {best_va*100:.1f}%  ckpt -> {exp/ckpt}")
    return exp / ckpt


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval()
    ys, ps, dss = [], [], []
    for person, inter, mask, y, ds, _ in dl:
        person, inter, mask = (t.to(dev) for t in (person, inter, mask))
        pred = (torch.sigmoid(model(person, inter, mask)) > 0.5).float().cpu()
        ys.append(y); ps.append(pred); dss += list(ds)
    y = torch.cat(ys); p = torch.cat(ps)
    out = {"acc": (y == p).float().mean().item(), "n": len(y)}
    for d in sorted(set(dss)):
        m = torch.tensor([x == d for x in dss])
        out[d] = ((y[m] == p[m]).float().mean().item(), int(m.sum()))
    return out


def run_eval(exp: Path, ckpt: str, split_file=None):
    rows = apply_split_file(load_rows(exp), split_file)
    te = [r for r in rows if r.get("split") == "test"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = WGLearned().to(dev)
    model.load_state_dict(torch.load(exp / ckpt, map_location=dev)["model"])
    res = evaluate(model, DataLoader(TrajDataset(te, False), batch_size=64, num_workers=2), dev)
    print(f"TEST acc {res['acc']*100:.1f}%  (n={res['n']})")
    for k, v in res.items():
        if isinstance(v, tuple):
            print(f"  {k:10s} {v[0]*100:5.1f}%  (n={v[1]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--ckpt", default="wg_learned.pt")
    ap.add_argument("--split-file", default=None,
                    help="{clip_id: train|test} json; restricts + overrides splits")
    args = ap.parse_args()
    exp = Path(args.exp).expanduser()
    if args.cmd == "train":
        run_train(exp, epochs=args.epochs, ckpt=args.ckpt, split_file=args.split_file)
        run_eval(exp, args.ckpt, split_file=args.split_file)
    else:
        run_eval(exp, args.ckpt, split_file=args.split_file)


if __name__ == "__main__":
    main()
