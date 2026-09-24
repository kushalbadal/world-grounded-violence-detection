"""
Fine-tune a Kinetics-pretrained video backbone (MViTv2-S) on the official
RWF-2000 split — the strong appearance baseline for the SOTA-path fusion.

Saves best checkpoint + per-clip validation probabilities (for late fusion
with the world-grounded learned model).

    python -m research.wg_violence.train_video \
        --rwf ~/Documents/cvpr/dataset/RWF-2000 \
        --out ~/Documents/cvpr/GVHMR/outputs/exp_full/video_backbone
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

MEAN = np.array([0.45, 0.45, 0.45], np.float32)
STD = np.array([0.225, 0.225, 0.225], np.float32)
T, SIZE = 16, 224


def read_clip(path: str, t=T, train=False) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = set(np.linspace(0, max(n - 1, 0), t).astype(int).tolist())
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idxs:
            frames.append(f)
        i += 1
    cap.release()
    while len(frames) < t:
        frames.append(frames[-1] if frames else np.zeros((SIZE, SIZE, 3), np.uint8))
    out = []
    # shared crop params across frames
    if train:
        scale = random.uniform(0.75, 1.0)
        flip = random.random() < 0.5
        rx, ry = random.random(), random.random()
    for f in frames:
        h, w = f.shape[:2]
        s = 256 / min(h, w)
        f = cv2.resize(f, (int(w * s + 0.5), int(h * s + 0.5)))
        h, w = f.shape[:2]
        if train:
            ch, cw = int(h * scale), int(w * scale)
            y0, x0 = int((h - ch) * ry), int((w - cw) * rx)
            f = cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (SIZE, SIZE))
            if flip:
                f = f[:, ::-1]
        else:
            y0, x0 = (h - SIZE) // 2, (w - SIZE) // 2
            f = f[y0:y0 + SIZE, x0:x0 + SIZE]
        f = (f[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
        out.append(f)
    return np.stack(out).transpose(3, 0, 1, 2)  # (3,T,H,W)


class RWFDataset(Dataset):
    def __init__(self, root: Path, split: str, train: bool):
        self.items = []
        for lbl, y in (("Fight", 1), ("NonFight", 0)):
            for f in sorted((root / split / lbl).iterdir()):
                self.items.append((str(f), y, f"{split}/{lbl}/{f.stem}"))
        self.train = train


class ListDataset(Dataset):
    """P2 corpus: entries from main_list.json with a split field."""
    def __init__(self, list_file: str, split: str, train: bool):
        import json
        items = json.loads(Path(list_file).read_text())
        self.items = [(it["path"], 1 if it["label"] == "violent" else 0,
                       it["clip_id"]) for it in items if it.get("split") == split]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, cid = self.items[i]
        try:
            x = read_clip(path, train=self.train)
        except Exception:
            x = np.zeros((3, T, SIZE, SIZE), np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(y), cid


def build_model():
    from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights
    m = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
    head_in = m.head[1].in_features
    m.head[1] = nn.Linear(head_in, 2)
    return m


@torch.no_grad()
def evaluate(model, dl, dev, save_probs=None):
    model.eval()
    correct = total = 0
    probs = {}
    for x, y, cid in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(dev))
        p = logits.float().softmax(-1)[:, 1].cpu()
        pred = (p > 0.5).long()
        correct += (pred == y).sum().item()
        total += len(y)
        for c, pv in zip(cid, p.tolist()):
            probs[c] = pv
    if save_probs:
        Path(save_probs).write_text(json.dumps(probs, indent=1))
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rwf", default=None)
    ap.add_argument("--list", default=None, help="main_list.json for P2 corpus mode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    dev = "cuda"
    model = build_model().to(dev)
    print(f"MViTv2-S params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    if args.list:
        ds_tr = ListDataset(args.list, "train", True)
        ds_va = ListDataset(args.list, "test", False)
    else:
        root = Path(args.rwf).expanduser()
        ds_tr = RWFDataset(root, "train", True)
        ds_va = RWFDataset(root, "val", False)
    print(f"train {len(ds_tr)}  eval {len(ds_va)}", flush=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs,
                       shuffle=True, num_workers=6, drop_last=True, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=args.bs,
                       num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler()

    best = 0.0
    for ep in range(args.epochs):
        model.train()
        tl = 0.0
        for bi, (x, y, _) in enumerate(dl_tr):
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(dev)), y.to(dev))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tl += loss.item()
            if bi % 50 == 0:
                print(f"  ep{ep} [{bi}/{len(dl_tr)}] loss {tl/(bi+1):.4f}", flush=True)
        sched.step()
        acc = evaluate(model, dl_va, dev)
        print(f"ep {ep}: train-loss {tl/len(dl_tr):.4f}  VAL ACC {acc*100:.2f}%"
              f"  (best {best*100:.2f}%)", flush=True)
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "acc": acc}, out / "mvit_rwf_best.pt")
            evaluate(model, dl_va, dev, save_probs=out / "val_probs.json")
    print(f"BEST VAL ACC {best*100:.2f}%  -> {out}/mvit_rwf_best.pt", flush=True)


if __name__ == "__main__":
    main()
