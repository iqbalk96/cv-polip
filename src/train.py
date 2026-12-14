"""Training U-Net. Contoh:
  python src/train.py --data data/kvasir --size 256 --epochs 50          (auto GPU/CPU)
  python src/train.py --synthetic --epochs 3 --device cpu                (uji cepat)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data import SegDataset, find_pairs, make_synthetic, split_pairs
from device import describe, get_device
from metrics import dice_loss, scores
from model import UNet


def evaluate(model, loader, device):
    model.eval()
    agg, n = {}, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            s = scores(model(x), y)
            for k, v in s.items():
                agg[k] = agg.get(k, 0) + v * len(x)
            n += len(x)
    return {k: v / n for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kvasir")
    ap.add_argument("--synthetic", action="store_true", help="pakai data tiruan untuk uji cepat")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--size", type=int, default=None, help="default: 256 (GPU) / 128 (CPU)")
    ap.add_argument("--base", type=int, default=None, help="lebar kanal; default: 32 (GPU) / 16 (CPU)")
    ap.add_argument("--batch", type=int, default=None, help="default: 8 (GPU) / 4 (CPU)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="runs/unet")
    a = ap.parse_args()

    device = get_device(a.device)
    gpu = device.type == "cuda"
    size = a.size or (256 if gpu else 128)
    base = a.base or (32 if gpu else 16)
    batch = a.batch or (8 if gpu else 4)
    print(f"Perangkat: {describe(device)} | size={size} base={base} batch={batch}")

    if a.synthetic:
        a.data = "data/synthetic"
        make_synthetic(a.data)
    tr, va, te = split_pairs(find_pairs(a.data))
    print(f"Data: train={len(tr)} val={len(va)} test={len(te)}")
    kw = dict(batch_size=batch, num_workers=a.workers, pin_memory=gpu)
    tl = DataLoader(SegDataset(tr, size, True), shuffle=True, **kw)
    vl = DataLoader(SegDataset(va, size), **kw)
    sl = DataLoader(SegDataset(te, size), **kw)

    model = UNet(base=base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)  # mixed precision hanya di GPU

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, hist = -1, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0
        for x, y in tqdm(tl, desc=f"Epoch {ep}/{a.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=gpu):
                lg = model(x)
                loss = bce(lg, y) + dice_loss(lg.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(x)
        v = evaluate(model, vl, device)
        hist.append({"epoch": ep, "loss": tot / len(tr), **v})
        print(f"Ep {ep:3d} | loss {tot/len(tr):.4f} | val dice {v['dice']:.4f} iou {v['iou']:.4f} | {time.time()-t0:.0f}s")
        if v["dice"] > best:
            best = v["dice"]
            torch.save({"model": model.state_dict(), "size": size, "base": base}, out / "best.pt")

    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    test = evaluate(model, sl, device)
    print("TEST:", {k: round(v, 4) for k, v in test.items()})
    json.dump({"history": hist, "test": test}, open(out / "results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
