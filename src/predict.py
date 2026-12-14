"""Visualisasi prediksi pada data test: gambar | ground truth | prediksi.
  python src/predict.py --data data/kvasir --ckpt runs/unet/best.pt --n 6
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data import SegDataset, find_pairs, split_pairs
from device import get_device
from model import UNet

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/kvasir")
ap.add_argument("--ckpt", default="runs/unet/best.pt")
ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--out", default="runs/unet/predictions.png")
a = ap.parse_args()

dev = get_device(a.device)
ck = torch.load(a.ckpt, map_location=dev)
model = UNet(base=ck["base"]).to(dev)
model.load_state_dict(ck["model"])
model.eval()
ds = SegDataset(split_pairs(find_pairs(a.data))[2], ck["size"])
n = min(a.n, len(ds))
fig, ax = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
with torch.no_grad():
    for i in range(n):
        x, y = ds[i]
        p = (torch.sigmoid(model(x[None].to(dev)))[0, 0] > 0.5).cpu()
        for j, (im, t) in enumerate([(x.permute(1, 2, 0), "Citra"), (y[0], "Ground truth"), (p, "Prediksi")]):
            ax[i, j].imshow(im, cmap="gray"); ax[i, j].set_title(t); ax[i, j].axis("off")
plt.tight_layout()
plt.savefig(a.out, dpi=120)
print("Disimpan:", a.out)
