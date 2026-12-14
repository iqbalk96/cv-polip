"""Dataset segmentasi: folder `images/` dan `masks/` dengan nama file berpasangan.

Struktur (contoh Kvasir-SEG):  data/kvasir/images/xxx.jpg , data/kvasir/masks/xxx.jpg
Mode `--synthetic` membuat data tiruan untuk uji cepat tanpa mengunduh dataset.
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_pairs(root):
    root = Path(root)
    imgs = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in EXT)
    masks = {p.stem: p for p in (root / "masks").iterdir() if p.suffix.lower() in EXT}
    pairs = [(i, masks[i.stem]) for i in imgs if i.stem in masks]
    if not pairs:
        raise FileNotFoundError(f"Tidak ada pasangan gambar/mask di {root}")
    return pairs


def split_pairs(pairs, val=0.15, test=0.15, seed=42):
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    nt, nv = int(n * test), int(n * val)
    return pairs[nt + nv:], pairs[nt:nt + nv], pairs[:nt]  # train, val, test


class SegDataset(Dataset):
    def __init__(self, pairs, size=256, augment=False):
        self.pairs, self.size, self.augment = pairs, size, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = Image.open(ip).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        msk = Image.open(mp).convert("L").resize((self.size, self.size), Image.NEAREST)
        img = np.asarray(img, dtype=np.float32) / 255.0
        msk = (np.asarray(msk, dtype=np.float32) > 127).astype(np.float32)
        if self.augment:
            if random.random() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if random.random() < 0.5:
                img, msk = img[::-1], msk[::-1]
            k = random.randint(0, 3)
            img, msk = np.rot90(img, k), np.rot90(msk, k)
            img = np.clip(img * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05), 0, 1)
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        msk = torch.from_numpy(np.ascontiguousarray(msk))[None]
        return img, msk


def make_synthetic(root, n=60, size=128, seed=0):
    """Gambar tiruan: bercak elips terang pada latar berderau; mask = bercak."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    for k in range(n):
        cy, cx = rng.integers(30, size - 30, 2)
        a, b = rng.integers(10, 25, 2)
        m = (((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2) < 1
        img = rng.normal(0.3, 0.1, (size, size, 3))
        img[m] += 0.35
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(root / "images" / f"{k:03d}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(root / "masks" / f"{k:03d}.png")
