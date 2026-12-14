# UAS Computer Vision – Segmentasi Citra Medis dengan U-Net

Kode berjalan di **CPU maupun GPU (CUDA)**; perangkat dipilih otomatis (`--device auto|cpu|cuda`).
Tanpa GPU, ukuran gambar/model/batch otomatis diperkecil (128 px, base=16, batch=4).

## Instalasi
- **Laptop tanpa GPU NVIDIA (ASUS):** `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- **Laptop RTX 2050 (MSI):** `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
- Lalu: `pip install -r requirements.txt`

## Dataset
Letakkan dataset (mis. Kvasir-SEG) sebagai `data/kvasir/images/*` dan `data/kvasir/masks/*` (nama file sama).

## Menjalankan
```
python src/train.py --synthetic --epochs 3          # uji cepat tanpa dataset
python src/train.py --data data/kvasir --epochs 50  # training sebenarnya
python src/predict.py --data data/kvasir            # gambar hasil prediksi
```
Jika VRAM 4 GB habis: `--batch 4` atau `--size 192`.
Keluaran: `runs/unet/best.pt`, `results.json` (Dice/IoU/precision/recall), `predictions.png`.
