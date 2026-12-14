# Catatan Proyek UAS Computer Vision

## Topik
Segmentasi polip kolorektal pada citra kolonoskopi dengan U-Net (dataset Kvasir-SEG).

Judul usulan:
- Segmentasi Polip Kolorektal pada Citra Kolonoskopi Menggunakan U-Net
- Deteksi Dini Kanker Kolorektal: Segmentasi Polip dengan Deep Learning (U-Net)

## Latar belakang klinis
- Polip = tonjolan jaringan abnormal di dinding usus besar; sebagian (adenoma) bisa menjadi kanker kolorektal.
- Polip kecil/datar sering terlewat saat kolonoskopi (sekitar 20-25%).
- Segmentasi otomatis membantu dokter menandai lokasi dan bentuk polip (computer-aided detection).

## Dataset
Kvasir-SEG: 1000 citra polip + mask (sumber: datasets.simula.no/downloads/kvasir-seg.zip).
Lokasi: `data/kvasir/images/` dan `data/kvasir/masks/`.
Split otomatis (seed 42): train 700 / val 150 / test 150.

## Perangkat
| | ASUS Vivobook M1405YA | MSI |
|---|---|---|
| CPU/GPU | Ryzen 7 7730U, Radeon integrated (tanpa CUDA) | RTX 2050 4 GB (CUDA) |
| RAM | 23 GB | 16 GB |
| Peran | Menulis kode, uji cepat, presentasi | Training |

Kode berjalan di CPU maupun GPU (`--device auto|cpu|cuda`). Default CPU: 128 px, base=16, batch=4. Default GPU: 256 px, base=32, batch=8 (mixed precision).

## Cara menjalankan
Lihat `README.md`. Ringkas:
1. Pasang PyTorch (MSI: `--index-url https://download.pytorch.org/whl/cu121`; ASUS: `.../whl/cpu`) dan `pip install -r requirements.txt`.
2. `python src/train.py --data data/kvasir --epochs 50`
3. `python src/predict.py --data data/kvasir`
Jika VRAM habis: `--batch 4` atau `--size 192`.

## Status
- [x] Kode U-Net (model, data, train, predict) dibuat dan diuji dengan data tiruan di CPU
- [x] Dataset Kvasir-SEG diunduh
- [ ] Training sebenarnya di MSI (GPU) dan uji jalur CUDA
- [ ] Evaluasi: Dice, IoU, precision, recall + contoh keberhasilan/kegagalan
- [ ] (Opsional) pembanding: U-Net standar vs backbone pretrained / Attention U-Net
- [ ] Rekam paparan lisan, unggah ke YouTube (Unlisted/Public), laporkan tautannya

## Hasil uji dan target
Uji 2 epoch di ASUS (CPU; 128 px, base=16, batch=4; ~33 detik/epoch; hasil di `runs/kvasir_test/`):

| Metrik (test) | Hasil 2 epoch | Target training penuh |
|---|---|---|
| Dice | 0,37 | 0,75 - 0,85 |
| IoU | 0,26 | 0,65 - 0,75 |
| Precision | 0,40 | > 0,80 |
| Recall | 0,51 | > 0,80 |

Dice validasi per epoch: 0,35 -> 0,28 (belum stabil, wajar karena baru 2 epoch).
Target dicapai dengan ~50 epoch di MSI (GPU, 256 px, base=32). Perkiraan CPU: 50 epoch ~28 menit pada setelan ringan, tetapi hasil lebih rendah daripada GPU.

## Outline presentasi
1. Masalah klinis (polip, kanker kolorektal)
2. Dataset Kvasir-SEG
3. Arsitektur U-Net
4. Setup training (loss Dice+BCE, augmentasi, perangkat)
5. Hasil kuantitatif dan visualisasi prediksi
6. Analisis kegagalan dan keterbatasan
