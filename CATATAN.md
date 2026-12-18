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
- [x] Training 50 epoch di ASUS (CPU), hasil di `runs/kvasir_50/` (semua target tercapai, lihat bagian hasil)
- [ ] (Opsional) Training di MSI (GPU, 256 px, base=32) dan uji jalur CUDA
- [x] Evaluasi kuantitatif: Dice, IoU, precision, recall pada 150 citra test
- [ ] Contoh keberhasilan/kegagalan untuk presentasi (gambar belum dibuat)
- [x] Aplikasi Streamlit (`app.py`) dengan putusan Polip/Bukan Polip
- [ ] (Opsional) pembanding: U-Net standar vs backbone pretrained / Attention U-Net
- [ ] Rekam paparan lisan, unggah ke YouTube (Unlisted/Public), laporkan tautannya

## Hasil dan target
Setelan: ASUS (CPU), 128 px, base=16, batch=4, ~30 detik/epoch. Hasil training penuh di `runs/kvasir_50/` (`best.pt`, `results.json`, `curves.png`).

| Metrik (test, 150 citra) | Uji 2 epoch | **Hasil 50 epoch** | Target |
|---|---|---|---|
| Dice | 0,37 | **0,824** | 0,75 - 0,85 |
| IoU | 0,26 | **0,744** | 0,65 - 0,75 |
| Precision | 0,40 | **0,836** | > 0,80 |
| Recall | 0,51 | **0,872** | > 0,80 |

Semua target tercapai. Bobot terbaik ada di epoch 45 (Dice validasi 0,828, Dice test 0,824, jadi tidak ada tanda overfitting jelas).

Kurva (`runs/kvasir_50/curves.png`): loss turun 1,12 -> 0,32 dan hampir datar di epoch 40-50. Dice validasi naik-turun tajam sampai epoch ~16, lalu stabil di 0,78-0,83. Menambah epoch (mis. 100) tidak dinilai perlu. Peningkatan lebih mungkin dari GPU (256 px, base=32).

Run lain di `runs/`: `kvasir_test` (2 epoch, hanya uji) dan `unet` (3 epoch data tiruan, tidak bermakna). Jangan dipakai untuk hasil.

## Putusan Polip / Bukan Polip
Model hanya melakukan segmentasi (mask piksel), tanpa klasifikasi citra. Fungsi `klasifikasi_polip()` di `app.py` menyatakan citra "Polip" bila luas mask >= 2% citra (bisa diatur di sidebar).

Kalibrasi pada `kvasir_50`: 146/150 citra test berpolip melewati batas 2%. Dari 6 potongan jaringan normal (`contoh/bukan_polip/`), 5 benar di bawah batas dan 1 positif palsu (9,08%). Sampel negatif kecil dan batas dipilih dari sampel yang sama, jadi angkanya cenderung optimis. Kvasir-SEG tidak punya citra normal asli.

## Keterbatasan (bahan analisis presentasi)
- Dilatih hanya dengan citra berpolip, sehingga model tidak punya mekanisme menolak input di luar domain (foto non-kolonoskopi tetap diproses).
- Positif palsu kecil muncul pada jaringan normal, mis. lipatan atau kilau yang mirip tepi polip.
- 4 dari 150 citra test berpolip menghasilkan luas < 2% (polip terlewat/terlalu kecil).
- Batas polip yang tidak tegas membuat Dice tidak mendekati 1 (wajar, 0,80-0,90 realistis).

## Outline presentasi
1. Masalah klinis (polip, kanker kolorektal)
2. Dataset Kvasir-SEG
3. Arsitektur U-Net
4. Setup training (loss Dice+BCE, augmentasi, perangkat)
5. Hasil kuantitatif dan visualisasi prediksi
6. Analisis kegagalan dan keterbatasan
