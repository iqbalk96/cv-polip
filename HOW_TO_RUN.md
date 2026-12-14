# How to Run – Segmentasi Polip (Kvasir-SEG) dengan U-Net

Kode berjalan di **GPU NVIDIA (CUDA)** maupun **CPU**. Perangkat dipilih otomatis.

## 0. Prasyarat
- Python 3.10 - 3.12
- Folder proyek lengkap, termasuk `data/kvasir/images/` dan `data/kvasir/masks/` (1000 pasang)
- Laptop GPU: driver NVIDIA terpasang (cek dengan `nvidia-smi`)

## 1. Siapkan environment
Jalankan dari folder proyek (`UAS`).

```powershell
python -m venv .venv
.venv\Scripts\activate
```

## 2. Pasang PyTorch (pilih salah satu)

**Laptop dengan GPU NVIDIA (MSI RTX 2050):**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Laptop tanpa GPU NVIDIA (ASUS, CPU saja):**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Lalu:
```powershell
pip install -r requirements.txt
```

## 3. Cek perangkat
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```
- `True`  -> GPU terbaca, training memakai GPU.
- `False` -> training memakai CPU (otomatis lebih ringan). Di laptop MSI, kalau `False`, PyTorch yang terpasang versi CPU: `pip uninstall torch torchvision`, lalu ulangi langkah 2 (versi cu121).

## 4. Uji cepat tanpa dataset (opsional)
```powershell
python src/train.py --synthetic --epochs 3
```

## 5. Training
Uji 2 epoch:
```powershell
python src/train.py --data data/kvasir --epochs 2 --out runs/uji
```

Training penuh:
```powershell
python src/train.py --data data/kvasir --epochs 50 --out runs/unet
```

Opsi yang berguna:

| Opsi | Fungsi | Default GPU / CPU |
|---|---|---|
| `--device auto\|cpu\|cuda` | pilih perangkat | auto |
| `--size` | ukuran gambar (px) | 256 / 128 |
| `--base` | lebar kanal U-Net | 32 / 16 |
| `--batch` | ukuran batch | 8 / 4 |
| `--epochs` | jumlah epoch | 30 |
| `--lr` | learning rate | 0.001 |
| `--out` | folder keluaran | runs/unet |

Jika muncul `CUDA out of memory` (VRAM 4 GB): tambahkan `--batch 4` atau `--size 192`.

## 6. Hasil prediksi (gambar)
```powershell
python src/predict.py --data data/kvasir --ckpt runs/unet/best.pt --n 6
```

## 7. Keluaran
Di folder `runs/unet/`:
- `best.pt` : bobot model terbaik (Dice validasi tertinggi)
- `results.json` : riwayat per epoch + metrik test (Dice, IoU, precision, recall)
- `predictions.png` : citra | ground truth | prediksi

Baris `TEST: {...}` di akhir training adalah hasil pada data test (150 gambar).

## Estimasi waktu
| Perangkat | Setelan | Per epoch |
|---|---|---|
| ASUS (CPU) | 128 px, base=16, batch=4 | ±33 detik |
| MSI RTX 2050 | 256 px, base=32, batch=8 | perkiraan 10 - 30 detik |

## Masalah umum
- `No module named torch` : environment belum diaktifkan atau PyTorch belum dipasang (langkah 1-2).
- `CUDA diminta tetapi tidak tersedia` : PyTorch versi CPU atau driver NVIDIA bermasalah.
- `FileNotFoundError ... images` : struktur data salah; harus `data/kvasir/images/*` dan `data/kvasir/masks/*`.
