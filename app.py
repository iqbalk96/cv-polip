"""UI Streamlit: segmentasi polip dengan U-Net.
  streamlit run app.py
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from data import SegDataset, find_pairs, split_pairs  # noqa: E402
from device import describe, get_device  # noqa: E402
from model import UNet  # noqa: E402

st.set_page_config(page_title="Segmentasi Polip U-Net", layout="wide")
st.title("Segmentasi Polip Kolorektal dengan U-Net")
st.caption("Dataset Kvasir-SEG. Hanya untuk keperluan akademik, bukan alat diagnosis.")


# ---------- fungsi ----------
@st.cache_resource
def load_model(path: str, device_choice: str):
    dev = get_device(device_choice)
    ck = torch.load(path, map_location=dev)
    m = UNet(base=ck["base"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck["size"], ck["base"], dev


@st.cache_data
def test_pairs():
    try:
        return [(str(i), str(m)) for i, m in split_pairs(find_pairs(ROOT / "data" / "kvasir"))[2]]
    except Exception:
        return []


def predict(model, size, dev, img: Image.Image):
    x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(dev)
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].cpu().numpy()


def edge(mask: np.ndarray, width=2):
    er = mask.copy()
    for _ in range(width):
        p = np.pad(er, 1)
        er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~er


def overlay(img, mask, style="Isi", color=(255, 0, 0), alpha=0.45):
    out = img.astype(np.float32).copy()
    if style == "Kontur":
        m = edge(mask, max(2, img.shape[0] // 200))
        out[m] = color
    else:
        out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def scores(pred, gt):
    inter = (pred & gt).sum()
    return 2 * inter / (pred.sum() + gt.sum() + 1e-8), inter / ((pred | gt).sum() + 1e-8)


def klasifikasi_polip(pred: np.ndarray, min_area_pct: float = 2.0):
    """Putusan tingkat citra: 'Polip' bila luas mask prediksi >= min_area_pct (% citra).

    Batas 2% dipilih dari uji: 146/150 citra test berpolip melewatinya, dan
    5 dari 6 potongan jaringan normal di bawahnya.
    """
    area = pred.mean() * 100
    return area >= min_area_pct, area


def png_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


@st.cache_data(show_spinner="Mengevaluasi test set...")
def eval_testset(ckpt: str, device_choice: str, thr: float):
    model, size, _, dev = load_model(ckpt, device_choice)
    ds = SegDataset([(Path(a), Path(b)) for a, b in test_pairs()], size)
    rows = []
    for i in range(len(ds)):
        x, y = ds[i]
        with torch.no_grad():
            p = (torch.sigmoid(model(x[None].to(dev)))[0, 0] > thr).cpu().numpy()
        g = y[0].numpy() > 0.5
        d, j = scores(p, g)
        tp = (p & g).sum()
        rows.append(dict(i=i, dice=d, iou=j, precision=tp / (p.sum() + 1e-8), recall=tp / (g.sum() + 1e-8)))
    return rows


# ---------- sidebar ----------
ckpts = sorted(ROOT.glob("runs/*/best.pt"))
with st.sidebar:
    st.header("Pengaturan")
    if not ckpts:
        st.error("Belum ada checkpoint di runs/*/best.pt. Latih model dulu (lihat HOW_TO_RUN.md).")
        st.stop()
    ck_name = st.selectbox("Checkpoint", [str(p.relative_to(ROOT)) for p in ckpts])
    device_choice = st.radio("Perangkat", ["auto", "cpu", "cuda"], horizontal=True)
    thr = st.slider("Ambang (threshold)", 0.05, 0.95, 0.5, 0.05)
    style = st.radio("Gaya overlay", ["Isi", "Kontur"], horizontal=True)
    alpha = st.slider("Transparansi isi", 0.1, 0.9, 0.45, 0.05, disabled=style == "Kontur")
    min_area = st.slider("Batas luas minimum polip (% citra)", 0.0, 10.0, 2.0, 0.5,
                         help="Citra dinyatakan 'Polip' bila luas area terdeteksi >= batas ini.")

ck_path = str(ROOT / ck_name)
model, size, base, dev = load_model(ck_path, device_choice)
res_file = Path(ck_path).with_name("results.json")
res = json.loads(res_file.read_text()) if res_file.exists() else None

with st.sidebar:
    st.divider()
    st.caption(f"{describe(dev)}  \nInput model: {size}x{size} px, base={base}")
    if res:
        epochs = len(res["history"])
        t = res["test"]
        st.caption(f"Dilatih {epochs} epoch  \nTest: Dice {t['dice']:.3f} | IoU {t['iou']:.3f}")
        if epochs < 20:
            st.warning("Model baru dilatih sedikit epoch; hasil belum representatif.")

tab_pred, tab_eval, tab_hist = st.tabs(["Prediksi", "Evaluasi test set", "Riwayat training"])

# ---------- tab prediksi ----------
with tab_pred:
    source = st.radio("Sumber citra", ["Unggah citra", "Sampel data test"], horizontal=True)
    img, gt = None, None
    if source == "Unggah citra":
        c1, c2 = st.columns(2)
        up = c1.file_uploader("Citra kolonoskopi", type=["jpg", "jpeg", "png", "bmp"])
        up_gt = c2.file_uploader("Mask ground truth (opsional, untuk Dice/IoU)", type=["jpg", "jpeg", "png", "bmp"])
        if up:
            img = Image.open(up).convert("RGB")
        if up_gt:
            gt = Image.open(up_gt).convert("L")
    else:
        pairs = test_pairs()
        if not pairs:
            st.warning("Dataset tidak ditemukan di data/kvasir/. Gunakan mode unggah.")
        else:
            default = st.session_state.pop("jump_to", 0)
            idx = st.slider("Indeks sampel test", 0, len(pairs) - 1, default)
            img = Image.open(pairs[idx][0]).convert("RGB")
            gt = Image.open(pairs[idx][1]).convert("L")

    if img is None:
        st.info("Pilih atau unggah citra untuk memulai.")
    else:
        prob = predict(model, size, dev, img)
        W, H = img.size
        pred = np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) > thr * 255
        img_np = np.asarray(img)
        ov = overlay(img_np, pred, style, alpha=alpha)

        is_polyp, area_pct = klasifikasi_polip(pred, min_area)
        if is_polyp:
            st.error(f"**POLIP** terdeteksi (luas {area_pct:.1f}% citra, batas {min_area:.1f}%)")
        else:
            st.success(f"**BUKAN POLIP** (luas terdeteksi {area_pct:.1f}% citra, di bawah batas {min_area:.1f}%)")

        cols = st.columns(4 if gt is not None else 3)
        cols[0].image(img_np, caption="Citra asli", width="stretch")
        cols[1].image((pred * 255).astype(np.uint8), caption="Mask prediksi", width="stretch")
        cols[2].image(ov, caption="Overlay prediksi", width="stretch")

        m = st.columns(4)
        m[0].metric("Luas area polip", f"{pred.mean() * 100:.1f}% citra")
        m[1].metric("Piksel terdeteksi", f"{int(pred.sum()):,}")
        if gt is not None:
            g = np.asarray(gt.resize((W, H), Image.NEAREST)) > 127
            cols[3].image((g * 255).astype(np.uint8), caption="Ground truth", width="stretch")
            d, j = scores(pred, g)
            m[2].metric("Dice", f"{d:.3f}")
            m[3].metric("IoU", f"{j:.3f}")
            # peta kesalahan: hijau=benar, merah=positif palsu, biru=terlewat
            err = np.zeros((*pred.shape, 3), np.uint8)
            err[pred & g] = (0, 200, 0)
            err[pred & ~g] = (230, 0, 0)
            err[~pred & g] = (0, 100, 255)
            with st.expander("Peta kesalahan"):
                st.image(err, width=360)
                st.caption("Hijau = benar, merah = positif palsu, biru = polip yang terlewat.")

        d1, d2 = st.columns(2)
        d1.download_button("Unduh mask (PNG)", png_bytes((pred * 255).astype(np.uint8)), "mask.png", "image/png")
        d2.download_button("Unduh overlay (PNG)", png_bytes(ov), "overlay.png", "image/png")
        with st.expander("Peta probabilitas"):
            st.image((prob * 255).astype(np.uint8), width=360, caption="Terang = model yakin polip")

# ---------- tab evaluasi ----------
with tab_eval:
    pairs = test_pairs()
    if not pairs:
        st.warning("Dataset tidak ditemukan di data/kvasir/.")
    else:
        st.write(f"Evaluasi pada {len(pairs)} citra test (threshold {thr}, resolusi model {size}px).")
        if st.button("Jalankan evaluasi", type="primary"):
            st.session_state["eval"] = (ck_path, thr, eval_testset(ck_path, device_choice, thr))
        ev = st.session_state.get("eval")
        if ev and ev[0] == ck_path and ev[1] == thr:
            rows = ev[2]
            m = st.columns(4)
            for c, k in zip(m, ["dice", "iou", "precision", "recall"]):
                c.metric(k.capitalize() if k != "iou" else "IoU", f"{np.mean([r[k] for r in rows]):.3f}")

            dices = np.array([r["dice"] for r in rows])
            hist, _ = np.histogram(dices, bins=10, range=(0, 1))
            st.subheader("Sebaran Dice per citra")
            st.bar_chart({"jumlah citra": hist}, x_label="Dice (0,0 - 1,0 per 0,1)", y_label="jumlah citra")
            st.caption(f"Citra dengan Dice < 0,5: {(dices < 0.5).sum()} dari {len(dices)}.")

            order = np.argsort(dices)
            for title, sel in [("Kasus terburuk (bahan analisis kegagalan)", order[:3]),
                               ("Kasus terbaik", order[::-1][:3])]:
                st.subheader(title)
                cs = st.columns(3)
                for c, k in zip(cs, sel):
                    ip, mp = pairs[rows[k]["i"]]
                    im = Image.open(ip).convert("RGB")
                    gm = np.asarray(Image.open(mp).convert("L").resize(im.size, Image.NEAREST)) > 127
                    pr = predict(model, size, dev, im)
                    pm = np.asarray(Image.fromarray((pr * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)) > thr * 255
                    ino = np.asarray(im)
                    both = np.concatenate([overlay(ino, gm, "Kontur", (0, 255, 0)),
                                           overlay(ino, pm, "Kontur", (255, 0, 0))], axis=1)
                    c.image(both, caption=f"Indeks {rows[k]['i']} | Dice {rows[k]['dice']:.2f} (kiri GT hijau, kanan prediksi merah)",
                            width="stretch")
                    if c.button("Buka di tab Prediksi", key=f"{title}{k}"):
                        st.session_state["jump_to"] = rows[k]["i"]
                        st.info("Pilih 'Sampel data test' di tab Prediksi; slider akan melompat ke indeks ini.")

# ---------- tab riwayat ----------
with tab_hist:
    if not res:
        st.info("results.json tidak ditemukan di folder checkpoint.")
    else:
        h = res["history"]
        st.subheader("Metrik validasi per epoch")
        st.line_chart({k: [e[k] for e in h] for k in ["dice", "iou", "precision", "recall"]}, x_label="epoch")
        st.subheader("Loss training per epoch")
        st.line_chart({"loss": [e["loss"] for e in h]}, x_label="epoch")
        st.subheader("Hasil akhir (test)")
        st.table({k: [f"{v:.3f}"] for k, v in res["test"].items()})
