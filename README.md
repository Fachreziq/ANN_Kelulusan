# TA-11 – Prediksi Kelulusan Mahasiswa Tepat Waktu (ANN)
Fadhly Muhammad Fachrezi | NIM 301240001 | Kelas 5A | Pembelajaran Mesin

Realisasi rancangan TP-11: klasifikasi biner (0 = Terlambat, 1 = Tepat Waktu) dengan ANN Keras.

> **Catatan data:** `data/kelulusan_mahasiswa.csv` adalah dataset **sintetis** (dibuat oleh `generate_dataset.py`, seed 42). Ganti dengan data asli jika tersedia, dengan kolom yang sama: `IPK, Absensi, TOEFL, Jalur_Masuk, Status_Kelulusan`.

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `TA11_ANN_Kelulusan.ipynb` | Notebook: EDA → preprocessing → model → training → grafik → evaluasi |
| `app.py` | Aplikasi deployment (Streamlit) |
| `model/` | Model `.keras`, preprocessor `.joblib`, gambar kurva & confusion matrix |
| `generate_dataset.py` | Pembuat dataset sintetis |
| `Laporan_TA11_Fadhly_301240001.pdf` | Laporan analisis |

## Menjalankan
```bash
pip install -r requirements.txt
jupyter notebook TA11_ANN_Kelulusan.ipynb      # latih ulang model
streamlit run app.py                           # jalankan aplikasi
```

## Deploy gratis (Streamlit Community Cloud)
1. Push folder ini ke GitHub (repo publik).
2. Buka https://share.streamlit.io → *New app* → pilih repo, branch `main`, file `app.py`.
3. Salin URL aplikasi ke laporan.
