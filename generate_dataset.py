"""Membuat dataset SINTETIS kelulusan mahasiswa (untuk latihan TA-11).
Ganti data/kelulusan_mahasiswa.csv dengan data asli jika tersedia (kolom harus sama)."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 2000
ipk     = np.clip(rng.normal(3.1, 0.40, n), 2.0, 4.0).round(2)
absensi = np.clip(rng.normal(85, 10, n), 40, 100).round(1)
toefl   = np.clip(rng.normal(480, 60, n), 310, 677).round(0)
jalur   = rng.choice(["SNBP", "SNBT", "Mandiri"], n, p=[0.30, 0.40, 0.30])

efek_jalur = pd.Series(jalur).map({"SNBP": 0.4, "SNBT": 0.1, "Mandiri": -0.3}).values
z = (3.2*(ipk-2.85) + 0.06*(absensi-78) + 0.012*(toefl-440) + efek_jalur
     + rng.normal(0, 0.7, n))
p = 1/(1+np.exp(-z))
lulus = rng.random(n) < p

df = pd.DataFrame({"IPK": ipk, "Absensi": absensi, "TOEFL": toefl,
                   "Jalur_Masuk": jalur,
                   "Status_Kelulusan": np.where(lulus, "Tepat Waktu", "Terlambat")})

# sisipkan missing value (~3%) agar tahap imputasi bermakna
for col in ["IPK", "Absensi", "TOEFL"]:
    idx = rng.choice(n, size=int(0.03*n), replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("data/kelulusan_mahasiswa.csv", index=False)
print(df.shape); print(df["Status_Kelulusan"].value_counts()); print(df.isna().sum())
