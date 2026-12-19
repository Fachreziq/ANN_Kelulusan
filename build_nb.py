import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# TA-11: Prediksi Kelulusan Mahasiswa Tepat Waktu dengan Artificial Neural Network (ANN)
**Nama:** Fadhly Muhammad Fachrezi | **NIM:** 301240001 | **Kelas:** 5A  
**Mata Praktikum:** Pembelajaran Mesin | **Studi kasus:** realisasi rancangan TP-11 (klasifikasi biner)

Alur notebook: 1) Load Data & EDA → 2) Preprocessing → 3) Definisi Model → 4) Training → 5) Visualisasi Loss/Accuracy → 6) Evaluasi Akhir → 7) Simpan model & prediksi data baru.""")

code("""import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import joblib, random, os
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
print("TensorFlow", tf.__version__)""")

md("## 1. Load Data & EDA Singkat")
code("""df = pd.read_csv("data/kelulusan_mahasiswa.csv")
display(df.head())
df.info()""")
code("""print("Jumlah baris, kolom:", df.shape)
print("\\nMissing value per kolom:"); print(df.isna().sum())
display(df.describe().T)""")
code("""fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(x="Status_Kelulusan", data=df, ax=ax[0], palette=["#C2C4E2", "#EED4E5"])
ax[0].set_title("Distribusi Target")
sns.countplot(x="Jalur_Masuk", hue="Status_Kelulusan", data=df, ax=ax[1], palette=["#C2C4E2", "#EED4E5"])
ax[1].set_title("Jalur Masuk vs Status")
sns.heatmap(df[["IPK","Absensi","TOEFL"]].corr(), annot=True, cmap="coolwarm", ax=ax[2])
ax[2].set_title("Korelasi Fitur Numerik")
plt.tight_layout(); plt.show()
print(df["Status_Kelulusan"].value_counts(normalize=True).round(3))""")
md("""**Catatan EDA:** terdapat missing value pada IPK, Absensi, dan TOEFL (perlu imputasi), skala ketiga fitur sangat berbeda (perlu scaling), dan target **tidak seimbang** (mayoritas *Tepat Waktu*), sehingga akurasi saja tidak cukup; F1-score dan recall kelas minoritas juga harus dilihat.""")

md("""## 2. Preprocessing (Encoding, Imputasi & Scaling)
Urutan dibuat agar **tidak terjadi data leakage**: encoding → split → imputasi & scaling di-*fit* hanya pada data latih.""")
code("""# a) Label Encoder untuk target biner (0 = Terlambat, 1 = Tepat Waktu)
le = LabelEncoder()
le.fit(df["Status_Kelulusan"])
le.classes_ = np.array(["Terlambat", "Tepat Waktu"])   # urutan eksplisit sesuai TP-11: 0 = Terlambat, 1 = Tepat Waktu
y = le.transform(df["Status_Kelulusan"])
print("Kelas:", dict(zip(le.classes_, le.transform(le.classes_))))

# b) One-Hot Encoding untuk fitur kategori nominal
X = pd.get_dummies(df.drop(columns="Status_Kelulusan"), columns=["Jalur_Masuk"], dtype=int)
NUM_COLS   = ["IPK", "Absensi", "TOEFL"]
DUMMY_COLS = [c for c in X.columns if c.startswith("Jalur_Masuk_")]
FEATURE_ORDER = NUM_COLS + DUMMY_COLS
X = X[FEATURE_ORDER]
print("Fitur akhir:", FEATURE_ORDER)""")
code("""# c) Split: Train 80% / Test 20% (stratified). Validation otomatis saat fit (validation_split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# d) Imputasi (median) -> tidak boleh ada NaN; fit hanya di data latih
imputer = SimpleImputer(strategy="median")
X_train[NUM_COLS] = imputer.fit_transform(X_train[NUM_COLS])
X_test[NUM_COLS]  = imputer.transform(X_test[NUM_COLS])

# e) Feature Scaling (WAJIB) - StandardScaler pada fitur numerik
scaler = StandardScaler()
X_train[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
X_test[NUM_COLS]  = scaler.transform(X_test[NUM_COLS])

print("NaN train:", X_train.isna().sum().sum(), "| NaN test:", X_test.isna().sum().sum())
print("Train:", X_train.shape, "| Test:", X_test.shape)
display(X_train[NUM_COLS].describe().T[["mean","std","min","max"]].round(3))""")

md("""## 3. Definisi Model (Arsitektur)
Modifikasi dari TP-11: TP-11 memakai 1 hidden layer (3-5-1), sedangkan ketentuan TA-11 mewajibkan **minimal 2 hidden layer ReLU**. Input bertambah menjadi 6 karena One-Hot Encoding `Jalur_Masuk` (3 kolom).

| Layer | Neuron | Aktivasi |
|---|---|---|
| Input | 6 | – |
| Hidden 1 | 16 | ReLU |
| Hidden 2 | 8 | ReLU (+ Dropout 0.2) |
| Output | 1 | Sigmoid |""")
code("""model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(16, activation="relu"),
    Dense(8,  activation="relu"),
    Dropout(0.2),
    Dense(1,  activation="sigmoid"),
])
model.summary()""")

md("## 4. Training Process")
code("""model.compile(optimizer=Adam(learning_rate=0.001),
              loss="binary_crossentropy", metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)

# Penanganan imbalanced data: kelas 'Terlambat' (minoritas) diberi bobot lebih besar
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
class_weight = {0: cw[0], 1: cw[1]}
print("class_weight:", {k: round(v, 3) for k, v in class_weight.items()})

history = model.fit(X_train, y_train,
                    epochs=100, batch_size=32,
                    validation_split=0.2, class_weight=class_weight,
                    callbacks=[early_stop], verbose=2)
print("Epoch yang dijalankan:", len(history.history["loss"]))""")

md("## 5. Visualisasi Grafik Loss & Accuracy (Train vs Validation)")
code("""hist = pd.DataFrame(history.history)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(hist["loss"], label="Training loss"); ax[0].plot(hist["val_loss"], label="Validation loss")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Binary crossentropy"); ax[0].legend()
ax[1].plot(hist["accuracy"], label="Training accuracy"); ax[1].plot(hist["val_accuracy"], label="Validation accuracy")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("model/learning_curves.png", dpi=150); plt.show()

best = hist["val_loss"].idxmin()
print(f"Val loss terendah di epoch {best+1}: {hist['val_loss'].min():.4f}")
print(f"Gap akhir -> train loss {hist['loss'].iloc[-1]:.4f} vs val loss {hist['val_loss'].iloc[-1]:.4f}")
print(f"Gap akhir -> train acc {hist['accuracy'].iloc[-1]:.4f} vs val acc {hist['val_accuracy'].iloc[-1]:.4f}")""")
md("""**Analisis kurva:** cek apakah *validation loss* mulai naik sementara *training loss* terus turun. Jika ya, itu tanda **overfitting**. Jika kedua kurva sama-sama tinggi dan mendatar, itu tanda **underfitting**. Interpretasi hasil aktual untuk run ini ada di sel berikutnya dan di laporan PDF.""")

md("## 6. Evaluasi Akhir pada Test Set")
code("""test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}\\n")

y_prob = model.predict(X_test, verbose=0).ravel()
y_pred = (y_prob > 0.5).astype(int)

print(f"Baseline (selalu tebak kelas mayoritas): {max(y_test.mean(), 1-y_test.mean()):.4f}\\n")
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=3))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Confusion Matrix (jumlah)")
sns.heatmap(cm/cm.sum(), annot=True, fmt=".3f", cmap="Blues", cbar=False,
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax[1])
ax[1].set_title("Confusion Matrix (proporsi)"); ax[1].set_xlabel("Prediksi"); ax[1].set_ylabel("Aktual")
plt.tight_layout(); plt.savefig("model/confusion_matrix.png", dpi=150); plt.show()""")

md("## 7. Simpan Model & Uji Prediksi Data Baru")
code("""model.save("model/ann_kelulusan.keras")
joblib.dump({"imputer": imputer, "scaler": scaler, "num_cols": NUM_COLS,
             "dummy_cols": DUMMY_COLS, "feature_order": FEATURE_ORDER,
             "classes": list(le.classes_)}, "model/preprocessor.joblib")

def prediksi(ipk, absensi, toefl, jalur):
    row = pd.DataFrame([{"IPK": ipk, "Absensi": absensi, "TOEFL": toefl}])
    for c in DUMMY_COLS: row[c] = int(c == f"Jalur_Masuk_{jalur}")
    row = row[FEATURE_ORDER]
    row[NUM_COLS] = scaler.transform(pd.DataFrame(imputer.transform(row[NUM_COLS]), columns=NUM_COLS))
    p = float(model.predict(row, verbose=0)[0][0])
    return p, ("Tepat Waktu" if p > 0.5 else "Terlambat")

for kasus in [(3.7, 95, 550, "SNBP"), (2.4, 60, 400, "Mandiri"), (3.0, 80, 450, "SNBT")]:
    p, label = prediksi(*kasus)
    print(f"IPK={kasus[0]}, Absensi={kasus[1]}%, TOEFL={kasus[2]}, Jalur={kasus[3]} -> P(tepat waktu)={p:.3f} -> {label}")""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nbf.write(nb, "TA11_ANN_Kelulusan.ipynb")
