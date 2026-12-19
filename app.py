import joblib, numpy as np, pandas as pd, streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Prediksi Kelulusan Tepat Waktu", page_icon="🎓")

@st.cache_resource
def load_artifacts():
    return load_model("model/ann_kelulusan.keras"), joblib.load("model/preprocessor.joblib")

model, pre = load_artifacts()

st.title("🎓 Prediksi Kelulusan Mahasiswa Tepat Waktu")
st.caption("Artificial Neural Network (Keras) | TA-11 Pembelajaran Mesin | Fadhly Muhammad Fachrezi (301240001)")

col1, col2 = st.columns(2)
with col1:
    ipk = st.number_input("IPK", 0.0, 4.0, 3.0, 0.01)
    absensi = st.slider("Kehadiran / Absensi (%)", 0, 100, 85)
with col2:
    toefl = st.number_input("Nilai TOEFL", 310, 677, 480, 1)
    jalur = st.selectbox("Jalur Masuk", ["SNBP", "SNBT", "Mandiri"])

if st.button("Prediksi", type="primary"):
    row = pd.DataFrame([{"IPK": ipk, "Absensi": absensi, "TOEFL": toefl}])
    for c in pre["dummy_cols"]:
        row[c] = int(c == f"Jalur_Masuk_{jalur}")
    row = row[pre["feature_order"]]
    nums = pd.DataFrame(pre["imputer"].transform(row[pre["num_cols"]]), columns=pre["num_cols"])
    row[pre["num_cols"]] = pre["scaler"].transform(nums)

    p = float(model.predict(row, verbose=0)[0][0])
    label = pre["classes"][int(p > 0.5)]
    if p > 0.5:
        st.success(f"Prediksi: **{label}**")
    else:
        st.error(f"Prediksi: **{label}**")
    st.metric("Probabilitas lulus tepat waktu", f"{p*100:.1f}%")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption("Ambang keputusan 0,5. Model dilatih pada data sintetis untuk keperluan tugas, bukan untuk keputusan akademik nyata.")
