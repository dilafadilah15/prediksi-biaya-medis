import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Biaya Medis", page_icon="🏥", layout="centered")

MODEL_PATH = "model_biaya_medis.pkl"
FITUR = ["age", "sex", "bmi", "children", "smoker", "region"]

# Rentang data latih untuk peringatan input di luar rentang
RENTANG_LATIH = {"age": (18, 64), "bmi": (15.96, 53.13), "children": (0, 5)}

# Hasil evaluasi model pada data uji
METRIK = {"R²": 0.807, "MAE": 4177.05, "RMSE": 5956.34}

# Rata-rata biaya medis pada dataset sebagai pembanding grafik
RATA_RATA = {"Rata-rata non-perokok": 8440.66, "Rata-rata perokok": 32050.23}


# Memuat model dengan caching agar tidak dimuat ulang setiap interaksi
@st.cache_resource
def muat_model(path):
    return joblib.load(path)


# Menangani error ketika file model tidak ditemukan atau gagal dimuat
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan. Pastikan file berada satu folder dengan aplikasi.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🏥 Prediksi Biaya Medis")
st.write("Masukkan data pemegang polis asuransi untuk memperoleh prediksi biaya medis tahunan (dalam USD).")

# Input numerik (kolom kiri) dan kategorikal (kolom kanan)
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=30, step=1)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    children = st.number_input("Jumlah anak/tanggungan", min_value=0, max_value=10, value=0, step=1)
with col2:
    sex = st.selectbox("Jenis kelamin", ["female", "male"])
    smoker = st.radio("Perokok", ["no", "yes"], horizontal=True)
    region = st.selectbox("Wilayah", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Prediksi Biaya Medis"):
    nilai = {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}

    # Memvalidasi input terhadap rentang data latih
    luar = [f for f, (bawah, atas) in RENTANG_LATIH.items() if not bawah <= nilai[f] <= atas]
    if luar:
        st.warning(
            "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
            "(age: 18-64; bmi: 15,96-53,13; children: 0-5). Prediksi kurang reliable."
        )

    # Menangani error ketika prediksi gagal
    try:
        data = pd.DataFrame([nilai], columns=FITUR)
        hasil = float(model.predict(data)[0])
    except Exception as e:
        st.error(f"Prediksi gagal dilakukan: {e}")
    else:
        hasil = max(hasil, 0.0)  # biaya medis tidak boleh negatif
        st.subheader("Hasil Prediksi")
        st.metric("Prediksi biaya medis", f"$ {hasil:,.2f}")
        st.success("Prediksi berhasil dihitung.")

        # Visualisasi: prediksi dibandingkan dengan rata-rata dataset
        grafik = pd.DataFrame({"Biaya (USD)": [hasil, *RATA_RATA.values()]}, index=["Prediksi Anda", *RATA_RATA.keys()])
        st.bar_chart(grafik)

# Menampilkan informasi singkat tentang model
with st.expander("Informasi Model"):
    st.write("**Algoritma:** Regresi Linear Berganda (dalam pipeline dengan StandardScaler dan OneHotEncoder)")
    st.write("**Dataset:** Medical Cost Personal Dataset (Kaggle), 1.337 baris, 6 fitur, target `charges`")
    st.write("**Evaluasi pada data uji:**")
    k1, k2, k3 = st.columns(3)
    k1.metric("R²", f"{METRIK['R²']:.3f}")
    k2.metric("MAE", f"{METRIK['MAE']:,.2f}")
    k3.metric("RMSE", f"{METRIK['RMSE']:,.2f}")

st.caption("Hasil merupakan estimasi model berdasarkan pola pada data latih, bukan jaminan biaya medis sebenarnya.")