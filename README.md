# Prediksi Biaya Medis

Aplikasi web berbasis Streamlit untuk memprediksi biaya medis tahunan pemegang polis asuransi kesehatan menggunakan model Regresi Linear Berganda.

## Dataset
Medical Cost Personal Dataset (Kaggle), 1.337 baris setelah menghapus data duplikat.
Fitur: age, sex, bmi, children, smoker, region. Target: charges.

## Model
- Algoritma: Regresi Linear Berganda
- Preprocessing: StandardScaler (atribut numerik) dan OneHotEncoder (atribut kategorikal), digabung dalam satu pipeline
- Evaluasi pada data uji (80:20): R² 0,807, MAE 4.177,05, RMSE 5.956,34
- Model disimpan dengan joblib pada file `model_biaya_medis.pkl`

## Cara Menjalankan
1. Pasang library: `pip install -r requirements.txt`
2. Jalankan aplikasi: `streamlit run biaya_app.py`
3. Buka `http://localhost:8501` pada browser.

## Struktur Berkas
- `biaya_app.py`: kode aplikasi Streamlit
- `model_biaya_medis.pkl`: pipeline model
- `requirements.txt`: daftar library beserta versinya