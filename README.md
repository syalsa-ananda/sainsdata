## Prediksi Cakupan Imunisasi Anak di Indonesia Berdasarkan Faktor Kesehatan, Gizi, dan Lingkungan Menggunakan Random Forest

## 📌 Latar Belakang
Cakupan imunisasi anak merupakan salah satu indikator penting dalam sistem kesehatan masyarakat.  
Meskipun program imunisasi nasional telah berjalan, cakupan di berbagai wilayah Indonesia masih bervariasi karena dipengaruhi oleh banyak faktor seperti:
- Gizi masyarakat
- Akses air bersih dan sanitasi (WASH)
- Akses pelayanan kesehatan
- Faktor sosial ekonomi dan wilayah

**Tujuan utama proyek ini**:
> Menganalisis dan memvisualisasikan hubungan berbagai indikator kesehatan dengan cakupan imunisasi anak di Indonesia, serta melakukan prediksi cakupan imunisasi menggunakan algoritma machine learning (Random Forest).

---

## 🧰 Tech Stack
- 🐍 **Python 3.12**
- 📊 Pandas, NumPy, Matplotlib, Seaborn
- 📈 Plotly, Streamlit (Dashboard)
- 🧠 scikit-learn (Model Prediksi)
- 📅 VS Code, Google Colab, Jupyter Notebook
- ⚡ Virtual Environment (venv)

---

## 📂 Struktur Folder
```

Data Science/
│
├── dashboard/
│   ├── app.py                     # Main file Streamlit
│   ├── venv/                      # Virtual environment
│   ├── requirements.txt          # Dependensi project
│   ├── nutrition_clean.csv
│   ├── wash_clean.csv
│   ├── health_clean.csv
│   ├── immun_clean.csv
│
├── Dataset/
│   ├── nutrition_indicators_idn.csv
│   ├── immunization_coverage_and_vaccine_preventable_disease_idn.csv
│   ├── water_sanitation_and_hygiene_wash_indicators_idn.csv
│   ├── health_workforce_indicators_idn.csv
│
└── K3_Data_Science.ipynb          # Analisis EDA awal di Colab

````

---

## 🧪 Tahapan Proyek

### 1. 📝 Penentuan Topik
**Judul Proyek:**  
> “Prediksi Cakupan Imunisasi Anak di Indonesia Berdasarkan Indikator Gizi, Sanitasi, dan Kesehatan”

Alasan pemilihan:
- Imunisasi penting untuk menurunkan angka kesakitan dan kematian anak.  
- Banyak faktor lingkungan dan kesehatan yang berpengaruh pada cakupan imunisasi.  
- Data kesehatan Indonesia tersedia secara terbuka dari WHO.

---

### 2. 📥 Pengumpulan dan Pembersihan Data
**Dataset yang digunakan:**
- Gizi (`nutrition_indicators_idn.csv`)
- Sanitasi & air (`water_sanitation_and_hygiene_wash_indicators_idn.csv`)
- Kesehatan (`health_workforce_indicators_idn.csv`)
- Imunisasi (`immunization_coverage_and_vaccine_preventable_disease_idn.csv`)

Langkah yang dilakukan:
- Ekstraksi data mentah WHO
- Filtering hanya data Indonesia
- Pembersihan nilai kosong, konversi tipe data numerik (`Value_clean`)
- Simpan hasil bersih dalam file `*_clean.csv`

---

### 3. 🧠 Exploratory Data Analysis (EDA)
#### EDA 1 – Gizi vs Imunisasi
- Hitung rata-rata per indikator
- Analisis hubungan indikator gizi terhadap cakupan imunisasi
- Buat visualisasi scatter plot dan korelasi Pearson

#### EDA 2 – WASH vs Imunisasi
- Lakukan perhitungan korelasi antar indikator sanitasi dengan cakupan imunisasi
- Analisis spesifik dan rata-rata tahunan

#### EDA 3 – Urban vs Rural
- Bandingkan nilai indikator berdasarkan wilayah Urban dan Rural
- Hitung statistik deskriptif (mean, std, min, max)
- Analisis perbedaan cakupan antar wilayah

#### EDA 4 – Top Hubungan Gizi → Imunisasi
- Buat kombinasi semua indikator gizi × imunisasi
- Urutkan berdasarkan selisih absolut atau korelasi terkuat
- Identifikasi indikator yang paling relevan terhadap cakupan imunisasi

#### Visualisasi Lanjutan
- Buat **heatmap korelasi** antar faktor Gizi, WASH, Kesehatan, Imunisasi
- Buat **pairplot** untuk melihat distribusi dan hubungan antar variabel
- Buat **tren multi-indikator per tahun**

---

### 4. 📈 Model Prediksi (Random Forest)
- Gunakan `RandomForestRegressor` dari scikit-learn
- Fitur input: indikator Gizi, WASH, Kesehatan
- Target: cakupan imunisasi (misalnya MCV1)
- Metode:
  - `train_test_split`
  - Evaluasi dengan **R²**, **MAE**, **MSE**
- Output: nilai prediksi cakupan imunisasi

---

### 5. 🖥️ Pembuatan Dashboard Streamlit
#### Fitur yang tersedia:
- 📊 EDA 1 s.d. EDA 4 dengan visual interaktif
- 📉 Korelasi multi-faktor (Heatmap + Pairplot)
- 🏙️ Analisis Urban vs Rural
- 🔍 Filter berdasarkan tahun
- 📈 Grafik tren indikator per tahun
- 🤖 Prediksi cakupan imunisasi (model Random Forest)

#### Menjalankan Dashboard
```powershell
# Aktifkan virtual environment
.\venv\Scripts\Activate.ps1

# Jalankan Streamlit
streamlit run app.py
````

Dashboard dapat diakses melalui:
👉 [http://localhost:8501](http://localhost:8501)

---

## 🧰 Virtual Environment & Requirements

### Membuat Virtual Environment

```powershell
# Buat environment baru
python -m venv venv

# Aktivasi (PowerShell)
.\venv\Scripts\Activate.ps1
```

### Isi `requirements.txt`

```txt
# Data Wrangling & Analisis
pandas>=2.2.0
numpy>=1.26.0

# Visualisasi
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.24.1

# Machine Learning
scikit-learn>=1.4.2

# Dashboard
streamlit>=1.39.0

# Tambahan
ipython>=8.0.0
```

### Install dependency

```powershell
pip install -r requirements.txt
```

---

## 📊 Hasil Analisis Singkat

* Korelasi terkuat terhadap cakupan imunisasi cenderung berasal dari indikator **stunting**, **obesitas anak**, dan **breastfeeding**.
* Wilayah **Urban** menunjukkan cakupan imunisasi lebih tinggi dibanding **Rural**.
* Korelasi antar indikator bervariasi per tahun, namun tren umum menunjukkan keterkaitan antara status gizi dan imunisasi.
* Model Random Forest memberikan prediksi yang cukup stabil untuk cakupan imunisasi MCV1.

---

## 🛡️ Kendala & Solusi Teknis

| Kendala                                           | Penyebab                               | Solusi                                      |
| ------------------------------------------------- | -------------------------------------- | ------------------------------------------- |
| Perbedaan hasil korelasi antara Colab & Streamlit | perbedaan metode join data / nilai NaN | Menyamakan metode cleaning dan penggabungan |
| Error pip / streamlit                             | Environment salah                      | Pastikan `venv` aktif sebelum install       |
| Garis hijau di VS Code                            | Import belum digunakan                 | Gunakan import atau tambahkan `# noqa`      |
| Data tidak muncul di dashboard                    | rentang tahun terlalu sempit           | Perluas rentang tahun filter                |

---

## 🏁 Penutup

Proyek ini menunjukkan bagaimana **indikator kesehatan lingkungan** seperti gizi, sanitasi, dan akses kesehatan **berpengaruh terhadap cakupan imunisasi anak**.
Dengan dashboard interaktif ini, pembuat kebijakan atau peneliti dapat:

* Memahami tren & hubungan indikator kesehatan
* Mengidentifikasi faktor penting
* Melakukan prediksi cakupan imunisasi di masa depan.

---

## 👩‍💻 Author

* **Nama:** [Nama Kamu]
* 📅 *Terakhir diperbarui:* 28 Oktober 2025
* 🧠 Dibuat menggunakan: Python & Streamlit

