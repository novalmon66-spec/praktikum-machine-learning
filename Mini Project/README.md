# Prediksi Kualitas Udara DKI Jakarta

Website prediksi **kategori kualitas udara (ISPU)** berbasis machine learning, dibangun dengan Python, Streamlit, dan scikit-learn. Proyek ini dibuat sebagai Mini Project mata kuliah Machine Learning.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://website-prediksi-kualitas-udara.streamlit.app/)

**Coba langsung:** https://website-prediksi-kualitas-udara.streamlit.app/

> Aplikasi berjalan di Streamlit Community Cloud (gratis). Jika lama tidak dikunjungi, aplikasi akan tidur. Klik tombol bangunkan lalu tunggu beberapa detik.

---

## Daftar isi

- [Tentang proyek](#tentang-proyek)
- [Fitur](#fitur)
- [Dataset](#dataset)
- [Metodologi](#metodologi)
- [Hasil](#hasil)
- [Teknologi](#teknologi)
- [Struktur proyek](#struktur-proyek)
- [Menjalankan di komputer sendiri](#menjalankan-di-komputer-sendiri)
- [Deploy ke Streamlit Community Cloud](#deploy-ke-streamlit-community-cloud)
- [Mengunggah dataset sendiri](#mengunggah-dataset-sendiri)
- [Keterbatasan](#keterbatasan)
- [Pengembang](#pengembang)

---

## Tentang proyek

Di Indonesia, kualitas udara dilaporkan dengan **Indeks Standar Pencemar Udara (ISPU)** yang dikelompokkan menjadi Baik, Sedang, Tidak Sehat, Sangat Tidak Sehat, dan Berbahaya. Kategori ditentukan dari sub-indeks tertinggi di antara enam polutan: PM10, PM2,5, SO₂, CO, O₃, dan NO₂.

Website ini memprediksi kategori tersebut dari enam sub-indeks polutan, membandingkan beberapa model machine learning, dan menampilkan hasilnya dalam antarmuka yang mudah dipakai, termasuk ketika sebagian data pengukuran kosong.

## Fitur

| Menu | Isi |
|---|---|
| **Dashboard** | Jumlah data, sebaran kategori, statistik fitur, pratinjau data, unduh dan unggah dataset CSV |
| **Training Model** | Preprocessing otomatis, latih satu algoritma, perbandingan 4 model dengan tuning hyperparameter, akurasi, presisi, recall, F1, confusion matrix, dan pengaruh fitur |
| **Prediksi** | Form 6 sub-indeks polutan, hasil kategori beserta tingkat keyakinan, saran singkat, grafik peluang, dan pembanding aturan ISPU |
| **Riwayat** | Daftar prediksi selama sesi, grafik ringkasan, dan tombol hapus |

Tampilan bersifat responsif sehingga nyaman dibuka dari ponsel.

## Dataset

- **Sumber:** Data ISPU DKI Jakarta periode Januari 2024 sampai November 2025 dari Dinas Lingkungan Hidup Provinsi DKI Jakarta melalui [Satu Data Jakarta](https://satudata.jakarta.go.id/).
- **Ukuran:** 3.501 baris dari 5 stasiun pemantau kualitas udara.
- **Fitur:** `pm10`, `pm25`, `so2`, `co`, `o3`, `no2` (sub-indeks ISPU, skala 0 sampai 500).
- **Target:** `kategori`.
- Kolom `max` dan `parameter_pencemar_kritis` **tidak dipakai** sebagai fitur untuk mencegah kebocoran label (data leakage).

Berkas ada di `data/ispu_dki_jakarta_2024_2025.csv`.

## Metodologi

1. **Preprocessing otomatis:** penyeragaman kolom dan label, hapus duplikat, hapus label kosong atau "Tidak Ada Data", buang kategori langka (kurang dari 10 data), validasi rentang nilai 0–500.
2. **Pembagian data:** 80% latih dan 20% uji (stratified, `random_state=42`).
3. **Pipeline:** imputasi median → `StandardScaler` → model klasifikasi (hanya dipelajari dari data latih).
4. **Algoritma yang dibandingkan:** Random Forest, Decision Tree, K-Nearest Neighbors, dan Logistic Regression.
5. **Tuning:** `GridSearchCV` dengan stratified 5-fold cross-validation, lalu model dengan akurasi CV tertinggi dipakai untuk prediksi.
6. **Evaluasi:** akurasi, presisi, recall, F1 (rata-rata makro), confusion matrix, dan feature importance.

## Hasil

Hasil pada data uji setelah tuning (angka dapat bergeser sedikit tergantung versi pustaka):

| Model | Akurasi CV | Akurasi uji | F1 makro (uji) |
|---|---|---|---|
| **Random Forest** | **97,6%** | 97,7% | 96,4% |
| Decision Tree | 97,4% | 97,8% | 96,6% |
| Logistic Regression | 93,0% | 95,4% | 92,5% |
| KNN | 91,5% | 94,1% | 89,9% |

- Model berbasis pohon jauh lebih baik daripada model linear dan KNN.
- **PM2,5** adalah fitur yang paling berpengaruh.
- Tuning hanya memberi perubahan kecil (sekitar dua data uji dari 696) dibandingkan parameter bawaan.

## Teknologi

- Python 3.10+
- [Streamlit](https://streamlit.io/) untuk antarmuka web
- [scikit-learn](https://scikit-learn.org/) untuk model machine learning
- pandas dan NumPy untuk pengolahan data
- Matplotlib untuk grafik
- Flask (versi alternatif, opsional)

## Struktur proyek

```
.
├── streamlit_app.py                         # Antarmuka Streamlit (berkas utama)
├── app.py                                   # Logika preprocessing, training, tuning (juga backend Flask)
├── ispu.py                                  # Daftar fitur, alias kolom, aturan kategori ISPU
├── data/
│   └── ispu_dki_jakarta_2024_2025.csv       # Dataset publik
├── templates/
│   └── index.html                           # Antarmuka versi Flask (alternatif)
├── .streamlit/
│   └── config.toml                          # Tema aplikasi
├── requirements.txt                         # Daftar pustaka
├── Procfile                                 # Konfigurasi hosting alternatif
├── render.yaml                              # Konfigurasi hosting alternatif
└── README.md
```

## Menjalankan di komputer sendiri

```bash
# 1. Salin repository
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO

# 2. Buat dan aktifkan virtual environment
python -m venv venv
venv\Scripts\activate            # Windows (CMD)
# source venv/bin/activate       # Mac / Linux

# 3. Pasang pustaka
pip install -r requirements.txt

# 4. Jalankan aplikasi
streamlit run streamlit_app.py
```

Buka http://localhost:8501 di peramban. Pada penggunaan pertama, Matplotlib membuat cache font sehingga proses awal bisa memakan waktu 1–3 menit. Jangan hentikan prosesnya.

**Versi Flask (opsional):**

```bash
python app.py
```

Lalu buka http://127.0.0.1:5000.

## Deploy ke Streamlit Community Cloud

1. Unggah semua berkas proyek ke repository GitHub. Pastikan `streamlit_app.py` dan `requirements.txt` berada di halaman utama repository, dan berkas dataset di folder `data/` ikut terunggah.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
3. Klik **Create app**, pilih repository dan branch `main`.
4. Isi **Main file path** dengan `streamlit_app.py`, lalu klik **Deploy**.

Jika muncul `ModuleNotFoundError`, periksa bahwa semua pustaka sudah tertulis di `requirements.txt`, lalu pilih **Manage app > Reboot app**.

## Mengunggah dataset sendiri

Di menu **Dashboard**, klik **Upload** dan pilih berkas CSV. Model akan dilatih ulang otomatis dengan dataset tersebut. Berkas harus memuat kolom berikut:

```
pm10, pm25, so2, co, o3, no2, kategori
```

Nama kolom asli dari Satu Data Jakarta (misalnya `pm_sepuluh`, `pm_duakomalima`, dan `categori`) juga dapat dibaca. Nilai polutan berupa sub-indeks ISPU (0–500), bukan konsentrasi mentah.

## Keterbatasan

- Kategori ISPU ditentukan langsung dari sub-indeks tertinggi, sehingga akurasi yang tinggi sebagian besar mencerminkan aturan tersebut. Aplikasi ini bukan peramal kondisi udara di masa depan.
- Model hanya mengenal tiga kategori (Baik, Sedang, Tidak Sehat). Kategori Sangat Tidak Sehat hanya satu baris dan Berbahaya tidak ada di data.
- Data tidak seimbang (kategori Sedang sekitar 77%) dan hanya berasal dari lima stasiun, tanpa data cuaca.
- Dataset unggahan, model, dan riwayat prediksi hanya tersimpan selama sesi peramban dan hilang saat halaman dimuat ulang.

## Pengembang

**Novalindra Saputra**, NPM 202343500150
Program Studi Teknik Informatika, Universitas Indraprasta PGRI
