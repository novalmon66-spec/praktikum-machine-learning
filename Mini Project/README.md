# Website Prediksi Kualitas Udara (Mini Project Machine Learning)

Aplikasi web berbasis Python (**Flask + scikit-learn**) untuk memprediksi **kategori kualitas udara (ISPU)**
dari sub-indeks polutan PM10, PM2.5, SO₂, CO, O₃, dan NO₂.

## Kesesuaian dengan ketentuan mini project (modul bab 14)

| Ketentuan | Pemenuhan |
|---|---|
| Dataset publik | **ISPU DKI Jakarta 2024–2025** dari Dinas Lingkungan Hidup DKI Jakarta (Satu Data Jakarta), 3.501 baris, 5 stasiun pemantau. File: `data/ispu_dki_jakarta_2024_2025.csv` |
| Membandingkan minimal 2 model | 4 model: Random Forest, Decision Tree, KNN, Logistic Regression |
| Hyperparameter tuning dengan cross-validation | `GridSearchCV` dengan `StratifiedKFold` 5 lipatan pada data latih, lalu dievaluasi pada data uji |
| Aplikasi sederhana Streamlit/Flask | Streamlit (`streamlit_app.py`) dan Flask (`app.py` + `templates/index.html`), keduanya memakai logika model yang sama |

## Fitur

| Fitur | Keterangan |
|---|---|
| Dashboard dataset | Jumlah data, sebaran kategori (grafik), statistik, pratinjau data, unduh/unggah CSV |
| Preprocessing otomatis | Hapus duplikat, hapus baris tanpa label atau "Tidak Ada Data", hapus kategori langka (<10 data), tandai nilai tidak valid, isi nilai kosong dengan median, standarisasi |
| Training model | Pilih algoritma dan porsi data uji |
| Perbandingan dan tuning | Tombol "Jalankan perbandingan dan tuning": tabel hasil, grafik, model terbaik otomatis aktif |
| Akurasi model | Akurasi, presisi, recall, F1, validasi silang, confusion matrix, pengaruh fitur |
| Form prediksi | Input 6 sub-indeks (0–500) dengan tombol contoh |
| Hasil dan grafik | Kategori, keyakinan model, saran, grafik peluang dan nilai input |
| Riwayat | Disimpan di `data/riwayat.json` |

## Struktur folder

```
ml-web/
├── app.py                                   # backend Flask + model ML
├── streamlit_app.py                         # versi Streamlit (untuk hosting)
├── .streamlit/config.toml                   # tema Streamlit
├── ispu.py                                  # konstanta & aturan ISPU
├── data/ispu_dki_jakarta_2024_2025.csv      # dataset publik
├── templates/index.html                     # tampilan web
├── requirements.txt
├── Procfile / render.yaml                   # untuk hosting
├── README.md
└── .gitignore
```

## Cara menjalankan

```bash
python -m venv venv
venv\Scripts\activate        # Windows PowerShell: venv\Scripts\Activate.ps1 | Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000. Model dasar (Random Forest) otomatis dilatih saat aplikasi mulai.

## Alur machine learning

1. Baca dataset dan samakan nama kolom (`pm_sepuluh` → `pm10`, dst.)
2. Preprocessing (lihat tabel fitur di atas)
3. Split data latih/uji 80:20 (stratified, `random_state=42`)
4. Pipeline: imputasi median → StandardScaler → model
5. GridSearchCV (5-fold) untuk tiap algoritma → pilih akurasi CV tertinggi
6. Evaluasi model terbaik pada data uji, lalu dipakai untuk prediksi

## Catatan penting untuk pembahasan

- Fitur adalah **sub-indeks ISPU**, dan kategori ditentukan dari sub-indeks **tertinggi**. Karena aturan itu hampir deterministik, akurasi model tinggi (sekitar 97–98%). Kesalahan terutama muncul karena sebagian nilai polutan kosong (misalnya PM10) dan nilai yang dekat batas kategori.
- Kolom `max` dan `parameter_pencemar_kritis` **tidak dipakai sebagai fitur** agar tidak terjadi kebocoran label.
- Data sangat tidak seimbang: kategori Sedang mendominasi, dan "Sangat Tidak Sehat" hanya 1 baris sehingga dibuang. Model hanya mengenal Baik, Sedang, dan Tidak Sehat.
- Jika mengunggah dataset lain, dataset asli otomatis disalin ke `data/ispu_dki_jakarta_2024_2025.asli.csv`.

## Hosting

**PythonAnywhere (gratis):** unggah folder, jalankan `pip install --user -r requirements.txt`, buat web app *Manual configuration*,
isi file WSGI dengan:
```python
import sys
sys.path.insert(0, "/home/USERNAME/ml-web")
from app import app as application
```
lalu *Reload*.

**Render:** unggah ke GitHub, pilih *New > Blueprint* (memakai `render.yaml`).

## Versi Streamlit dan hosting di Streamlit Community Cloud

`streamlit_app.py` memiliki fitur yang sama dengan versi Flask (dashboard, training, perbandingan model dan tuning, prediksi, riwayat).
Perbedaannya, tiap pengunjung memiliki model, dataset unggahan, dan riwayat sendiri (disimpan selama sesi browser).

**Menjalankan di komputer sendiri**
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Buka alamat yang tampil di terminal (biasanya http://localhost:8501).

**Hosting gratis di Streamlit Community Cloud**
1. Unggah isi folder proyek ke repository GitHub (file `streamlit_app.py` dan `requirements.txt` berada di root repository):
   ```bash
   git init
   git add .
   git commit -m "Prediksi kualitas udara"
   git branch -M main
   git remote add origin https://github.com/USERNAME/NAMA-REPO.git
   git push -u origin main
   ```
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Klik *Create app*, pilih repository dan branch `main`.
4. Isi *Main file path* dengan `streamlit_app.py`. (Jika proyek berada di subfolder, tulis `ml-web/streamlit_app.py`.)
5. Klik *Deploy*. Proses pertama sekitar 2-5 menit, lalu aplikasi dapat dibuka lewat alamat `https://NAMA-APP.streamlit.app`.

Catatan: aplikasi gratis akan tidur jika lama tidak dikunjungi (cukup klik tombol bangunkan), dan berkas `data/ispu_dki_jakarta_2024_2025.csv`
harus ikut terunggah ke GitHub.
