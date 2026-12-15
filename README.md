<div align="center">

# 🧠 Praktikum Machine Learning

**Dokumentasi praktikum Machine Learning menggunakan Python dan Jupyter Notebook.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-2ea44f)

</div>

---

## 📌 Tentang Repository

Repository ini berisi kumpulan tugas praktikum mata kuliah **Machine Learning** dari Bab 1 sampai Bab 14. Setiap materi disusun dalam Jupyter Notebook (`.ipynb`) yang berisi implementasi Python, percobaan, evaluasi, visualisasi, serta analisis hasil.

Tujuan repository ini adalah mendokumentasikan proses pembelajaran dan penerapan berbagai algoritma serta teknik Machine Learning.

## 📚 Daftar Materi

| Bab | Materi | Notebook |
|:---:|---|---|
| 01 | Alur Kerja ML Dasar dengan Iris dan KNN | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab1_Alur_Kerja_ML_SMOTE_KNN.ipynb) |
| 02 | CRISP-DM, Bias, dan Variance | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab2_CRISP-DM_Bias_Variance.ipynb) |
| 03 | Missing Value, Outlier, dan Imbalanced Data | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab3_Imputasi_Imbalanced_Data.ipynb) |
| 04 | Feature Selection dan Pipeline | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab4_Feature_Selection_Pipeline.ipynb) |
| 05 | Pruning pada Decision Tree | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab5_Pruning_Decision_Tree.ipynb) |
| 06 | KNN, Naive Bayes, dan Klasifikasi Teks | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab6_KNN_Naive_Bayes.ipynb) |
| 07 | Evaluasi Model Klasifikasi | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab7_Evaluasi_Model.ipynb) |
| 08 | Support Vector Machine (SVM) | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab8_SVM.ipynb) |
| 09 | Ensemble Learning | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab9_Ensemble_Learning.ipynb) |
| 10 | Clustering: K-Means, Hierarchical, dan DBSCAN | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab10_Clustering.ipynb) |
| 11 | Reduksi Dimensi: PCA, t-SNE, dan LDA | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab11_Reduksi_Dimensi.ipynb) |
| 12 | Neural Network (MLP) dengan Keras | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab12_Neural_Network_MLP.ipynb) |
| 13 | CNN dan Transfer Learning | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab13_CNN_Transfer_Learning.ipynb) |
| 14 | Tuning, Pemilihan Model, dan Deployment | [Buka Notebook](https://colab.research.google.com/github/novalmon66-spec/praktikum-machine-learning/blob/main/notebook/Praktikum_Bab14_Deployment_Model.ipynb) |

## 🛠️ Teknologi dan Library

- Python
- Jupyter Notebook / Google Colab
- NumPy dan Pandas
- Matplotlib dan Seaborn
- Scikit-learn
- imbalanced-learn
- TensorFlow / Keras
- Streamlit dan Joblib

## 🚀 Cara Menjalankan

### Opsi 1 — Google Colab (paling mudah)

1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **File → Upload notebook**.
3. Pilih notebook dari folder `notebooks`.
4. Jalankan setiap sel secara berurutan.

> Beberapa notebook membutuhkan instalasi library tambahan. Ikuti perintah instalasi yang tersedia di dalam notebook jika ada.

### Opsi 2 — Menjalankan di komputer lokal

Pastikan Python sudah terpasang, lalu jalankan:

```bash
git clone https://github.com/USERNAME/praktikum-machine-learning.git
cd praktikum-machine-learning

python -m venv .venv
```

Aktifkan virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Instal library:

```bash
pip install -r requirements.txt
```

Jalankan Jupyter:

```bash
jupyter notebook
```

Kemudian buka notebook yang ingin dipelajari di folder `notebooks`.

## 📁 Struktur Repository

```text
praktikum-machine-learning/
├── notebooks/
│   ├── Praktikum_Bab1_Alur_Kerja_ML_Iris_KNN.ipynb
│   ├── Praktikum_Bab2_CRISP-DM_Bias_Variance.ipynb
│   ├── ...
│   └── Praktikum_Bab14_Deployment_Model.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## 📝 Catatan

- Jalankan sel notebook secara berurutan dari atas ke bawah.
- Hasil eksperimen dapat berbeda bergantung pada versi library, pembagian data, dan lingkungan eksekusi.

---

<div align="center">

**Dibuat sebagai dokumentasi tugas praktikum Machine Learning**  
⭐ Terima kasih sudah berkunjung!

</div>
