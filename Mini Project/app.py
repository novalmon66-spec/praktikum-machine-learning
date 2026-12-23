"""Website prediksi kualitas udara (Flask + scikit-learn).

Dataset publik: ISPU DKI Jakarta 2024-2025 (Dinas Lingkungan Hidup DKI Jakarta
melalui Satu Data Jakarta).
"""
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import joblib
import shutil
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ispu import (ALIAS_KOLOM, BATAS_NILAI, FITUR, KATEGORI, NAMA_FITUR,
                  hitung_ispu)

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "ispu_dki_jakarta_2024_2025.csv"
ASLI_PATH = BASE / "data" / "ispu_dki_jakarta_2024_2025.asli.csv"
RIWAYAT_PATH = BASE / "data" / "riwayat.json"
MODEL_PATH = BASE / "model" / "model_udara.joblib"
TARGET = "kategori"
MIN_DATA_KELAS = 10  # kategori dengan data lebih sedikit dibuang
LABEL_TIDAK_VALID = {"tidak ada data", "null", "nan", ""}

SARAN = {
    "Baik": "Udara bersih dan aman untuk beraktivitas di luar ruangan.",
    "Sedang": "Dapat diterima, tetapi kelompok sensitif (anak, lansia, penderita asma) sebaiknya mengurangi aktivitas berat di luar.",
    "Tidak Sehat": "Dapat merugikan kesehatan sebagian orang. Kurangi aktivitas di luar ruangan dan gunakan masker.",
    "Sangat Tidak Sehat": "Berisiko bagi semua orang. Hindari aktivitas di luar ruangan; gunakan masker N95 bila harus keluar.",
    "Berbahaya": "Kondisi darurat. Tetap di dalam ruangan, tutup ventilasi, dan ikuti arahan pihak berwenang.",
}

ALGORITMA = {
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, random_state=42),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=7),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
}

# Kandidat hyperparameter untuk GridSearchCV
GRID = {
    "Random Forest": {"model__n_estimators": [100, 200],
                      "model__max_depth": [None, 10],
                      "model__min_samples_split": [2, 5]},
    "Decision Tree": {"model__max_depth": [3, 5, 8, None],
                      "model__min_samples_leaf": [1, 5]},
    "KNN": {"model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"]},
    "Logistic Regression": {"model__C": [0.1, 1, 10]},
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # batas unggah 5 MB
kunci = threading.Lock()
STATE = {"pipeline": None, "meta": None, "perbandingan": None}


# --------------------------------------------------------------------------
# Dataset & preprocessing
# --------------------------------------------------------------------------
def urutkan_kelas(kelas):
    return sorted(kelas, key=lambda k: KATEGORI.index(k) if k in KATEGORI else 99)


def normalisasi(df):
    """Samakan nama kolom/label dan pastikan kolom wajib ada."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=ALIAS_KOLOM)  # terima nama kolom asli Satu Data Jakarta
    kurang = [c for c in FITUR + [TARGET] if c not in df.columns]
    if kurang:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(kurang))
    df[TARGET] = df[TARGET].astype("string").str.strip().str.title()
    return df


def baca_dataset(path=DATA_PATH):
    return normalisasi(pd.read_csv(path))


def info_dataset():
    df = baca_dataset()
    angka = df[FITUR].apply(pd.to_numeric, errors="coerce")
    statistik = angka.describe().T[["mean", "std", "min", "50%", "max"]].round(2)
    distribusi = df[TARGET].value_counts()
    return {
        "baris": int(len(df)),
        "kolom": list(df.columns),
        "fitur": FITUR,
        "nama_fitur": NAMA_FITUR,
        "target": TARGET,
        "distribusi": {k: int(distribusi[k]) for k in urutkan_kelas(distribusi.index)},
        "kosong": {c: int(df[c].isna().sum()) for c in FITUR + [TARGET]},
        "statistik": json.loads(statistik.to_json(orient="index")),
        "preview": json.loads(df.head(10).to_json(orient="records")),
    }


def preprocess(df):
    """Pembersihan data otomatis. Imputasi & scaling dilakukan di Pipeline
    (hanya dipelajari dari data latih) agar tidak terjadi kebocoran data."""
    laporan = {"baris_awal": int(len(df))}
    df = df.copy()

    df[FITUR] = df[FITUR].apply(pd.to_numeric, errors="coerce")

    laporan["duplikat_dihapus"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Baris tanpa label, atau berlabel "Tidak Ada Data", tidak bisa dipakai belajar
    tanpa_label = df[TARGET].isna() | df[TARGET].str.lower().isin(LABEL_TIDAK_VALID)
    laporan["tanpa_label_dihapus"] = int(tanpa_label.sum())
    df = df[~tanpa_label]

    # Kategori yang terlalu sedikit datanya tidak bisa dipelajari/dievaluasi
    jumlah = df[TARGET].value_counts()
    langka = jumlah[jumlah < MIN_DATA_KELAS]
    laporan["kelas_langka_dihapus"] = {str(k): int(v) for k, v in langka.items()}
    df = df[~df[TARGET].isin(langka.index)]

    tidak_valid = {}
    for f in FITUR:
        mask = (df[f] < 0) | (df[f] > BATAS_NILAI)
        tidak_valid[f] = int(mask.sum())
        df.loc[mask, f] = np.nan
    laporan["nilai_tidak_valid"] = tidak_valid

    laporan["nilai_kosong_diisi"] = {f: int(df[f].isna().sum()) for f in FITUR}
    laporan["baris_akhir"] = int(len(df))
    laporan["langkah_pipeline"] = [
        "Imputasi nilai kosong dengan median",
        "Standarisasi fitur (StandardScaler)",
    ]
    return df.reset_index(drop=True), laporan


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def buat_pipeline(nama):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ALGORITMA[nama]()),
    ])


def pentingnya_fitur(pipe):
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        nilai = model.feature_importances_
    elif hasattr(model, "coef_"):
        nilai = np.abs(model.coef_).mean(axis=0)
        nilai = nilai / nilai.sum()
    else:
        return None
    return {NAMA_FITUR[f]: round(float(v), 4) for f, v in zip(FITUR, nilai)}


def _data_latih(test_size, mentah=None):
    test_size = min(max(float(test_size), 0.1), 0.5)
    df, laporan = preprocess(baca_dataset() if mentah is None else mentah)
    X, y = df[FITUR], df[TARGET].astype(str)
    jumlah = y.value_counts()
    if len(jumlah) < 2:
        raise ValueError("Dataset harus memiliki minimal 2 kategori.")
    stratify = y if jumlah.min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify)
    return {"X": X, "y": y, "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
            "jumlah": jumlah, "laporan": laporan, "test_size": test_size}


def _meta(pipe, nama, d, mulai, parameter=None):
    """Evaluasi pipeline yang sudah dilatih pada data uji dan susun ringkasannya."""
    pred = pipe.predict(d["X_te"])
    labels = urutkan_kelas(pipe.classes_)
    prec, rec, f1, _ = precision_recall_fscore_support(
        d["y_te"], pred, average="macro", zero_division=0)
    rep = classification_report(d["y_te"], pred, labels=labels, output_dict=True, zero_division=0)

    akurasi_cv, n_lipat = None, int(min(5, d["jumlah"].min()))
    if n_lipat >= 2:
        cv = StratifiedKFold(n_splits=n_lipat, shuffle=True, random_state=42)
        akurasi_cv = round(float(cross_val_score(clone(pipe), d["X"], d["y"], cv=cv).mean()), 4)

    return {
        "algoritma": nama,
        "parameter": parameter or {},
        "test_size": d["test_size"],
        "n_latih": int(len(d["X_tr"])),
        "n_uji": int(len(d["X_te"])),
        "akurasi": round(float(accuracy_score(d["y_te"], pred)), 4),
        "presisi": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "akurasi_cv": akurasi_cv,
        "lipatan_cv": n_lipat if akurasi_cv is not None else None,
        "labels": labels,
        "matriks": confusion_matrix(d["y_te"], pred, labels=labels).tolist(),
        "laporan_kelas": [
            {"kelas": k, "presisi": round(rep[k]["precision"], 3),
             "recall": round(rep[k]["recall"], 3), "f1": round(rep[k]["f1-score"], 3),
             "jumlah": int(rep[k]["support"])} for k in labels],
        "pentingnya_fitur": pentingnya_fitur(pipe),
        "waktu_latih": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "durasi_detik": round(time.time() - mulai, 2),
        "preprocessing": d["laporan"],
    }


def _simpan_model(pipe, meta):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "meta": meta}, MODEL_PATH)
    with kunci:
        STATE["pipeline"], STATE["meta"] = pipe, meta


def latih(nama="Random Forest", test_size=0.2, mentah=None, kembalikan_model=False):
    """Latih satu algoritma dengan parameter bawaan.

    mentah: DataFrame (sudah dinormalisasi) bila tidak memakai dataset bawaan.
    kembalikan_model: True -> return (meta, pipeline) tanpa mengubah model global
    (dipakai versi Streamlit agar tiap pengunjung punya model sendiri)."""
    if nama not in ALGORITMA:
        raise ValueError("Algoritma tidak dikenal.")
    mulai = time.time()
    d = _data_latih(test_size, mentah)
    pipe = buat_pipeline(nama)
    pipe.fit(d["X_tr"], d["y_tr"])
    meta = _meta(pipe, nama, d, mulai)
    if kembalikan_model:
        return meta, pipe
    _simpan_model(pipe, meta)
    return meta


def bandingkan(test_size=0.2, mentah=None, kembalikan_model=False):
    """Bandingkan semua algoritma dengan GridSearchCV (cross-validation pada
    data latih), lalu pakai model terbaik (akurasi CV tertinggi)."""
    mulai = time.time()
    d = _data_latih(test_size, mentah)
    n_lipat = int(min(5, d["y_tr"].value_counts().min()))
    if n_lipat < 2:
        raise ValueError("Data terlalu sedikit untuk cross-validation.")
    cv = StratifiedKFold(n_splits=n_lipat, shuffle=True, random_state=42)

    hasil, terbaik = [], None
    for nama in ALGORITMA:
        t0 = time.time()
        gs = GridSearchCV(buat_pipeline(nama), GRID[nama], cv=cv, scoring="accuracy")
        gs.fit(d["X_tr"], d["y_tr"])
        pred = gs.predict(d["X_te"])
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        _, _, f1, _ = precision_recall_fscore_support(
            d["y_te"], pred, average="macro", zero_division=0)
        hasil.append({
            "algoritma": nama,
            "parameter": params,
            "kombinasi": int(len(gs.cv_results_["params"])),
            "akurasi_cv": round(float(gs.best_score_), 4),
            "akurasi_uji": round(float(accuracy_score(d["y_te"], pred)), 4),
            "f1_uji": round(float(f1), 4),
            "durasi_detik": round(time.time() - t0, 1),
        })
        if terbaik is None or gs.best_score_ > terbaik[0]:
            terbaik = (gs.best_score_, nama, gs.best_estimator_, params)

    _, nama, pipe, params = terbaik
    meta = _meta(pipe, nama, d, mulai, params)
    perbandingan = {"hasil": hasil, "terbaik": nama, "lipatan": n_lipat,
                    "test_size": d["test_size"],
                    "waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S")}
    if kembalikan_model:
        return {"perbandingan": perbandingan, "model": meta}, pipe
    _simpan_model(pipe, meta)
    STATE["perbandingan"] = perbandingan
    return {"perbandingan": perbandingan, "model": meta}


# --------------------------------------------------------------------------
# Riwayat
# --------------------------------------------------------------------------
def baca_riwayat():
    if not RIWAYAT_PATH.exists():
        return []
    try:
        return json.loads(RIWAYAT_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def simpan_riwayat(item):
    with kunci:
        data = baca_riwayat()
        item["id"] = (data[0]["id"] + 1) if data else 1
        data.insert(0, item)
        RIWAYAT_PATH.parent.mkdir(exist_ok=True)
        RIWAYAT_PATH.write_text(json.dumps(data[:200], ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
def galat(pesan, kode=400):
    return jsonify({"error": pesan}), kode


@app.route("/")
def beranda():
    return render_template(
        "index.html",
        fitur=FITUR, nama_fitur=NAMA_FITUR, algoritma=list(ALGORITMA), kategori=KATEGORI)


@app.route("/api/status")
def status():
    try:
        _, laporan = preprocess(baca_dataset())
        return jsonify({"dataset": info_dataset(), "preprocessing": laporan,
                        "model": STATE["meta"], "perbandingan": STATE["perbandingan"]})
    except Exception as e:
        return galat(str(e))


@app.route("/api/train", methods=["POST"])
def train():
    isi = request.get_json(silent=True) or {}
    try:
        return jsonify(latih(isi.get("algoritma", "Random Forest"), isi.get("test_size", 0.2)))
    except Exception as e:
        return galat(str(e))


@app.route("/api/compare", methods=["POST"])
def compare():
    isi = request.get_json(silent=True) or {}
    try:
        return jsonify(bandingkan(isi.get("test_size", 0.2)))
    except Exception as e:
        return galat(str(e))


@app.route("/api/predict", methods=["POST"])
def predict():
    if STATE["pipeline"] is None:
        return galat("Model belum dilatih.", 409)
    isi = request.get_json(silent=True) or {}
    nilai = {}
    for f in FITUR:
        try:
            v = float(isi.get(f))
        except (TypeError, ValueError):
            return galat(f"Nilai {NAMA_FITUR[f]} harus berupa angka.")
        if not np.isfinite(v) or v < 0 or v > BATAS_NILAI:
            return galat(f"Nilai {NAMA_FITUR[f]} harus antara 0 dan {BATAS_NILAI}.")
        nilai[f] = v

    with kunci:
        pipe, meta = STATE["pipeline"], STATE["meta"]
    proba = pipe.predict_proba(pd.DataFrame([nilai], columns=FITUR))[0]
    hasil = str(pipe.classes_[int(np.argmax(proba))])
    peluang = {str(k): round(float(p), 4) for k, p in zip(pipe.classes_, proba)}
    peluang = {k: peluang[k] for k in urutkan_kelas(peluang)}

    sub, kritis, ispu, kategori_ispu = hitung_ispu(nilai)
    keluaran = {
        "prediksi": hasil,
        "keyakinan": peluang[hasil],
        "peluang": peluang,
        "saran": SARAN.get(hasil, ""),
        "ispu": {"sub_indeks": {NAMA_FITUR[p]: v for p, v in sub.items()},
                 "parameter_kritis": NAMA_FITUR[kritis], "nilai": ispu, "kategori": kategori_ispu},
    }
    simpan_riwayat({
        "waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "input": nilai, "prediksi": hasil, "keyakinan": peluang[hasil],
        "algoritma": meta["algoritma"], "ispu": ispu,
    })
    return jsonify(keluaran)


@app.route("/api/history", methods=["GET", "DELETE"])
def riwayat():
    if request.method == "DELETE":
        with kunci:
            RIWAYAT_PATH.write_text("[]", encoding="utf-8")
        return jsonify({"ok": True})
    return jsonify(baca_riwayat())


@app.route("/api/upload", methods=["POST"])
def unggah():
    berkas = request.files.get("file")
    if not berkas or not berkas.filename.lower().endswith(".csv"):
        return galat("Pilih berkas berformat .csv.")
    sementara = DATA_PATH.with_suffix(".upload.csv")
    try:
        berkas.save(sementara)
        baca_dataset(sementara)  # validasi kolom
        if not ASLI_PATH.exists():
            shutil.copyfile(DATA_PATH, ASLI_PATH)  # simpan dataset asli
        sementara.replace(DATA_PATH)
        STATE["perbandingan"] = None
        meta = latih(STATE["meta"]["algoritma"] if STATE["meta"] else "Random Forest")
        return jsonify({"ok": True, "model": meta})
    except Exception as e:
        sementara.unlink(missing_ok=True)
        return galat(str(e))


@app.route("/unduh-dataset")
def unduh():
    baca_dataset()
    return send_file(DATA_PATH, as_attachment=True, download_name=DATA_PATH.name)


def inisialisasi():
    try:
        latih("Random Forest", 0.2)
    except Exception as e:  # aplikasi tetap jalan; pengguna bisa melatih ulang
        print("Pelatihan awal gagal:", e)


if os.environ.get("ML_SKIP_INIT") != "1":  # versi Streamlit melatih sendiri
    inisialisasi()

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
