"""Konstanta dan aturan ISPU (Indeks Standar Pencemar Udara).

Dataset yang dipakai (ISPU DKI Jakarta 2024-2025) berisi SUB-INDEKS ISPU tiap
polutan (skala 0-500), bukan konsentrasi mentah. ISPU harian = sub-indeks
tertinggi, lalu dikelompokkan menjadi kategori.
Acuan: Permen LHK No. P.14/MENLHK/SETJEN/KUM.1/7/2020.
"""

FITUR = ["pm10", "pm25", "so2", "co", "o3", "no2"]

NAMA_FITUR = {
    "pm10": "PM10",
    "pm25": "PM2.5",
    "so2": "SO₂",
    "co": "CO",
    "o3": "O₃",
    "no2": "NO₂",
}

# Nama kolom pada dataset asli (Satu Data Jakarta) -> nama singkat di aplikasi
ALIAS_KOLOM = {
    "pm_sepuluh": "pm10",
    "pm_duakomalima": "pm25",
    "sulfur_dioksida": "so2",
    "karbon_monoksida": "co",
    "ozon": "o3",
    "nitrogen_dioksida": "no2",
    "categori": "kategori",  # ejaan pada berkas Kaggle senadu34
    "pm_10": "pm10",
    "pm_25": "pm25",
}

KATEGORI = ["Baik", "Sedang", "Tidak Sehat", "Sangat Tidak Sehat", "Berbahaya"]

# Sub-indeks ISPU berada pada rentang 0-500
BATAS_NILAI = 500


def kategori_dari_indeks(indeks):
    if indeks <= 50:
        return "Baik"
    if indeks <= 100:
        return "Sedang"
    if indeks <= 200:
        return "Tidak Sehat"
    if indeks <= 300:
        return "Sangat Tidak Sehat"
    return "Berbahaya"


def hitung_ispu(nilai):
    """Hitung ISPU dari dict {parameter: sub-indeks}.

    Return: (sub-indeks per parameter, parameter kritis, ISPU, kategori)
    """
    sub = {p: round(float(nilai[p]), 1) for p in FITUR}
    kritis = max(sub, key=sub.get)
    ispu = sub[kritis]
    return sub, kritis, ispu, kategori_dari_indeks(ispu)
