"""Versi Streamlit dari website prediksi kualitas udara.

Menjalankan:  streamlit run streamlit_app.py
Memakai ulang logika model yang sama dengan versi Flask (app.py).
Tiap pengunjung memiliki model, dataset unggahan, dan riwayat sendiri (session_state).
"""
import html
import os

os.environ["ML_SKIP_INIT"] = "1"  # app.py tidak perlu melatih model sendiri

from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import app as core
from ispu import BATAS_NILAI, FITUR, NAMA_FITUR, hitung_ispu

st.set_page_config(page_title="Prediksi Kualitas Udara", page_icon="🌫️", layout="wide")

# ---------------------------------------------------------------- desain antarmuka
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#142b2b; --muted:#647a78; --green:#087f68; --green-dark:#075b50; --mint:#e7f5ef; --line:#e2ece8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#f4faf7 0%,#f7f9fb 42%,#f7f9fb 100%); color:var(--ink); }
.block-container { max-width:1400px; padding-top:4.5rem; padding-bottom:3rem; }
[data-testid="stHeader"] { background:rgba(244,250,247,.88); }
[data-testid="stToolbar"] { right:1rem; }
.hero-wrap { position:relative; overflow:hidden; padding:30px 34px; margin:0 0 24px; border-radius:24px; color:white;
 background:linear-gradient(115deg,#073f3b 0%,#087f68 58%,#21a487 100%); box-shadow:0 16px 38px rgba(7,91,80,.16); }
.hero-wrap:after { content:' '; position:absolute; width:270px;height:270px;right:-65px;top:-130px;border:1px solid rgba(255,255,255,.16);border-radius:50%;box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
.hero-kicker { display:inline-block; padding:6px 11px; margin-bottom:12px; border-radius:999px; background:rgba(255,255,255,.14); color:#dcfff3; font-size:.76rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
.hero-title { font-family:'Manrope',sans-serif; font-size:clamp(1.8rem,3vw,2.65rem); font-weight:800; letter-spacing:-.045em; line-height:1.12; margin:0 0 9px; }
.hero-sub { color:rgba(255,255,255,.82); font-size:.98rem; max-width:760px; margin:0; line-height:1.65; }
.hero-meta { display:flex; gap:9px; flex-wrap:wrap; margin-top:19px; }
.hero-chip { padding:7px 11px; border-radius:9px; background:rgba(4,43,39,.25); border:1px solid rgba(255,255,255,.16); font-size:.78rem; color:#effff8; }
.section-note { color:var(--muted); font-size:.9rem; margin-top:-8px; margin-bottom:18px; }
h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif!important; color:var(--ink); letter-spacing:-.025em; }
h2 { font-size:1.35rem!important; font-weight:800!important; }
h3 { font-size:1.08rem!important; font-weight:750!important; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:17px 18px; border-radius:16px; box-shadow:0 5px 18px rgba(22,63,55,.035); }
[data-testid="stMetricLabel"] { color:#607572; font-weight:600; }
[data-testid="stMetricValue"] { color:#0b6255; font-family:'Manrope',sans-serif; font-weight:800; }
[data-testid="stTabs"] { background:transparent; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:7px; padding:7px; background:#eaf2ef; border:1px solid #e1ebe7; border-radius:14px; }
[data-testid="stTabs"] button[role="tab"] { border-radius:10px; padding:10px 17px; color:#526965; font-weight:650; }
[data-testid="stTabs"] button[aria-selected="true"] { background:#fff; color:#087f68; box-shadow:0 2px 8px rgba(20,60,52,.08); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:transparent; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line); border-radius:16px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; border:1px solid #cfe1da; font-weight:650; min-height:42px; transition:all .18s ease; }
.stButton>button[kind="primary"] { background:linear-gradient(110deg,#087f68,#11977c); border:0; color:white; box-shadow:0 6px 14px rgba(8,127,104,.17); }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:#087f68; color:#087f68; transform:translateY(-1px); }
.stButton>button[kind="primary"]:hover { color:#fff; filter:brightness(1.05); }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] { border-radius:10px; }
[data-testid="stFileUploader"] section { border:1px dashed #a8c9bd; border-radius:14px; background:#f8fcfa; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color:#566b68!important; opacity:1!important; }
hr { border-color:var(--line); }
footer { visibility:hidden; }
@media (max-width: 760px) {
 .block-container { padding:4.5rem 1rem 2rem; }
 .hero-wrap { padding:23px 21px; border-radius:18px; }
 .hero-sub { font-size:.88rem; }
 [data-testid="stTabs"] [data-baseweb="tab-list"] { overflow-x:auto; }
 [data-testid="stTabs"] button[role="tab"] { padding:9px 12px; font-size:.82rem; }
}
</style>
""", unsafe_allow_html=True)

WARNA = {"Baik": "#2f9e5b", "Sedang": "#2f7fc1", "Tidak Sehat": "#e0a800",
         "Sangat Tidak Sehat": "#d64533", "Berbahaya": "#1c1c1c"}
CONTOH = {
    "Baik": dict(pm10=30, pm25=40, so2=15, co=10, o3=20, no2=25),
    "Sedang": dict(pm10=55, pm25=80, so2=30, co=15, o3=40, no2=60),
    "Tidak Sehat": dict(pm10=120, pm25=150, so2=50, co=25, o3=60, no2=110),
}
KETERANGAN = {"pm10": "Sub-indeks partikulat ≤ 10 µm", "pm25": "Sub-indeks partikulat ≤ 2,5 µm",
              "so2": "Sub-indeks sulfur dioksida", "co": "Sub-indeks karbon monoksida",
              "o3": "Sub-indeks ozon", "no2": "Sub-indeks nitrogen dioksida"}
TEAL, TEAL_MUDA = "#0f6b66", "#7cc5bd"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def warna(k):
    return WARNA.get(k, "#9aa5a8")


def angka(n):
    return f"{int(round(n)):,}".replace(",", ".")


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


def sekarang():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%d-%m-%Y %H:%M:%S")
    except Exception:
        return datetime.now().strftime("%d-%m-%Y %H:%M:%S")


# ---------------------------------------------------------------- data & model
@st.cache_data(show_spinner=False)
def dataset_bawaan():
    return core.baca_dataset()


@st.cache_resource(show_spinner="Melatih model awal…")
def model_awal():
    return core.latih("Random Forest", 0.2, mentah=dataset_bawaan(), kembalikan_model=True)


ss = st.session_state
if "pipe" not in ss:
    ss.meta, ss.pipe = model_awal()
    ss.banding = None
    ss.riwayat = []
    ss.hasil = None
    ss.df = None
    ss.nama_data = "ISPU DKI Jakarta 2024–2025 (dataset bawaan)"
    ss.upload_key = 0
    ss.upload_terakhir = None
    for f in FITUR:
        ss[f"in_{f}"] = float(CONTOH["Sedang"][f])


def mentah():
    return ss.df if ss.df is not None else dataset_bawaan()


def isi_contoh(nama):
    for f in FITUR:
        ss[f"in_{f}"] = float(CONTOH[nama][f])


# ---------------------------------------------------------------- grafik
def grafik_batang(label, nilai, warna_batang, ylabel, tinggi=3.0, ymax=None, anotasi=None):
    fig, ax = plt.subplots(figsize=(6, tinggi))
    batang = ax.bar(label, nilai, color=warna_batang)
    for b, v in zip(batang, nilai):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), anotasi(v) if anotasi else f"{v:g}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel)
    if ymax:
        ax.set_ylim(0, ymax)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    return fig


def tampil_distribusi(raw):
    dist = raw[core.TARGET].fillna("(kosong)").value_counts()
    urut = core.urutkan_kelas(dist.index)
    st.pyplot(grafik_batang(urut, [int(dist[k]) for k in urut], [warna(k) for k in urut], "Jumlah data",
                            anotasi=lambda v: angka(v), ymax=dist.max() * 1.12))


# ---------------------------------------------------------------- tampilan model
def tampil_model(m):
    st.markdown(f"**Model aktif: {m['algoritma']}**" +
                (f" · parameter: {', '.join(f'{k}={v}' for k, v in m['parameter'].items())}" if m["parameter"] else ""))
    c = st.columns(5)
    c[0].metric("Akurasi data uji", pct(m["akurasi"]))
    c[1].metric("Presisi (makro)", pct(m["presisi"]))
    c[2].metric("Recall (makro)", pct(m["recall"]))
    c[3].metric("F1-score (makro)", pct(m["f1"]))
    c[4].metric(f"Akurasi CV ({m['lipatan_cv']} lipatan)" if m["akurasi_cv"] is not None else "Akurasi CV",
                pct(m["akurasi_cv"]) if m["akurasi_cv"] is not None else "-")
    st.caption(f"{angka(m['n_latih'])} data latih, {angka(m['n_uji'])} data uji · dilatih {m['waktu_latih']} ({m['durasi_detik']} detik)")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Confusion matrix**")
        cm = pd.DataFrame(m["matriks"], index=[f"Aktual: {k}" for k in m["labels"]],
                          columns=[f"Prediksi: {k}" for k in m["labels"]])
        st.dataframe(cm.style.background_gradient(cmap="Greens", axis=None))
    with kanan:
        st.markdown("**Performa tiap kategori**")
        kls = pd.DataFrame(m["laporan_kelas"]).rename(columns={
            "kelas": "Kategori", "presisi": "Presisi", "recall": "Recall", "f1": "F1", "jumlah": "Data uji"})
        st.dataframe(kls, hide_index=True)
    if m["pentingnya_fitur"]:
        st.markdown("**Pengaruh tiap fitur**")
        fi = sorted(m["pentingnya_fitur"].items(), key=lambda t: t[1])
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.barh([k for k, _ in fi], [v for _, v in fi], color=TEAL)
        ax.set_xlabel("Tingkat pengaruh")
        fig.tight_layout()
        st.pyplot(fig)


def tampil_banding(p):
    h = pd.DataFrame(p["hasil"])
    tabel = pd.DataFrame({
        "Algoritma": [r + (" ✓" if r == p["terbaik"] else "") for r in h["algoritma"]],
        "Parameter terbaik": [", ".join(f"{k}={v}" for k, v in d.items()) for d in h["parameter"]],
        "Kombinasi": h["kombinasi"],
        "Akurasi CV": [pct(v) for v in h["akurasi_cv"]],
        "Akurasi uji": [pct(v) for v in h["akurasi_uji"]],
        "F1 uji": [pct(v) for v in h["f1_uji"]],
    })
    st.dataframe(tabel, hide_index=True)
    st.caption(f"Model terbaik: **{p['terbaik']}** (GridSearchCV, validasi silang {p['lipatan']} lipatan, {p['waktu']}). "
               "Model ini sudah aktif untuk prediksi.")
    x = np.arange(len(h)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    b1 = ax.bar(x - w / 2, h["akurasi_cv"] * 100, w, color=TEAL, label="Akurasi CV (data latih)")
    b2 = ax.bar(x + w / 2, h["akurasi_uji"] * 100, w, color=TEAL_MUDA, label="Akurasi data uji")
    for bs in (b1, b2):
        for r in bs:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.2, f"{r.get_height():.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, h["algoritma"]); ax.set_ylim(80, 100); ax.set_ylabel("Akurasi (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    st.pyplot(fig)


# ---------------------------------------------------------------- kepala halaman
hero_ph = st.empty()          # diisi di akhir skrip supaya selalu memakai model & dataset terbaru
side_ph = st.sidebar.empty()


def render_header():
    nama = html.escape(ss.nama_data)
    with hero_ph.container():
        st.markdown(
            f"""<section class="hero-wrap">
          <div class="hero-kicker">🌿 Environmental intelligence</div>
          <h1 class="hero-title">Prediksi Kualitas Udara</h1>
          <p class="hero-sub">Kenali kondisi udara melalui analisis enam parameter polutan dan klasifikasi Indeks Standar Pencemar Udara (ISPU) berbasis machine learning.</p>
          <div class="hero-meta">
            <span class="hero-chip">🤖 Model aktif: {ss.meta['algoritma']}</span>
            <span class="hero-chip">✓ Akurasi uji: {pct(ss.meta['akurasi'])}</span>
            <span class="hero-chip">📍 Dataset: {nama}</span>
          </div>
        </section>""",
            unsafe_allow_html=True,
        )
    with side_ph.container():
        st.markdown("### 🌿 ISPU Monitor")
        st.caption("Sistem analisis dan prediksi kualitas udara")
        st.divider()
        st.markdown("**Model saat ini**")
        st.markdown(f"`{ss.meta['algoritma']}`")
        st.metric("Akurasi model", pct(ss.meta["akurasi"]))
        st.divider()
        st.caption("Gunakan tab Dashboard untuk melihat dataset, Training Model untuk melatih algoritma, dan Prediksi untuk menguji kondisi udara.")
        st.caption(f"Data: {ss.nama_data}")


tab_dash, tab_train, tab_pred, tab_riwayat = st.tabs(["📊  Dashboard", "🧠  Training Model", "🌫️  Prediksi", "🕘  Riwayat"])

# ================================================================= DASHBOARD
with tab_dash:
    raw = mentah()
    kosong = int(raw[FITUR + [core.TARGET]].isna().sum().sum())
    m = st.columns(4)
    m[0].metric("Baris data", angka(len(raw)))
    m[1].metric("Fitur (polutan)", len(FITUR))
    m[2].metric("Kategori pada label", raw[core.TARGET].nunique())
    m[3].metric("Nilai kosong", angka(kosong))

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Sebaran kategori")
        tampil_distribusi(raw)
    with kanan:
        st.subheader("Dataset CSV")
        st.markdown(f"**Dataset aktif:** {ss.nama_data}")
        st.caption("Dataset publik: ISPU DKI Jakarta 2024–2025 (Dinas Lingkungan Hidup DKI Jakarta melalui Satu Data Jakarta), "
                   "data harian dari 5 stasiun pemantau. Fitur berupa sub-indeks ISPU (0–500). CSV unggahan harus memuat kolom "
                   "`pm10, pm25, so2, co, o3, no2, kategori` (nama asli seperti `pm_sepuluh` juga diterima).")
        data_unduh = (core.DATA_PATH.read_bytes() if ss.df is None else raw.to_csv(index=False).encode("utf-8"))
        st.download_button("Unduh dataset aktif", data_unduh, file_name="dataset_ispu.csv", mime="text/csv")
        berkas = st.file_uploader("Unggah CSV baru (model akan dilatih ulang)", type="csv", key=f"upload_{ss.upload_key}")
        if berkas is not None and ss.upload_terakhir != (berkas.name, berkas.size):
            try:
                df_baru = core.normalisasi(pd.read_csv(berkas))
                with st.spinner("Melatih ulang model dengan dataset baru…"):
                    ss.meta, ss.pipe = core.latih(ss.meta["algoritma"], 0.2, mentah=df_baru, kembalikan_model=True)
                ss.df, ss.nama_data, ss.banding = df_baru, berkas.name, None
                ss.upload_terakhir = (berkas.name, berkas.size)
                st.rerun()
            except Exception as e:
                st.error(str(e))
        if ss.df is not None and st.button("Kembali ke dataset bawaan"):
            ss.df, ss.nama_data, ss.banding, ss.upload_terakhir = None, "ISPU DKI Jakarta 2024–2025 (dataset bawaan)", None, None
            ss.meta, ss.pipe = model_awal()
            ss.upload_key += 1
            st.rerun()

    st.subheader("Fitur dan target")
    st.dataframe(pd.DataFrame({"Kolom": [NAMA_FITUR[f] for f in FITUR] + ["kategori"],
                               "Keterangan": [KETERANGAN[f] for f in FITUR] + ["Target prediksi (kategori ISPU)"]}),
                 hide_index=True)
    st.subheader("Statistik fitur")
    stat = raw[FITUR].apply(pd.to_numeric, errors="coerce").describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
    stat.index = [NAMA_FITUR[f] for f in FITUR]
    stat.columns = ["Terisi", "Rata-rata", "Std", "Min", "Median", "Maks"]
    stat["Kosong"] = [int(raw[f].isna().sum()) for f in FITUR]
    st.dataframe(stat)
    st.subheader("10 baris pertama")
    st.dataframe(raw.head(10))

# ================================================================= TRAINING
with tab_train:
    raw = mentah()
    _, lap = core.preprocess(raw)
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Preprocessing otomatis")
        tv = ", ".join(f"{NAMA_FITUR[f]} ({n})" for f, n in lap["nilai_tidak_valid"].items() if n > 0) or "tidak ada"
        langka = ", ".join(f"{k} ({n})" for k, n in lap["kelas_langka_dihapus"].items()) or "tidak ada"
        st.markdown(
            f"1. Data awal: **{angka(lap['baris_awal'])}** baris\n"
            f"2. Baris duplikat dihapus: **{angka(lap['duplikat_dihapus'])}**\n"
            f"3. Baris tanpa label atau berlabel “Tidak Ada Data” dihapus: **{angka(lap['tanpa_label_dihapus'])}**\n"
            f"4. Kategori langka (kurang dari 10 data) dihapus: {langka}\n"
            f"5. Nilai tidak valid (negatif atau di atas 500) dijadikan kosong: {tv}\n"
            f"6. Total nilai kosong yang akan diisi median: **{angka(sum(lap['nilai_kosong_diisi'].values()))}**\n"
            f"7. Standarisasi fitur dengan StandardScaler\n"
            f"8. Data akhir: **{angka(lap['baris_akhir'])}** baris")
    with kanan:
        st.subheader("Latih model")
        algoritma = st.selectbox("Algoritma", list(core.ALGORITMA),
                                 index=list(core.ALGORITMA).index(ss.meta["algoritma"]))
        uji = st.slider("Porsi data uji (%)", 10, 40, 20, 5) / 100
        if st.button("Latih model", type="primary"):
            with st.spinner("Melatih model…"):
                try:
                    ss.meta, ss.pipe = core.latih(algoritma, uji, mentah=raw, kembalikan_model=True)
                    st.success("Model berhasil dilatih dan siap dipakai untuk prediksi.")
                except Exception as e:
                    st.error(str(e))

    st.subheader("Bandingkan model dan tuning hyperparameter")
    st.caption("Keempat algoritma dicoba dengan GridSearchCV (cross-validation 5 lipatan) pada data latih. Model dengan akurasi "
               "validasi silang tertinggi dipilih dan langsung dipakai untuk prediksi. Prosesnya sekitar 15–60 detik.")
    if st.button("Jalankan perbandingan dan tuning"):
        with st.spinner("Menjalankan GridSearchCV untuk 4 algoritma…"):
            try:
                hasil, pipe = core.bandingkan(uji, mentah=raw, kembalikan_model=True)
                ss.banding, ss.meta, ss.pipe = hasil["perbandingan"], hasil["model"], pipe
                st.success(f"Selesai. Model terbaik: {hasil['perbandingan']['terbaik']}.")
            except Exception as e:
                st.error(str(e))
    if ss.banding:
        tampil_banding(ss.banding)

    st.divider()
    tampil_model(ss.meta)

# ================================================================= PREDIKSI
with tab_pred:
    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Masukkan sub-indeks ISPU")
        st.caption(f"Isi nilai sub-indeks tiap polutan (0–{BATAS_NILAI}), sama seperti kolom pada dataset.")
        baris1, baris2 = st.columns(3), st.columns(3)
        for kol, f in zip(list(baris1) + list(baris2), FITUR):
            kol.number_input(NAMA_FITUR[f], min_value=0.0, max_value=float(BATAS_NILAI), step=1.0, key=f"in_{f}")
        st.caption("Isi dengan contoh:")
        cols = st.columns(len(CONTOH))
        for kol, nama in zip(cols, CONTOH):
            kol.button(nama, on_click=isi_contoh, args=(nama,), key=f"contoh_{nama}")
        if st.button("Prediksi", type="primary"):
            nilai = {f: float(ss[f"in_{f}"]) for f in FITUR}
            proba = ss.pipe.predict_proba(pd.DataFrame([nilai], columns=FITUR))[0]
            kelas = [str(k) for k in ss.pipe.classes_]
            hasil = kelas[int(np.argmax(proba))]
            peluang = {k: float(p) for k, p in zip(kelas, proba)}
            peluang = {k: peluang[k] for k in core.urutkan_kelas(peluang)}
            sub, kritis, ispu, kat_ispu = hitung_ispu(nilai)
            ss.hasil = {"prediksi": hasil, "keyakinan": peluang[hasil], "peluang": peluang, "sub": sub,
                        "kritis": kritis, "ispu": ispu, "kat_ispu": kat_ispu}
            ss.riwayat.append({"Waktu": sekarang(), **{NAMA_FITUR[f]: nilai[f] for f in FITUR},
                               "Hasil": hasil, "Keyakinan": peluang[hasil], "Algoritma": ss.meta["algoritma"]})
    with kanan:
        h = ss.hasil
        if h is None:
            st.info("Hasil prediksi akan muncul di sini.")
        else:
            teks = "#1c1c1c" if h["prediksi"] == "Tidak Sehat" else "#ffffff"
            st.markdown(
                f"<div style='background:{warna(h['prediksi'])};color:{teks};padding:20px 24px;border-radius:10px'>"
                f"<div style='opacity:.9;font-size:.9rem'>Prediksi kualitas udara</div>"
                f"<div style='font-size:2rem;font-weight:800;line-height:1.2'>{h['prediksi']}</div>"
                f"<div>Keyakinan model {pct(h['keyakinan'])}</div>"
                f"<p style='margin:12px 0 0'>{core.SARAN.get(h['prediksi'], '')}</p></div>", unsafe_allow_html=True)
            st.markdown("**Peluang tiap kategori**")
            kl = list(h["peluang"])
            st.pyplot(grafik_batang(kl, [round(h["peluang"][k] * 100, 1) for k in kl], [warna(k) for k in kl],
                                    "Peluang (%)", tinggi=2.6, ymax=110, anotasi=lambda v: f"{v:g}%"))
            st.markdown("**Nilai sub-indeks yang diinput**")
            pl = [NAMA_FITUR[f] for f in FITUR]
            wi = lambda v: warna(hitung_ispu({f: v for f in FITUR})[3])
            st.pyplot(grafik_batang(pl, [h["sub"][f] for f in FITUR], [wi(h["sub"][f]) for f in FITUR],
                                    "Sub-indeks", tinggi=2.6))
            cocok = h["kat_ispu"] == h["prediksi"]
            st.caption(f"Aturan ISPU (nilai tertinggi): {NAMA_FITUR[h['kritis']]} dominan dengan indeks {h['ispu']:g}, "
                       f"kategori {h['kat_ispu']}. " + ("Sama dengan prediksi model." if cocok else
                       "Berbeda dengan prediksi model: bisa karena nilai dekat batas kategori, atau kategori itu tidak ada di data latih."))

# ================================================================= RIWAYAT
with tab_riwayat:
    st.subheader("Riwayat prediksi")
    st.caption("Riwayat tersimpan selama sesi browser Anda dan hilang jika halaman dimuat ulang.")
    if not ss.riwayat:
        st.info("Belum ada prediksi. Coba buat satu di menu Prediksi.")
    else:
        df_r = pd.DataFrame(ss.riwayat[::-1])
        df_r.insert(0, "#", range(len(df_r), 0, -1))
        df_r["Keyakinan"] = [pct(v) for v in df_r["Keyakinan"]]
        st.dataframe(df_r, hide_index=True)
        hitung = pd.Series([r["Hasil"] for r in ss.riwayat]).value_counts()
        urut = core.urutkan_kelas(hitung.index)
        st.markdown("**Ringkasan prediksi per kategori**")
        st.pyplot(grafik_batang(urut, [int(hitung[k]) for k in urut], [warna(k) for k in urut], "Jumlah prediksi", tinggi=2.6))
        if st.button("Hapus semua riwayat"):
            ss.riwayat = []
            st.rerun()


render_header()  # terakhir: ss.meta & ss.nama_data sudah yang terbaru
