# Dasbor Pemantauan & Peringatan Dini Harga Pangan Provinsi Lampung

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mahadata-kelompok-01-wqyjnedywajjagubqvnkhx.streamlit.app/)

**Live Demo / Link Deploy:** [https://mahadata-kelompok-01-wqyjnedywajjagubqvnkhx.streamlit.app/](https://mahadata-kelompok-01-wqyjnedywajjagubqvnkhx.streamlit.app/)

**Mata Kuliah:** Mahadata (`IF25-40402`) — Institut Teknologi Sumatera  
**Kelompok:** Kelompok 01

---

## Ringkasan Proyek

Proyek ini mengimplementasikan alur pengolahan data dan dasbor pemantauan harga pangan harian komoditas **Cabai dan Bawang** (empat komoditas utama: **Bawang Merah**, **Bawang Putih**, **Cabai Merah**, dan **Cabai Rawit**) di Provinsi Lampung yang bersumber dari **PIHPS Bank Indonesia (10 Juli 2017 – 31 Oktober 2026)**.

Alur sistem mencakup eksplorasi data (EDA), pembersihan serta rekayasa fitur deret waktu (*lag*, *moving average*, volatilitas, *rate of change*), evaluasi pemodelan prediksi harian ($t+1$) berbasis **Apache Spark MLlib** (beserta pemrosesan langsung model `Ridge` di Streamlit ketika pengguna mengunggah berkas Excel), deteksi anomali ($|Z\text{-Score}| > 3$), hingga sistem pendukung keputusan dengan 4 status siaga.

---

## Fitur Utama

Aplikasi Streamlit (`app.py`) terdiri dari sidebar kontrol global dan empat tab utama:

- **Sidebar Interaktif & Pemuatan Data Multi-Sumber**
  - Mendukung unggahan opsional berkas `.xlsx` berformat PIHPS untuk pemrosesan langsung (*live processing*).
  - Prioritas pembacaan otomatis: **Apache Parquet** (`data_processed/` & `output_bigdata/`) $\rightarrow$ **CSV Silver/Gold** $\rightarrow$ **Excel PIHPS lokal**.
  - Pengaturan cakupan komoditas (*4 Komoditas Utama*, *Semua Varietas*, atau *Pilih Manual*) dan filter rentang tanggal untuk analisis EDA.
- **Tab 1 — Eksplorasi & Kualitas Data (EDA)**
  - Ringkasan metrik jumlah rekaman, hari *trading*, nilai kosong, serta komoditas paling volatil dan paling stabil berdasarkan Koefisien Variasi (CV).
  - Visualisasi interaktif tren harga harian (*time-series*), *boxplot* distribusi & pencilan, matriks korelasi Pearson antar-komoditas, pola musiman rata-rata harga per bulan, dan tabel statistik deskriptif.
- **Tab 2 — Prediksi MLlib ($t+1$) & Deteksi Anomali**
  - Grafik periode uji kronologis per komoditas yang menampilkan harga aktual ($t+1$), hasil prediksi ($t+1$), pita batas siaga (`+15% MA-30`) dan batas surplus (`-10% MA-30`), serta penanda titik anomali ($|Z\text{-Score}| > 3$).
  - Tabel benchmark evaluasi **Apache Spark MLlib** (`Linear Regression (L2)`, `Random Forest`, `Gradient-Boosted Trees`) dibandingkan terhadap `Naive Baseline` lengkap dengan metrik MAE, RMSE, $R^2$, dan MAPE.
- **Tab 3 — Peringatan Dini & Rekomendasi Kebijakan**
  - Kartu status terkini untuk 4 komoditas utama dengan 4 level peringatan: `MERAH (SIAGA TINGGI)`, `KUNING (WASPADA)`, `HIJAU (STABIL)`, dan `BIRU (SURPLUS PANEN)`.
  - Tabel *Actionable Policy Brief* harian, grafik distribusi jumlah hari per status siaga pada periode uji, serta tombol unduh dataset keputusan dalam format `.csv` dan `.parquet`.
- **Tab 4 — Status Pipeline & Penyimpanan (M2 & M3)**
  - Pemeriksaan ketersediaan dan ukuran berkas pada lapisan Ingesti/Bronze, Silver, Gold, dan Benchmark Spark.
  - Tabel serta grafik benchmark kinerja paralelisme **Apache Spark** (`local[1]`, `local[2]`, `local[*]`), pratinjau `data_processed/silver_komoditas.csv` dan `output_bigdata/gold_keputusan.csv`, serta ringkasan alur komponen proyek.

---

## Tech Stack & Struktur Folder

### Tech Stack
Berdasarkan `requirements.txt` dan konfigurasi CI/CD (`.github/workflows/release.yml`):
- **Bahasa & Runtime:** Python `3.12`
- **Antarmuka Web:** `streamlit>=1.50.0`
- **Pengolahan Data & Fitur:** `pandas>=2.1.0`, `numpy>=1.26.0`, `pyarrow>=15.0.0`, `openpyxl>=3.1.2`, `jinja2>=3.1.0`
- **Visualisasi:** `plotly>=5.20.0`
- **Pemodelan & Analitik:** `scikit-learn>=1.4.0` (`Ridge`, `StandardScaler`), serta Apache Spark MLlib pada notebook eksperimen (`EDA_Kelompok01.ipynb`)

### Struktur Folder
```text
mahadata-kelompok-01/
├── .github/
│   └── workflows/
│       └── release.yml                     # CI/CD verifikasi & publikasi GitHub Release
├── data_processed/
│   ├── bronze_pihps_lampung.csv            # Data mentah hasil ingesti awal
│   ├── clean_komoditas_lampung.csv         # Silver Layer (format long & hasil imputasi)
│   └── silver_komoditas.csv                # Artefak Silver Layer dari eksperimen Spark (M2 & M3)
├── output_bigdata/
│   ├── benchmark_spark.csv                 # Hasil benchmark paralel Apache Spark (local[1], local[2], local[*])
│   ├── gold_keputusan.csv                  # Artefak Gold Layer dari eksperimen Spark (M2 & M3)
│   └── lampung_commodity_decisions.csv     # Gold Layer (record uji, prediksi t+1, Z-Score, 4 status siaga)
├── EDA_Kelompok01.ipynb                    # Notebook EDA, Spark MLlib, sistem keputusan, & benchmark M2/M3
├── app.py                                  # Entry point aplikasi web Streamlit (4 tab)
├── clean_komoditas_lampung.csv             # Salinan dataset bersih format long di root
├── requirements.txt                        # Daftar dependensi Python
├── CHANGELOG.md                            # Catatan riwayat perubahan proyek
└── README.md                               # Dokumentasi proyek
```

> **Catatan Sumber Opsional:**
> - Berkas Excel `Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx` *(opsional)* dapat diletakkan di root repositori atau diunggah langsung melalui sidebar aplikasi.
> - **Mode Parquet:** Jika berkas `clean_komoditas_lampung.parquet` diletakkan di `data_processed/` dan `lampung_commodity_decisions.parquet` di `output_bigdata/` (hasil ekspor PySpark), aplikasi akan otomatis memprioritaskan pembacaan format Parquet tersebut sebelum CSV/Excel.

---

## Cara Menjalankan Secara Lokal

### 1. Clone Repositori
```bash
git clone https://github.com/TaufiqurRahman15/mahadata-kelompok-01.git
cd mahadata-kelompok-01
```

### 2. Buat dan Aktifkan Virtual Environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Pasang Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Dasbor Streamlit
```bash
streamlit run app.py
```

---

## Informasi Tambahan

### Anggota Kelompok 01
- **Rizky Patriawan** (`123140112`)
- **Ahmad Mulia Saputra** (`123140168`)
- **Taufiqur Rahman** (`123140007`)
- **Ilyas Ramadhan** (`123140016`)

### Sumber Dataset
- **PIHPS (Pusat Informasi Harga Pangan Strategis) Bank Indonesia** — Data harga pangan harian Provinsi Lampung (10 Juli 2017 – 31 Oktober 2026).

### Rilis & Riwayat Perubahan
- Paket rilis (`.zip` beserta checksum `.sha256`) tersedia pada halaman [GitHub Releases](https://github.com/TaufiqurRahman15/mahadata-kelompok-01/releases).
- Rincian pembaruan versi dapat dilihat pada berkas [`CHANGELOG.md`](CHANGELOG.md).
