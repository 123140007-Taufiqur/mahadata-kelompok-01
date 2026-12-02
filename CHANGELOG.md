# Changelog

Seluruh perubahan penting pada proyek **Dasbor Pemantauan & Peringatan Dini Harga Pangan Provinsi Lampung (Mahadata — Kelompok 01)** dicatat dalam berkas ini.

Format mengacu pada [Keep a Changelog](https://keepachangelog.com/id-ID/1.1.0/) dan penomoran versi mengikuti [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- Memperbarui `README.md` dengan tautan Live Deploy Streamlit, badge akses cepat, ringkasan fitur 4 tab, tech stack, struktur repositori, dan panduan instalasi lokal.

## [1.0.0] - 2026-12-01

### Added
- **Dasbor Streamlit 4 Tab (`app.py`):**
  1. Eksplorasi & Kualitas Data (EDA tren harian, boxplot, korelasi Pearson, pola musiman, dan koefisien variasi).
  2. Pemodelan Prediksi Harian ($t+1$) berbasis Apache Spark MLlib / fallback `Ridge` + deteksi anomali ($|Z\text{-Score}| > 3$).
  3. Sistem Pendukung Keputusan 4 status siaga (`HIJAU`, `KUNING`, `MERAH`, `BIRU`), panduan kebijakan harian, serta ekspor `.csv` dan `.parquet`.
  4. Status Pipeline & Penyimpanan M2/M3 serta pratinjau hasil benchmark paralel Apache Spark.
- **Notebook Analitik (`EDA_Kelompok01.ipynb`):** Alur lengkap persiapan data PIHPS (2017–2026), pemodelan Spark MLlib, lapisan keputusan, dan benchmark paralelisme (`local[1]`, `local[2]`, `local[*]`).
- **Pipeline Release Otomatis (`.github/workflows/release.yml`):** Quality gate (lint, validasi notebook, automated `AppTest` & security check), pengemasan arsip rilis `.zip` + checksum `.sha256`, dan publikasi GitHub Release otomatis untuk tag `v*.*.*`.

### Fixed
- **Stabilisasi Filter & Edge Case UI (`app.py`):** Menangani filter rentang tanggal tunggal tanpa crash `ValueError` pada perhitungan volatilitas, menukar otomatis rentang tanggal terbalik, serta menambahkan pesan informatif saat filter benchmark dikosongkan.
- **Keamanan & Integritas Data Tab 3 (`app.py`):** Meng-escape HTML/XSS pada kartu status peringatan dini, memformat `NaN`/`None` secara aman menjadi `"-"`, dan mencegah pencampuran nilai antar-tanggal akibat `groupby().last()` saat baris terakhir mengandung `NaN`.
- **Ketahanan Ingesti & Error Handling (`app.py`):** Menambahkan validasi skema Excel, dukungan header tanggal native `datetime`, deduplikasi & imputasi `ffill().bfill()`, pemetaan nama bulan deterministik (`Jan`–`Dec`), peringatan saat fallback dari Parquet korup, serta pembatasan kolom pratinjau wide-CSV di Tab 4.
- **Perbaikan Pipeline Spark Notebook (`EDA_Kelompok01.ipynb`):** Mengubah masukan benchmark M2/M3 ke format *long* untuk mengatasi `java.lang.StackOverflowError`, mengisolasi `SparkSession` antar skenario `master`, mempartisi *window* per komoditas (`Window.partitionBy("komoditas").orderBy("tanggal")`), serta menyelaraskan konvensi hari (`Senin=1..Minggu=7`) dan guard pembagian nol.
- **Dependensi & Dokumentasi (`requirements.txt`, `README.md`):** Memperbarui batas minimum `streamlit>=1.50.0` (dukungan `width="stretch"`), menambahkan `jinja2>=3.1.0` untuk `DataFrame.style`, dan melengkapi panduan instalasi serta struktur berkas.
