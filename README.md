# Dasbor Pemantauan & Peringatan Dini Harga Pangan Provinsi Lampung

**Mata Kuliah:** Mahadata (IF25-40402) — Institut Teknologi Sumatera  
**Kelompok 01:**
- Rizky Patriawan (123140112)
- Ahmad Mulia Saputra (123140168)
- Taufiqur Rahman (123140007)
- Ilyas Ramadhan (123140016)

## Ringkasan Proyek
Proyek ini mengimplementasikan alur pengolahan data harga pangan harian komoditas **Cabai dan Bawang** di Provinsi Lampung bersumber dari **PIHPS Bank Indonesia (10 Juli 2017 – 31 Oktober 2026)**. Sistem mencakup eksplorasi data (EDA), pembersihan serta rekayasa fitur deret waktu, evaluasi pemodelan prediksi harian ($t+1$) berbasis **Apache Spark MLlib**, deteksi anomali ($|Z\text{-Score}| > 3$), hingga sistem pendukung keputusan 4 status siaga.

## Struktur Berkas
- `app.py` — Aplikasi web utama berbasis Streamlit (4 tab: Eksplorasi & Kualitas Data, Prediksi MLlib $t+1$ & Deteksi Anomali, Peringatan Dini & Rekomendasi Kebijakan, serta Status Pipeline & Penyimpanan M2).
- `EDA_Kelompok01.ipynb` — Notebook Jupyter untuk eksplorasi data awal, statistik deskriptif, dan visualisasi pola harga.
- `requirements.txt` — Daftar pustaka Python yang diperlukan.
- `Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx` — Dataset sumber PIHPS Bank Indonesia (Bronze Layer).
- `data_processed/clean_komoditas_lampung.csv` — Silver Layer (data hasil *reshape* ke format *long* dan imputasi *forward-fill*).
- `output_bigdata/lampung_commodity_decisions.csv` — Gold Layer (1.920 *record* uji dengan prediksi $t+1$, *Z-Score*, dan 4 status siaga).

> **Opsional (Mode Parquet):** Jika berkas `clean_komoditas_lampung.parquet` diletakkan di `data_processed/` dan `lampung_commodity_decisions.parquet` di `output_bigdata/` (hasil ekspor PySpark), aplikasi akan otomatis memprioritaskan pembacaan format Parquet tersebut sebelum CSV/Excel.

## Cara Menjalankan di Lokal

### 1. Pasang Dependensi
```bash
pip install -r requirements.txt