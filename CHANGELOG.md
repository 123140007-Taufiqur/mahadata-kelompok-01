# Changelog

## [2.0.0] - 2026-12-02

### Added
- **Direct Multi-Horizon Forecasting (`H+1` s.d. `H+7`):** Proyeksi harga masa depan nyata pasca-30 Okt 2026 (`2 Nov – 10 Nov 2026`) lengkap dengan interval ketidakpastian 80% (`±1,28 × RMSE_h`), status siaga 4 warna, dan evaluasi lintas horizon vs *Naive Baseline* (`output_bigdata/gold_forecast_7d.csv` & `eval_multihorizon.csv`).
- **Bagian IV Notebook Colab (`EDA_Kelompok01.ipynb`):** Pipeline PySpark MLlib multi-horizon, benchmark skalabilitas paralel 1x (9.720 baris) & 10x replikasi (97.200 baris), serta ekspor terpadu `.parquet` & `.csv`.

### Changed
- **Desain Ulang Dasbor Streamlit (`app.py`):** Diringkas dari 4 tab padat menjadi 3 tab terfokus pada pengambilan keputusan (*Prediksi 1–7 Hari*, *Evaluasi & Anomali*, *Tren Historis & Kinerja Spark*). Visualisasi sekunder (*boxplot*, korelasi, cek berkas) dipindahkan ke `st.expander`.
- **Perapian Struktur Medallion:** Memisahkan berkas mentah ke `data_raw/`, menghapus salinan duplikat CSV di root, dan menyelaraskan `release.yml` CI/CD untuk 3 tab & validasi integritas Medallion.

### Fixed
- **Perbaikan Artefak Korup:** Memperbaiki `data_processed/silver_komoditas.csv` dan `output_bigdata/gold_keputusan.csv` yang sebelumnya masih berformat *wide* mentah menjadi format *long* bersih (9.720 baris, 0 nilai kosong), serta menyinkronkan `output_bigdata/benchmark_spark.csv` dengan eksperimen M3.
