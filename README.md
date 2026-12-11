# Sistem Prediksi (1–7 Hari) & Peringatan Dini Harga Pangan Provinsi Lampung

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mahadata-kelompok-01-a8ekqysds2wqtmqynghcn7.streamlit.app)

- **Live Demo:** [https://mahadata-kelompok-01-a8ekqysds2wqtmqynghcn7.streamlit.app](https://mahadata-kelompok-01-a8ekqysds2wqtmqynghcn7.streamlit.app)
- **Video Demo (YouTube):** [Tonton Demo Aplikasi di YouTube](https://youtu.be/oDJq4n8vgvg?si=EnYkOchFr8wvQVSH)
- **Mata Kuliah:** Mahadata (`IF25-40402`) — Institut Teknologi Sumatera (ITERA)
- **Kelompok 01:** Rizky Patriawan (123140112), Ahmad Mulia Saputra (123140168), Taufiqur Rahman (123140007), Ilyas Ramadhan (123140016)

---

## Ringkasan Arsitektur (v2.0)

Proyek ini mengimplementasikan pipeline **Arsitektur Medallion (Bronze → Silver → Gold)** berbasis **Apache Spark (`PySpark` & `Spark MLlib`)** dan antarmuka pendukung keputusan **Streamlit** untuk memantau sekaligus **memprediksi harga 1 hingga 7 hari kerja ke depan (`H+1` s.d. `H+7`)** pada 4 komoditas strategis Provinsi Lampung (**Bawang Merah**, **Bawang Putih**, **Cabai Merah**, dan **Cabai Rawit**) menggunakan dataset PIHPS Bank Indonesia (10 Juli 2017 – 30 Oktober 2026).

### Fitur Utama Dasbor (3 Tab Terfokus)
1. **Tab 1 — Prediksi 1–7 Hari & Status Siaga (Utama):**
   - Pemilih komoditas + **slider horizon interaktif (`H+1` s.d. `H+7` hari kerja)** untuk proyeksi masa depan nyata (`2 Nov – 10 Nov 2026`).
   - 4 kartu peringatan dini dinamis (`HIJAU`, `KUNING`, `MERAH`, `BIRU`), grafik proyeksi lengkap dengan **pita ketidakpastian 80% (±1,28 × RMSE)**, tabel rekomendasi kebijakan bagi TPID/distributor/petani, dan tombol unduh `.csv`/`.parquet`.
2. **Tab 2 — Evaluasi Model & Anomali:**
   - Perbandingan akurasi **Ridge (L2) vs Naive Baseline** lintas horizon (`H+1` s.d. `H+7`) pada pembagian uji kronologis 80:20.
   - Grafik *backtesting* aktual vs prediksi (`t+1`) dengan deteksi anomali (`|Z-Score| > 3`) serta *expander* benchmark 3 algoritma Spark MLlib (`Linear Regression`, `Random Forest`, `GBTRegressor`).
3. **Tab 3 — Tren Historis & Kinerja Spark:**
   - Grafik tren jangka panjang & pola musiman bulanan (default 4 komoditas utama agar bebas penghitungan ganda induk–anak).
   - Grafik & tabel benchmark paralelisme **Apache Spark** (skala 1x = 9.720 baris & 10x replikasi = 97.200 baris).
   - *Expander* EDA lanjutan (*boxplot*, korelasi Pearson, statistik volatilitas) dan status lapisan penyimpanan Medallion.

---

## Struktur Direktori
```text
mahadata-kelompok-01/
├── data_raw/
│   └── Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx   # Bronze: berkas asli PIHPS
├── data_processed/
│   ├── bronze_pihps_lampung.csv                                 # Bronze (long, pra-imputasi)
│   ├── clean_komoditas_lampung.csv                              # Silver: 10 varietas bersih (24.300 baris)
│   └── silver_komoditas.csv                                     # Silver: 4 komoditas utama bersih (9.720 baris)
├── output_bigdata/
│   ├── gold_forecast_7d.csv                                     # Gold: proyeksi masa depan H+1 s.d. H+7
│   ├── eval_multihorizon.csv                                    # Gold: metrik Ridge vs Naive (H+1..H+7)
│   ├── lampung_commodity_decisions.csv                          # Gold: backtesting keputusan t+1 (1.920 baris)
│   ├── gold_keputusan.csv                                       # Gold: agregasi rolling MA-7 & MA-30 (9.720 baris)
│   └── benchmark_spark.csv                                      # Benchmark skalabilitas paralel Spark (1x & 10x)
├── EDA_Kelompok01.ipynb                                         # Notebook Colab: EDA + PySpark MLlib + Multi-Horizon + Benchmark
├── app.py                                                       # Aplikasi Streamlit (3 tab bersih)
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
