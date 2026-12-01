import os
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dasbor Harga Pangan Lampung — Kelompok 01",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

KOMODITAS_UTAMA = ["Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit"]
DEFAULT_EXCEL = "Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx"
SILVER_PARQUET = "data_processed/clean_komoditas_lampung.parquet"
GOLD_PARQUET = "output_bigdata/lampung_commodity_decisions.parquet"
SILVER_CSV = "data_processed/clean_komoditas_lampung.csv"
GOLD_CSV = "output_bigdata/lampung_commodity_decisions.csv"

STATUS_CONFIG = {
    "MERAH (SIAGA TINGGI)": {"bg": "#fdecea", "border": "#d62728", "text": "#9e1c1c", "color": "#d62728"},
    "KUNING (WASPADA)": {"bg": "#fff8e1", "border": "#f59f00", "text": "#8a5a00", "color": "#f59f00"},
    "HIJAU (STABIL)": {"bg": "#e9f7ef", "border": "#2ca02c", "text": "#1b6e1b", "color": "#2ca02c"},
    "BIRU (SURPLUS PANEN)": {"bg": "#e8f4fd", "border": "#1f77b4", "text": "#114c75", "color": "#1f77b4"},
}

# Benchmark resmi dari evaluasi Spark MLlib (Minggu 10) + Naive Baseline
BENCHMARK_MLLIB = pd.DataFrame([
    {"Komoditas": "Bawang Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 581, "RMSE (Rp)": 943, "R2 Score": 0.9765, "MAPE (%)": 1.45},
    {"Komoditas": "Bawang Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 924, "RMSE (Rp)": 1364, "R2 Score": 0.9509, "MAPE (%)": 2.27},
    {"Komoditas": "Bawang Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1178, "RMSE (Rp)": 1656, "R2 Score": 0.9277, "MAPE (%)": 2.89},
    {"Komoditas": "Bawang Merah", "Algoritma": "Naive Baseline (y_t = y_t-1)", "MAE (Rp)": 568, "RMSE (Rp)": 981, "R2 Score": 0.9746, "MAPE (%)": 1.42},
    {"Komoditas": "Bawang Putih", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 274, "RMSE (Rp)": 532, "R2 Score": 0.9789, "MAPE (%)": 0.72},
    {"Komoditas": "Bawang Putih", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 792, "RMSE (Rp)": 1219, "R2 Score": 0.8891, "MAPE (%)": 2.03},
    {"Komoditas": "Bawang Putih", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 843, "RMSE (Rp)": 1342, "R2 Score": 0.8656, "MAPE (%)": 2.14},
    {"Komoditas": "Bawang Putih", "Algoritma": "Naive Baseline (y_t = y_t-1)", "MAE (Rp)": 237, "RMSE (Rp)": 518, "R2 Score": 0.9800, "MAPE (%)": 0.62},
    {"Komoditas": "Cabai Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1626, "RMSE (Rp)": 2638, "R2 Score": 0.9398, "MAPE (%)": 3.35},
    {"Komoditas": "Cabai Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 2097, "RMSE (Rp)": 3228, "R2 Score": 0.9099, "MAPE (%)": 4.21},
    {"Komoditas": "Cabai Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 2226, "RMSE (Rp)": 3387, "R2 Score": 0.9008, "MAPE (%)": 4.46},
    {"Komoditas": "Cabai Merah", "Algoritma": "Naive Baseline (y_t = y_t-1)", "MAE (Rp)": 1603, "RMSE (Rp)": 2655, "R2 Score": 0.9391, "MAPE (%)": 3.30},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1307, "RMSE (Rp)": 1931, "R2 Score": 0.9768, "MAPE (%)": 2.45},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 1822, "RMSE (Rp)": 2529, "R2 Score": 0.9603, "MAPE (%)": 3.33},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1815, "RMSE (Rp)": 2556, "R2 Score": 0.9594, "MAPE (%)": 3.29},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Naive Baseline (y_t = y_t-1)", "MAE (Rp)": 1298, "RMSE (Rp)": 1989, "R2 Score": 0.9754, "MAPE (%)": 2.45},
])


# ==============================================================================
# FUNGSI PEMUATAN & PEMROSESAN DATA (PARQUET -> CSV -> EXCEL)
# ==============================================================================
def _clean_excel_to_long(excel_source) -> tuple[pd.DataFrame, dict]:
    df_raw = pd.read_excel(excel_source, header=0)
    date_cols = df_raw.columns[2:]

    df_long = df_raw.melt(
        id_vars=["No", "Komoditas (Rp)"],
        value_vars=date_cols,
        var_name="tanggal_raw",
        value_name="harga_raw",
    )
    df_long["tanggal"] = pd.to_datetime(
        df_long["tanggal_raw"].astype(str).str.replace(" ", "", regex=False),
        format="%d/%m/%Y",
        errors="coerce",
    )
    df_long["harga"] = pd.to_numeric(
        df_long["harga_raw"].replace("-", np.nan).astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    df_long = (
        df_long.rename(columns={"Komoditas (Rp)": "komoditas"})[["tanggal", "komoditas", "harga"]]
        .sort_values(["komoditas", "tanggal"])
        .reset_index(drop=True)
    )

    null_before = int(df_long["harga"].isna().sum())
    null_pct = (null_before / len(df_long)) * 100

    df_clean = df_long.copy()
    df_clean["harga"] = df_clean.groupby("komoditas")["harga"].transform(lambda s: s.ffill())
    df_clean["bulan"] = df_clean["tanggal"].dt.month
    df_clean["nama_bulan"] = df_clean["tanggal"].dt.strftime("%b")

    meta = {
        "total_rows": len(df_clean),
        "total_days": int(df_clean["tanggal"].nunique()),
        "null_before": null_before,
        "null_pct": null_pct,
        "dup_count": int(df_clean.duplicated(subset=["tanggal", "komoditas"]).sum()),
    }
    return df_clean, meta


def _build_decisions_from_clean(df_clean: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        "harga", "lag_1d", "lag_2d", "lag_7d", "lag_14d", "lag_30d",
        "ma_7d", "ma_30d", "volatility_30d", "roc_7d", "bulan", "hari_minggu",
    ]
    all_test = []

    for kom in KOMODITAS_UTAMA:
        sub = df_clean[df_clean["komoditas"] == kom].sort_values("tanggal").copy()
        sub["lag_1d"] = sub["harga"].shift(1)
        sub["lag_2d"] = sub["harga"].shift(2)
        sub["lag_7d"] = sub["harga"].shift(7)
        sub["lag_14d"] = sub["harga"].shift(14)
        sub["lag_30d"] = sub["harga"].shift(30)
        sub["ma_7d"] = sub["harga"].rolling(7).mean()
        sub["ma_30d"] = sub["harga"].rolling(30).mean()
        sub["volatility_30d"] = sub["harga"].rolling(30).std()
        sub["roc_7d"] = (sub["harga"] - sub["lag_7d"]) / sub["lag_7d"]
        sub["z_score_30d"] = np.where(
            sub["volatility_30d"] > 0,
            (sub["harga"] - sub["ma_30d"]) / sub["volatility_30d"],
            0.0,
        )
        sub["is_anomaly"] = (sub["z_score_30d"].abs() > 3.0).astype(int)
        sub["bulan"] = sub["tanggal"].dt.month
        sub["hari_minggu"] = sub["tanggal"].dt.dayofweek + 1
        sub["target_t1"] = sub["harga"].shift(-1)
        sub = sub.dropna().reset_index(drop=True)

        cutoff = int(len(sub) * 0.8)
        train = sub.iloc[:cutoff]
        test = sub.iloc[cutoff:].copy()

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[feature_cols])
        X_test = scaler.transform(test[feature_cols])

        model = Ridge(alpha=0.5)
        model.fit(X_train, train["target_t1"])

        test["prediction"] = model.predict(X_test)
        test["champion_model"] = "Linear Regression (L2)"
        test["delta_t1_pct"] = np.round(((test["prediction"] - test["harga"]) / test["harga"]) * 100, 2)
        test["deviasi_ma30_pct"] = np.round(((test["prediction"] - test["ma_30d"]) / test["ma_30d"]) * 100, 2)

        conds = [
            (test["deviasi_ma30_pct"] > 15.0) | (test["delta_t1_pct"] > 5.0) | (test["is_anomaly"] == 1),
            (test["deviasi_ma30_pct"] > 5.0) | (test["delta_t1_pct"] > 1.5),
            (test["deviasi_ma30_pct"] < -10.0),
        ]
        choices = ["MERAH (SIAGA TINGGI)", "KUNING (WASPADA)", "BIRU (SURPLUS PANEN)"]
        test["level_siaga"] = np.select(conds, choices, default="HIJAU (STABIL)")

        rec_map = {
            "MERAH (SIAGA TINGGI)": "TPID/Dinas: Intervensi operasi pasar murah & distribusi pasokan antar-daerah.",
            "KUNING (WASPADA)": "Distributor/Dinas: Pengawasan ketat stok gudang & kelancaran rantai pasok.",
            "BIRU (SURPLUS PANEN)": "Petani/Bulog: Penyerapan hasil panen lokal & penyimpanan stok penyangga.",
            "HIJAU (STABIL)": "Seluruh Pemangku Kepentingan: Kondisi pasar kondusif, distribusi normal.",
        }
        test["rekomendasi_kebijakan"] = test["level_siaga"].map(rec_map)
        all_test.append(test)

    return pd.concat(all_test, ignore_index=True)


@st.cache_data(show_spinner="Memuat dan memproses dataset harga pangan Lampung...")
def load_all_data(uploaded_bytes: bytes | None = None):
    if uploaded_bytes is not None:
        df_clean, meta = _clean_excel_to_long(io.BytesIO(uploaded_bytes))
        df_dec = _build_decisions_from_clean(df_clean)
        return df_clean, df_dec, meta, "Unggahan Excel Pengguna (Live Processing)"

    if os.path.exists(SILVER_PARQUET) and os.path.exists(GOLD_PARQUET):
        df_clean = pd.read_parquet(SILVER_PARQUET)
        df_clean["tanggal"] = pd.to_datetime(df_clean["tanggal"])
        if "bulan" not in df_clean.columns:
            df_clean["bulan"] = df_clean["tanggal"].dt.month
            df_clean["nama_bulan"] = df_clean["tanggal"].dt.strftime("%b")

        df_dec = pd.read_parquet(GOLD_PARQUET)
        df_dec["tanggal"] = pd.to_datetime(df_dec["tanggal"])

        meta = {
            "total_rows": len(df_clean),
            "total_days": int(df_clean["tanggal"].nunique()),
            "null_before": 840,
            "null_pct": 3.46,
            "dup_count": 0,
        }
        return df_clean, df_dec, meta, "Apache Parquet Lakehouse (Silver & Gold Layer)"

    if os.path.exists(SILVER_CSV) and os.path.exists(GOLD_CSV):
        df_clean = pd.read_csv(SILVER_CSV)
        df_clean["tanggal"] = pd.to_datetime(df_clean["tanggal"])
        df_dec = pd.read_csv(GOLD_CSV)
        df_dec["tanggal"] = pd.to_datetime(df_dec["tanggal"])
        meta = {
            "total_rows": len(df_clean),
            "total_days": int(df_clean["tanggal"].nunique()),
            "null_before": 840,
            "null_pct": 3.46,
            "dup_count": 0,
        }
        return df_clean, df_dec, meta, "Silver & Gold Layer Terproses (CSV)"

    if os.path.exists(DEFAULT_EXCEL):
        df_clean, meta = _clean_excel_to_long(DEFAULT_EXCEL)
        df_dec = _build_decisions_from_clean(df_clean)
        return df_clean, df_dec, meta, f"Dataset PIHPS Lokal ({DEFAULT_EXCEL})"

    return None, None, None, None


# ==============================================================================
# SIDEBAR & FILTER GLOBAL
# ==============================================================================
with st.sidebar:
    st.title("🌶️ Mahadata — Kelompok 01")
    st.caption("Institut Teknologi Sumatera | IF25-40402")
    st.divider()

    uploaded_file = st.file_uploader(
        "Unggah Dataset PIHPS (.xlsx) [Opsional]",
        type=["xlsx"],
        help="Biarkan kosong jika berkas Excel/Parquet sudah tersedia di folder proyek.",
    )

    df_clean, df_dec, meta, source_label = load_all_data(
        uploaded_file.getvalue() if uploaded_file is not None else None
    )

    if df_clean is None:
        st.error(
            f"Berkas `{DEFAULT_EXCEL}` atau folder data tidak ditemukan. "
            "Silakan unggah berkas Excel PIHPS pada kolom di atas."
        )
        st.stop()

    st.success(f"**Sumber Aktif:**\n{source_label}")
    st.divider()

    semua_komoditas = sorted(df_clean["komoditas"].unique().tolist())
    mode_komoditas = st.radio(
        "Cakupan Komoditas (Tab EDA):",
        ["4 Komoditas Utama", "Semua 10 Varietas", "Pilih Manual"],
        index=0,
    )
    if mode_komoditas == "4 Komoditas Utama":
        selected_kom = [k for k in KOMODITAS_UTAMA if k in semua_komoditas]
    elif mode_komoditas == "Semua 10 Varietas":
        selected_kom = semua_komoditas
    else:
        selected_kom = st.multiselect("Pilih Komoditas:", semua_komoditas, default=KOMODITAS_UTAMA)
        if not selected_kom:
            selected_kom = KOMODITAS_UTAMA

    min_date = df_clean["tanggal"].min().date()
    max_date = df_clean["tanggal"].max().date()
    date_range = st.date_input(
        "Rentang Tanggal (Tab EDA):",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

    st.divider()
    st.markdown(
        "**Anggota Kelompok 01:**\n"
        "- Rizky Patriawan (123140112)\n"
        "- Ahmad Mulia Saputra (123140168)\n"
        "- Taufiqur Rahman (123140007)\n"
        "- Ilyas Ramadhan (123140016)"
    )

# Filter dataframe untuk Tab EDA
df_eda = df_clean[
    (df_clean["komoditas"].isin(selected_kom))
    & (df_clean["tanggal"] >= start_d)
    & (df_clean["tanggal"] <= end_d)
].copy()

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Dasbor Pemantauan & Peringatan Dini Harga Pangan Provinsi Lampung")
st.markdown(
    "Implementasi *Exploratory Data Analysis* (EDA), Pemodelan Prediksi Harian ($t+1$) berbasis **Apache Spark MLlib**, "
    "dan Sistem Pendukung Keputusan 4 Status Siaga untuk komoditas **Cabai & Bawang** (PIHPS Bank Indonesia, 2017–2026)."
)

tab1, tab2, tab3 = st.tabs([
    "📊 1. Eksplorasi & Kualitas Data (EDA)",
    "🤖 2. Prediksi MLlib (t+1) & Deteksi Anomali",
    "🚨 3. Peringatan Dini & Rekomendasi Kebijakan",
])

# ==============================================================================
# TAB 1: EKSPLORASI & KUALITAS DATA (MEMENUHI TASK MINGGU 12)
# ==============================================================================
with tab1:
    stats_df = df_eda.groupby("komoditas")["harga"].agg(["min", "median", "mean", "max", "std"]).reset_index()
    stats_df["cv_pct"] = (stats_df["std"] / stats_df["mean"]) * 100
    most_volatile = stats_df.loc[stats_df["cv_pct"].idxmax()]
    most_stable = stats_df.loc[stats_df["cv_pct"].idxmin()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rekaman (Long)", f"{meta['total_rows']:,} baris", f"{meta['total_days']:,} hari trading")
    c2.metric("Imputasi Forward-Fill", f"{meta['null_before']:,} sel", f"{meta['null_pct']:.2f}% nilai kosong -> 0%")
    c3.metric("Paling Volatil (CV)", most_volatile["komoditas"], f"CV {most_volatile['cv_pct']:.2f}%", delta_color="inverse")
    c4.metric("Paling Stabil (CV)", most_stable["komoditas"], f"CV {most_stable['cv_pct']:.2f}%")

    st.divider()

    st.subheader("1. Tren Harga Harian Komoditas (Time-Series)")
    fig_trend = px.line(
        df_eda,
        x="tanggal",
        y="harga",
        color="komoditas",
        labels={"tanggal": "Tanggal", "harga": "Harga (Rp/kg)", "komoditas": "Komoditas"},
        template="plotly_white",
    )
    fig_trend.update_layout(hovermode="x unified", height=420, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig_trend, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("2. Distribusi Harga & Pencilan (Boxplot)")
        fig_box = px.box(
            df_eda,
            x="komoditas",
            y="harga",
            color="komoditas",
            labels={"komoditas": "Komoditas", "harga": "Harga (Rp/kg)"},
            template="plotly_white",
        )
        fig_box.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_box, use_container_width=True)

    with col_right:
        st.subheader("3. Korelasi Pearson Antar-Komoditas")
        pivot_corr = df_eda.pivot_table(index="tanggal", columns="komoditas", values="harga").corr()
        fig_corr = px.imshow(
            pivot_corr.round(2),
            text_auto=True,
            color_continuous_scale="RdYlGn",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("4. Pola Musiman — Rata-rata Harga per Bulan (Agregat)")
    bulan_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    musiman = (
        df_eda.groupby(["bulan", "nama_bulan", "komoditas"])["harga"]
        .mean()
        .reset_index()
        .sort_values("bulan")
    )
    fig_season = px.line(
        musiman,
        x="nama_bulan",
        y="harga",
        color="komoditas",
        markers=True,
        category_orders={"nama_bulan": bulan_order},
        labels={"nama_bulan": "Bulan", "harga": "Rata-rata Harga (Rp/kg)", "komoditas": "Komoditas"},
        template="plotly_white",
    )
    fig_season.update_layout(hovermode="x unified", height=380, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig_season, use_container_width=True)

    st.subheader("5. Ringkasan Statistik Deskriptif & Volatilitas")
    display_stats = stats_df.rename(
        columns={
            "komoditas": "Komoditas",
            "min": "Min (Rp)",
            "median": "Median (Rp)",
            "mean": "Rata-rata (Rp)",
            "max": "Max (Rp)",
            "std": "Std Dev (Rp)",
            "cv_pct": "Koefisien Variasi (%)",
        }
    ).sort_values("Koefisien Variasi (%)", ascending=False)
    st.dataframe(
        display_stats.style.format({
            "Min (Rp)": "{:,.0f}",
            "Median (Rp)": "{:,.0f}",
            "Rata-rata (Rp)": "{:,.0f}",
            "Max (Rp)": "{:,.0f}",
            "Std Dev (Rp)": "{:,.0f}",
            "Koefisien Variasi (%)": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ==============================================================================
# TAB 2: EVALUASI MODEL MLLIB & PREDIKSI (t+1)
# ==============================================================================
with tab2:
    st.subheader("1. Pemantauan Prediksi Harga (t+1), Pita MA-30, & Anomali (|Z-Score| > 3)")
    pilih_kom_ml = st.selectbox("Pilih Komoditas untuk Inspeksi Detail:", KOMODITAS_UTAMA, index=2)

    sub_dec = df_dec[df_dec["komoditas"] == pilih_kom_ml].sort_values("tanggal")
    anom_df = sub_dec[sub_dec["is_anomaly"] == 1]

    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=sub_dec["tanggal"],
        y=sub_dec["ma_30d"] * 1.15,
        mode="lines",
        line=dict(color="rgba(214,39,40,0.65)", dash="dot", width=1.4),
        name="Batas Siaga (+15% MA-30)",
    ))
    fig_pred.add_trace(go.Scatter(
        x=sub_dec["tanggal"],
        y=sub_dec["ma_30d"] * 0.90,
        mode="lines",
        line=dict(color="rgba(31,119,180,0.5)", dash="dot", width=1.2),
        fill="tonexty",
        fillcolor="rgba(160,160,160,0.12)",
        name="Batas Surplus (-10% MA-30)",
    ))
    fig_pred.add_trace(go.Scatter(
        x=sub_dec["tanggal"],
        y=sub_dec["target_t1"],
        mode="lines",
        line=dict(color="#1f77b4", width=2),
        name="Harga Aktual (t+1)",
    ))
    fig_pred.add_trace(go.Scatter(
        x=sub_dec["tanggal"],
        y=sub_dec["prediction"],
        mode="lines",
        line=dict(color="#ff7f0e", width=1.8, dash="dash"),
        name="Prediksi MLlib (t+1)",
    ))
    if not anom_df.empty:
        fig_pred.add_trace(go.Scatter(
            x=anom_df["tanggal"],
            y=anom_df["target_t1"],
            mode="markers",
            marker=dict(color="#d62728", size=8, symbol="circle"),
            name="Anomali (|Z-Score| > 3)",
        ))

    fig_pred.update_layout(
        title=f"Periode Uji Kronologis 20% — {pilih_kom_ml} ({len(sub_dec)} hari pengamatan)",
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rp/kg)",
        hovermode="x unified",
        template="plotly_white",
        height=460,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    st.divider()
    st.subheader("2. Benchmark Evaluasi Spark MLlib vs Naive Baseline (Data Uji 20%)")
    st.info(
        "**Catatan Kritis Evaluasi:** Tingginya nilai $R^2$ (0,94–0,98) sebagian besar dipengaruhi oleh autokorelasi "
        "harga harian. Oleh karena itu, evaluasi juga dibandingkan terhadap *Naive Baseline* ($\\hat{y}_{t+1} = y_t$). "
        "Linear Regression (L2) tetap unggul dalam menekan RMSE pada komoditas volatil (Cabai Merah & Cabai Rawit) "
        "serta menghindari masalah ekstrapolasi pada model berbasis pohon (RF/GBT)."
    )

    filter_kom_bench = st.multiselect(
        "Filter Komoditas pada Tabel Benchmark:",
        KOMODITAS_UTAMA,
        default=KOMODITAS_UTAMA,
    )
    bench_view = BENCHMARK_MLLIB[BENCHMARK_MLLIB["Komoditas"].isin(filter_kom_bench)]
    st.dataframe(
        bench_view.style.format({
            "MAE (Rp)": "{:,.0f}",
            "RMSE (Rp)": "{:,.0f}",
            "R2 Score": "{:.4f}",
            "MAPE (%)": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ==============================================================================
# TAB 3: SISTEM PERINGATAN DINI & REKOMENDASI KEBIJAKAN (MINGGU 11)
# ==============================================================================
with tab3:
    st.subheader("1. Status Peringatan Dini Terkini (4 Komoditas Utama)")

    latest_df = (
        df_dec.sort_values("tanggal")
        .groupby("komoditas", as_index=False)
        .last()
    )
    latest_date_str = latest_df["tanggal"].max().strftime("%d %B %Y")
    st.caption(f"Tanggal data terkini pada periode uji: **{latest_date_str}** | Total record uji: **{len(df_dec):,} baris**")

    cols_card = st.columns(4)
    for col, kom in zip(cols_card, KOMODITAS_UTAMA):
        row = latest_df[latest_df["komoditas"] == kom].iloc[0]
        status = row["level_siaga"]
        cfg = STATUS_CONFIG.get(status, STATUS_CONFIG["HIJAU (STABIL)"])

        with col:
            st.markdown(
                f"""
                <div style="background-color:{cfg['bg']}; border-left:6px solid {cfg['border']};
                            padding:14px; border-radius:8px; margin-bottom:10px;">
                    <div style="font-weight:700; font-size:16px; color:#111;">{kom}</div>
                    <div style="font-weight:700; font-size:13px; color:{cfg['text']}; margin:4px 0 8px 0;">
                        {status}
                    </div>
                    <div style="font-size:13px; color:#222;">
                        Aktual: <b>Rp {row['harga']:,.0f}</b><br>
                        Prediksi t+1: <b>Rp {row['prediction']:,.0f}</b> ({row['delta_t1_pct']:+.2f}%)<br>
                        Deviasi MA-30: <b>{row['deviasi_ma30_pct']:+.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("2. Tabel Panduan Keputusan Harian (Actionable Policy Brief)")
    brief_table = latest_df[[
        "tanggal", "komoditas", "harga", "prediction",
        "delta_t1_pct", "deviasi_ma30_pct", "level_siaga", "rekomendasi_kebijakan"
    ]].copy()
    brief_table["tanggal"] = brief_table["tanggal"].dt.strftime("%Y-%m-%d")
    brief_table.columns = [
        "Tanggal", "Komoditas", "Aktual (Rp)", "Prediksi t+1 (Rp)",
        "Delta (%)", "Deviasi MA-30 (%)", "Status Siaga", "Rekomendasi Kebijakan"
    ]
    st.dataframe(
        brief_table.style.format({
            "Aktual (Rp)": "{:,.0f}",
            "Prediksi t+1 (Rp)": "{:,.0f}",
            "Delta (%)": "{:+.2f}%",
            "Deviasi MA-30 (%)": "{:+.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("3. Distribusi Jumlah Hari Berdasarkan Level Peringatan Dini (Periode Uji)")
    status_order = ["HIJAU (STABIL)", "KUNING (WASPADA)", "MERAH (SIAGA TINGGI)", "BIRU (SURPLUS PANEN)"]
    color_map = {k: v["color"] for k, v in STATUS_CONFIG.items()}

    dist_df = df_dec.groupby(["komoditas", "level_siaga"]).size().reset_index(name="jumlah_hari")
    fig_bar = px.bar(
        dist_df,
        x="komoditas",
        y="jumlah_hari",
        color="level_siaga",
        barmode="group",
        text="jumlah_hari",
        category_orders={"level_siaga": status_order},
        color_discrete_map=color_map,
        labels={"komoditas": "Komoditas", "jumlah_hari": "Jumlah Hari", "level_siaga": "Status Peringatan"},
        template="plotly_white",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(height=420, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.subheader("4. Unduh Luaran Data")
    dl1, dl2 = st.columns(2)
    with dl1:
        csv_bytes = df_dec.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Dataset Keputusan (.csv)",
            data=csv_bytes,
            file_name="lampung_commodity_decisions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        try:
            pq_buffer = io.BytesIO()
            df_dec.to_parquet(pq_buffer, index=False)
            st.download_button(
                "⬇️ Unduh Dataset Keputusan (.parquet)",
                data=pq_buffer.getvalue(),
                file_name="lampung_commodity_decisions.parquet",
                mime="application/octet-stream",
                use_container_width=True,
            )
        except Exception:
            st.info("Install `pyarrow` (`pip install pyarrow`) untuk mengaktifkan unduhan format `.parquet`.")
