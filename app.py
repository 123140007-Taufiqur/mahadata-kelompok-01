import html
import io
import os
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
    layout="wide",
    initial_sidebar_state="expanded",
)

KOMODITAS_UTAMA = ["Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit"]
BULAN_LABELS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
BULAN_ORDER = list(BULAN_LABELS.values())
REQUIRED_CLEAN_COLS = {"tanggal", "komoditas", "harga"}
DEFAULT_EXCEL = "Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx"
SILVER_PARQUET = "data_processed/clean_komoditas_lampung.parquet"
GOLD_PARQUET = "output_bigdata/lampung_commodity_decisions.parquet"
SILVER_CSV = "data_processed/clean_komoditas_lampung.csv"
GOLD_CSV = "output_bigdata/lampung_commodity_decisions.csv"
SILVER_SPARK_CSV = "data_processed/silver_komoditas.csv"
GOLD_SPARK_CSV = "output_bigdata/gold_keputusan.csv"
BENCHMARK_SPARK_CSV = "output_bigdata/benchmark_spark.csv"

STATUS_CONFIG = {
    "MERAH (SIAGA TINGGI)": {
        "bg": "#fdecea",
        "border": "#d62728",
        "text": "#9e1c1c",
        "color": "#d62728",
    },
    "KUNING (WASPADA)": {
        "bg": "#fff8e1",
        "border": "#f59f00",
        "text": "#8a5a00",
        "color": "#f59f00",
    },
    "HIJAU (STABIL)": {
        "bg": "#e9f7ef",
        "border": "#2ca02c",
        "text": "#1b6e1b",
        "color": "#2ca02c",
    },
    "BIRU (SURPLUS PANEN)": {
        "bg": "#e8f4fd",
        "border": "#1f77b4",
        "text": "#114c75",
        "color": "#1f77b4",
    },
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
def _ensure_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tanggal"] = pd.to_datetime(out["tanggal"], errors="coerce")
    out = out.dropna(subset=["tanggal"])
    out["bulan"] = out["tanggal"].dt.month
    out["nama_bulan"] = out["bulan"].map(BULAN_LABELS)
    return out


def _validate_clean_df(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    if not REQUIRED_CLEAN_COLS.issubset(df.columns):
        missing = sorted(REQUIRED_CLEAN_COLS - set(df.columns))
        raise ValueError(
            f"Kolom wajib {sorted(REQUIRED_CLEAN_COLS)} tidak lengkap pada {source_name} (kurang: {missing})."
        )
    out = df.copy()
    out["komoditas"] = out["komoditas"].astype(str).str.strip()
    out = out[out["komoditas"].ne("") & out["komoditas"].ne("nan") & out["komoditas"].ne("None")]
    out["harga"] = pd.to_numeric(out["harga"], errors="coerce")
    out = _ensure_time_cols(out)
    return out.sort_values(["komoditas", "tanggal"]).reset_index(drop=True)


def _clean_excel_to_long(excel_source) -> tuple[pd.DataFrame, dict]:
    df_raw = pd.read_excel(excel_source, header=0)
    required_raw_cols = {"No", "Komoditas (Rp)"}
    if df_raw.shape[1] < 3 or not required_raw_cols.issubset(df_raw.columns):
        raise ValueError(
            "Format berkas Excel tidak sesuai standar PIHPS: wajib memiliki minimal 3 kolom dengan header 'No' dan 'Komoditas (Rp)'."
        )

    date_cols = df_raw.columns[2:]
    df_long = df_raw.melt(
        id_vars=["No", "Komoditas (Rp)"],
        value_vars=date_cols,
        var_name="tanggal_raw",
        value_name="harga_raw",
    )

    tanggal_str = df_long["tanggal_raw"].astype(str).str.replace(" ", "", regex=False).str.strip()
    parsed_tanggal = pd.to_datetime(tanggal_str, format="%d/%m/%Y", errors="coerce")
    mask_nat = parsed_tanggal.isna()
    if mask_nat.any():
        parsed_tanggal = parsed_tanggal.fillna(
            pd.to_datetime(df_long.loc[mask_nat, "tanggal_raw"], dayfirst=True, errors="coerce")
        )
    df_long["tanggal"] = parsed_tanggal

    harga_str = (
        df_long["harga_raw"]
        .astype(str)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan, "<NA>": np.nan})
        .str.replace(",", "", regex=False)
    )
    df_long["harga"] = pd.to_numeric(harga_str, errors="coerce")

    df_long = df_long.rename(columns={"Komoditas (Rp)": "komoditas"})
    df_long["komoditas"] = df_long["komoditas"].astype(str).str.strip()
    df_long = (
        df_long[df_long["komoditas"].ne("") & df_long["komoditas"].ne("nan") & df_long["komoditas"].ne("None")][
            ["tanggal", "komoditas", "harga"]
        ]
        .dropna(subset=["tanggal", "komoditas"])
        .sort_values(["komoditas", "tanggal"])
        .reset_index(drop=True)
    )

    if df_long.empty:
        raise ValueError("Tidak ada baris tanggal dan komoditas valid yang dapat diekstrak dari berkas Excel.")

    null_before = int(df_long["harga"].isna().sum())
    null_pct = (null_before / len(df_long) * 100) if len(df_long) > 0 else 0.0
    dup_count = int(df_long.duplicated(subset=["tanggal", "komoditas"]).sum())

    df_clean = df_long.drop_duplicates(subset=["tanggal", "komoditas"], keep="last").copy()
    df_clean["harga"] = df_clean.groupby("komoditas")["harga"].transform(lambda s: s.ffill().bfill())
    df_clean = df_clean.dropna(subset=["harga"]).reset_index(drop=True)
    if df_clean.empty:
        raise ValueError("Seluruh nilai harga pada berkas Excel bernilai kosong/tidak valid setelah pembersihan.")

    df_clean = _ensure_time_cols(df_clean)

    meta = {
        "total_rows": int(len(df_clean)),
        "total_days": int(df_clean["tanggal"].nunique()),
        "null_before": null_before,
        "null_after": int(df_clean["harga"].isna().sum()),
        "null_pct": float(null_pct),
        "dup_count": dup_count,
        "is_precleaned": False,
        "warnings": [],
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
        if len(sub) < 40:
            continue

        sub["lag_1d"] = sub["harga"].shift(1)
        sub["lag_2d"] = sub["harga"].shift(2)
        sub["lag_7d"] = sub["harga"].shift(7)
        sub["lag_14d"] = sub["harga"].shift(14)
        sub["lag_30d"] = sub["harga"].shift(30)
        sub["ma_7d"] = sub["harga"].rolling(7).mean()
        sub["ma_30d"] = sub["harga"].rolling(30).mean()
        sub["volatility_30d"] = sub["harga"].rolling(30).std()
        sub["roc_7d"] = np.where(
            sub["lag_7d"] > 0, (sub["harga"] - sub["lag_7d"]) / sub["lag_7d"], 0.0
        )
        sub["z_score_30d"] = np.where(
            sub["volatility_30d"] > 0,
            (sub["harga"] - sub["ma_30d"]) / sub["volatility_30d"],
            0.0,
        )
        sub["is_anomaly"] = (np.abs(sub["z_score_30d"]) > 3.0).astype(int)
        sub["bulan"] = sub["tanggal"].dt.month
        sub["hari_minggu"] = sub["tanggal"].dt.dayofweek + 1
        sub["target_t1"] = sub["harga"].shift(-1)
        sub = sub.dropna(subset=feature_cols + ["z_score_30d", "target_t1"]).reset_index(drop=True)

        if len(sub) < 10:
            continue

        cutoff = max(1, int(len(sub) * 0.8))
        train = sub.iloc[:cutoff]
        test = sub.iloc[cutoff:].copy()
        if test.empty:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[feature_cols])
        X_test = scaler.transform(test[feature_cols])

        model = Ridge(alpha=0.5)
        model.fit(X_train, train["target_t1"])

        test["prediction"] = model.predict(X_test)
        test["champion_model"] = "Linear Regression (L2)"
        test["delta_t1_pct"] = np.where(
            test["harga"] > 0,
            np.round(((test["prediction"] - test["harga"]) / test["harga"]) * 100, 2),
            0.0,
        )
        test["deviasi_ma30_pct"] = np.where(
            test["ma_30d"] > 0,
            np.round(((test["prediction"] - test["ma_30d"]) / test["ma_30d"]) * 100, 2),
            0.0,
        )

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

    if not all_test:
        return pd.DataFrame()
    return pd.concat(all_test, ignore_index=True)


def compute_eda_stats(df_eda: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    stats_df = (
        df_eda.groupby("komoditas", as_index=False)["harga"]
        .agg(min="min", median="median", mean="mean", max="max", std="std")
    )
    stats_df["cv_pct"] = np.where(
        (stats_df["mean"] > 0) & stats_df["std"].notna(),
        (stats_df["std"] / stats_df["mean"]) * 100,
        np.nan,
    )
    valid_cv = stats_df["cv_pct"].dropna()
    if valid_cv.empty:
        return stats_df, None, None
    most_volatile = stats_df.loc[valid_cv.idxmax()]
    most_stable = stats_df.loc[valid_cv.idxmin()]
    return stats_df, most_volatile, most_stable


def _fmt_num(val, fmt: str, prefix: str = "", suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "-"
    try:
        return f"{prefix}{format(float(val), fmt)}{suffix}"
    except (TypeError, ValueError):
        return "-"


def render_status_card_html(kom: str, row: pd.Series | dict) -> str:
    status = str(row.get("level_siaga", "HIJAU (STABIL)"))
    cfg = STATUS_CONFIG.get(status, STATUS_CONFIG["HIJAU (STABIL)"])
    kom_safe = html.escape(str(kom))
    status_safe = html.escape(status)
    harga_str = _fmt_num(row.get("harga"), ",.0f", prefix="Rp ")
    pred_str = _fmt_num(row.get("prediction"), ",.0f", prefix="Rp ")
    delta_str = _fmt_num(row.get("delta_t1_pct"), "+.2f", suffix="%")
    dev_str = _fmt_num(row.get("deviasi_ma30_pct"), "+.2f", suffix="%")
    return (
        f'<div style="background-color:{cfg["bg"]}; border-left:6px solid {cfg["border"]}; '
        f'padding:14px; border-radius:8px; margin-bottom:10px;">'
        f'<div style="font-weight:700; font-size:16px; color:#111;">{kom_safe}</div>'
        f'<div style="font-weight:700; font-size:13px; color:{cfg["text"]}; margin:4px 0 8px 0;">'
        f'{status_safe}</div>'
        f'<div style="font-size:13px; color:#222;">'
        f'Aktual: <b>{harga_str}</b><br>'
        f'Prediksi t+1: <b>{pred_str}</b> ({delta_str})<br>'
        f'Deviasi MA-30: <b>{dev_str}</b>'
        f'</div></div>'
    )


def preview_spark_csv(path: str, max_rows: int = 25, max_cols: int = 30) -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, f"Gagal membaca berkas `{path}`: {exc}"
    if df.shape[1] > max_cols:
        cols = list(df.columns[:10]) + list(df.columns[-4:])
        note = (
            f"Berkas `{path}` memiliki {df.shape[1]:,} kolom (format wide); "
            f"menampilkan 10 kolom awal & 4 kolom akhir untuk menjaga performa browser."
        )
        return df[cols].head(max_rows), note
    return df.head(max_rows), None


@st.cache_data(show_spinner="Memuat dan memproses dataset harga pangan Lampung...")
def load_all_data(uploaded_bytes: bytes | None = None):
    if uploaded_bytes is not None:
        df_clean, meta = _clean_excel_to_long(io.BytesIO(uploaded_bytes))
        df_dec = _build_decisions_from_clean(df_clean)
        return df_clean, df_dec, meta, "Unggahan Excel Pengguna (Live Processing)"

    warnings_list: list[str] = []

    if os.path.exists(SILVER_PARQUET) and os.path.exists(GOLD_PARQUET):
        try:
            df_clean = _validate_clean_df(pd.read_parquet(SILVER_PARQUET), SILVER_PARQUET)
            df_dec = pd.read_parquet(GOLD_PARQUET)
            if "tanggal" in df_dec.columns:
                df_dec["tanggal"] = pd.to_datetime(df_dec["tanggal"], errors="coerce")
            meta = {
                "total_rows": int(len(df_clean)),
                "total_days": int(df_clean["tanggal"].nunique()),
                "null_before": int(df_clean["harga"].isna().sum()),
                "null_after": int(df_clean["harga"].isna().sum()),
                "null_pct": float(df_clean["harga"].isna().mean() * 100) if len(df_clean) > 0 else 0.0,
                "dup_count": int(df_clean.duplicated(subset=["tanggal", "komoditas"]).sum()),
                "is_precleaned": True,
                "warnings": warnings_list,
            }
            return df_clean, df_dec, meta, "Apache Parquet Lakehouse (Silver & Gold Layer)"
        except Exception as exc:
            warnings_list.append(f"Gagal membaca Parquet ({exc}); beralih ke sumber cadangan.")

    if os.path.exists(SILVER_CSV) and os.path.exists(GOLD_CSV):
        try:
            df_clean = _validate_clean_df(pd.read_csv(SILVER_CSV), SILVER_CSV)
            df_dec = pd.read_csv(GOLD_CSV)
            if "tanggal" in df_dec.columns:
                df_dec["tanggal"] = pd.to_datetime(df_dec["tanggal"], errors="coerce")
            meta = {
                "total_rows": int(len(df_clean)),
                "total_days": int(df_clean["tanggal"].nunique()),
                "null_before": int(df_clean["harga"].isna().sum()),
                "null_after": int(df_clean["harga"].isna().sum()),
                "null_pct": float(df_clean["harga"].isna().mean() * 100) if len(df_clean) > 0 else 0.0,
                "dup_count": int(df_clean.duplicated(subset=["tanggal", "komoditas"]).sum()),
                "is_precleaned": True,
                "warnings": warnings_list,
            }
            return df_clean, df_dec, meta, "Silver & Gold Layer Terproses (CSV)"
        except Exception as exc:
            warnings_list.append(f"Gagal membaca CSV Silver/Gold ({exc}); beralih ke sumber cadangan.")

    if os.path.exists(DEFAULT_EXCEL):
        df_clean, meta = _clean_excel_to_long(DEFAULT_EXCEL)
        meta["warnings"] = warnings_list
        df_dec = _build_decisions_from_clean(df_clean)
        return df_clean, df_dec, meta, f"Dataset PIHPS Lokal ({DEFAULT_EXCEL})"

    return None, None, {"warnings": warnings_list}, None


# ==============================================================================
# SIDEBAR & FILTER GLOBAL
# ==============================================================================
with st.sidebar:
    st.title("Mahadata — Kelompok 01")
    st.caption("Institut Teknologi Sumatera | IF25-40402")
    st.divider()

    uploaded_file = st.file_uploader(
        "Unggah Dataset PIHPS (.xlsx) [Opsional]",
        type=["xlsx"],
        help="Biarkan kosong jika berkas Excel/Parquet/CSV sudah tersedia di folder proyek.",
    )

    try:
        df_clean, df_dec, meta, source_label = load_all_data(
            uploaded_file.getvalue() if uploaded_file is not None else None
        )
    except Exception as exc:
        st.error(f"Gagal memuat atau memproses dataset: {exc}")
        st.stop()

    if df_clean is None or df_clean.empty:
        if meta and meta.get("warnings"):
            for warn_msg in meta["warnings"]:
                st.warning(warn_msg)
        st.error(
            f"Berkas `{DEFAULT_EXCEL}` atau data olahan tidak ditemukan. "
            "Silakan unggah berkas Excel PIHPS pada kolom di atas."
        )
        st.stop()

    st.success(f"**Sumber Aktif:**\n{source_label}")
    st.divider()

    semua_komoditas = sorted(df_clean["komoditas"].dropna().unique().tolist())
    mode_komoditas = st.radio(
        "Cakupan Komoditas (Tab EDA):",
        ["4 Komoditas Utama", "Semua Varietas", "Pilih Manual"],
        index=0,
    )
    if mode_komoditas == "4 Komoditas Utama":
        selected_kom = [k for k in KOMODITAS_UTAMA if k in semua_komoditas] or semua_komoditas
    elif mode_komoditas == "Semua Varietas":
        selected_kom = semua_komoditas
    else:
        default_pick = [k for k in KOMODITAS_UTAMA if k in semua_komoditas] or semua_komoditas[:1]
        selected_kom = st.multiselect("Pilih Komoditas:", semua_komoditas, default=default_pick)
        if not selected_kom:
            selected_kom = default_pick

    min_date = df_clean["tanggal"].min().date()
    max_date = df_clean["tanggal"].max().date()
    date_range = st.date_input(
        "Rentang Tanggal (Tab EDA):",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        if start_d > end_d:
            start_d, end_d = end_d, start_d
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

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Eksplorasi & Kualitas Data (EDA)",
    "2. Prediksi MLlib (t+1) & Deteksi Anomali",
    "3. Peringatan Dini & Rekomendasi Kebijakan",
    "4. Status Pipeline & Penyimpanan (M2 & M3)",
])

# ==============================================================================
# TAB 1: EKSPLORASI & KUALITAS DATA
# ==============================================================================
with tab1:
    if df_eda.empty:
        st.warning("Tidak ada data yang cocok dengan pilihan komoditas dan rentang tanggal saat ini.")
    else:
        stats_df, most_volatile, most_stable = compute_eda_stats(df_eda)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rekaman (Long)", f"{len(df_eda):,} baris", f"{df_eda['tanggal'].nunique():,} hari trading")
        if meta.get("is_precleaned", False):
            c2.metric("Nilai Kosong (Silver)", f"{meta['null_before']:,} sel", "Pasca-imputasi")
        else:
            c2.metric("Nilai Kosong Awal", f"{meta['null_before']:,} sel", f"{meta['null_pct']:.2f}% awal")

        if most_volatile is not None and most_stable is not None:
            c3.metric("Paling Volatil (CV)", str(most_volatile["komoditas"]), f"CV {most_volatile['cv_pct']:.2f}%", delta_color="inverse")
            c4.metric("Paling Stabil (CV)", str(most_stable["komoditas"]), f"CV {most_stable['cv_pct']:.2f}%")
        else:
            c3.metric("Paling Volatil (CV)", "N/A", "Butuh >= 2 hari")
            c4.metric("Paling Stabil (CV)", "N/A", "Butuh >= 2 hari")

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
        st.plotly_chart(fig_trend, width="stretch")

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
            st.plotly_chart(fig_box, width="stretch")

        with col_right:
            st.subheader("3. Korelasi Pearson Antar-Komoditas")
            pivot_df = df_eda.pivot_table(index="tanggal", columns="komoditas", values="harga")
            if pivot_df.shape[1] >= 2 and pivot_df.shape[0] >= 2:
                fig_corr = px.imshow(
                    pivot_df.corr().round(2),
                    text_auto=True,
                    color_continuous_scale="RdYlGn",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                )
                fig_corr.update_layout(height=400)
                st.plotly_chart(fig_corr, width="stretch")
            else:
                st.info("Pilih minimal 2 komoditas dan rentang >= 2 hari untuk menampilkan matriks korelasi.")

        st.subheader("4. Pola Musiman — Rata-rata Harga per Bulan (Agregat)")
        musiman = (
            df_eda.groupby(["bulan", "nama_bulan", "komoditas"], as_index=False)["harga"]
            .mean()
            .sort_values(["komoditas", "bulan"])
        )
        fig_season = px.line(
            musiman,
            x="nama_bulan",
            y="harga",
            color="komoditas",
            markers=True,
            category_orders={"nama_bulan": BULAN_ORDER},
            labels={"nama_bulan": "Bulan", "harga": "Rata-rata Harga (Rp/kg)", "komoditas": "Komoditas"},
            template="plotly_white",
        )
        fig_season.update_layout(hovermode="x unified", height=380, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_season, width="stretch")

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
        ).sort_values("Koefisien Variasi (%)", ascending=False, na_position="last")
        st.dataframe(
            display_stats.style.format(
                {
                    "Min (Rp)": "{:,.0f}",
                    "Median (Rp)": "{:,.0f}",
                    "Rata-rata (Rp)": "{:,.0f}",
                    "Max (Rp)": "{:,.0f}",
                    "Std Dev (Rp)": "{:,.0f}",
                    "Koefisien Variasi (%)": "{:.2f}%",
                },
                na_rep="-",
            ),
            width="stretch",
            hide_index=True,
        )

# ==============================================================================
# TAB 2: EVALUASI MODEL MLLIB & PREDIKSI (t+1)
# ==============================================================================
with tab2:
    st.subheader("1. Pemantauan Prediksi Harga (t+1), Pita MA-30, & Anomali (|Z-Score| > 3)")
    if df_dec is None or df_dec.empty or not {"komoditas", "tanggal"}.issubset(df_dec.columns):
        st.warning("Data keputusan/prediksi belum tersedia atau kolom wajib tidak lengkap.")
    else:
        tersedia_kom = [k for k in KOMODITAS_UTAMA if k in df_dec["komoditas"].unique()] or sorted(df_dec["komoditas"].unique())
        default_idx = tersedia_kom.index("Cabai Merah") if "Cabai Merah" in tersedia_kom else 0
        pilih_kom_ml = st.selectbox("Pilih Komoditas untuk Inspeksi Detail:", tersedia_kom, index=default_idx)

        sub_dec = df_dec[df_dec["komoditas"] == pilih_kom_ml].sort_values("tanggal")
        anom_df = sub_dec[sub_dec["is_anomaly"] == 1] if "is_anomaly" in sub_dec.columns else pd.DataFrame()

        fig_pred = go.Figure()
        if "ma_30d" in sub_dec.columns:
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
        if "target_t1" in sub_dec.columns:
            fig_pred.add_trace(go.Scatter(
                x=sub_dec["tanggal"],
                y=sub_dec["target_t1"],
                mode="lines",
                line=dict(color="#1f77b4", width=2),
                name="Harga Aktual (t+1)",
            ))
        if "prediction" in sub_dec.columns:
            fig_pred.add_trace(go.Scatter(
                x=sub_dec["tanggal"],
                y=sub_dec["prediction"],
                mode="lines",
                line=dict(color="#ff7f0e", width=1.8, dash="dash"),
                name="Prediksi (t+1)",
            ))
        if not anom_df.empty and "target_t1" in anom_df.columns:
            fig_pred.add_trace(go.Scatter(
                x=anom_df["tanggal"],
                y=anom_df["target_t1"],
                mode="markers",
                marker=dict(color="#d62728", size=8, symbol="circle"),
                name="Anomali (|Z-Score| > 3)",
            ))

        fig_pred.update_layout(
            title=f"Periode Uji Kronologis — {pilih_kom_ml} ({len(sub_dec)} hari pengamatan)",
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rp/kg)",
            hovermode="x unified",
            template="plotly_white",
            height=460,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_pred, width="stretch")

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
    if bench_view.empty:
        st.info("Pilih minimal 1 komoditas untuk menampilkan tabel benchmark.")
    else:
        st.dataframe(
            bench_view.style.format(
                {
                    "MAE (Rp)": "{:,.0f}",
                    "RMSE (Rp)": "{:,.0f}",
                    "R2 Score": "{:.4f}",
                    "MAPE (%)": "{:.2f}%",
                },
                na_rep="-",
            ),
            width="stretch",
            hide_index=True,
        )

# ==============================================================================
# TAB 3: SISTEM PERINGATAN DINI & REKOMENDASI KEBIJAKAN
# ==============================================================================
with tab3:
    if df_dec is None or df_dec.empty or not {"komoditas", "tanggal"}.issubset(df_dec.columns):
        st.warning("Data keputusan belum tersedia atau kolom wajib (`tanggal`, `komoditas`) tidak lengkap.")
    else:
        st.subheader("1. Status Peringatan Dini Terkini (4 Komoditas Utama)")

        latest_df = (
            df_dec.dropna(subset=["tanggal"])
            .sort_values("tanggal")
            .drop_duplicates(subset=["komoditas"], keep="last")
            .sort_values("komoditas")
            .reset_index(drop=True)
        )
        max_dec_date = latest_df["tanggal"].max() if not latest_df.empty else pd.NaT
        latest_date_str = max_dec_date.strftime("%d %B %Y") if pd.notna(max_dec_date) else "-"
        st.caption(f"Tanggal data terkini pada periode uji: **{latest_date_str}** | Total record uji: **{len(df_dec):,} baris**")

        cols_card = st.columns(4)
        for col, kom in zip(cols_card, KOMODITAS_UTAMA):
            matched = latest_df[latest_df["komoditas"] == kom]
            with col:
                if matched.empty:
                    st.info(f"**{kom}**\nData belum tersedia.")
                else:
                    row = matched.iloc[0]
                    st.markdown(render_status_card_html(kom, row), unsafe_allow_html=True)

        st.subheader("2. Tabel Panduan Keputusan Harian (Actionable Policy Brief)")
        kol_brief = [
            "tanggal", "komoditas", "harga", "prediction",
            "delta_t1_pct", "deviasi_ma30_pct", "level_siaga", "rekomendasi_kebijakan",
        ]
        tersedia_brief = [k for k in kol_brief if k in latest_df.columns]
        brief_table = latest_df[tersedia_brief].copy()
        if "tanggal" in brief_table.columns:
            brief_table["tanggal"] = brief_table["tanggal"].dt.strftime("%Y-%m-%d")

        rename_brief = {
            "tanggal": "Tanggal",
            "komoditas": "Komoditas",
            "harga": "Aktual (Rp)",
            "prediction": "Prediksi t+1 (Rp)",
            "delta_t1_pct": "Delta (%)",
            "deviasi_ma30_pct": "Deviasi MA-30 (%)",
            "level_siaga": "Status Siaga",
            "rekomendasi_kebijakan": "Rekomendasi Kebijakan",
        }
        brief_table = brief_table.rename(columns=rename_brief)
        fmt_brief = {}
        for col_name, fmt_str in [
            ("Aktual (Rp)", "{:,.0f}"),
            ("Prediksi t+1 (Rp)", "{:,.0f}"),
            ("Delta (%)", "{:+.2f}%"),
            ("Deviasi MA-30 (%)", "{:+.2f}%"),
        ]:
            if col_name in brief_table.columns:
                fmt_brief[col_name] = fmt_str

        st.dataframe(
            brief_table.style.format(fmt_brief, na_rep="-"),
            width="stretch",
            hide_index=True,
        )

        st.divider()
        st.subheader("3. Distribusi Jumlah Hari Berdasarkan Level Peringatan Dini (Periode Uji)")
        if "level_siaga" in df_dec.columns:
            status_order = ["HIJAU (STABIL)", "KUNING (WASPADA)", "MERAH (SIAGA TINGGI)", "BIRU (SURPLUS PANEN)"]
            color_map = {k: v["color"] for k, v in STATUS_CONFIG.items()}

            dist_df = df_dec.groupby(["komoditas", "level_siaga"], as_index=False).size().rename(columns={"size": "jumlah_hari"})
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
            st.plotly_chart(fig_bar, width="stretch")

        st.divider()
        st.subheader("4. Unduh Luaran Data")
        dl1, dl2 = st.columns(2)
        with dl1:
            csv_bytes = df_dec.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Dataset Keputusan (.csv)",
                data=csv_bytes,
                file_name="lampung_commodity_decisions.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            try:
                pq_buffer = io.BytesIO()
                df_dec.to_parquet(pq_buffer, index=False)
                st.download_button(
                    "Unduh Dataset Keputusan (.parquet)",
                    data=pq_buffer.getvalue(),
                    file_name="lampung_commodity_decisions.parquet",
                    mime="application/octet-stream",
                    width="stretch",
                )
            except ImportError:
                st.info("Install `pyarrow` (`pip install pyarrow`) untuk mengaktifkan unduhan format `.parquet`.")
            except Exception as exc:
                st.warning(f"Gagal mengekspor format `.parquet`: {exc}")

# ==============================================================================
# TAB 4: STATUS PIPELINE & PENYIMPANAN (M2 & M3)
# ==============================================================================
with tab4:
    if meta and meta.get("warnings"):
        for warn_msg in meta["warnings"]:
            st.warning(warn_msg)

    st.subheader("1. Status Berkas Penyimpanan (Ingesti / Silver / Gold / Benchmark Spark)")
    st.caption(
        "Catatan: Berkas .parquet bersifat opsional jika belum dihasilkan oleh pipeline Spark; "
        "saat ini dasbor memprioritaskan Parquet -> CSV -> Excel/Unggahan."
    )

    berkas_cek = [
        ("Ingesti / Bronze (Excel PIHPS)", DEFAULT_EXCEL),
        ("Silver Layer (Parquet)", SILVER_PARQUET),
        ("Silver Layer (CSV)", SILVER_CSV),
        ("Silver Komoditas Spark (CSV)", SILVER_SPARK_CSV),
        ("Gold Layer Keputusan (Parquet)", GOLD_PARQUET),
        ("Gold Layer Keputusan (CSV)", GOLD_CSV),
        ("Gold Keputusan Spark (CSV)", GOLD_SPARK_CSV),
        ("Benchmark Kinerja Paralel Spark (CSV)", BENCHMARK_SPARK_CSV),
    ]
    rows_status = []
    for label_b, path_b in berkas_cek:
        ada = os.path.exists(path_b)
        ukuran_kb = round(os.path.getsize(path_b) / 1024, 1) if ada else 0.0
        rows_status.append({
            "Lapisan / Berkas": label_b,
            "Lokasi": path_b,
            "Status": "Tersedia" if ada else "Belum Ada (Opsional / Fallback)",
            "Ukuran (KB)": ukuran_kb,
        })
    st.dataframe(pd.DataFrame(rows_status), width="stretch", hide_index=True)

    st.divider()
    st.subheader("2. Hasil Eksperimen Kinerja Paralel Apache Spark (M3)")
    if os.path.exists(BENCHMARK_SPARK_CSV):
        try:
            df_bench_spark = pd.read_csv(BENCHMARK_SPARK_CSV)
        except Exception as exc:
            st.error(f"Gagal membaca `{BENCHMARK_SPARK_CSV}`: {exc}")
            df_bench_spark = None
        if df_bench_spark is not None:
            st.dataframe(df_bench_spark, width="stretch", hide_index=True)
            if {"Konfigurasi", "Waktu_Eksekusi_Detik"}.issubset(df_bench_spark.columns):
                fig_bench = px.bar(
                    df_bench_spark,
                    x="Konfigurasi",
                    y="Waktu_Eksekusi_Detik",
                    text="Waktu_Eksekusi_Detik",
                    labels={"Konfigurasi": "Konfigurasi Spark", "Waktu_Eksekusi_Detik": "Waktu Eksekusi (Detik)"},
                    template="plotly_white",
                )
                fig_bench.update_traces(textposition="outside")
                fig_bench.update_layout(height=360)
                st.plotly_chart(fig_bench, width="stretch")
    else:
        st.warning(
            f"Berkas `{BENCHMARK_SPARK_CSV}` belum ditemukan. "
            "Unduh dari Google Colab lalu simpan ke folder `output_bigdata`."
        )

    with st.expander("Pratinjau Silver Komoditas Spark (`data_processed/silver_komoditas.csv`)"):
        if os.path.exists(SILVER_SPARK_CSV):
            df_prev, prev_note = preview_spark_csv(SILVER_SPARK_CSV)
            if prev_note:
                st.caption(prev_note)
            if df_prev is not None:
                st.dataframe(df_prev, width="stretch")
        else:
            st.info(f"Berkas `{SILVER_SPARK_CSV}` belum tersedia.")

    with st.expander("Pratinjau Gold Keputusan Spark (`output_bigdata/gold_keputusan.csv`)"):
        if os.path.exists(GOLD_SPARK_CSV):
            df_prev_g, prev_note_g = preview_spark_csv(GOLD_SPARK_CSV)
            if prev_note_g:
                st.caption(prev_note_g)
            if df_prev_g is not None:
                st.dataframe(df_prev_g, width="stretch")
        else:
            st.info(f"Berkas `{GOLD_SPARK_CSV}` belum tersedia.")

    st.divider()
    st.subheader("3. Ringkasan Alur Komponen Tubes Mahadata (IF25-40402)")
    st.markdown(
        "- **Ingesti:** Memuat data harga harian komoditas Cabai & Bawang Provinsi Lampung (PIHPS 2017–2026) dari berkas lokal atau unggahan `.xlsx`.\n"
        "- **Penyimpanan:** Menyimpan hasil olahan di `data_processed` dan `output_bigdata` (mendukung `.csv` maupun `.parquet`).\n"
        "- **Pemrosesan Spark:** Pembersihan tipe data, penyusunan fitur lag/moving average/volatilitas, pengujian paralelisme (`local[1]`, `local[2]`, `local[*]`), dan evaluasi model Spark MLlib.\n"
        "- **Model ML & Dasbor:** Menyajikan prediksi `t+1`, deteksi anomali (`|Z-Score| > 3`), serta 4 status peringatan dini untuk mendukung keputusan."
    )