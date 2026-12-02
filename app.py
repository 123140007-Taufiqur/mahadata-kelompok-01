import html
import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="Prediksi & Peringatan Dini Harga Pangan Lampung — Kelompok 01",
    layout="wide",
    initial_sidebar_state="expanded",
)

KOMODITAS_UTAMA = ["Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit"]
FEATURE_COLS = [
    "harga", "lag_1d", "lag_2d", "lag_7d", "lag_14d", "lag_30d",
    "ma_7d", "ma_30d", "volatility_30d", "roc_7d", "bulan", "hari_minggu",
]
BULAN_LABELS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
BULAN_ORDER = list(BULAN_LABELS.values())
REQUIRED_CLEAN_COLS = {"tanggal", "komoditas", "harga"}

DEFAULT_EXCEL_PATHS = [
    "data_raw/Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx",
    "Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx",
]
SILVER_PARQUET = "data_processed/clean_komoditas_lampung.parquet"
SILVER_CSV = "data_processed/clean_komoditas_lampung.csv"
SILVER_SPARK_CSV = "data_processed/silver_komoditas.csv"
GOLD_DEC_PARQUET = "output_bigdata/lampung_commodity_decisions.parquet"
GOLD_DEC_CSV = "output_bigdata/lampung_commodity_decisions.csv"
GOLD_FORECAST_PARQUET = "output_bigdata/gold_forecast_7d.parquet"
GOLD_FORECAST_CSV = "output_bigdata/gold_forecast_7d.csv"
EVAL_MULTI_CSV = "output_bigdata/eval_multihorizon.csv"
GOLD_SPARK_CSV = "output_bigdata/gold_keputusan.csv"
BENCHMARK_SPARK_CSV = "output_bigdata/benchmark_spark.csv"

STATUS_CONFIG = {
    "MERAH (SIAGA TINGGI)": {"bg": "#fdecea", "border": "#d62728", "text": "#9e1c1c", "color": "#d62728"},
    "KUNING (WASPADA)": {"bg": "#fff8e1", "border": "#f59f00", "text": "#8a5a00", "color": "#f59f00"},
    "HIJAU (STABIL)": {"bg": "#e9f7ef", "border": "#2ca02c", "text": "#1b6e1b", "color": "#2ca02c"},
    "BIRU (SURPLUS PANEN)": {"bg": "#e8f4fd", "border": "#1f77b4", "text": "#114c75", "color": "#1f77b4"},
}

REC_MAP = {
    "MERAH (SIAGA TINGGI)": "TPID/Dinas: Intervensi operasi pasar murah & distribusi pasokan antar-daerah.",
    "KUNING (WASPADA)": "Distributor/Dinas: Pengawasan ketat stok gudang & penyesuaian jadwal pasokan.",
    "BIRU (SURPLUS PANEN)": "Petani/Bulog: Penyerapan hasil panen lokal & penyimpanan stok penyangga (cold storage).",
    "HIJAU (STABIL)": "Seluruh Pemangku Kepentingan: Kondisi pasar kondusif, lanjutkan pemantauan rutin.",
}

# Benchmark perbandingan 3 algoritma Spark MLlib pada horizon t+1 (Minggu 10)
BENCHMARK_MLLIB_T1 = pd.DataFrame([
    {"Komoditas": "Bawang Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 581, "RMSE (Rp)": 943, "R2 Score": 0.9765, "MAPE (%)": 1.45},
    {"Komoditas": "Bawang Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 924, "RMSE (Rp)": 1364, "R2 Score": 0.9509, "MAPE (%)": 2.27},
    {"Komoditas": "Bawang Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1178, "RMSE (Rp)": 1656, "R2 Score": 0.9277, "MAPE (%)": 2.89},
    {"Komoditas": "Bawang Merah", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 568, "RMSE (Rp)": 981, "R2 Score": 0.9746, "MAPE (%)": 1.42},
    {"Komoditas": "Bawang Putih", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 274, "RMSE (Rp)": 532, "R2 Score": 0.9789, "MAPE (%)": 0.72},
    {"Komoditas": "Bawang Putih", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 792, "RMSE (Rp)": 1219, "R2 Score": 0.8891, "MAPE (%)": 2.03},
    {"Komoditas": "Bawang Putih", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 843, "RMSE (Rp)": 1342, "R2 Score": 0.8656, "MAPE (%)": 2.14},
    {"Komoditas": "Bawang Putih", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 237, "RMSE (Rp)": 518, "R2 Score": 0.9800, "MAPE (%)": 0.62},
    {"Komoditas": "Cabai Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1626, "RMSE (Rp)": 2638, "R2 Score": 0.9398, "MAPE (%)": 3.35},
    {"Komoditas": "Cabai Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 2097, "RMSE (Rp)": 3228, "R2 Score": 0.9099, "MAPE (%)": 4.21},
    {"Komoditas": "Cabai Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 2226, "RMSE (Rp)": 3387, "R2 Score": 0.9008, "MAPE (%)": 4.46},
    {"Komoditas": "Cabai Merah", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 1603, "RMSE (Rp)": 2655, "R2 Score": 0.9391, "MAPE (%)": 3.30},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1307, "RMSE (Rp)": 1931, "R2 Score": 0.9768, "MAPE (%)": 2.45},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 1822, "RMSE (Rp)": 2529, "R2 Score": 0.9603, "MAPE (%)": 3.33},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1815, "RMSE (Rp)": 2556, "R2 Score": 0.9594, "MAPE (%)": 3.29},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 1298, "RMSE (Rp)": 1989, "R2 Score": 0.9754, "MAPE (%)": 2.45},
])


# ==============================================================================
# UTILITAS DATA, VALIDASI & PEMODELAN MULTI-HORIZON (H+1 s.d. H+7)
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
    if df_raw.shape[1] < 3 or not {"No", "Komoditas (Rp)"}.issubset(df_raw.columns):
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
    parsed = pd.to_datetime(tanggal_str, format="%d/%m/%Y", errors="coerce")
    if parsed.isna().any():
        parsed = parsed.fillna(pd.to_datetime(df_long.loc[parsed.isna(), "tanggal_raw"], dayfirst=True, errors="coerce"))
    df_long["tanggal"] = parsed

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
    df_clean = df_long.drop_duplicates(subset=["tanggal", "komoditas"], keep="last").copy()
    df_clean["harga"] = df_clean.groupby("komoditas")["harga"].transform(lambda s: s.ffill().bfill())
    df_clean = df_clean.dropna(subset=["harga"]).reset_index(drop=True)
    if df_clean.empty:
        raise ValueError("Seluruh nilai harga bernilai kosong/tidak valid setelah pembersihan.")

    df_clean = _ensure_time_cols(df_clean)
    meta = {
        "total_rows": int(len(df_clean)),
        "total_days": int(df_clean["tanggal"].nunique()),
        "null_before": null_before,
        "null_after": int(df_clean["harga"].isna().sum()),
        "null_pct": float(null_pct),
        "is_precleaned": False,
        "warnings": [],
    }
    return df_clean, meta


def classify_alert(dev_ma30_pct: float, delta_pct: float, is_anomaly: int = 0) -> str:
    if dev_ma30_pct > 15.0 or delta_pct > 5.0 or is_anomaly == 1:
        return "MERAH (SIAGA TINGGI)"
    if dev_ma30_pct > 5.0 or delta_pct > 1.5:
        return "KUNING (WASPADA)"
    if dev_ma30_pct < -10.0:
        return "BIRU (SURPLUS PANEN)"
    return "HIJAU (STABIL)"


def _build_features_single(sub: pd.DataFrame) -> pd.DataFrame:
    s = sub.sort_values("tanggal").copy()
    s["lag_1d"] = s["harga"].shift(1)
    s["lag_2d"] = s["harga"].shift(2)
    s["lag_7d"] = s["harga"].shift(7)
    s["lag_14d"] = s["harga"].shift(14)
    s["lag_30d"] = s["harga"].shift(30)
    s["ma_7d"] = s["harga"].rolling(7).mean()
    s["ma_30d"] = s["harga"].rolling(30).mean()
    s["volatility_30d"] = s["harga"].rolling(30).std()
    s["roc_7d"] = np.where(s["lag_7d"] > 0, (s["harga"] - s["lag_7d"]) / s["lag_7d"], 0.0)
    s["z_score_30d"] = np.where(s["volatility_30d"] > 0, (s["harga"] - s["ma_30d"]) / s["volatility_30d"], 0.0)
    s["is_anomaly"] = (np.abs(s["z_score_30d"]) > 3.0).astype(int)
    s["bulan"] = s["tanggal"].dt.month
    s["hari_minggu"] = s["tanggal"].dt.dayofweek + 1
    return s


def build_multihorizon_pipeline(df_clean: pd.DataFrame, max_horizon: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menghasilkan backtesting t+1 (df_dec), proyeksi masa depan H+1..H+7 (df_fc), dan metrik lintas horizon (df_eval)."""
    all_dec, all_fc, all_eval = [], [], []

    for kom in KOMODITAS_UTAMA:
        raw_sub = df_clean[df_clean["komoditas"] == kom]
        if len(raw_sub) < 45:
            continue
        sub = _build_features_single(raw_sub)
        valid_latest = sub.dropna(subset=FEATURE_COLS + ["z_score_30d"])
        if valid_latest.empty:
            continue

        latest_row = valid_latest.iloc[-1]
        last_date = pd.to_datetime(latest_row["tanggal"])
        last_price = float(latest_row["harga"])
        last_ma30 = float(latest_row["ma_30d"])
        last_anom = int(latest_row["is_anomaly"])
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=max_horizon)

        for h in range(1, max_horizon + 1):
            tmp = sub.copy()
            tmp["target"] = tmp["harga"].shift(-h)
            tmp = tmp.dropna(subset=FEATURE_COLS + ["z_score_30d", "target"]).reset_index(drop=True)
            if len(tmp) < 15:
                continue

            cutoff = max(1, int(len(tmp) * 0.8))
            tr, te = tmp.iloc[:cutoff], tmp.iloc[cutoff:].copy()
            if te.empty:
                continue

            sc = StandardScaler()
            X_tr = sc.fit_transform(tr[FEATURE_COLS])
            X_te = sc.transform(te[FEATURE_COLS])
            mdl = Ridge(alpha=0.5).fit(X_tr, tr["target"])
            pred_te = mdl.predict(X_te)

            y_te = te["target"].values
            nv_te = te["harga"].values
            rmse_m = float(root_mean_squared_error(y_te, pred_te))
            mape_m = float(np.mean(np.abs((y_te - pred_te) / y_te)) * 100)

            all_eval.append({
                "komoditas": kom,
                "horizon_hari": h,
                "n_uji": int(len(te)),
                "mae_ridge": round(float(mean_absolute_error(y_te, pred_te)), 1),
                "rmse_ridge": round(rmse_m, 1),
                "r2_ridge": round(float(r2_score(y_te, pred_te)), 4),
                "mape_ridge": round(mape_m, 2),
                "mae_naive": round(float(mean_absolute_error(y_te, nv_te)), 1),
                "rmse_naive": round(float(root_mean_squared_error(y_te, nv_te)), 1),
                "r2_naive": round(float(r2_score(y_te, nv_te)), 4),
                "mape_naive": round(float(np.mean(np.abs((y_te - nv_te) / y_te)) * 100), 2),
            })

            if h == 1:
                te["target_t1"] = te["target"]
                te["prediction"] = pred_te
                te["champion_model"] = "Linear Regression (L2)"
                te["delta_t1_pct"] = np.where(te["harga"] > 0, np.round(((te["prediction"] - te["harga"]) / te["harga"]) * 100, 2), 0.0)
                te["deviasi_ma30_pct"] = np.where(te["ma_30d"] > 0, np.round(((te["prediction"] - te["ma_30d"]) / te["ma_30d"]) * 100, 2), 0.0)
                te["level_siaga"] = [
                    classify_alert(dv, dl, an)
                    for dv, dl, an in zip(te["deviasi_ma30_pct"], te["delta_t1_pct"], te["is_anomaly"])
                ]
                te["rekomendasi_kebijakan"] = te["level_siaga"].map(REC_MAP)
                all_dec.append(te)

            # Latih ulang pada 100% data historis untuk proyeksi masa depan out-of-sample
            sc_full = StandardScaler()
            X_full = sc_full.fit_transform(tmp[FEATURE_COLS])
            mdl_full = Ridge(alpha=0.5).fit(X_full, tmp["target"])
            x_now = sc_full.transform(pd.DataFrame([latest_row[FEATURE_COLS].values], columns=FEATURE_COLS))
            pred_fut = float(mdl_full.predict(x_now)[0])

            delta_pct = round(((pred_fut - last_price) / last_price) * 100, 2) if last_price > 0 else 0.0
            dev_ma30 = round(((pred_fut - last_ma30) / last_ma30) * 100, 2) if last_ma30 > 0 else 0.0
            siaga = classify_alert(dev_ma30, delta_pct, last_anom if h == 1 else 0)

            all_fc.append({
                "komoditas": kom,
                "tanggal_basis": last_date,
                "horizon_hari": h,
                "tanggal_prediksi": future_dates[h - 1],
                "harga_terakhir": round(last_price, 0),
                "ma_30d": round(last_ma30, 2),
                "prediksi_harga": round(pred_fut, 0),
                "batas_bawah_80": round(max(0.0, pred_fut - 1.28 * rmse_m), 0),
                "batas_atas_80": round(pred_fut + 1.28 * rmse_m, 0),
                "rmse_horizon": round(rmse_m, 0),
                "mape_horizon_pct": round(mape_m, 2),
                "delta_pct": delta_pct,
                "deviasi_ma30_pct": dev_ma30,
                "level_siaga": siaga,
                "rekomendasi_kebijakan": REC_MAP[siaga],
            })

    df_dec = pd.concat(all_dec, ignore_index=True) if all_dec else pd.DataFrame()
    df_fc = pd.DataFrame(all_fc)
    df_eval = pd.DataFrame(all_eval)
    return df_dec, df_fc, df_eval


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
    return stats_df, stats_df.loc[valid_cv.idxmax()], stats_df.loc[valid_cv.idxmin()]


def _fmt_num(val, fmt: str, prefix: str = "", suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "-"
    try:
        return f"{prefix}{format(float(val), fmt)}{suffix}"
    except (TypeError, ValueError):
        return "-"


def render_status_card_html(kom: str, row: pd.Series | dict, horizon_label: str = "H+1") -> str:
    status = str(row.get("level_siaga", "HIJAU (STABIL)"))
    cfg = STATUS_CONFIG.get(status, STATUS_CONFIG["HIJAU (STABIL)"])
    kom_safe = html.escape(str(kom))
    status_safe = html.escape(status)
    hl_safe = html.escape(str(horizon_label))
    harga_val = row.get("harga_terakhir", row.get("harga"))
    pred_val = row.get("prediksi_harga", row.get("prediction"))
    delta_val = row.get("delta_pct", row.get("delta_t1_pct"))
    dev_val = row.get("deviasi_ma30_pct")

    return (
        f'<div style="background-color:{cfg["bg"]}; border-left:5px solid {cfg["border"]}; '
        f'padding:14px 16px; border-radius:8px; margin-bottom:8px;">'
        f'<div style="font-weight:700; font-size:15px; color:#111;">{kom_safe}</div>'
        f'<div style="font-weight:700; font-size:12px; color:{cfg["text"]}; margin:3px 0 8px 0;">{status_safe}</div>'
        f'<div style="font-size:13px; color:#222; line-height:1.55;">'
        f'Aktual: <b>{_fmt_num(harga_val, ",.0f", prefix="Rp ")}</b><br>'
        f'Proyeksi {hl_safe}: <b>{_fmt_num(pred_val, ",.0f", prefix="Rp ")}</b> ({_fmt_num(delta_val, "+.2f", suffix="%")})<br>'
        f'Deviasi MA-30: <b>{_fmt_num(dev_val, "+.2f", suffix="%")}</b>'
        f'</div></div>'
    )


def preview_spark_csv(path: str, max_rows: int = 20, max_cols: int = 20) -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, f"Gagal membaca berkas `{path}`: {exc}"
    if df.shape[1] > max_cols:
        cols = list(df.columns[:8]) + list(df.columns[-4:])
        note = f"Menampilkan 12 dari {df.shape[1]:,} kolom untuk menjaga performa browser."
        return df[cols].head(max_rows), note
    return df.head(max_rows), None


def _read_table_prefer_parquet(parquet_path: str, csv_path: str, warnings_list: list[str]) -> tuple[pd.DataFrame | None, str | None]:
    if os.path.exists(parquet_path):
        try:
            return pd.read_parquet(parquet_path), "Parquet"
        except Exception as exc:
            warnings_list.append(f"Gagal membaca `{parquet_path}` ({exc}); beralih ke CSV.")
    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path), "CSV"
        except Exception as exc:
            warnings_list.append(f"Gagal membaca `{csv_path}` ({exc}).")
    return None, None


@st.cache_data(show_spinner="Memuat data & menghitung proyeksi harga 1–7 hari...")
def load_all_data(uploaded_bytes: bytes | None = None):
    if uploaded_bytes is not None:
        df_clean, meta = _clean_excel_to_long(io.BytesIO(uploaded_bytes))
        df_dec, df_fc, df_eval = build_multihorizon_pipeline(df_clean, max_horizon=7)
        return df_clean, df_dec, df_fc, df_eval, meta, "Unggahan Excel Pengguna (Live Multi-Horizon)"

    warnings_list: list[str] = []
    df_clean_raw, fmt_silver = _read_table_prefer_parquet(SILVER_PARQUET, SILVER_CSV, warnings_list)
    if df_clean_raw is not None:
        df_clean = _validate_clean_df(df_clean_raw, SILVER_CSV)
        meta = {
            "total_rows": int(len(df_clean)),
            "total_days": int(df_clean["tanggal"].nunique()),
            "null_before": 0,
            "null_after": int(df_clean["harga"].isna().sum()),
            "null_pct": 0.0,
            "is_precleaned": True,
            "warnings": warnings_list,
        }
        df_dec, fmt_dec = _read_table_prefer_parquet(GOLD_DEC_PARQUET, GOLD_DEC_CSV, warnings_list)
        df_fc, fmt_fc = _read_table_prefer_parquet(GOLD_FORECAST_PARQUET, GOLD_FORECAST_CSV, warnings_list)
        df_eval = pd.read_csv(EVAL_MULTI_CSV) if os.path.exists(EVAL_MULTI_CSV) else None

        if df_dec is None or df_fc is None or df_eval is None or df_fc.empty:
            df_dec_c, df_fc_c, df_eval_c = build_multihorizon_pipeline(df_clean, max_horizon=7)
            df_dec = df_dec if df_dec is not None else df_dec_c
            df_fc = df_fc if (df_fc is not None and not df_fc.empty) else df_fc_c
            df_eval = df_eval if df_eval is not None else df_eval_c

        for col_dt in ("tanggal",):
            if col_dt in df_dec.columns:
                df_dec[col_dt] = pd.to_datetime(df_dec[col_dt], errors="coerce")
        for col_dt in ("tanggal_basis", "tanggal_prediksi"):
            if col_dt in df_fc.columns:
                df_fc[col_dt] = pd.to_datetime(df_fc[col_dt], errors="coerce")

        layer_fmt = "Apache Parquet Lakehouse" if (fmt_silver == "Parquet" or fmt_fc == "Parquet") else "Silver & Gold Layer (CSV)"
        return df_clean, df_dec, df_fc, df_eval, meta, layer_fmt

    for excel_p in DEFAULT_EXCEL_PATHS:
        if os.path.exists(excel_p):
            df_clean, meta = _clean_excel_to_long(excel_p)
            meta["warnings"] = warnings_list
            df_dec, df_fc, df_eval = build_multihorizon_pipeline(df_clean, max_horizon=7)
            return df_clean, df_dec, df_fc, df_eval, meta, f"Dataset PIHPS Lokal ({os.path.basename(excel_p)})"

    return None, None, None, None, {"warnings": warnings_list}, None


# ==============================================================================
# SIDEBAR RINGKAS & KONTROL DATA
# ==============================================================================
with st.sidebar:
    st.title("Harga Pangan Lampung")
    st.caption("Mahadata IF25-40402 — Kelompok 01 | ITERA")
    st.divider()

    uploaded_file = st.file_uploader(
        "Unggah Dataset PIHPS Terbaru (.xlsx)",
        type=["xlsx"],
        help="Opsional: unggah berkas PIHPS terbaru untuk menghitung ulang prediksi 1–7 hari secara langsung.",
    )

    try:
        df_clean, df_dec, df_fc, df_eval, meta, source_label = load_all_data(
            uploaded_file.getvalue() if uploaded_file is not None else None
        )
    except Exception as exc:
        st.error(f"Gagal memuat dataset: {exc}")
        st.stop()

    if df_clean is None or df_clean.empty:
        st.error("Dataset PIHPS belum ditemukan. Silakan unggah berkas `.xlsx` melalui panel di atas.")
        st.stop()

    st.success(f"**Sumber Data Aktif:**\n{source_label}")
    st.caption(
        f"Periode historis: **{df_clean['tanggal'].min().strftime('%d %b %Y')}** s.d. "
        f"**{df_clean['tanggal'].max().strftime('%d %b %Y')}** ({df_clean['tanggal'].nunique():,} hari kerja)"
    )

    st.divider()
    st.markdown(
        "**Tim Kelompok 01:**\n"
        "- Rizky Patriawan (123140112)\n"
        "- Ahmad Mulia Saputra (123140168)\n"
        "- Taufiqur Rahman (123140007)\n"
        "- Ilyas Ramadhan (123140016)"
    )

# ==============================================================================
# HEADER & 3 TAB TERFOKUS
# ==============================================================================
st.title("Sistem Prediksi & Peringatan Dini Harga Cabai dan Bawang")
st.caption(
    "Provinsi Lampung (PIHPS Bank Indonesia 2017–2026) — Prediksi Multi-Horizon **1 s.d. 7 Hari Kerja ke Depan** "
    "berbasis Apache Spark MLlib & Arsitektur Medallion."
)

tab1, tab2, tab3 = st.tabs([
    "1. Prediksi 1–7 Hari & Status Siaga",
    "2. Evaluasi Model & Anomali",
    "3. Tren Historis & Kinerja Spark",
])

# ==============================================================================
# TAB 1: PREDIKSI 1–7 HARI KE DEPAN & PERINGATAN DINI (UTAMA)
# ==============================================================================
with tab1:
    if df_fc is None or df_fc.empty:
        st.warning("Proyeksi multi-horizon belum tersedia untuk dataset ini.")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1.5])
        tersedia_kom = [k for k in KOMODITAS_UTAMA if k in df_fc["komoditas"].unique()]
        with ctrl1:
            pilih_kom = st.selectbox("Komoditas Fokus:", tersedia_kom, index=tersedia_kom.index("Cabai Merah") if "Cabai Merah" in tersedia_kom else 0)
        with ctrl2:
            horizon_n = st.slider(
                "Horizon Prediksi (Hari Kerja ke Depan):",
                min_value=1,
                max_value=7,
                value=5,
                help="PIHPS mencatat hari kerja (Senin–Jumat). 5 hari kerja = 1 minggu kalender penuh; 7 hari kerja = 1,5 minggu.",
            )
        with ctrl3:
            window_hist = st.radio("Riwayat Grafik:", [30, 60, 90], index=1, horizontal=True, format_func=lambda x: f"{x} hari")

        # 4 Kartu Status Ringkas pada Horizon Terpilih
        snap_h = df_fc[df_fc["horizon_hari"] == horizon_n].copy()
        tgl_basis_str = pd.to_datetime(snap_h["tanggal_basis"].iloc[0]).strftime("%d %b %Y")
        tgl_target_str = pd.to_datetime(snap_h["tanggal_prediksi"].iloc[0]).strftime("%d %b %Y")
        st.caption(
            f"Data aktual terakhir: **{tgl_basis_str}** → Proyeksi **H+{horizon_n}** (**{tgl_target_str}**) "
            f"dengan interval ketidakpastian 80% (±1,28 × RMSE)."
        )

        cols_card = st.columns(4)
        for col, kom in zip(cols_card, KOMODITAS_UTAMA):
            m = snap_h[snap_h["komoditas"] == kom]
            with col:
                if m.empty:
                    st.info(f"**{kom}**\nBelum tersedia.")
                else:
                    st.markdown(render_status_card_html(kom, m.iloc[0], horizon_label=f"H+{horizon_n}"), unsafe_allow_html=True)

        # Grafik Hero: Riwayat Aktual Terakhir + Garis Proyeksi H+1..H+N + Pita Ketidakpastian
        hist_kom = df_clean[df_clean["komoditas"] == pilih_kom].sort_values("tanggal").tail(window_hist).copy()
        fc_kom = df_fc[(df_fc["komoditas"] == pilih_kom) & (df_fc["horizon_hari"] <= horizon_n)].sort_values("horizon_hari").copy()

        last_dt = hist_kom["tanggal"].iloc[-1]
        last_pr = float(hist_kom["harga"].iloc[-1])
        ma30_ref = float(fc_kom["ma_30d"].iloc[0])

        x_fc = [last_dt] + fc_kom["tanggal_prediksi"].tolist()
        y_fc = [last_pr] + fc_kom["prediksi_harga"].tolist()
        y_hi = [last_pr] + fc_kom["batas_atas_80"].tolist()
        y_lo = [last_pr] + fc_kom["batas_bawah_80"].tolist()

        fig_hero = go.Figure()
        fig_hero.add_trace(go.Scatter(
            x=hist_kom["tanggal"],
            y=hist_kom["harga"],
            mode="lines",
            line=dict(color="#1f77b4", width=2.2),
            name="Harga Aktual Historis",
        ))
        fig_hero.add_trace(go.Scatter(
            x=x_fc + x_fc[::-1],
            y=y_hi + y_lo[::-1],
            fill="toself",
            fillcolor="rgba(255, 127, 14, 0.18)",
            line=dict(color="rgba(255, 127, 14, 0)"),
            hoverinfo="skip",
            name="Rentang Risiko 80% (±1,28 RMSE)",
        ))
        fig_hero.add_trace(go.Scatter(
            x=x_fc,
            y=y_fc,
            mode="lines+markers",
            line=dict(color="#ff7f0e", width=2.6, dash="dash"),
            marker=dict(size=7),
            name=f"Prediksi H+1 s.d. H+{horizon_n}",
        ))
        fig_hero.add_hline(
            y=ma30_ref * 1.15,
            line_dash="dot",
            line_color="#d62728",
            annotation_text="Batas Siaga (+15% MA-30)",
            annotation_position="top left",
        )
        fig_hero.add_hline(
            y=ma30_ref * 0.90,
            line_dash="dot",
            line_color="#1f77b4",
            annotation_text="Batas Surplus (-10% MA-30)",
            annotation_position="bottom left",
        )
        fig_hero.update_layout(
            title=f"Proyeksi Harga {pilih_kom} — {horizon_n} Hari Kerja ke Depan ({tgl_basis_str} → {tgl_target_str})",
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rp/kg)",
            hovermode="x unified",
            template="plotly_white",
            height=430,
            legend=dict(orientation="h", y=-0.18),
        )
        st.plotly_chart(fig_hero, width="stretch")

        # Tabel Proyeksi Harian & Rekomendasi Kebijakan
        st.subheader(f"Rincian Proyeksi Harian & Rekomendasi — {pilih_kom}")
        tbl_fc = fc_kom[[
            "horizon_hari", "tanggal_prediksi", "prediksi_harga", "batas_bawah_80",
            "batas_atas_80", "delta_pct", "deviasi_ma30_pct", "level_siaga", "rekomendasi_kebijakan",
        ]].copy()
        tbl_fc["horizon_hari"] = tbl_fc["horizon_hari"].apply(lambda h: f"H+{h}")
        tbl_fc["tanggal_prediksi"] = pd.to_datetime(tbl_fc["tanggal_prediksi"]).dt.strftime("%a, %d %b %Y")
        tbl_fc = tbl_fc.rename(columns={
            "horizon_hari": "Horizon",
            "tanggal_prediksi": "Tanggal Prediksi",
            "prediksi_harga": "Proyeksi (Rp)",
            "batas_bawah_80": "Batas Bawah 80% (Rp)",
            "batas_atas_80": "Batas Atas 80% (Rp)",
            "delta_pct": "Perubahan (%)",
            "deviasi_ma30_pct": "Deviasi MA-30 (%)",
            "level_siaga": "Status Siaga",
            "rekomendasi_kebijakan": "Rekomendasi Tindakan",
        })
        st.dataframe(
            tbl_fc.style.format({
                "Proyeksi (Rp)": "{:,.0f}",
                "Batas Bawah 80% (Rp)": "{:,.0f}",
                "Batas Atas 80% (Rp)": "{:,.0f}",
                "Perubahan (%)": "{:+.2f}%",
                "Deviasi MA-30 (%)": "{:+.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Unduh Proyeksi 1–7 Hari (.csv)",
                data=df_fc.to_csv(index=False).encode("utf-8"),
                file_name="gold_forecast_7d.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            try:
                pq_buf = io.BytesIO()
                df_fc.to_parquet(pq_buf, index=False)
                st.download_button(
                    "Unduh Proyeksi 1–7 Hari (.parquet)",
                    data=pq_buf.getvalue(),
                    file_name="gold_forecast_7d.parquet",
                    mime="application/octet-stream",
                    width="stretch",
                )
            except Exception:
                st.download_button(
                    "Unduh Keputusan Uji t+1 (.csv)",
                    data=df_dec.to_csv(index=False).encode("utf-8"),
                    file_name="lampung_commodity_decisions.csv",
                    mime="text/csv",
                    width="stretch",
                )

# ==============================================================================
# TAB 2: EVALUASI MODEL MULTI-HORIZON & DETEKSI ANOMALI
# ==============================================================================
with tab2:
    tersedia_ev = [k for k in KOMODITAS_UTAMA if df_eval is not None and k in df_eval["komoditas"].unique()]
    pilih_kom_ev = st.selectbox("Pilih Komoditas Evaluasi:", tersedia_ev or KOMODITAS_UTAMA, key="kom_eval")

    if df_eval is not None and not df_eval.empty:
        st.subheader(f"1. Akurasi Lintas Horizon (H+1 s.d. H+7): Ridge (L2) vs Naive Baseline — {pilih_kom_ev}")
        sub_ev = df_eval[df_eval["komoditas"] == pilih_kom_ev].sort_values("horizon_hari").copy()

        c_ev1, c_ev2 = st.columns([1.3, 1.2])
        with c_ev1:
            plot_ev = pd.DataFrame({
                "Horizon": [f"H+{h}" for h in sub_ev["horizon_hari"]] * 2,
                "RMSE (Rp/kg)": list(sub_ev["rmse_ridge"]) + list(sub_ev["rmse_naive"]),
                "Model": ["Linear Regression (L2)"] * len(sub_ev) + ["Naive Baseline (y_t+h = y_t)"] * len(sub_ev),
            })
            fig_ev = px.bar(
                plot_ev,
                x="Horizon",
                y="RMSE (Rp/kg)",
                color="Model",
                barmode="group",
                color_discrete_map={"Linear Regression (L2)": "#1f77b4", "Naive Baseline (y_t+h = y_t)": "#adb5bd"},
                template="plotly_white",
            )
            fig_ev.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_ev, width="stretch")

        with c_ev2:
            ev_tbl = sub_ev[["horizon_hari", "rmse_ridge", "rmse_naive", "mape_ridge", "mape_naive", "r2_ridge"]].copy()
            ev_tbl["horizon_hari"] = ev_tbl["horizon_hari"].apply(lambda h: f"H+{h}")
            ev_tbl = ev_tbl.rename(columns={
                "horizon_hari": "Horizon",
                "rmse_ridge": "RMSE Ridge (Rp)",
                "rmse_naive": "RMSE Naive (Rp)",
                "mape_ridge": "MAPE Ridge (%)",
                "mape_naive": "MAPE Naive (%)",
                "r2_ridge": "R² Ridge",
            })
            st.dataframe(
                ev_tbl.style.format({
                    "RMSE Ridge (Rp)": "{:,.0f}",
                    "RMSE Naive (Rp)": "{:,.0f}",
                    "MAPE Ridge (%)": "{:.2f}%",
                    "MAPE Naive (%)": "{:.2f}%",
                    "R² Ridge": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
                height=310,
            )
            st.caption(
                "Catatan: Semakin panjang horizon (H+3 s.d. H+7), keunggulan model ML dibanding tebakan naif "
                "terlihat lebih jelas pada komoditas volatil (Cabai Merah, Cabai Rawit, Bawang Merah)."
            )

    st.divider()
    st.subheader(f"2. Backtesting Periode Uji 20% (t+1) & Deteksi Anomali (|Z-Score| > 3) — {pilih_kom_ev}")
    if df_dec is not None and not df_dec.empty:
        sub_dec = df_dec[df_dec["komoditas"] == pilih_kom_ev].sort_values("tanggal")
        anom_df = sub_dec[sub_dec["is_anomaly"] == 1] if "is_anomaly" in sub_dec.columns else pd.DataFrame()

        fig_bt = go.Figure()
        if "ma_30d" in sub_dec.columns:
            fig_bt.add_trace(go.Scatter(
                x=sub_dec["tanggal"], y=sub_dec["ma_30d"] * 1.15, mode="lines",
                line=dict(color="rgba(214,39,40,0.5)", dash="dot", width=1.2), name="Batas Siaga (+15% MA-30)",
            ))
            fig_bt.add_trace(go.Scatter(
                x=sub_dec["tanggal"], y=sub_dec["ma_30d"] * 0.90, mode="lines",
                line=dict(color="rgba(31,119,180,0.4)", dash="dot", width=1.1),
                fill="tonexty", fillcolor="rgba(160,160,160,0.10)", name="Zona Normal MA-30",
            ))
        fig_bt.add_trace(go.Scatter(
            x=sub_dec["tanggal"], y=sub_dec["target_t1"], mode="lines",
            line=dict(color="#1f77b4", width=1.8), name="Aktual (t+1)",
        ))
        fig_bt.add_trace(go.Scatter(
            x=sub_dec["tanggal"], y=sub_dec["prediction"], mode="lines",
            line=dict(color="#ff7f0e", width=1.6, dash="dash"), name="Prediksi (t+1)",
        ))
        if not anom_df.empty:
            fig_bt.add_trace(go.Scatter(
                x=anom_df["tanggal"], y=anom_df["target_t1"], mode="markers",
                marker=dict(color="#d62728", size=8), name=f"Anomali |Z|>3 ({len(anom_df)} titik)",
            ))
        fig_bt.update_layout(height=400, hovermode="x unified", template="plotly_white", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_bt, width="stretch")

    with st.expander("Perbandingan 3 Algoritma Spark MLlib (t+1) & Distribusi Status Siaga Periode Uji"):
        filter_kom_bench = st.multiselect(
            "Filter Komoditas Benchmark Spark MLlib:",
            KOMODITAS_UTAMA,
            default=KOMODITAS_UTAMA,
        )
        bench_view = BENCHMARK_MLLIB_T1[BENCHMARK_MLLIB_T1["Komoditas"].isin(filter_kom_bench)]
        if bench_view.empty:
            st.info("Pilih minimal 1 komoditas untuk menampilkan tabel benchmark.")
        else:
            st.dataframe(
                bench_view.style.format({"MAE (Rp)": "{:,.0f}", "RMSE (Rp)": "{:,.0f}", "R2 Score": "{:.4f}", "MAPE (%)": "{:.2f}%"}),
                width="stretch",
                hide_index=True,
            )

        if df_dec is not None and not df_dec.empty and "level_siaga" in df_dec.columns:
            status_order = ["HIJAU (STABIL)", "KUNING (WASPADA)", "MERAH (SIAGA TINGGI)", "BIRU (SURPLUS PANEN)"]
            dist_df = df_dec.groupby(["komoditas", "level_siaga"], as_index=False).size().rename(columns={"size": "jumlah_hari"})
            fig_dist = px.bar(
                dist_df, x="komoditas", y="jumlah_hari", color="level_siaga", barmode="group", text="jumlah_hari",
                category_orders={"level_siaga": status_order},
                color_discrete_map={k: v["color"] for k, v in STATUS_CONFIG.items()},
                template="plotly_white",
            )
            fig_dist.update_traces(textposition="outside")
            fig_dist.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_dist, width="stretch")

# ==============================================================================
# TAB 3: TREN HISTORIS & KINERJA PARALEL APACHE SPARK
# ==============================================================================
with tab3:
    f1, f2 = st.columns([2, 1.5])
    semua_kom = sorted(df_clean["komoditas"].dropna().unique().tolist())
    with f1:
        tampilkan_semua = st.checkbox("Sertakan 6 sub-varietas PIHPS (default: 4 komoditas utama agar bebas duplikasi induk-anak)", value=False)
        kom_eda_list = semua_kom if tampilkan_semua else [k for k in KOMODITAS_UTAMA if k in semua_kom]
    with f2:
        min_d, max_d = df_clean["tanggal"].min().date(), df_clean["tanggal"].max().date()
        dr = st.date_input("Rentang Tanggal Historis:", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        if isinstance(dr, (tuple, list)) and len(dr) == 2:
            start_d, end_d = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
            if start_d > end_d:
                start_d, end_d = end_d, start_d
        else:
            start_d, end_d = pd.to_datetime(min_d), pd.to_datetime(max_d)

    df_eda = df_clean[(df_clean["komoditas"].isin(kom_eda_list)) & (df_clean["tanggal"] >= start_d) & (df_clean["tanggal"] <= end_d)].copy()

    if df_eda.empty:
        st.warning("Tidak ada data pada rentang tanggal tersebut.")
    else:
        stats_df, most_vol, most_stab = compute_eda_stats(df_eda)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rekaman Aktif", f"{len(df_eda):,} baris", f"{df_eda['tanggal'].nunique():,} hari kerja")
        m2.metric("Nilai Kosong (Silver)", f"{int(df_eda['harga'].isna().sum())} sel", "Imputasi forward-fill")
        if most_vol is not None and most_stab is not None:
            m3.metric("Paling Volatil (CV)", str(most_vol["komoditas"]), f"CV {most_vol['cv_pct']:.2f}%", delta_color="inverse")
            m4.metric("Paling Stabil (CV)", str(most_stab["komoditas"]), f"CV {most_stab['cv_pct']:.2f}%")
        else:
            m3.metric("Paling Volatil (CV)", "N/A", "Butuh >= 2 hari")
            m4.metric("Paling Stabil (CV)", "N/A", "Butuh >= 2 hari")

        st.subheader("1. Tren Harga Historis & Pola Musiman Bulanan")
        fig_tr = px.line(
            df_eda, x="tanggal", y="harga", color="komoditas",
            labels={"tanggal": "Tanggal", "harga": "Harga (Rp/kg)", "komoditas": "Komoditas"},
            template="plotly_white",
        )
        fig_tr.update_layout(hovermode="x unified", height=360, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_tr, width="stretch")

        musiman = df_eda.groupby(["bulan", "nama_bulan", "komoditas"], as_index=False)["harga"].mean().sort_values(["komoditas", "bulan"])
        fig_ms = px.line(
            musiman, x="nama_bulan", y="harga", color="komoditas", markers=True,
            category_orders={"nama_bulan": BULAN_ORDER},
            labels={"nama_bulan": "Bulan", "harga": "Rata-rata (Rp/kg)", "komoditas": "Komoditas"},
            template="plotly_white",
        )
        fig_ms.update_layout(hovermode="x unified", height=320, legend=dict(orientation="h", y=-0.24))
        st.plotly_chart(fig_ms, width="stretch")

    st.divider()
    st.subheader("2. Benchmark Kinerja Paralel Apache Spark (M3)")
    if os.path.exists(BENCHMARK_SPARK_CSV):
        df_bm = pd.read_csv(BENCHMARK_SPARK_CSV)
        b1, b2 = st.columns([1.2, 1.3])
        with b1:
            st.dataframe(df_bm, width="stretch", hide_index=True)
        with b2:
            if {"Konfigurasi", "Waktu_Eksekusi_Detik"}.issubset(df_bm.columns):
                fig_bm = px.bar(
                    df_bm, x="Konfigurasi", y="Waktu_Eksekusi_Detik", text="Speedup" if "Speedup" in df_bm.columns else "Waktu_Eksekusi_Detik",
                    labels={"Konfigurasi": "Konfigurasi Spark", "Waktu_Eksekusi_Detik": "Waktu (Detik)"},
                    template="plotly_white",
                )
                fig_bm.update_traces(textposition="outside")
                fig_bm.update_layout(height=300)
                st.plotly_chart(fig_bm, width="stretch")
    else:
        st.info(f"Berkas `{BENCHMARK_SPARK_CSV}` belum tersedia.")

    with st.expander("Detail EDA Lanjutan: Boxplot, Korelasi Pearson & Statistik Volatilitas"):
        if not df_eda.empty:
            e1, e2 = st.columns(2)
            with e1:
                fig_bx = px.box(df_eda, x="komoditas", y="harga", color="komoditas", template="plotly_white")
                fig_bx.update_layout(showlegend=False, height=340, title="Distribusi & Pencilan Harga")
                st.plotly_chart(fig_bx, width="stretch")
            with e2:
                piv_eda = df_eda.pivot_table(index="tanggal", columns="komoditas", values="harga")
                if piv_eda.shape[1] >= 2 and piv_eda.shape[0] >= 2:
                    fig_cr = px.imshow(piv_eda.corr().round(2), text_auto=True, color_continuous_scale="RdYlGn", zmin=-1, zmax=1, aspect="auto")
                    fig_cr.update_layout(height=340, title="Korelasi Pearson Antar-Komoditas")
                    st.plotly_chart(fig_cr, width="stretch")
            disp_st = stats_df.rename(columns={
                "komoditas": "Komoditas", "min": "Min (Rp)", "median": "Median (Rp)",
                "mean": "Rata-rata (Rp)", "max": "Max (Rp)", "std": "Std Dev (Rp)", "cv_pct": "CV (%)",
            }).sort_values("CV (%)", ascending=False, na_position="last")
            st.dataframe(
                disp_st.style.format({"Min (Rp)": "{:,.0f}", "Median (Rp)": "{:,.0f}", "Rata-rata (Rp)": "{:,.0f}", "Max (Rp)": "{:,.0f}", "Std Dev (Rp)": "{:,.0f}", "CV (%)": "{:.2f}%"}, na_rep="-"),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Status Lapisan Medallion (Bronze / Silver / Gold) & Pratinjau Berkas"):
        cek_list = [
            ("Bronze — Excel Mentah PIHPS", DEFAULT_EXCEL_PATHS[0]),
            ("Silver — Semua Varietas (Parquet)", SILVER_PARQUET),
            ("Silver — Semua Varietas (CSV)", SILVER_CSV),
            ("Silver — 4 Komoditas Utama (CSV)", SILVER_SPARK_CSV),
            ("Gold — Proyeksi 1–7 Hari (Parquet)", GOLD_FORECAST_PARQUET),
            ("Gold — Proyeksi 1–7 Hari (CSV)", GOLD_FORECAST_CSV),
            ("Gold — Backtesting Keputusan t+1 (CSV)", GOLD_DEC_CSV),
            ("Gold — Evaluasi Multi-Horizon (CSV)", EVAL_MULTI_CSV),
            ("Gold — Agregasi Spark MA-7/MA-30 (CSV)", GOLD_SPARK_CSV),
            ("Benchmark — Kinerja Paralel Spark (CSV)", BENCHMARK_SPARK_CSV),
        ]
        st.dataframe(
            pd.DataFrame([
                {
                    "Lapisan": lbl,
                    "Lokasi": pth,
                    "Status": "Tersedia" if os.path.exists(pth) else "Opsional / Fallback",
                    "Ukuran (KB)": round(os.path.getsize(pth) / 1024, 1) if os.path.exists(pth) else 0.0,
                }
                for lbl, pth in cek_list
            ]),
            width="stretch",
            hide_index=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            st.caption("Pratinjau Silver (`data_processed/silver_komoditas.csv`)")
            if os.path.exists(SILVER_SPARK_CSV):
                df_p, note_p = preview_spark_csv(SILVER_SPARK_CSV, max_rows=8)
                if note_p:
                    st.caption(note_p)
                if df_p is not None:
                    st.dataframe(df_p, width="stretch", hide_index=True)
        with p2:
            st.caption("Pratinjau Gold (`output_bigdata/gold_keputusan.csv`)")
            if os.path.exists(GOLD_SPARK_CSV):
                df_g, note_g = preview_spark_csv(GOLD_SPARK_CSV, max_rows=8)
                if note_g:
                    st.caption(note_g)
                if df_g is not None:
                    st.dataframe(df_g, width="stretch", hide_index=True)
