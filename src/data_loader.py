"""Data loading, Cross-Band 4G LTE feature extraction, and Spatial/Random CV splits."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors


EARTH_RADIUS_M = 6371000.0

# 3GPP EARFCN physical band groupings present in AT&T INFOCOM23 traces
LOW_BAND_EARFCN = {5110, 5330, 2425}          # 700-850 MHz (deep penetration)
MID_BAND_EARFCN = {850, 2000, 2175, 9820, 9840, 66486, 66661, 66936}  # 1900-2300 MHz
HIGH_BAND_EARFCN_RANGE = (50000, 60000)       # Band 46 / 5 GHz LAA (clutter-sensitive)


def latlon_to_meters(lat: np.ndarray, lon: np.ndarray, ref_lat: float, ref_lon: float) -> np.ndarray:
    """Project (lat, lon) degrees to local tangent-plane metric coordinates (x_m, y_m)."""
    lat_rad = np.radians(lat)
    ref_lat_rad = np.radians(ref_lat)
    x_m = EARTH_RADIUS_M * np.radians(lon - ref_lon) * np.cos(ref_lat_rad)
    y_m = EARTH_RADIUS_M * (lat_rad - ref_lat_rad)
    return np.column_stack([x_m, y_m])


def _extract_lte_environment_table(df: pd.DataFrame, ref_lat: float, ref_lon: float) -> pd.DataFrame:
    """Build city-wide 4G LTE radio-environment feature table per spatial grid cell.

    Because 4G LTE measurements are ubiquitous across existing deployments, these
    features act as zero-leakage exogenous urban clutter / propagation proxies for 5G prediction.
    """
    lte = df[df["rat"] == "lte"].copy()

    is_low = lte["freq"].isin(LOW_BAND_EARFCN)
    is_mid = lte["freq"].isin(MID_BAND_EARFCN)
    is_high = (lte["freq"] >= HIGH_BAND_EARFCN_RANGE[0]) & (lte["freq"] < HIGH_BAND_EARFCN_RANGE[1])

    lte["rsrp_low"] = np.where(is_low, lte["rsrp_avg"], np.nan)
    lte["rsrp_mid"] = np.where(is_mid, lte["rsrp_avg"], np.nan)
    lte["rsrp_high"] = np.where(is_high, lte["rsrp_avg"], np.nan)
    lte["rsrp_iqr_row"] = lte["rsrp_75"] - lte["rsrp_25"]

    agg = lte.groupby(["grid_lat", "grid_lon"], as_index=False).agg(
        lte_rsrp_max=("rsrp_avg", "max"),
        lte_rsrp_mean=("rsrp_avg", "mean"),
        lte_rsrp_median=("rsrp_avg", "median"),
        lte_rsrp_std=("rsrp_avg", "std"),
        lte_rsrp_min=("rsrp_avg", "min"),
        lte_rsrp_p90=("rsrp_90", "max"),
        lte_rsrp_p10=("rsrp_10", "min"),
        lte_rsrp_iqr=("rsrp_iqr_row", "mean"),
        lte_rsrq_max=("rsrq_avg", "max"),
        lte_rsrq_mean=("rsrq_avg", "mean"),
        lte_n_cells=("cid", "nunique"),
        lte_n_freqs=("freq", "nunique"),
        lte_log_samples=("sample", lambda s: np.log1p(s.sum())),
        lte_low_max=("rsrp_low", "max"),
        lte_mid_max=("rsrp_mid", "max"),
        lte_high_max=("rsrp_high", "max"),
        lte_low_mean=("rsrp_low", "mean"),
        lte_mid_mean=("rsrp_mid", "mean"),
    )

    agg["lte_rsrp_std"] = agg["lte_rsrp_std"].fillna(0.0)
    agg["lte_rsrp_iqr"] = agg["lte_rsrp_iqr"].fillna(0.0)
    agg["lte_has_highband"] = agg["lte_high_max"].notna().astype(float)
    agg["lte_low_max"] = agg["lte_low_max"].fillna(agg["lte_rsrp_max"])
    agg["lte_mid_max"] = agg["lte_mid_max"].fillna(agg["lte_rsrp_max"])
    agg["lte_high_max"] = agg["lte_high_max"].fillna(agg["lte_rsrp_median"])
    agg["lte_low_mean"] = agg["lte_low_mean"].fillna(agg["lte_rsrp_mean"])
    agg["lte_mid_mean"] = agg["lte_mid_mean"].fillna(agg["lte_rsrp_mean"])

    # Frequency-dependent urban attenuation proxies (larger gap => stronger NLOS/building blockage)
    agg["lte_low_mid_gap"] = agg["lte_low_max"] - agg["lte_mid_max"]
    agg["lte_low_high_gap"] = agg["lte_low_max"] - agg["lte_high_max"]
    agg["lte_max_med_gap"] = agg["lte_rsrp_max"] - agg["lte_rsrp_median"]
    agg["lte_dyn_range"] = agg["lte_rsrp_max"] - agg["lte_rsrp_min"]

    # Multi-scale spatial context of the *ubiquitous 4G LTE field* (zero 5G target leakage!)
    xy_lte = latlon_to_meters(agg["grid_lat"].to_numpy(), agg["grid_lon"].to_numpy(), ref_lat, ref_lon)
    k_max = min(16, len(agg))
    nn = NearestNeighbors(n_neighbors=k_max, metric="euclidean").fit(xy_lte)
    dists, idxs = nn.kneighbors(xy_lte)
    rsrp_max_arr = agg["lte_rsrp_max"].to_numpy()
    rsrp_med_arr = agg["lte_rsrp_median"].to_numpy()

    for k, tag in [(5, "local"), (15, "macro")]:
        ke = min(k, k_max)
        w = 1.0 / (dists[:, :ke] + 25.0)
        w /= w.sum(axis=1, keepdims=True)
        nb_max = (w * rsrp_max_arr[idxs[:, :ke]]).sum(axis=1)
        nb_med = (w * rsrp_med_arr[idxs[:, :ke]]).sum(axis=1)
        nb_std = rsrp_max_arr[idxs[:, :ke]].std(axis=1)
        agg[f"lte_nb_{tag}_max"] = nb_max
        agg[f"lte_nb_{tag}_med"] = nb_med
        agg[f"lte_nb_{tag}_std"] = nb_std
        # Local spatial contrast / shadowing edge detector
        agg[f"lte_contrast_{tag}"] = rsrp_max_arr - nb_max

    return agg


LTE_FEATURE_COLS = [
    "lte_rsrp_max", "lte_rsrp_mean", "lte_rsrp_median", "lte_rsrp_std", "lte_rsrp_min",
    "lte_rsrp_p90", "lte_rsrp_p10", "lte_rsrp_iqr", "lte_rsrq_max", "lte_rsrq_mean",
    "lte_n_cells", "lte_n_freqs", "lte_log_samples",
    "lte_low_max", "lte_mid_max", "lte_high_max", "lte_low_mean", "lte_mid_mean",
    "lte_has_highband", "lte_low_mid_gap", "lte_low_high_gap", "lte_max_med_gap", "lte_dyn_range",
    "lte_nb_local_max", "lte_nb_local_med", "lte_nb_local_std", "lte_contrast_local",
    "lte_nb_macro_max", "lte_nb_macro_med", "lte_nb_macro_std", "lte_contrast_macro",
]


def load_5g_with_lte_context(
    csv_path: str | Path,
    target_rat: str = "sub6",
    min_samples: int = 3,
    ref_lat: float | None = None,
    ref_lon: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load real-world INFOCOM23 5G dominant coverage map aligned with co-located 4G LTE features."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["grid_lat", "grid_lon", "rsrp_avg"]).copy()
    df = df[(df["sample"] >= min_samples) & (df["rsrp_avg"] >= -140.0) & (df["rsrp_avg"] <= -44.0)]

    tdf = df[df["rat"] == target_rat]
    dom = (
        tdf.sort_values("rsrp_avg", ascending=False)
        .groupby(["grid_lat", "grid_lon"], as_index=False)
        .first()
    )

    if ref_lat is None:
        ref_lat = float(dom["grid_lat"].mean())
    if ref_lon is None:
        ref_lon = float(dom["grid_lon"].mean())

    lte_env = _extract_lte_environment_table(df, ref_lat=ref_lat, ref_lon=ref_lon)
    merged = dom.merge(lte_env, on=["grid_lat", "grid_lon"], how="inner").reset_index(drop=True)

    xy_m = latlon_to_meters(merged["grid_lat"].to_numpy(), merged["grid_lon"].to_numpy(), ref_lat, ref_lon)
    merged["x_m"] = xy_m[:, 0]
    merged["y_m"] = xy_m[:, 1]

    meta = {
        "rat": target_rat,
        "n_grids": len(merged),
        "ref_lat": ref_lat,
        "ref_lon": ref_lon,
        "rsrp_mean": float(merged["rsrp_avg"].mean()),
        "rsrp_std": float(merged["rsrp_avg"].std()),
        "x_span_m": float(merged["x_m"].max() - merged["x_m"].min()),
        "y_span_m": float(merged["y_m"].max() - merged["y_m"].min()),
        "n_lte_features": len(LTE_FEATURE_COLS),
    }
    return merged, meta


def make_cv_splits(
    xy_m: np.ndarray,
    n_splits: int = 5,
    mode: str = "spatial",
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create standard Random K-Fold or Spatial Block K-Fold (contiguous K-Means districts)."""
    n = len(xy_m)
    indices = np.arange(n)
    if mode == "random":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(kf.split(indices))
    if mode == "spatial":
        km = KMeans(n_clusters=n_splits, n_init=20, random_state=random_state)
        blocks = km.fit_predict(xy_m)
        return [(indices[blocks != b], indices[blocks == b]) for b in range(n_splits)]
    raise ValueError(f"Unknown CV mode: {mode}")
