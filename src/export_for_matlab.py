"""Export the shared model table and fixed CV fold assignments for MATLAB.

MATLAB baselines and the Python model must be evaluated on identical rows and
identical folds. This script is the single producer of both files; folds are
generated once and must not be regenerated after results depend on them.

Run from the project root:  python3 -m src.export_for_matlab
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_loader import load_5g_with_lte_context, make_cv_splits

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "processed"

# (column name, n_splits, mode). random9 = submission #1 protocol,
# spatial5 = connected districts. random5 is not used in the report.
FOLD_SCHEMES = [("fold_random9", 9, "random"), ("fold_random5", 5, "random"), ("fold_spatial5", 5, "spatial")]
SEED = 42


def fold_ids(xy_m: np.ndarray, n_splits: int, mode: str) -> np.ndarray:
    """1-based fold id per row (MATLAB indexing); row i is tested in fold f[i]."""
    f = np.zeros(len(xy_m), dtype=int)
    for k, (_, test_idx) in enumerate(make_cv_splits(xy_m, n_splits=n_splits, mode=mode, random_state=SEED), start=1):
        f[test_idx] = k
    return f


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, meta = load_5g_with_lte_context(ROOT / "data" / "A-R1_rss_cell.csv", target_rat="sub6", min_samples=3)

    table = pd.DataFrame({
        "row_id": np.arange(1, len(df) + 1),
        "lat": df["grid_lat"],
        "lon": df["grid_lon"],
        "x_m": df["x_m"],
        "y_m": df["y_m"],
        "cid": df["cid"],
        "freq": df["freq"],
        "n_samples": df["sample"],
        "rsrp": df["rsrp_avg"],
    })
    table.to_csv(OUT_DIR / "att_sub6_r1.csv", index=False, float_format="%.10g")

    xy_m = df[["x_m", "y_m"]].to_numpy()
    folds = pd.DataFrame({"row_id": table["row_id"]})
    for col, k, mode in FOLD_SCHEMES:
        folds[col] = fold_ids(xy_m, k, mode)
    folds.to_csv(OUT_DIR / "folds_sub6_r1.csv", index=False)

    print(f"rows={len(table)}  ref_lat={meta['ref_lat']:.6f}  ref_lon={meta['ref_lon']:.6f}")
    for col, _, _ in FOLD_SCHEMES:
        print(f"{col}: test sizes {np.bincount(folds[col])[1:].tolist()}")


if __name__ == "__main__":
    main()
