"""Data loading, cleaning, column profiling and filtering (the Pandas / NumPy backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------- loading
def find_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Return the first CSV in data/ so a different dataset can simply be dropped in."""
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No .csv file found in {data_dir}")
    return files[0]


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


# ---------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw frame. Returns (clean_df, report) where report documents each step."""
    report: dict = {"rows_before": len(df), "cols_before": df.shape[1]}
    df = df.copy()

    # 1. tidy column names and text values
    df.columns = [c.strip() for c in df.columns]
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        df[c] = df[c].astype("string").str.strip().replace(
            {"": pd.NA, "N/A": pd.NA, "n/a": pd.NA, "NA": pd.NA, "null": pd.NA}
        )

    # 2. parse dates
    date_cols = []
    for c in df.columns:
        if "date" in c.lower() or "time" == c.lower():
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[c] = parsed
                date_cols.append(c)
    report["date_columns_parsed"] = date_cols

    # 3. duplicates
    n = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = n - len(df)

    # 4. aggregate rows (OWID stores continents / income groups as fake "countries")
    if "iso_code" in df.columns:
        mask = df["iso_code"].astype("string").str.startswith("OWID_", na=False)
        report["aggregate_rows_removed"] = int(mask.sum())
        df = df[~mask]
    else:
        report["aggregate_rows_removed"] = 0

    # 5. columns that are entirely empty
    empty = [c for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty)
    report["empty_columns_dropped"] = empty

    # 6. impossible values: daily counts can never be negative (data corrections)
    neg_total = 0
    for c in df.columns:
        if c.startswith("new_") and pd.api.types.is_numeric_dtype(df[c]):
            neg = df[c] < 0
            neg_total += int(neg.sum())
            df.loc[neg, c] = np.nan
    report["negative_daily_values_set_to_nan"] = neg_total

    # 7. fill gaps in cumulative "total_*" series within each entity (carry last value forward)
    group_col = "location" if "location" in df.columns else None
    filled = 0
    if group_col and date_cols:
        df = df.sort_values([group_col, date_cols[0]])
        for c in [c for c in df.columns if c.startswith("total_") and pd.api.types.is_numeric_dtype(df[c])]:
            before = df[c].isna().sum()
            df[c] = df.groupby(group_col, observed=True)[c].ffill()
            filled += int(before - df[c].isna().sum())
    report["cumulative_gaps_forward_filled"] = filled

    # 8. memory: low-cardinality text -> category, float64 -> float32
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if df[c].nunique() <= 500:
            df[c] = df[c].astype("category")
    for c in df.select_dtypes(include="float64").columns:
        df[c] = df[c].astype("float32")

    report["missing_by_column"] = (df.isna().mean() * 100).round(1).sort_values(ascending=False).to_dict()
    report["rows_after"] = len(df)
    report["cols_after"] = df.shape[1]
    return df.reset_index(drop=True), report


# ---------------------------------------------------------------- profiling
def profile_columns(df: pd.DataFrame) -> dict:
    """Detect column roles automatically so the app works on any dataset."""
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    num_cols = [c for c in df.select_dtypes(include="number").columns]
    text_cols = [c for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)
                 or pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    cat_cols = [c for c in text_cols if 2 <= df[c].nunique() <= 60]
    # numeric columns, most complete first
    num_cols = sorted(num_cols, key=lambda c: df[c].isna().mean())
    return {"date": date_cols, "num": num_cols, "cat": cat_cols, "text": text_cols}


# ---------------------------------------------------------------- filtering
def apply_filters(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Apply every active filter. `spec` keys (all optional):
    date: (col, start, end) | cat: (col, values) | multi: (col, values)
    num: (col, lo, hi, include_missing) | search: (cols, text)
    """
    mask = pd.Series(True, index=df.index)

    if spec.get("date"):
        col, start, end = spec["date"]
        mask &= (df[col] >= pd.Timestamp(start)) & (df[col] <= pd.Timestamp(end))

    for key in ("cat", "multi"):
        if spec.get(key):
            col, values = spec[key]
            if values:
                mask &= df[col].isin(values)

    if spec.get("num"):
        col, lo, hi, keep_na = spec["num"]
        inside = df[col].between(lo, hi)
        mask &= (inside | df[col].isna()) if keep_na else inside

    if spec.get("search"):
        cols, text = spec["search"]
        text = (text or "").strip()
        if text:
            hit = pd.Series(False, index=df.index)
            for c in cols:
                hit |= df[c].astype("string").str.contains(text, case=False, na=False, regex=False)
            mask &= hit

    return df[mask]
