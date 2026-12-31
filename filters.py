"""Data loading, cleaning, column profiling and filtering (the Pandas / NumPy backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------- loading
def find_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Find the first CSV or compressed CSV file in data/."""
    files = sorted(
        list(data_dir.glob("*.csv")) +
        list(data_dir.glob("*.csv.gz"))
    )
    if not files:
        raise FileNotFoundError(f"No CSV file found in {data_dir}")
    return files[0]


def load_raw(path: Path) -> pd.DataFrame:
    """Load CSV or compressed CSV file."""
    return pd.read_csv(path, low_memory=False, compression="infer")


# ---------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw frame and return cleaning report."""
    report: dict = {"rows_before": len(df), "cols_before": df.shape[1]}
    df = df.copy()

    # 1. Tidy column names and text values
    df.columns = [c.strip() for c in df.columns]
    obj_cols = df.select_dtypes(include=["object", "string"]).columns

    for c in obj_cols:
        df[c] = df[c].astype("string").str.strip().replace(
            {"": pd.NA, "N/A": pd.NA, "n/a": pd.NA,
             "NA": pd.NA, "null": pd.NA}
        )

    # 2. Parse dates
    date_cols = []
    for c in df.columns:
        if "date" in c.lower() or c.lower() == "time":
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[c] = parsed
                date_cols.append(c)

    report["date_columns_parsed"] = date_cols

    # 3. Remove duplicates
    n = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = n - len(df)

    # 4. Remove aggregate rows
    if "iso_code" in df.columns:
        mask = df["iso_code"].astype("string").str.startswith(
            "OWID_", na=False
        )
        report["aggregate_rows_removed"] = int(mask.sum())
        df = df[~mask]
    else:
        report["aggregate_rows_removed"] = 0

    # 5. Remove completely empty columns
    empty = [c for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty)
    report["empty_columns_dropped"] = empty

    # 6. Handle negative daily values
    neg_total = 0
    for c in df.columns:
        if c.startswith("new_") and pd.api.types.is_numeric_dtype(df[c]):
            neg = df[c] < 0
            neg_total += int(neg.sum())
            df.loc[neg, c] = np.nan

    report["negative_daily_values_set_to_nan"] = neg_total

    # 7. Fill cumulative gaps
    group_col = "location" if "location" in df.columns else None
    filled = 0

    if group_col and date_cols:
        df = df.sort_values([group_col, date_cols[0]])

        for c in [
            c for c in df.columns
            if c.startswith("total_")
            and pd.api.types.is_numeric_dtype(df[c])
        ]:
            before = df[c].isna().sum()
            df[c] = df.groupby(group_col, observed=True)[c].ffill()
            filled += int(before - df[c].isna().sum())

    report["cumulative_gaps_forward_filled"] = filled

    # 8. Optimize memory
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if df[c].nunique() <= 500:
            df[c] = df[c].astype("category")

    for c in df.select_dtypes(include="float64").columns:
        df[c] = df[c].astype("float32")

    report["missing_by_column"] = (
        (df.isna().mean() * 100)
        .round(1)
        .sort_values(ascending=False)
        .to_dict()
    )

    report["rows_after"] = len(df)
    report["cols_after"] = df.shape[1]

    return df.reset_index(drop=True), report


# ---------------------------------------------------------------- profiling
def profile_columns(df: pd.DataFrame) -> dict:
    """Detect column roles automatically."""
    date_cols = [
        c for c in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[c])
    ]

    num_cols = list(df.select_dtypes(include="number").columns)

    text_cols = [
        c for c in df.columns
        if isinstance(df[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(df[c])
        or df[c].dtype == object
    ]

    cat_cols = [
        c for c in text_cols
        if 2 <= df[c].nunique() <= 60
    ]

    num_cols = sorted(
        num_cols,
        key=lambda c: df[c].isna().mean()
    )

    return {
        "date": date_cols,
        "num": num_cols,
        "cat": cat_cols,
        "text": text_cols
    }


# ---------------------------------------------------------------- filtering
def apply_filters(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Apply every active filter."""
    mask = pd.Series(True, index=df.index)

    if spec.get("date"):
        col, start, end = spec["date"]
        mask &= (
            (df[col] >= pd.Timestamp(start))
            & (df[col] <= pd.Timestamp(end))
        )

    for key in ("cat", "multi"):
        if spec.get(key):
            col, values = spec[key]
            if values:
                mask &= df[col].isin(values)

    if spec.get("num"):
        col, lo, hi, keep_na = spec["num"]
        inside = df[col].between(lo, hi)

        if keep_na:
            mask &= inside | df[col].isna()
        else:
            mask &= inside

    if spec.get("search"):
        cols, text = spec["search"]
        text = (text or "").strip()

        if text:
            hit = pd.Series(False, index=df.index)

            for c in cols:
                hit |= df[c].astype("string").str.contains(
                    text,
                    case=False,
                    na=False,
                    regex=False
                )

            mask &= hit

    return df[mask]
