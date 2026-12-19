"""
Data loading, discrepancy auditing, deduplication, and morphological feature engineering
for the IrisTaxon Lab research dashboard.
"""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

RAW_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
ENGINEERED_FEATURES = ["sepal_ratio", "petal_ratio", "petal_area"]
ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

FEATURE_LABELS = {
    "sepal_length": "Sepal Length (cm)",
    "sepal_width": "Sepal Width (cm)",
    "petal_length": "Petal Length (cm)",
    "petal_width": "Petal Width (cm)",
    "sepal_ratio": "Sepal Ratio (L/W)",
    "petal_ratio": "Petal Ratio (L/W)",
    "petal_area": "Petal Area (cm²)",
}

SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

SPECIES_COLORS = {
    "Iris-setosa": "#10B981",      # Botanical Emerald
    "Iris-versicolor": "#F59E0B",  # Warm Amber
    "Iris-virginica": "#8B5CF6",   # Iris Violet
}

SPECIES_SHORT = {
    "Iris-setosa": "Setosa",
    "Iris-versicolor": "Versicolor",
    "Iris-virginica": "Virginica",
}

OVERLAP_BOUNDS = {
    "petal_length_min": 4.50,
    "petal_length_max": 5.10,
    "petal_width_min": 1.40,
    "petal_width_max": 1.80,
}


def load_bezdek_iris() -> pd.DataFrame:
    """
    Load the corrected Iris dataset (bezdekIris.data, 150 samples),
    matching sklearn.datasets.load_iris() where index 34 = [4.9, 3.1, 1.5, 0.2]
    and index 37 = [4.9, 3.6, 1.4, 0.1].
    """
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=RAW_FEATURES)
    target_map = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
    df["species"] = pd.Series(iris.target).map(target_map)
    return df


def load_uci_iris() -> pd.DataFrame:
    """
    Reconstruct the original UCI iris.data (150 samples) containing the
    known recording discrepancies at indices 34 and 37: [4.9, 3.1, 1.5, 0.1],
    which match index 9 and yield 3 total duplicate rows.
    """
    df = load_bezdek_iris().copy()
    df.loc[34, RAW_FEATURES] = [4.9, 3.1, 1.5, 0.1]
    df.loc[37, RAW_FEATURES] = [4.9, 3.1, 1.5, 0.1]
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 3 morphological ratio and area features without mutating input."""
    out = df.copy()
    out["sepal_ratio"] = np.round(out["sepal_length"] / out["sepal_width"].replace(0, np.nan), 4)
    out["petal_ratio"] = np.round(out["petal_length"] / out["petal_width"].replace(0, np.nan), 4)
    out["petal_area"] = np.round(out["petal_length"] * out["petal_width"], 4)
    return out


def deduplicate_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove exact duplicate rows before train/test split or CV to prevent data leakage.
    Returns (deduplicated_df, duplicate_rows_df).
    """
    dup_mask_all = df.duplicated(keep=False)
    dup_rows = df[dup_mask_all].copy()
    dup_rows["original_index"] = dup_rows.index
    clean_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return clean_df, dup_rows


def parse_uploaded_iris(uploaded_bytes: bytes) -> pd.DataFrame:
    """
    Parse an uploaded UCI iris.data or bezdekIris.data CSV file (with or without headers).
    Cleans trailing blank lines via dropna(how='all').
    """
    text = uploaded_bytes.decode("utf-8", errors="ignore")
    df_raw = pd.read_csv(io.StringIO(text), header=None)
    df_raw = df_raw.dropna(how="all").reset_index(drop=True)

    # Check if first row is a header
    first_val = str(df_raw.iloc[0, 0]).strip().lower()
    if any(ch.isalpha() for ch in first_val):
        df_raw = pd.read_csv(io.StringIO(text)).dropna(how="all").reset_index(drop=True)

    if df_raw.shape[1] < 5:
        raise ValueError("File harus memiliki minimal 5 kolom (4 fitur numerik + 1 kolom spesies).")

    df = df_raw.iloc[:, :5].copy()
    df.columns = RAW_FEATURES + ["species"]
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["species"] = df["species"].astype(str).str.strip()
    df = df.dropna(subset=RAW_FEATURES + ["species"]).reset_index(drop=True)
    return df


def get_discrepancy_audit(df_uci: pd.DataFrame, df_bezdek: pd.DataFrame) -> pd.DataFrame:
    """
    Build a side-by-side audit table highlighting indices where UCI iris.data
    differs from corrected bezdekIris.data (indices 34 and 37, plus reference index 9).
    """
    focus_indices = [9, 34, 37]
    rows = []
    for idx in focus_indices:
        uci_row = df_uci.loc[idx]
        bez_row = df_bezdek.loc[idx]
        is_diff = not np.allclose(
            uci_row[RAW_FEATURES].values.astype(float),
            bez_row[RAW_FEATURES].values.astype(float),
        )
        rows.append(
            {
                "Index": idx,
                "Status": "⚠️ Galat Pencatatan" if is_diff else "ℹ️ Referensi Indeks 9",
                "UCI iris.data": f"[{uci_row['sepal_length']}, {uci_row['sepal_width']}, {uci_row['petal_length']}, {uci_row['petal_width']}]",
                "bezdekIris.data": f"[{bez_row['sepal_length']}, {bez_row['sepal_width']}, {bez_row['petal_length']}, {bez_row['petal_width']}]",
                "Spesies": bez_row["species"],
            }
        )
    return pd.DataFrame(rows)


def is_in_overlap_zone(petal_length: float, petal_width: float) -> bool:
    """Check whether a specimen falls inside the Versicolor–Virginica overlap zone."""
    return (
        OVERLAP_BOUNDS["petal_length_min"] <= petal_length <= OVERLAP_BOUNDS["petal_length_max"]
        and OVERLAP_BOUNDS["petal_width_min"] <= petal_width <= OVERLAP_BOUNDS["petal_width_max"]
    )


def get_overlap_specimens(df: pd.DataFrame) -> pd.DataFrame:
    """Return specimens inside the Versicolor–Virginica overlap zone."""
    mask = (
        (df["petal_length"] >= OVERLAP_BOUNDS["petal_length_min"])
        & (df["petal_length"] <= OVERLAP_BOUNDS["petal_length_max"])
        & (df["petal_width"] >= OVERLAP_BOUNDS["petal_width_min"])
        & (df["petal_width"] <= OVERLAP_BOUNDS["petal_width_max"])
    )
    return df[mask].copy()
