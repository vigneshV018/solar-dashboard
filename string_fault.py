"""String-level fault detection pipeline mirroring string_model.py exactly.

Uses train.csv and test.csv by default (relative paths), or uploaded CSVs.
The `anomaly_class` column is NEVER used for training:
- If present in the training file, only rows with anomaly_class == 0 are used.
- If present in the test file, it is used solely for evaluation metrics.
- If absent in the test file, evaluation metrics are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, precision_score, recall_score

DEFAULT_TRAIN_PATH = "train.csv"
DEFAULT_TEST_PATH = "test.csv"

STRINGS = ["S1", "S2", "S3", "S4"]
CHANNELS = "AV"
WEATHER_COLS = ["SolRad", "T_o"]
NUMERIC_FEATURE_COLS = [f"{s}_{c}" for s in STRINGS for c in CHANNELS] + WEATHER_COLS
REQUIRED_COLS = {"timestamp", *NUMERIC_FEATURE_COLS}

N_ESTIMATORS = 200
RANDOM_STATE = 42
THRESHOLD_QUANTILE = 0.01


@dataclass
class StringFaultResult:
    test_df: pd.DataFrame
    class_df: pd.DataFrame | None
    has_labels: bool
    summary: dict[str, Any]
    threshold: float
    date_stats: pd.DataFrame
    source_info: dict[str, str]


def _read_csv_checked(source: str | IO[bytes], label: str) -> pd.DataFrame:
    """Read a CSV path or file-like buffer with clear error messages."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The {label} CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"The {label} file could not be parsed as a valid CSV ({exc})."
        ) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"The {label} file is not a valid UTF-8 text CSV file."
        ) from exc
    except FileNotFoundError as exc:
        raise ValueError(
            f"Default {label} file not found: {source}. "
            "Upload a CSV above or keep train.csv and test.csv in the project folder."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not read the {label} CSV file: {exc}") from exc

    if df.empty:
        raise ValueError(f"The {label} CSV file contains no data rows.")
    return df


def _validate_and_prepare(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Validate required columns, timestamp, and numeric values."""
    missing = sorted(REQUIRED_COLS - set(df.columns))
    if missing:
        found = ", ".join(map(str, list(df.columns)[:10]))
        raise ValueError(
            f"Invalid {label} CSV: missing required column(s): {', '.join(missing)}. "
            f"Found columns: {found}."
        )

    out = df.copy()

    # Validate timestamps
    try:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="raise")
    except Exception as exc:
        raise ValueError(
            f"Invalid {label} CSV: could not parse 'timestamp' column ({exc})."
        ) from exc

    if out["timestamp"].isna().any():
        raise ValueError(
            f"Invalid {label} CSV: 'timestamp' column contains empty or invalid dates."
        )

    # Validate all required numeric feature columns
    for col in NUMERIC_FEATURE_COLS:
        if not pd.api.types.is_numeric_dtype(out[col]):
            try:
                out[col] = pd.to_numeric(out[col], errors="raise")
            except Exception as exc:
                raise ValueError(
                    f"Invalid {label} CSV: column '{col}' must contain numeric values only."
                ) from exc
        if out[col].isna().any():
            raise ValueError(
                f"Invalid {label} CSV: column '{col}' contains missing or non-numeric values."
            )
        out[col] = out[col].astype(float)

    # If anomaly_class is present, validate it is numeric and complete
    if "anomaly_class" in out.columns:
        if not pd.api.types.is_numeric_dtype(out["anomaly_class"]):
            try:
                out["anomaly_class"] = pd.to_numeric(out["anomaly_class"], errors="raise")
            except Exception as exc:
                raise ValueError(
                    f"Invalid {label} CSV: column 'anomaly_class' must contain numeric values."
                ) from exc
        if out["anomaly_class"].isna().any():
            raise ValueError(
                f"Invalid {label} CSV: column 'anomaly_class' contains missing values."
            )

    return out


def _build_features(
    df: pd.DataFrame,
    models: dict[str, LinearRegression],
) -> list[pd.DataFrame]:
    """One DataFrame per string: peer difference and weather-model residual for A and V."""
    out: list[pd.DataFrame] = []
    for s in STRINGS:
        f: dict[str, Any] = {}
        for c in CHANNELS:
            allc = df[[f"{x}_{c}" for x in STRINGS]]
            f[f"peer_{c}"] = df[f"{s}_{c}"] - allc.median(axis=1)
            f[f"res_{c}"] = df[f"{s}_{c}"] - models[c].predict(df[WEATHER_COLS])
        out.append(pd.DataFrame(f))
    return out


def run_string_fault_detection(
    train_source: str | IO[bytes] = DEFAULT_TRAIN_PATH,
    test_source: str | IO[bytes] = DEFAULT_TEST_PATH,
    train_name: str = DEFAULT_TRAIN_PATH,
    test_name: str = DEFAULT_TEST_PATH,
    train_path: str | None = None,
    test_path: str | None = None,
) -> StringFaultResult:
    """Train on normal data (never using anomaly_class) and score test data."""
    if train_path is not None:
        train_source = train_path
        train_name = train_path
    if test_path is not None:
        test_source = test_path
        test_name = test_path

    tr_raw = _read_csv_checked(train_source, "Normal (training) data")
    te_raw = _read_csv_checked(test_source, "Test data")

    tr = _validate_and_prepare(tr_raw, "Normal (training) data")
    te = _validate_and_prepare(te_raw, "Test data")

    n_train_raw = int(len(tr))
    n_train_excluded = 0
    if "anomaly_class" in tr.columns:
        normal_mask = tr["anomaly_class"] == 0
        n_train_excluded = int((~normal_mask).sum())
        tr = tr[normal_mask].reset_index(drop=True)
        if tr.empty:
            raise ValueError(
                "Invalid Normal (training) data CSV: no rows have anomaly_class == 0."
            )

    if len(tr) < 2:
        raise ValueError(
            "Invalid Normal (training) data CSV: at least 2 normal rows are required to fit the model."
        )

    # Fit weather linear regressions on normal training rows (mean across S1..S4)
    models = {
        c: LinearRegression().fit(
            tr[WEATHER_COLS],
            tr[[f"{s}_{c}" for s in STRINGS]].mean(axis=1),
        )
        for c in CHANNELS
    }

    # Build features exactly as in string_model.py
    Ftr = pd.concat(_build_features(tr, models))
    Fte = _build_features(te, models)

    # Train IsolationForest strictly without anomaly_class
    forest = IsolationForest(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE).fit(Ftr)
    threshold = float(np.quantile(forest.score_samples(Ftr), THRESHOLD_QUANTILE))

    # Score each string on test data
    scores = np.column_stack([forest.score_samples(f) for f in Fte])
    min_scores = scores.min(axis=1)
    pred = min_scores < threshold
    lowest_idx = scores.argmin(axis=1)
    suspected_strings = np.array([STRINGS[i] for i in lowest_idx])

    has_labels = "anomaly_class" in te.columns

    # Attach predictions & string scores to test view DataFrame
    view_cols = ["timestamp", "S1_A", "S2_A", "S3_A", "S4_A"]
    if has_labels:
        view_cols.append("anomaly_class")
    test_view = te[view_cols].copy()
    test_view["date"] = test_view["timestamp"].dt.date
    test_view["flagged"] = pred
    test_view["min_score"] = min_scores
    test_view["suspected_string"] = np.where(pred, suspected_strings, "")
    for idx, s in enumerate(STRINGS):
        test_view[f"{s}_score"] = scores[:, idx]

    if has_labels:
        y_true = (te["anomaly_class"] != 0).to_numpy()
        precision: float | None = float(precision_score(y_true, pred, zero_division=0))
        recall: float | None = float(recall_score(y_true, pred, zero_division=0))
        f1: float | None = float(f1_score(y_true, pred, zero_division=0))
        false_alarm_rate: float | None = (
            float(pred[~y_true].mean()) if (~y_true).any() else 0.0
        )
        n_faults: int | None = int(y_true.sum())

        if n_faults > 0:
            eval_df = pd.DataFrame(
                {
                    "anomaly_class": te["anomaly_class"][y_true].to_numpy(),
                    "hit": pred[y_true],
                }
            )
            class_df: pd.DataFrame | None = (
                eval_df.groupby("anomaly_class", as_index=False)
                .agg(
                    count=("hit", "size"),
                    detected=("hit", "sum"),
                    detection_rate=("hit", "mean"),
                )
                .sort_values("anomaly_class")
                .reset_index(drop=True)
            )
            class_df["anomaly_class"] = class_df["anomaly_class"].astype(int)
            class_df["count"] = class_df["count"].astype(int)
            class_df["detected"] = class_df["detected"].astype(int)
            class_df["detection_pct"] = class_df["detection_rate"] * 100.0
        else:
            class_df = pd.DataFrame(
                columns=["anomaly_class", "count", "detected", "detection_rate", "detection_pct"]
            )

        date_stats = (
            test_view.groupby("date", as_index=False)
            .agg(
                readings=("flagged", "size"),
                flagged_count=("flagged", "sum"),
                labeled_faults=("anomaly_class", lambda col: int((col != 0).sum())),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )
    else:
        precision = None
        recall = None
        f1 = None
        false_alarm_rate = None
        n_faults = None
        class_df = None

        date_stats = (
            test_view.groupby("date", as_index=False)
            .agg(
                readings=("flagged", "size"),
                flagged_count=("flagged", "sum"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )

    date_stats["flagged_count"] = date_stats["flagged_count"].astype(int)

    summary = {
        "n_train_raw": n_train_raw,
        "n_train_excluded": n_train_excluded,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_faults": n_faults,
        "n_flagged": int(pred.sum()),
        "false_alarm_rate": false_alarm_rate,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold,
        "has_labels": has_labels,
    }

    return StringFaultResult(
        test_df=test_view,
        class_df=class_df,
        has_labels=has_labels,
        summary=summary,
        threshold=threshold,
        date_stats=date_stats,
        source_info={"train": train_name, "test": test_name},
    )
