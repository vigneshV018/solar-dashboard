"""Data loading, anomaly detection, localization, and benchmark pipeline.

Logic and model parameters strictly mirror pv_anomaly.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, precision_score, recall_score

DEFAULT_GENERATION_PATH = "Plant_1_Generation_Data.csv"
DEFAULT_WEATHER_PATH = "Plant_1_Weather_Sensor_Data.csv"

REQUIRED_GEN_COLS = {"DATE_TIME", "SOURCE_KEY", "DC_POWER"}
REQUIRED_WEA_COLS = {"DATE_TIME", "IRRADIATION", "MODULE_TEMPERATURE"}

IRRADIATION_THRESHOLD = 0.05
PEER_RATIO_THRESHOLD = 0.9
N_ESTIMATORS = 200
CONTAMINATION_MAIN = 0.02
CONTAMINATION_COMPARE = 0.04
RANDOM_STATE = 42


@dataclass
class PipelineResult:
    df: pd.DataFrame
    model: LinearRegression
    inverter_map: dict[str, str]
    label_to_key: dict[str, str]
    per_inverter: pd.DataFrame
    summary: dict[str, Any]
    source_info: dict[str, str]


@dataclass
class ComparisonResult:
    metrics_df: pd.DataFrame
    n_rows: int
    n_eligible: int
    n_simulated_faults: int
    sim_df: pd.DataFrame


def _read_csv_checked(source: str | IO[bytes], label: str) -> pd.DataFrame:
    """Read a CSV file or uploaded buffer with clear error messages."""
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
            f"The {label} file is not a valid UTF-8/text CSV file."
        ) from exc
    except FileNotFoundError as exc:
        raise ValueError(
            f"Default {label} file not found: {source}. "
            "Please upload the CSV in the sidebar or keep the Plant_1 CSV files in the project folder."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not read the {label} CSV file: {exc}") from exc

    if df.empty:
        raise ValueError(f"The {label} CSV file contains no data rows.")
    return df


def _validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        found = ", ".join(map(str, list(df.columns)[:8]))
        raise ValueError(
            f"Invalid {label} CSV: missing required column(s) {', '.join(missing)}. "
            f"Found columns: {found}."
        )


def build_inverter_labels(source_keys: pd.Series) -> tuple[dict[str, str], dict[str, str]]:
    """Map sorted SOURCE_KEY values to INV-01, INV-02, ..."""
    sorted_keys = sorted(source_keys.astype(str).unique())
    width = max(2, len(str(len(sorted_keys))))
    key_to_label = {
        key: f"INV-{idx:0{width}d}" for idx, key in enumerate(sorted_keys, start=1)
    }
    label_to_key = {label: key for key, label in key_to_label.items()}
    return key_to_label, label_to_key


def run_pipeline(
    gen_source: str | IO[bytes] = DEFAULT_GENERATION_PATH,
    wea_source: str | IO[bytes] = DEFAULT_WEATHER_PATH,
    gen_name: str = DEFAULT_GENERATION_PATH,
    wea_name: str = DEFAULT_WEATHER_PATH,
) -> PipelineResult:
    """Run the exact anomaly detection and localization pipeline from pv_anomaly.py."""
    gen = _read_csv_checked(gen_source, "generation")
    wea = _read_csv_checked(wea_source, "weather")

    _validate_columns(gen, REQUIRED_GEN_COLS, "generation")
    _validate_columns(wea, REQUIRED_WEA_COLS, "weather")

    # Parse timestamps exactly as in pv_anomaly.py
    try:
        gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], dayfirst=True)
    except Exception as exc:
        raise ValueError(
            "Could not parse DATE_TIME in the generation CSV (expected day-first format "
            f"such as DD-MM-YYYY HH:MM): {exc}"
        ) from exc

    try:
        wea["DATE_TIME"] = pd.to_datetime(wea["DATE_TIME"])
    except Exception as exc:
        raise ValueError(
            "Could not parse DATE_TIME in the weather CSV (expected standard format "
            f"such as YYYY-MM-DD HH:MM:SS): {exc}"
        ) from exc

    # Ensure numeric columns are valid
    for col in ("DC_POWER",):
        if not pd.api.types.is_numeric_dtype(gen[col]):
            try:
                gen[col] = pd.to_numeric(gen[col], errors="raise")
            except Exception as exc:
                raise ValueError(
                    f"Column '{col}' in the generation CSV must contain numeric values."
                ) from exc

    for col in ("IRRADIATION", "MODULE_TEMPERATURE"):
        if not pd.api.types.is_numeric_dtype(wea[col]):
            try:
                wea[col] = pd.to_numeric(wea[col], errors="raise")
            except Exception as exc:
                raise ValueError(
                    f"Column '{col}' in the weather CSV must contain numeric values."
                ) from exc

    # 1. Merge and keep daytime readings only
    df = gen.merge(
        wea[["DATE_TIME", "IRRADIATION", "MODULE_TEMPERATURE"]],
        on="DATE_TIME",
    )
    if df.empty:
        raise ValueError(
            "No matching timestamps were found when merging the generation and weather CSVs. "
            "Verify that both files cover the same plant and date range."
        )

    df = df[df["IRRADIATION"] > IRRADIATION_THRESHOLD].copy()
    if df.empty:
        raise ValueError(
            f"No daytime readings found (IRRADIATION > {IRRADIATION_THRESHOLD}) after merging."
        )

    if df[["IRRADIATION", "MODULE_TEMPERATURE", "DC_POWER"]].isna().any().any():
        raise ValueError(
            "Merged daytime data contains missing values in DC_POWER, IRRADIATION, "
            "or MODULE_TEMPERATURE."
        )

    # 2. Weather-aware feature: actual minus expected power
    X = df[["IRRADIATION", "MODULE_TEMPERATURE"]]
    model = LinearRegression().fit(X, df["DC_POWER"])
    df["residual"] = df["DC_POWER"] - model.predict(X)

    # 3. Compare each inverter with the others at the same time
    median = df.groupby("DATE_TIME")["DC_POWER"].transform("median")
    df["peer_median"] = median
    df["peer_ratio"] = df["DC_POWER"] / (median + 1)

    # 4. Isolation Forest
    features = df[["residual", "peer_ratio", "IRRADIATION"]]
    forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION_MAIN,
        random_state=RANDOM_STATE,
    )
    df["anomaly"] = forest.fit_predict(features) == -1

    # 5. Localization: underperforming anomalies, counted per inverter
    df["low_output"] = df["anomaly"] & (df["peer_ratio"] < PEER_RATIO_THRESHOLD)
    df["zero_output"] = df["low_output"] & (df["DC_POWER"] == 0)
    df["partial_drop"] = df["low_output"] & (df["DC_POWER"] > 0)

    # Add friendly inverter labels INV-01, INV-02, ... in sorted SOURCE_KEY order
    inverter_map, label_to_key = build_inverter_labels(df["SOURCE_KEY"])
    df["INVERTER_LABEL"] = df["SOURCE_KEY"].astype(str).map(inverter_map)
    df["DATE"] = df["DATE_TIME"].dt.date

    # Aggregate per-inverter counts
    base_inv = pd.DataFrame(
        {
            "SOURCE_KEY": list(inverter_map.keys()),
            "INVERTER_LABEL": list(inverter_map.values()),
        }
    )
    grouped = (
        df.groupby("SOURCE_KEY", as_index=False)
        .agg(
            low_output=("low_output", "sum"),
            zero_output=("zero_output", "sum"),
            partial_drop=("partial_drop", "sum"),
            total_anomalies=("anomaly", "sum"),
            readings=("DC_POWER", "size"),
        )
    )
    per_inverter = (
        base_inv.merge(grouped, on="SOURCE_KEY", how="left")
        .fillna(0)
    )
    for col in ("low_output", "zero_output", "partial_drop", "total_anomalies", "readings"):
        per_inverter[col] = per_inverter[col].astype(int)

    per_inverter = per_inverter.sort_values(
        by=["low_output", "zero_output", "INVERTER_LABEL"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    summary = {
        "n_inverters": int(len(inverter_map)),
        "n_readings": int(len(df)),
        "total_anomalies": int(df["anomaly"].sum()),
        "low_output": int(df["low_output"].sum()),
        "zero_output": int(df["zero_output"].sum()),
        "partial_drop": int(df["partial_drop"].sum()),
    }

    return PipelineResult(
        df=df,
        model=model,
        inverter_map=inverter_map,
        label_to_key=label_to_key,
        per_inverter=per_inverter,
        summary=summary,
        source_info={"generation": gen_name, "weather": wea_name},
    )


def run_method_comparison(
    df: pd.DataFrame,
    model: LinearRegression,
) -> ComparisonResult:
    """Compare Basic vs Proposed IsolationForest using simulated artificial faults."""
    sim = df.copy()
    sim["DC_POWER"] = sim["DC_POWER"].astype(float)

    rng = np.random.default_rng(RANDOM_STATE)
    eligible = sim.index[sim["peer_ratio"] > PEER_RATIO_THRESHOLD].to_numpy()
    n_faults = int(0.02 * len(sim))

    if n_faults == 0 or len(eligible) < n_faults:
        raise ValueError(
            "Not enough healthy rows (peer_ratio > 0.9) to inject simulated faults."
        )

    chosen = rng.choice(eligible, size=n_faults, replace=False)
    sim["truth"] = False
    sim.loc[chosen, "truth"] = True

    multipliers = rng.uniform(0.3, 0.7, size=n_faults)
    sim.loc[chosen, "DC_POWER"] = sim.loc[chosen, "DC_POWER"].to_numpy() * multipliers

    # Recompute residual with the already fitted linear regression
    sim["residual"] = sim["DC_POWER"] - model.predict(
        sim[["IRRADIATION", "MODULE_TEMPERATURE"]]
    )

    # Recompute peer_ratio = DC_POWER / (median per DATE_TIME + 1)
    median = sim.groupby("DATE_TIME")["DC_POWER"].transform("median")
    sim["peer_ratio"] = sim["DC_POWER"] / (median + 1)

    y_true = sim["truth"].to_numpy()

    basic_model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION_COMPARE,
        random_state=RANDOM_STATE,
    )
    basic_pred = basic_model.fit_predict(sim[["DC_POWER", "IRRADIATION"]]) == -1

    proposed_model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION_COMPARE,
        random_state=RANDOM_STATE,
    )
    proposed_pred = (
        proposed_model.fit_predict(sim[["residual", "peer_ratio", "IRRADIATION"]]) == -1
    )

    rows = []
    for name, features_desc, pred in [
        ("Basic", "DC_POWER, IRRADIATION", basic_pred),
        ("Proposed", "residual, peer_ratio, IRRADIATION", proposed_pred),
    ]:
        tp = int(np.sum(pred & y_true))
        fp = int(np.sum(pred & ~y_true))
        fn = int(np.sum(~pred & y_true))
        rows.append(
            {
                "Method": name,
                "Features": features_desc,
                "Precision": float(precision_score(y_true, pred, zero_division=0)),
                "Recall": float(recall_score(y_true, pred, zero_division=0)),
                "F1 Score": float(f1_score(y_true, pred, zero_division=0)),
                "TP": tp,
                "FP": fp,
                "FN": fn,
            }
        )

    sim["basic_pred"] = basic_pred
    sim["proposed_pred"] = proposed_pred

    return ComparisonResult(
        metrics_df=pd.DataFrame(rows),
        n_rows=int(len(sim)),
        n_eligible=int(len(eligible)),
        n_simulated_faults=n_faults,
        sim_df=sim,
    )
