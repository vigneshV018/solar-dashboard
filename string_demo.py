"""String-level SMU current anomaly detection demo (simulated & uploaded CSVs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

REQUIRED_STRING_COLS = {"DATE_TIME", "INVERTER_ID", "STRING_ID", "CURRENT"}
MIN_STRINGS = 3
NEAR_ZERO_MEDIAN_THRESHOLD = 0.1
RATIO_THRESHOLD = 0.9
N_ESTIMATORS = 200
CONTAMINATION = 0.04
RANDOM_STATE = 42


@dataclass
class StringDemoResult:
    df: pd.DataFrame
    active_df: pd.DataFrame
    suspected_df: pd.DataFrame
    per_string: pd.DataFrame
    summary: dict[str, Any]
    source_name: str


def generate_sample_string_data() -> pd.DataFrame:
    """Generate one day of simulated 15-min SMU current data for INV-01 (5 strings).

    String S3 is reduced by 30-50% between 10:00 and 14:00 (simulated drop).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    timestamps = pd.date_range("2020-05-15 00:00", "2020-05-15 23:45", freq="15min")
    strings = ["S1", "S2", "S3", "S4", "S5"]

    rows: list[dict[str, Any]] = []
    for ts in timestamps:
        hour = ts.hour + ts.minute / 60.0
        # Smooth daytime bell curve peaking near 9.0 A around solar noon
        if 6.0 <= hour <= 18.0:
            base_current = 9.0 * float(np.sin(np.pi * (hour - 6.0) / 12.0))
        else:
            base_current = 0.0

        in_drop_window = 10.0 <= hour <= 14.0

        for s_id in strings:
            if base_current > 0.0:
                current = base_current * float(rng.normal(1.0, 0.015))
                if s_id == "S3" and in_drop_window:
                    current *= float(rng.uniform(0.50, 0.70))
                current = max(current, 0.0)
            else:
                current = 0.0

            rows.append(
                {
                    "DATE_TIME": ts.strftime("%Y-%m-%d %H:%M"),
                    "INVERTER_ID": "INV-01",
                    "STRING_ID": s_id,
                    "CURRENT": round(current, 3),
                }
            )

    return pd.DataFrame(rows)


def sample_string_csv_bytes() -> bytes:
    """Return the simulated sample SMU CSV encoded as UTF-8 bytes."""
    return generate_sample_string_data().to_csv(index=False).encode("utf-8")


def _read_string_csv(source: str | IO[bytes]) -> pd.DataFrame:
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"The uploaded file could not be parsed as a valid CSV ({exc})."
        ) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            "The uploaded file is not a valid UTF-8 text CSV file."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded CSV file contains no data rows.")
    return df


def analyze_string_data(
    source: str | IO[bytes] | pd.DataFrame,
    source_name: str = "Uploaded CSV",
) -> StringDemoResult:
    """Detect suspected low-current strings using per-timestamp median ratio + Isolation Forest."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = _read_string_csv(source)

    if df.empty:
        raise ValueError("The uploaded CSV file contains no data rows.")

    missing = sorted(REQUIRED_STRING_COLS - set(df.columns))
    if missing:
        found = ", ".join(map(str, list(df.columns)[:8]))
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected: DATE_TIME, INVERTER_ID, STRING_ID, CURRENT. "
            f"Found: {found}."
        )

    df = df[["DATE_TIME", "INVERTER_ID", "STRING_ID", "CURRENT"]].copy()

    # Check ID columns aren't blank
    if df["INVERTER_ID"].isna().any() or df["STRING_ID"].isna().any():
        raise ValueError("Columns INVERTER_ID and STRING_ID must not contain empty values.")

    df["INVERTER_ID"] = df["INVERTER_ID"].astype(str).str.strip()
    df["STRING_ID"] = df["STRING_ID"].astype(str).str.strip()
    if (df["INVERTER_ID"] == "").any() or (df["STRING_ID"] == "").any():
        raise ValueError("Columns INVERTER_ID and STRING_ID must not contain blank values.")

    # Parse DATE_TIME strictly
    try:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], errors="raise")
    except Exception as exc:
        raise ValueError(
            "Could not parse DATE_TIME values. Use a valid format such as "
            f"'2020-05-15 10:15' ({exc})."
        ) from exc

    if df["DATE_TIME"].isna().any():
        raise ValueError("Column DATE_TIME contains empty or invalid dates.")

    # Validate CURRENT is numeric
    if not pd.api.types.is_numeric_dtype(df["CURRENT"]):
        try:
            df["CURRENT"] = pd.to_numeric(df["CURRENT"], errors="raise")
        except Exception as exc:
            raise ValueError(
                "Column CURRENT must contain numeric current readings (e.g. 7.45)."
            ) from exc

    if df["CURRENT"].isna().any():
        raise ValueError("Column CURRENT contains missing or non-numeric values.")
    df["CURRENT"] = df["CURRENT"].astype(float)

    # Require at least 3 strings per inverter
    strings_per_inv = df.groupby("INVERTER_ID")["STRING_ID"].nunique()
    too_few = strings_per_inv[strings_per_inv < MIN_STRINGS]
    if not too_few.empty:
        inv_list = ", ".join(f"{inv} ({cnt})" for inv, cnt in too_few.items())
        raise ValueError(
            f"At least {MIN_STRINGS} strings per inverter are required for peer comparison. "
            f"Found fewer than {MIN_STRINGS} strings for: {inv_list}."
        )

    # Compute median across strings for each inverter and timestamp
    df["string_median"] = df.groupby(["INVERTER_ID", "DATE_TIME"])["CURRENT"].transform("median")

    # Skip near-zero medians (nighttime / very low sun)
    active_mask = df["string_median"] > NEAR_ZERO_MEDIAN_THRESHOLD
    active_df = df[active_mask].copy()
    n_skipped = int((~active_mask).sum())

    if active_df.empty:
        raise ValueError(
            f"No active readings remain after skipping near-zero medians (<= {NEAR_ZERO_MEDIAN_THRESHOLD} A). "
            "Check that the file includes daytime current readings."
        )

    active_df["ratio"] = active_df["CURRENT"] / active_df["string_median"]

    forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )
    active_df["flagged"] = forest.fit_predict(active_df[["ratio"]]) == -1
    active_df["suspected"] = active_df["flagged"] & (active_df["ratio"] < RATIO_THRESHOLD)

    suspected_df = active_df[active_df["suspected"]].sort_values(
        ["INVERTER_ID", "DATE_TIME", "STRING_ID"]
    ).copy()

    # Per-string summary table across all strings
    all_strings = (
        df[["INVERTER_ID", "STRING_ID"]]
        .drop_duplicates()
        .sort_values(["INVERTER_ID", "STRING_ID"])
        .reset_index(drop=True)
    )
    grouped = (
        active_df.groupby(["INVERTER_ID", "STRING_ID"], as_index=False)
        .agg(
            active_readings=("CURRENT", "size"),
            suspected_count=("suspected", "sum"),
            min_ratio=("ratio", "min"),
            avg_ratio=("ratio", "mean"),
        )
    )
    per_string = all_strings.merge(grouped, on=["INVERTER_ID", "STRING_ID"], how="left")
    per_string["active_readings"] = per_string["active_readings"].fillna(0).astype(int)
    per_string["suspected_count"] = per_string["suspected_count"].fillna(0).astype(int)
    per_string = per_string.sort_values(
        ["suspected_count", "avg_ratio", "STRING_ID"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    top_row = per_string.iloc[0]
    if int(top_row["suspected_count"]) > 0:
        top_string = f"{top_row['STRING_ID']}"
        top_string_count = int(top_row["suspected_count"])
    else:
        top_string = "None"
        top_string_count = 0

    summary = {
        "n_inverters": int(df["INVERTER_ID"].nunique()),
        "n_strings": int(len(all_strings)),
        "n_readings_raw": int(len(df)),
        "n_readings_active": int(len(active_df)),
        "n_skipped_near_zero": n_skipped,
        "n_suspected": int(len(suspected_df)),
        "top_string": top_string,
        "top_string_count": top_string_count,
    }

    return StringDemoResult(
        df=df,
        active_df=active_df,
        suspected_df=suspected_df,
        per_string=per_string,
        summary=summary,
        source_name=source_name,
    )
