# Isolation Forest Based Anomaly Detection and Fault Localization for Solar PV System

A Streamlit web dashboard for detecting abnormal solar PV inverter readings and localizing suspected low-output inverters using weather-aware regression residuals, peer comparison, and Isolation Forest.

## Key Results (Default Plant 1 Dataset)

- **Total anomalies:** 666
- **Low-output anomalies (`peer_ratio < 0.9`):** 407 (63 zero output, 344 partial drop)
- **Simulated fault comparison:** Recall ~0.35 (Basic) vs ~0.99 (Proposed)

*(All detected issues are treated as **suspected** problems for inspection, not confirmed faults.)*

## Pages

1. **Overview** — Four KPI cards (inverters, readings analysed, total anomalies, low-output split) and a horizontal bar chart of suspected low-output anomalies per inverter (`INV-01`, `INV-02`, ... in sorted `SOURCE_KEY` order, top two highlighted in red, original key on hover).
2. **Inverter Explorer** — Inverter and date selectors, Plotly comparison of DC power vs the median of all inverters with suspected low-output readings marked in red, plus a table and CSV download button.
3. **Method Comparison** — Simulated artificial fault benchmark comparing Basic (`DC_POWER`, `IRRADIATION`) and Proposed (`residual`, `peer_ratio`, `IRRADIATION`) Isolation Forest models across Precision, Recall, and F1 score.
4. **About** — Problem statement, pipeline flow diagram, limitations, base paper, and dataset credit.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` is not on your `PATH` on Windows, run:

```bash
python -m streamlit run app.py
```

By default the app loads `Plant_1_Generation_Data.csv` and `Plant_1_Weather_Sensor_Data.csv` from this folder. You can also upload custom generation and weather CSV files from the sidebar.

## Project Files

- `app.py` — Streamlit UI and pages
- `pipeline.py` — Data validation, feature engineering, Isolation Forest, localization, and benchmark logic
- `pv_anomaly.py` — Original reference script
- `.streamlit/config.toml` — Dashboard theme configuration
- `requirements.txt` — Python dependencies
- `Plant_1_Generation_Data.csv` — Default generation data
- `Plant_1_Weather_Sensor_Data.csv` — Default weather sensor data

## Deployment (Streamlit Community Cloud)

Push all project files listed above (including `.streamlit/config.toml` and both `Plant_1_*.csv` files) to a GitHub repository, connect the repository on [share.streamlit.io](https://share.streamlit.io), and set the main file path to `app.py`.

## References

- **Base Paper:** Kabir, Shufian and Zishan, *ICREST 2023*
- **Data Source:** "Solar Power Generation Data" by Ani Kannal, Kaggle
