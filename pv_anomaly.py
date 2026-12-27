import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

# 1. Load data (keep both CSV files in the same folder as this script)
gen = pd.read_csv("Plant_1_Generation_Data.csv")
wea = pd.read_csv("Plant_1_Weather_Sensor_Data.csv")
gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], dayfirst=True)
wea["DATE_TIME"] = pd.to_datetime(wea["DATE_TIME"])

df = gen.merge(
    wea[["DATE_TIME", "IRRADIATION", "MODULE_TEMPERATURE"]], on="DATE_TIME"
)
df = df[df["IRRADIATION"] > 0.05].copy()  # daytime only

# 2. Weather-aware feature: actual minus expected power
X = df[["IRRADIATION", "MODULE_TEMPERATURE"]]
model = LinearRegression().fit(X, df["DC_POWER"])
df["residual"] = df["DC_POWER"] - model.predict(X)

# 3. Compare each inverter with the others at the same time
median = df.groupby("DATE_TIME")["DC_POWER"].transform("median")
df["peer_ratio"] = df["DC_POWER"] / (median + 1)

# 4. Isolation Forest
features = df[["residual", "peer_ratio", "IRRADIATION"]]
forest = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
df["anomaly"] = forest.fit_predict(features) == -1

# 5. Localization: underperforming anomalies, counted per inverter
faults = df[df["anomaly"] & (df["peer_ratio"] < 0.9)]
print("Total anomalies:", df["anomaly"].sum())
print("\nLow-output anomalies per inverter:")
print(faults["SOURCE_KEY"].value_counts())

df.to_csv("results.csv", index=False)
