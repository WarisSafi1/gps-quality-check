import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic

st.set_page_config(page_title="GPS Quality Check", layout="wide")
st.title("📍 GPS Quality Check – Outlier Detection")

# =========================
# CONFIG – CHANGE IF NEEDED
# =========================
LAT_COL = "Geopoint1-Latitude"
LON_COL = "Geopoint1-Longitude"
VILLAGE_COL = "Village"          # <-- GPS location name
ENUMERATOR_COL = "Enumerator"    # optional
DISTANCE_THRESHOLD = 100  # meters

# =========================
# FILE UPLOAD
# =========================
uploaded_file = st.file_uploader("Upload GPS CSV file", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(uploaded_file, encoding="latin1")
    except pd.errors.EmptyDataError:
        st.error("❌ The uploaded file is empty.")
        st.stop()

    st.success(f"✅ File loaded successfully ({len(df)} rows)")

    # =========================
    # BASIC VALIDATION
    # =========================
    required_cols = [LAT_COL, LON_COL, VILLAGE_COL]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        st.error(f"❌ Missing required columns: {missing}")
        st.stop()

    # Convert GPS to numeric & drop invalid rows
    df[LAT_COL] = pd.to_numeric(df[LAT_COL], errors="coerce")
    df[LON_COL] = pd.to_numeric(df[LON_COL], errors="coerce")

    df = df.dropna(subset=[LAT_COL, LON_COL])

    df = df[
        (df[LAT_COL].between(-90, 90)) &
        (df[LON_COL].between(-180, 180))
    ]

    # =========================
    # OUTLIER FUNCTION
    # =========================
    def detect_outliers_within_village(data):
        results = []

        for village, g in data.groupby(VILLAGE_COL):
            if len(g) < 2:
                continue

            center_lat = g[LAT_COL].mean()
            center_lon = g[LON_COL].mean()

            for _, r in g.iterrows():
                try:
                    dist = geodesic(
                        (center_lat, center_lon),
                        (r[LAT_COL], r[LON_COL])
                    ).meters
                except ValueError:
                    continue

                results.append({
                    "Village": village,
                    "Latitude": r[LAT_COL],
                    "Longitude": r[LON_COL],
                    "Distance_from_center_m": round(dist, 2),
                    "Outlier": "Yes" if dist > DISTANCE_THRESHOLD else "No",
                    "Enumerator": r.get(ENUMERATOR_COL, "N/A")
                })

        return pd.DataFrame(results)

    # =========================
    # RUN CHECK
    # =========================
    result_df = detect_outliers_within_village(df)

    if result_df.empty:
        st.warning("⚠️ No valid GPS points found for analysis.")
        st.stop()

    # =========================
    # FILTER OUTLIERS
    # =========================
    outliers = result_df[result_df["Outlier"] == "Yes"]

    st.subheader("🚨 GPS Outliers Detected")
    st.write(f"Outliers (>{DISTANCE_THRESHOLD} meters from village center)")

    st.dataframe(
        outliers.sort_values(
            ["Village", "Distance_from_center_m"],
            ascending=[True, False]
        ),
        use_container_width=True
    )

    # =========================
    # DOWNLOAD
    # =========================
    csv = outliers.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Outlier Report",
        csv,
        "gps_outliers.csv",
        "text/csv"
    )
