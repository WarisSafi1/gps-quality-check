import streamlit as st
import pandas as pd
from geopy.distance import geodesic
import numpy as np

st.set_page_config(page_title="GPS Quality Check", layout="wide")

st.title("📍 GPS Quality Check")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# -----------------------------
# Helper: detect GPS name column
# -----------------------------
def detect_gps_name_column(df):
    possible_cols = [
        "gps_name",
        "location_name",
        "village",
        "Village",
        "settlement",
        "enum_village"
    ]
    for col in possible_cols:
        if col in df.columns:
            return col
    return None


# --------------------------------------
# Detect outliers within same GPS location
# --------------------------------------
def detect_outliers_within_village(df, distance_threshold=100):
    results = []

    gps_name_col = detect_gps_name_column(df)

    # Group by GPS name if exists, otherwise treat all as one group
    group_cols = [gps_name_col] if gps_name_col else []

    for _, group in df.groupby(group_cols) if group_cols else [(None, df)]:

        # Drop invalid coordinates
        group = group.dropna(
            subset=["Geopoint1-Latitude", "Geopoint1-Longitude"]
        )

        group = group[
            np.isfinite(group["Geopoint1-Latitude"]) &
            np.isfinite(group["Geopoint1-Longitude"])
        ]

        if group.empty:
            continue

        center_lat = group["Geopoint1-Latitude"].mean()
        center_lon = group["Geopoint1-Longitude"].mean()

        for _, r in group.iterrows():
            try:
                d = geodesic(
                    (center_lat, center_lon),
                    (r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
                ).meters
            except ValueError:
                continue

            row = r.to_dict()
            row["distance_from_center_m"] = round(d, 2)
            row["gps_outlier"] = "Yes" if d > distance_threshold else "No"

            # 🔹 Add GPS name (original value)
            if gps_name_col:
                row["gps_location_name"] = r[gps_name_col]
            else:
                row["gps_location_name"] = "Unknown"

            results.append(row)

    return pd.DataFrame(results)


# -----------------------------
# Main app logic
# -----------------------------
if uploaded_file:
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(uploaded_file, encoding="latin1")

        if df.empty:
            st.error("Uploaded file is empty.")
            st.stop()

        required_cols = [
            "Geopoint1-Latitude",
            "Geopoint1-Longitude"
        ]

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
            st.stop()

        df_result = detect_outliers_within_village(df)

        if df_result.empty:
            st.warning("No valid GPS points found.")
            st.stop()

        st.success("GPS check completed successfully ✅")

        st.dataframe(
            df_result[
                [
                    "gps_location_name",
                    "Geopoint1-Latitude",
                    "Geopoint1-Longitude",
                    "distance_from_center_m",
                    "gps_outlier"
                ]
            ],
            use_container_width=True
        )

        # Download
        csv = df_result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Result",
            csv,
            "gps_quality_check_result.csv",
            "text/csv"
        )

    except pd.errors.EmptyDataError:
        st.error("The uploaded file has no data.")
    except Exception as e:
        st.error("Unexpected error occurred.")
        st.exception(e)
