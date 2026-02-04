import streamlit as st
import pandas as pd
import numpy as np
from pandas.errors import EmptyDataError

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# =====================================================================
# SIDEBAR
# =====================================================================
st.sidebar.header("Parameters")

compare_level = st.sidebar.selectbox(
    "Select GPS comparison level",
    ["Province", "District", "Village"]
)

near_distance_threshold = st.sidebar.number_input(
    "Near distance threshold (m)", value=15, step=1
)

# =====================================================================
# TITLE
# =====================================================================
st.title("GPS Quality Check & Text–GPS Consistency")

# =====================================================================
# FILE UPLOAD
# =====================================================================
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# =====================================================================
# HELPER FUNCTIONS
# =====================================================================
def is_valid_coord(lat, lon):
    return (
        pd.notna(lat) and pd.notna(lon) and
        np.isfinite(lat) and np.isfinite(lon) and
        (-90 <= lat <= 90) and (-180 <= lon <= 180)
    )

def get_gps_location_name(df):
    """Return GPS coordinates as name"""
    names = []
    for idx, row in df.iterrows():
        lat = row["Geopoint1-Latitude"]
        lon = row["Geopoint1-Longitude"]
        if is_valid_coord(lat, lon):
            names.append(f"{lat:.6f}, {lon:.6f}")  # precise to 6 decimals
        else:
            names.append("INVALID")
    return names

def check_gps_quality(df, gps_names):
    issues = []
    for idx, r in df.iterrows():
        issue = []
        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            issue.append("INVALID")
        issues.append(",".join(issue) if issue else "NONE")
    df["GPS_Issue_Reasons"] = issues
    df["GPS_Accurate"] = df["GPS_Issue_Reasons"] == "NONE"
    df["GPS_Location_Name"] = gps_names
    return df

# =====================================================================
# MAIN
# =====================================================================
if uploaded_file is not None:

    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin1")
    except EmptyDataError:
        st.error("CSV has no readable data.")
        st.stop()

    # Force numeric GPS
    df["Geopoint1-Latitude"] = pd.to_numeric(df["Geopoint1-Latitude"], errors="coerce")
    df["Geopoint1-Longitude"] = pd.to_numeric(df["Geopoint1-Longitude"], errors="coerce")

    with st.spinner("Processing GPS data…"):
        gps_names = get_gps_location_name(df)
        df = check_gps_quality(df, gps_names)

    st.success("Processing complete")
    st.dataframe(df.head(20))

    st.download_button(
        "Download Processed CSV",
        df.to_csv(index=False).encode("utf-8"),
        "gps_checked.csv",
        "text/csv"
    )

else:
    st.info("Upload a CSV to start")
