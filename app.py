import streamlit as st
import pandas as pd
import numpy as np
from pandas.errors import EmptyDataError
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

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

# Initialize geocoder
geolocator = Nominatim(user_agent="gps_quality_app")
geocode = RateLimiter(geolocator.reverse, min_delay_seconds=1)

# Cache reverse geocoding to avoid repeated requests
@st.cache_data
def reverse_geocode(lat, lon):
    try:
        location = geocode((lat, lon), language="en")
        if location:
            return location.address
        else:
            return "UNKNOWN"
    except:
        return "UNKNOWN"

def get_gps_location_name(df):
    """Return human-readable place names for each GPS point"""
    names = []
    for idx, row in df.iterrows():
        lat = row["Geopoint1-Latitude"]
        lon = row["Geopoint1-Longitude"]
        if is_valid_coord(lat, lon):
            names.append(reverse_geocode(lat, lon))
        else:
            names.append("INVALID")
    return names

def check_gps_quality(df, gps_names):
    """Add GPS_Location_Name and simple accuracy check"""
    df["GPS_Location_Name"] = gps_names
    df["GPS_Issue_Reasons"] = df.apply(
        lambda r: "INVALID" if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]) else "NONE",
        axis=1
    )
    df["GPS_Accurate"] = df["GPS_Issue_Reasons"] == "NONE"
    return df

def compare_text_with_gps(df, compare_column="Province"):
    """Compare selected text column with GPS_Location_Name"""
    match_list = []
    for idx, row in df.iterrows():
        gps_name = row["GPS_Location_Name"].lower() if pd.notna(row["GPS_Location_Name"]) else ""
        text_value = str(row[compare_column]).lower() if pd.notna(row[compare_column]) else ""
        # TRUE if the GPS place name contains the text value
        match_list.append(text_value in gps_name)
    df["GPS_Text_Match"] = match_list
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

    with st.spinner("Processing GPS data… This may take a few seconds per row…"):
        # Step 1: Get GPS names from coordinates
        gps_names = get_gps_location_name(df)
        df = check_gps_quality(df, gps_names)

        # Step 2: Compare selected text column with GPS name
        df = compare_text_with_gps(df, compare_level)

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
