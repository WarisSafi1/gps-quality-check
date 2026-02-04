import streamlit as st
import pandas as pd
import numpy as np
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from pandas.errors import EmptyDataError

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# =====================================================================
# SIDEBAR
# =====================================================================
st.sidebar.header("Parameters")
reverse_lookup = st.sidebar.checkbox("Fetch GPS location names (slow)", value=True)

# =====================================================================
# TITLE
# =====================================================================
st.title("GPS Quality Check & GPS Location Name")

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

def fetch_location_names(df):
    """Use Nominatim to reverse geocode GPS coordinates"""
    geolocator = Nominatim(user_agent="streamlit_gps_app")
    geocode = RateLimiter(geolocator.reverse, min_delay_seconds=1)  # avoid rate limits

    gps_names = []
    for idx, row in df.iterrows():
        lat = row["Geopoint1-Latitude"]
        lon = row["Geopoint1-Longitude"]

        if not is_valid_coord(lat, lon):
            gps_names.append("INVALID")
            continue

        try:
            location = geocode((lat, lon), language="en")
            if location is None:
                gps_names.append("UNKNOWN")
            else:
                gps_names.append(location.address)
        except:
            gps_names.append("ERROR")

    return gps_names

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

    if reverse_lookup:
        with st.spinner("Fetching GPS location names… this can take time for many rows"):
            df["GPS_Location_Name"] = fetch_location_names(df)
    else:
        df["GPS_Location_Name"] = "Not fetched"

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
