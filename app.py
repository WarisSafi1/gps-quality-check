import streamlit as st
import pandas as pd
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
import time
import chardet

# ---------------------------------------------------------
# Safe CSV loader to avoid UnicodeDecodeError
# ---------------------------------------------------------
def load_csv_safely(uploaded_file):
    raw = uploaded_file.read()
    enc = chardet.detect(raw)["encoding"]
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, encoding=enc)

# ---------------------------------------------------------
# Reverse geocoder setup
# ---------------------------------------------------------
geolocator = Nominatim(user_agent="gps_checker_app")
reverse_geocode = RateLimiter(geolocator.reverse, min_delay_seconds=1)

def get_gps_admin(lat, lon):
    try:
        location = reverse_geocode((lat, lon), language="en")
        if location is None:
            return None, None, None
        address = location.raw["address"]
        province = address.get("state", "")
        district = address.get("county", "")
        village = address.get("village", "") or address.get("town", "") or address.get("hamlet", "")
        return province, district, village
    except:
        return None, None, None

# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------
st.set_page_config(page_title="GPS Quality Checker", layout="wide")
st.title("📍 GPS Quality Check Tool")

st.write("""
Upload your SurveyCTO / Kobo dataset and compare:
- **Province** text vs GPS province  
- **District** text vs GPS district  
- **Village** text vs GPS village  
""")

uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file:

    # -------------------------------
    # Read file safely
    # -------------------------------
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        df = load_csv_safely(uploaded_file)

    elif file_name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)

    else:
        st.error("Invalid file type.")
        st.stop()

    st.success("File loaded successfully!")

    # -------------------------------
    # Check columns
    # -------------------------------
    required_cols = [
        "Province",
        "District",
        "Village",
        "Geopoint1-Latitude",
        "Geopoint1-Longitude"
    ]

    for col in required_cols:
        if col not in df.columns:
            st.error(f"Missing required column: **{col}**")
            st.stop()

    compare_level = st.selectbox(
        "Which level do you want to compare?",
        ["Province", "District", "Village", "All"]
    )

    if st.button("Start Checking"):

        st.info("Processing GPS... Please wait ⏳")

        gps_province = []
        gps_district = []
        gps_village = []

        # Process each row
        for i, row in df.iterrows():
            lat = row["Geopoint1-Latitude"]
            lon = row["Geopoint1-Longitude"]

            if pd.isna(lat) or pd.isna(lon):
                gps_province.append(None)
                gps_district.append(None)
                gps_village.append(None)
                continue

            p, d, v = get_gps_admin(lat, lon)
            gps_province.append(p)
            gps_district.append(d)
            gps_village.append(v)

        df["GPS_Province"] = gps_province
        df["GPS_District"] = gps_district
        df["GPS_Village"] = gps_village

        # comparisons
        df["Province_Match"] = df["Province"].str.lower() == df["GPS_Province"].str.lower()
        df["District_Match"] = df["District"].str.lower() == df["GPS_District"].str.lower()
        df["Village_Match"] = df["Village"].str.lower() == df["GPS_Village"].str.lower()

        # filtering based on selected comparison
        if compare_level == "Province":
            output = df[df["Province_Match"] == False]
        elif compare_level == "District":
            output = df[df["District_Match"] == False]
        elif compare_level == "Village":
            output = df[df["Village_Match"] == False]
        else:
            output = df[
                (df["Province_Match"] == False) |
                (df["District_Match"] == False) |
                (df["Village_Match"] == False)
            ]

        st.subheader("🔍 Mismatch Results")
        st.dataframe(output)

        # Download button
        output_file = "GPS_Quality_Check_Results.xlsx"
        output.to_excel(output_file, index=False)

        with open(output_file, "rb") as f:
            st.download_button(
                label="📥 Download Results Excel",
                data=f,
                file_name=output_file
            )

        st.success("Processing complete!")
