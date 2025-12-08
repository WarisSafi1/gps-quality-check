import streamlit as st
import pandas as pd
import chardet
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

# --------------------------------------------------------------------
# FIX: Load CSV safely to avoid UnicodeDecodeError
# --------------------------------------------------------------------
def safe_read(uploaded_file):
    raw = uploaded_file.read()
    enc = chardet.detect(raw)["encoding"]
    uploaded_file.seek(0)
    try:
        return pd.read_csv(uploaded_file, encoding=enc)
    except:
        return pd.read_csv(uploaded_file, encoding="latin1")


# --------------------------------------------------------------------
# Reverse Geocoder (Nominatim)
# --------------------------------------------------------------------
geolocator = Nominatim(user_agent="gps_checker_app")
reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)


def get_gps_info(lat, lon):
    try:
        loc = reverse((lat, lon), language="en")
        if not loc:
            return None, None, None

        add = loc.raw.get("address", {})
        province = add.get("state", "")
        district = add.get("county", "")
        village = add.get("village", "") or add.get("town", "") or add.get("hamlet", "")

        return province, district, village

    except:
        return None, None, None


# --------------------------------------------------------------------
# STREAMLIT UI — SAME SIMPLE LOOK
# --------------------------------------------------------------------
st.title("📍 GPS Text vs GPS Location Checker")

uploaded_file = st.file_uploader("Upload your CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file:

    # ---- Read file safely ----
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".csv"):
        df = safe_read(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("File loaded successfully!")

    required_cols = [
        "Province",
        "District",
        "Village",
        "Geopoint1-Latitude",
        "Geopoint1-Longitude"
    ]

    # ---- Check required columns ----
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()

    level = st.selectbox(
        "Choose comparison level",
        ["Province", "District", "Village", "All"]
    )

    if st.button("Start Checking"):

        st.info("Processing... Please wait ⏳")

        gps_p = []
        gps_d = []
        gps_v = []

        for i, row in df.iterrows():
            lat = row["Geopoint1-Latitude"]
            lon = row["Geopoint1-Longitude"]

            if pd.isna(lat) or pd.isna(lon):
                gps_p.append(None)
                gps_d.append(None)
                gps_v.append(None)
                continue

            p, d, v = get_gps_info(lat, lon)
            gps_p.append(p)
            gps_d.append(d)
            gps_v.append(v)

        df["GPS_Province"] = gps_p
        df["GPS_District"] = gps_d
        df["GPS_Village"] = gps_v

        # Matching logic
        df["Province_Match"] = df["Province"].astype(str).str.lower() == df["GPS_Province"].astype(str).str.lower()
        df["District_Match"] = df["District"].astype(str).str.lower() == df["GPS_District"].astype(str).str.lower()
        df["Village_Match"] = df["Village"].astype(str).str.lower() == df["GPS_Village"].astype(str).str.lower()

        # FILTER RESULTS
        if level == "Province":
            output = df[df["Province_Match"] == False]
        elif level == "District":
            output = df[df["District_Match"] == False]
        elif level == "Village":
            output = df[df["Village_Match"] == False]
        else:
            output = df[
                (df["Province_Match"] == False) |
                (df["District_Match"] == False) |
                (df["Village_Match"] == False)
            ]

        st.subheader("🔍 Mismatch Results")
        st.dataframe(output)

        # Download file
        out_file = "GPS_Results.xlsx"
        output.to_excel(out_file, index=False)

        with open(out_file, "rb") as f:
            st.download_button(
                label="📥 Download Results",
                data=f,
                file_name=out_file
            )

        st.success("Completed successfully!")
