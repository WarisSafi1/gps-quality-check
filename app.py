import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from shapely.geometry import Point, Polygon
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
# GPS SANITY CHECK
# =====================================================================
def is_valid_coord(lat, lon):
    if pd.isna(lat) or pd.isna(lon):
        return False
    if not np.isfinite(lat) or not np.isfinite(lon):
        return False
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False
    return True

# =====================================================================
# POLYGON BUILDER & GPS LOCATION NAME
# =====================================================================
def build_polygons(df, level):
    polygons = {}
    names = {}
    for name, subset in df.groupby(level):
        pts = [
            (r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
            for _, r in subset.iterrows()
            if is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
        ]
        if len(pts) >= 3:
            polygons[name] = Polygon([(lon, lat) for lat, lon in pts])
        else:
            polygons[name] = None
        names[name] = name
    return polygons, names

def get_gps_location_name(df, level):
    polygons, names = build_polygons(df, level)
    gps_names = []

    for idx, r in df.iterrows():
        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            gps_names.append("INVALID")
            continue

        pt = Point(r["Geopoint1-Longitude"], r["Geopoint1-Latitude"])
        found_name = "OUTSIDE"

        for area_name, poly in polygons.items():
            if poly is not None and poly.contains(pt):
                found_name = names[area_name]
                break

        gps_names.append(found_name)

    return gps_names

# =====================================================================
# GPS QUALITY CHECK
# =====================================================================
def check_gps_quality(df, gps_names):
    issues = []
    for idx, r in df.iterrows():
        issue = []

        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            issue.append("INVALID")

        # DUPLICATE check placeholder (distance calculations removed for speed)
        # You can add near-distance calculation here if needed

        if gps_names[idx] == "OUTSIDE":
            issue.append("TEXT_GPS_MISMATCH")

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
        gps_names = get_gps_location_name(df, compare_level)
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
