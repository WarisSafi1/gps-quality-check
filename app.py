import streamlit as st
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon
import geopandas as gpd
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

def build_polygons(df, level):
    polygons = {}
    for name, group in df.groupby(level):
        pts = [
            (lon, lat)  # shapely expects (x=lon, y=lat)
            for lat, lon in zip(group["Geopoint1-Latitude"], group["Geopoint1-Longitude"])
            if is_valid_coord(lat, lon)
        ]
        if len(pts) >= 3:
            polygons[name] = Polygon(pts)
        else:
            polygons[name] = None
    return polygons

def get_gps_location_name(df, level):
    polygons = build_polygons(df, level)

    # Convert points to GeoSeries for fast vectorized contains check
    points = gpd.GeoSeries([Point(lon, lat) if is_valid_coord(lat, lon) else None
                             for lat, lon in zip(df["Geopoint1-Latitude"], df["Geopoint1-Longitude"])])

    gps_names = []
    for pt, row_level in zip(points, df[level]):
        if pt is None:
            gps_names.append("INVALID")
            continue
        poly = polygons.get(row_level)
        if poly is None:
            gps_names.append("OUTSIDE")
        elif poly.contains(pt):
            gps_names.append(row_level)
        else:
            gps_names.append("OUTSIDE")
    return gps_names

def check_gps_quality(df, gps_names):
    issues = []
    for idx, r in df.iterrows():
        issue = []
        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            issue.append("INVALID")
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
