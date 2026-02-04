import streamlit as st
import pandas as pd
import numpy as np
from pandas.errors import EmptyDataError
from shapely.geometry import Point, Polygon
from scipy.spatial import ConvexHull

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

def check_gps_text_match(df, level):
    """Compare GPS to text area based on selected level"""
    df["GPS_Text_Match"] = False  # default False

    # Group points by text level
    for name, subset in df.groupby(level):
        # Only valid coordinates
        valid_coords = subset[
            subset.apply(lambda r: is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]), axis=1)
        ][["Geopoint1-Latitude", "Geopoint1-Longitude"]].values

        if len(valid_coords) < 3:
            # Not enough points to build polygon, consider all inside as True
            df.loc[subset.index, "GPS_Text_Match"] = True
            continue

        # Build convex hull polygon
        hull = ConvexHull(valid_coords)
        polygon_points = valid_coords[hull.vertices]
        polygon = Polygon([(lat, lon) for lat, lon in polygon_points])

        # Check each point
        for idx in subset.index:
            lat = df.loc[idx, "Geopoint1-Latitude"]
            lon = df.loc[idx, "Geopoint1-Longitude"]
            if is_valid_coord(lat, lon):
                df.loc[idx, "GPS_Text_Match"] = polygon.contains(Point(lat, lon))
            else:
                df.loc[idx, "GPS_Text_Match"] = False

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

    with st.spinner("Processing GPS vs text…"):
        df = check_gps_text_match(df, compare_level)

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
