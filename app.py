import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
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
cluster_radius = st.sidebar.number_input(
    "Cluster radius (m)", value=50, step=1
)
min_points_in_cluster = st.sidebar.number_input(
    "Minimum points in cluster", value=10, step=1
)
outlier_threshold = st.sidebar.number_input(
    "Outlier threshold (IQR multiplier)", value=1.5, step=0.1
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
# HELPER FUNCTIONS
# =====================================================================
def calculate_distance_matrix(df):
    coords = df[["Geopoint1-Latitude", "Geopoint1-Longitude"]].values
    n = len(coords)
    dist = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(i + 1, n):
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[j]

            if not (is_valid_coord(lat1, lon1) and is_valid_coord(lat2, lon2)):
                continue

            dist_ij = geodesic((lat1, lon1), (lat2, lon2)).meters
            dist[i, j] = dist_ij
            dist[j, i] = dist_ij

    return dist


def find_nearest_points(df, distance_matrix):
    nearest_dist, nearest_idx = [], []

    for i in range(len(df)):
        valid = [
            distance_matrix[i, j]
            for j in range(len(df))
            if j != i and not np.isnan(distance_matrix[i, j])
        ]

        if valid:
            idx = np.nanargmin([
                distance_matrix[i, j] if j != i else np.inf
                for j in range(len(df))
            ])
            nearest_dist.append(distance_matrix[i, idx])
            nearest_idx.append(idx)
        else:
            nearest_dist.append(np.nan)
            nearest_idx.append(-1)

    return nearest_dist, nearest_idx


def detect_outliers_within_village(df):
    df["Is_Outlier"] = False
    df["Distance_To_Village_Center_m"] = np.nan

    for village in df["Village"].unique():
        subset = df[df["Village"] == village]

        valid_subset = subset[
            subset.apply(
                lambda r: is_valid_coord(
                    r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]
                ),
                axis=1
            )
        ]

        if len(valid_subset) < 3:
            continue

        center_lat = valid_subset["Geopoint1-Latitude"].median()
        center_lon = valid_subset["Geopoint1-Longitude"].median()

        distances = []

        for idx, r in valid_subset.iterrows():
            d = geodesic(
                (center_lat, center_lon),
                (r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
            ).meters

            distances.append(d)
            df.loc[idx, "Distance_To_Village_Center_m"] = d

        q1, q3 = np.percentile(distances, [25, 75])
        iqr = q3 - q1
        upper = q3 + outlier_threshold * iqr

        df.loc[
            valid_subset.index[np.array(distances) > upper],
            "Is_Outlier"
        ] = True

    return df


def detect_clusters(df):
    df["Is_In_Cluster"] = False
    df["Cluster_ID"] = -1

    coords = df[
        df.apply(
            lambda r: is_valid_coord(
                r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]
            ),
            axis=1
        )
    ][["Geopoint1-Latitude", "Geopoint1-Longitude"]]

    if coords.empty:
        return df

    eps_deg = cluster_radius / 111000

    clustering = DBSCAN(
        eps=eps_deg,
        min_samples=min_points_in_cluster,
        metric="haversine"
    ).fit(np.radians(coords))

    df.loc[coords.index, "Cluster_ID"] = clustering.labels_
    df.loc[coords.index, "Is_In_Cluster"] = clustering.labels_ != -1

    return df


def detect_village_conflicts(df, distance_matrix):
    df["Conflict_Village_Name"] = ""
    df["Conflict_Village_KEY"] = ""
    df["Conflict_Village_Distance_m"] = np.nan

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if np.isnan(distance_matrix[i, j]):
                continue

            if (
                distance_matrix[i, j] <= near_distance_threshold
                and df.iloc[i]["Village"] != df.iloc[j]["Village"]
            ):
                df.loc[df.index[i], [
                    "Conflict_Village_Name",
                    "Conflict_Village_KEY",
                    "Conflict_Village_Distance_m"
                ]] = [
                    df.iloc[j]["Village"],
                    df.iloc[j]["KEY"],
                    distance_matrix[i, j]
                ]

                df.loc[df.index[j], [
                    "Conflict_Village_Name",
                    "Conflict_Village_KEY",
                    "Conflict_Village_Distance_m"
                ]] = [
                    df.iloc[i]["Village"],
                    df.iloc[i]["KEY"],
                    distance_matrix[i, j]
                ]

    return df


def build_polygons(df, level):
    polygons = {}

    for name, subset in df.groupby(level):
        pts = [
            (r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
            for _, r in subset.iterrows()
            if is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
        ]

        polygons[name] = (
            Polygon([(lon, lat) for lat, lon in pts])
            if len(pts) >= 3 else None
        )

    return polygons


# =====================================================================
# TEXT VS GPS CHECK + GPS LOCATION NAME
# =====================================================================
def text_gps_check(df, level):
    df["GPS_Text_Match_Level"] = level
    df["GPS_Text_Match_Result"] = "UNKNOWN"
    df["GPS_Location_Name"] = "UNKNOWN"  # <- NEW COLUMN

    polygons = build_polygons(df, level)

    for idx, r in df.iterrows():
        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            continue

        pt = Point(r["Geopoint1-Longitude"], r["Geopoint1-Latitude"])

        match_found = False
        for area_name, poly in polygons.items():
            if poly is None:
                continue
            if poly.contains(pt):
                df.loc[idx, "GPS_Location_Name"] = area_name
                match_found = True
                break

        if match_found:
            df.loc[idx, "GPS_Text_Match_Result"] = "MATCH" if r[level]==df.loc[idx,"GPS_Location_Name"] else "MISMATCH"
        else:
            df.loc[idx, "GPS_Text_Match_Result"] = "OUTSIDE"

    return df


def check_gps_quality(df):
    reasons = []

    for _, r in df.iterrows():
        issue = []

        if not is_valid_coord(r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]):
            issue.append("INVALID")

        if r["Nearest_Point_Distance_m"] <= near_distance_threshold:
            issue.append("DUPLICATE")

        if r.get("Is_Outlier"):
            issue.append("OUTLIER")

        if r.get("Is_In_Cluster"):
            issue.append("CLUSTER")

        if not pd.isna(r.get("Conflict_Village_Distance_m")):
            issue.append("CONFLICT")

        if r.get("GPS_Text_Match_Result") == "MISMATCH":
            issue.append("TEXT_GPS_MISMATCH")
        if r.get("GPS_Text_Match_Result") == "OUTSIDE":
            issue.append("TEXT_GPS_OUTSIDE")

        reasons.append(",".join(issue) if issue else "NONE")

    df["GPS_Issue_Reasons"] = reasons
    df["GPS_Accurate"] = df["GPS_Issue_Reasons"] == "NONE"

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
        dist_matrix = calculate_distance_matrix(df)
        near_d, near_i = find_nearest_points(df, dist_matrix)

        df["Nearest_Point_Distance_m"] = near_d
        df["Nearest_Point_KEY"] = [
            df.iloc[i]["KEY"] if i != -1 else "" for i in near_i
        ]

        df = detect_outliers_within_village(df)
        df = detect_clusters(df)
        df = detect_village_conflicts(df, dist_matrix)
        df = text_gps_check(df, compare_level)
        df = check_gps_quality(df)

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
