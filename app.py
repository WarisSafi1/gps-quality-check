import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# =====================================================================
# SIDEBAR PARAMETERS
# =====================================================================
st.sidebar.header("Parameters")

compare_level = st.sidebar.selectbox(
    "Select GPS comparison level",
    ["Province", "District", "Village"]
)

near_distance_threshold = st.sidebar.number_input(
    "Near distance threshold (m) for rules 1 & 3", value=15, step=1
)
cluster_radius = st.sidebar.number_input(
    "Radius (m) for detecting dense clusters", value=50, step=1
)
min_points_in_cluster = st.sidebar.number_input(
    "Minimum points within cluster radius to flag cluster", value=10, step=1
)
outlier_threshold = st.sidebar.number_input(
    "Outlier threshold (IQR multiplier)", value=1.5, step=0.1
)

# =====================================================================
# MAIN TITLE
# =====================================================================
st.title("GPS Quality Check & Text–GPS Consistency (Province/District/Village)")

st.markdown("""
This upgraded tool checks:
- General GPS quality  
- Outliers  
- Clusters  
- Duplicate / near points  
- Inter-village GPS conflicts  
- **NEW: Province/District/Village text vs GPS location correctness (inside file only)**
""")

# =====================================================================
# FILE UPLOAD
# =====================================================================
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================
def calculate_distance_matrix(df):
    coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
    n = len(coords)
    distances = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            try:
                dist = geodesic(coords[i], coords[j]).meters
                distances[i, j] = dist
                distances[j, i] = dist
            except:
                continue
    return distances


def find_nearest_points(df, distance_matrix):
    nearest_distances = []
    nearest_indices = []

    n = len(df)
    for i in range(n):
        valid_distances = [
            distance_matrix[i, j] for j in range(n)
            if j != i and not np.isnan(distance_matrix[i, j])
        ]
        if valid_distances:
            min_idx = np.nanargmin([
                distance_matrix[i, j] if j != i else np.inf
                for j in range(n)
            ])
            nearest_distances.append(distance_matrix[i, min_idx])
            nearest_indices.append(min_idx)
        else:
            nearest_distances.append(np.nan)
            nearest_indices.append(-1)

    return nearest_distances, nearest_indices


def detect_outliers_within_village(df):
    df['Is_Outlier'] = False
    df['Distance_To_Village_Center_m'] = 0.0

    for village in df['Village'].unique():
        mask = df['Village'] == village
        subset = df[mask]

        if len(subset) < 3:
            continue

        center_lat = subset['Geopoint1-Latitude'].median()
        center_lon = subset['Geopoint1-Longitude'].median()

        distances = []
        for idx, row in subset.iterrows():
            try:
                dist = geodesic(
                    (center_lat, center_lon),
                    (row['Geopoint1-Latitude'], row['Geopoint1-Longitude'])
                ).meters
            except:
                dist = 0
            distances.append(dist)
            df.loc[idx, 'Distance_To_Village_Center_m'] = dist

        q1 = np.percentile(distances, 25)
        q3 = np.percentile(distances, 75)
        iqr = q3 - q1
        upper_bound = q3 + outlier_threshold * iqr

        outliers = subset.index[distances > upper_bound]
        df.loc[outliers, 'Is_Outlier'] = True

    return df


def detect_clusters(df):
    df['Is_In_Cluster'] = False
    df['Cluster_ID'] = -1

    coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].dropna()
    if len(coords) == 0:
        return df

    eps_deg = cluster_radius / 111000

    clustering = DBSCAN(
        eps=eps_deg,
        min_samples=min_points_in_cluster,
        metric='haversine'
    ).fit(np.radians(coords))

    valid_idx = coords.index
    df.loc[valid_idx, 'Cluster_ID'] = clustering.labels_
    df.loc[valid_idx, 'Is_In_Cluster'] = clustering.labels_ != -1

    return df


def detect_village_conflicts(df, distance_matrix):
    df['Conflict_Village_Name'] = ''
    df['Conflict_Village_KEY'] = ''
    df['Conflict_Village_Distance_m'] = np.nan

    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            if (not np.isnan(distance_matrix[i, j])
                and distance_matrix[i, j] <= near_distance_threshold
                and df.iloc[i]['Village'] != df.iloc[j]['Village']):

                # Update point i
                if (np.isnan(df.iloc[i]['Conflict_Village_Distance_m']) or
                        distance_matrix[i, j] < df.iloc[i]['Conflict_Village_Distance_m']):
                    df.loc[df.index[i], 'Conflict_Village_Name'] = df.iloc[j]['Village']
                    df.loc[df.index[i], 'Conflict_Village_KEY'] = df.iloc[j]['KEY']
                    df.loc[df.index[i], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]

                # Update point j
                if (np.isnan(df.iloc[j]['Conflict_Village_Distance_m']) or
                        distance_matrix[i, j] < df.iloc[j]['Conflict_Village_Distance_m']):
                    df.loc[df.index[j], 'Conflict_Village_Name'] = df.iloc[i]['Village']
                    df.loc[df.index[j], 'Conflict_Village_KEY'] = df.iloc[i]['KEY']
                    df.loc[df.index[j], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]

    return df


# =====================================================================
# NEW — TEXT vs GPS CONSISTENCY CHECK
# =====================================================================
def build_polygons(df, level):
    polygons = {}

    groups = df.groupby(level)
    for name, subset in groups:

        pts = []
        for _, r in subset.iterrows():
            if not pd.isna(r["Geopoint1-Latitude"]) and not pd.isna(r["Geopoint1-Longitude"]):
                pts.append((r["Geopoint1-Latitude"], r["Geopoint1-Longitude"]))

        if len(pts) < 3:
            polygons[name] = None
        else:
            polygon = Polygon([(lon, lat) for lat, lon in pts])  # shapely expects lon,lat
            polygons[name] = polygon

    return polygons


def text_gps_check(df, level):
    df["GPS_Text_Match_Level"] = level
    df["GPS_Text_Match_Result"] = "UNKNOWN"
    df["GPS_Text_Match_Description"] = ""

    polygons = build_polygons(df, level)

    for idx, row in df.iterrows():

        area_name = row[level]
        poly = polygons.get(area_name)

        if poly is None:
            df.loc[idx, "GPS_Text_Match_Result"] = "NOT CHECKED"
            df.loc[idx, "GPS_Text_Match_Description"] = "Not enough GPS points to build area"
            continue

        pt = Point(row["Geopoint1-Longitude"], row["Geopoint1-Latitude"])

        if poly.contains(pt):
            df.loc[idx, "GPS_Text_Match_Result"] = "MATCH"
            df.loc[idx, "GPS_Text_Match_Description"] = "GPS location falls within the correct area"
        else:
            df.loc[idx, "GPS_Text_Match_Result"] = "MISMATCH"
            df.loc[idx, "GPS_Text_Match_Description"] = "GPS location is outside the expected area"

    return df


# =====================================================================
# FINAL GPS QUALITY FLAGGING
# =====================================================================
def check_gps_quality(df):
    issues = []
    descriptions = []

    for idx, row in df.iterrows():
        current_issues = []
        current_desc = []

        if (pd.isna(row["Geopoint1-Latitude"])
                or pd.isna(row["Geopoint1-Longitude"])
                or row["Geopoint1-Latitude"] == 0
                or row["Geopoint1-Longitude"] == 0):
            current_issues.append("INVALID")
            current_desc.append("Missing or zero coordinates")

        if row["Nearest_Point_Distance_m"] <= near_distance_threshold:
            current_issues.append("DUPLICATE")
            current_desc.append(
                f"Too close to another point ({row['Nearest_Point_Distance_m']:.1f}m)"
            )

        if row.get("Is_Outlier", False):
            current_issues.append("OUTLIER")

        if not pd.isna(row.get("Conflict_Village_Distance_m", np.nan)):
            current_issues.append("CONFLICT")

        if row.get("Is_In_Cluster", False):
            current_issues.append("CLUSTER")

        # NEW mismatch check
        if row["GPS_Text_Match_Result"] == "MISMATCH":
            current_issues.append("TEXT_GPS_MISMATCH")
            current_desc.append("GPS does not match text area name")

        issues.append(",".join(current_issues) if current_issues else "NONE")
        descriptions.append(
            "; ".join(current_desc) if current_desc else "No issues detected"
        )

    df["GPS_Issue_Reasons"] = issues
    df["GPS_Issue_Description"] = descriptions
    df["GPS_Accurate"] = df["GPS_Issue_Reasons"] == "NONE"

    return df


# =====================================================================
# PROCESSING
# =====================================================================
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df)} records")

    required = ["Province", "District", "Village",
                "Geopoint1-Latitude", "Geopoint1-Longitude", "KEY"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        st.stop()

    with st.spinner("Processing data…"):
        distance_matrix = calculate_distance_matrix(df)

        nearest_distances, nearest_idx = find_nearest_points(df, distance_matrix)
        df["Nearest_Point_Distance_m"] = nearest_distances
        df["Nearest_Point_KEY"] = [
            df.iloc[i]["KEY"] if i != -1 else "" for i in nearest_idx
        ]

        df = detect_outliers_within_village(df)
        df = detect_clusters(df)
        df = detect_village_conflicts(df, distance_matrix)

        # NEW LEVEL CHECK
        df = text_gps_check(df, compare_level)

        df = check_gps_quality(df)

    st.subheader("Results Summary")
    st.metric("Total Points", len(df))
    st.metric("Accurate GPS", df["GPS_Accurate"].sum())
    st.metric("Mismatches", (df["GPS_Text_Match_Result"] == "MISMATCH").sum())

    st.dataframe(df.head(20))

    st.download_button(
        label="Download Processed CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="gps_checked.csv",
        mime="text/csv"
    )

else:
    st.info("Upload a CSV to start")
