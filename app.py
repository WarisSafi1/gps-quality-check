import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
from shapely.geometry import Point, Polygon
from pandas.errors import EmptyDataError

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

st.markdown("""
This tool checks:
- Invalid GPS points  
- Duplicate / near points  
- Outliers within villages  
- Dense GPS clusters  
- Inter-village GPS conflicts  
- **Province / District / Village text vs GPS consistency**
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
    dist = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(i + 1, n):
            try:
                d = geodesic(coords[i], coords[j]).meters
                dist[i, j] = d
                dist[j, i] = d
            except:
                pass
    return dist


def find_nearest_points(df, distance_matrix):
    nearest_dist, nearest_idx = [], []

    for i in range(len(df)):
        vals = [
            distance_matrix[i, j]
            for j in range(len(df))
            if j != i and not np.isnan(distance_matrix[i, j])
        ]

        if vals:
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
    df["Distance_To_Village_Center_m"] = 0.0

    for village in df["Village"].unique():
        subset = df[df["Village"] == village]
        if len(subset) < 3:
            continue

        center_lat = subset["Geopoint1-Latitude"].median()
        center_lon = subset["Geopoint1-Longitude"].median()

        distances = []
        for idx, r in subset.iterrows():
            d = geodesic(
                (center_lat, center_lon),
                (r["Geopoint1-Latitude"], r["Geopoint1-Longitude"])
            ).meters
            distances.append(d)
            df.loc[idx, "Distance_To_Village_Center_m"] = d

        q1, q3 = np.percentile(distances, [25, 75])
        upper = q3 + outlier_threshold * (q3 - q1)

        df.loc[subset.index[np.array(distances) > upper], "Is_Outlier"] = True

    return df


def detect_clusters(df):
    df["Is_In_Cluster"] = False
    df["Cluster_ID"] = -1

    coords = df[["Geopoint1-Latitude", "Geopoint1-Longitude"]].dropna()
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
            if (
                not np.isnan(distance_matrix[i, j])
                and distance_matrix[i, j] <= near_distance_threshold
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
            if not pd.isna(r["Geopoint1-Latitude"])
        ]
        polygons[name] = (
            Polygon([(lon, lat) for lat, lon in pts])
            if len(pts) >= 3 else None
        )
    return polygons


def text_gps_check(df, level):
    df["GPS_Text_Match_Level"] = level
    df["GPS_Text_Match_Result"] = "UNKNOWN"
    df["GPS_Text_Match_Description"] = ""

    polygons = build_polygons(df, level)

    for idx, r in df.iterrows():
        poly = polygons.get(r[level])

        if poly is None:
            df.loc[idx, "GPS_Text_Match_Result"] = "NOT CHECKED"
            df.loc[idx, "GPS_Text_Match_Description"] = "Insufficient points"
            continue

        pt = Point(r["Geopoint1-Longitude"], r["Geopoint1-Latitude"])
        if poly.contains(pt):
            df.loc[idx, "GPS_Text_Match_Result"] = "MATCH"
        else:
            df.loc[idx, "GPS_Text_Match_Result"] = "MISMATCH"
            df.loc[idx, "GPS_Text_Match_Description"] = "GPS outside text area"

    return df


def check_gps_quality(df):
    reasons, descs = [], []

    for _, r in df.iterrows():
        issue, desc = [], []

        if pd.isna(r["Geopoint1-Latitude"]) or r["Geopoint1-Latitude"] == 0:
            issue.append("INVALID")
            desc.append("Missing or zero GPS")

        if r["Nearest_Point_Distance_m"] <= near_distance_threshold:
            issue.append("DUPLICATE")

        if r.get("Is_Outlier"):
            issue.append("OUTLIER")

        if r.get("Is_In_Cluster"):
            issue.append("CLUSTER")

        if not pd.isna(r.get("Conflict_Village_Distance_m")):
            issue.append("CONFLICT")

        if r["GPS_Text_Match_Result"] == "MISMATCH":
            issue.append("TEXT_GPS_MISMATCH")

        reasons.append(",".join(issue) if issue else "NONE")
        descs.append("; ".join(desc) if desc else "No issues")

    df["GPS_Issue_Reasons"] = reasons
    df["GPS_Issue_Description"] = descs
    df["GPS_Accurate"] = df["GPS_Issue_Reasons"] == "NONE"

    return df


# =====================================================================
# MAIN PROCESS
# =====================================================================
if uploaded_file is not None:

    if uploaded_file.size == 0:
        st.error("Uploaded file is empty.")
        st.stop()

    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin1")
    except EmptyDataError:
        st.error("CSV has no readable data.")
        st.stop()

    required = [
        "Province", "District", "Village",
        "Geopoint1-Latitude", "Geopoint1-Longitude", "KEY"
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()

    with st.spinner("Processing GPS data…"):
        dist_matrix = calculate_distance_matrix(df)
        nearest_dist, nearest_idx = find_nearest_points(df, dist_matrix)

        df["Nearest_Point_Distance_m"] = nearest_dist
        df["Nearest_Point_KEY"] = [
            df.iloc[i]["KEY"] if i != -1 else "" for i in nearest_idx
        ]

        df = detect_outliers_within_village(df)
        df = detect_clusters(df)
        df = detect_village_conflicts(df, dist_matrix)
        df = text_gps_check(df, compare_level)
        df = check_gps_quality(df)

    st.success(f"Loaded and processed {len(df)} records")

    st.metric("Accurate GPS", int(df["GPS_Accurate"].sum()))
    st.metric("Text–GPS Mismatch", int((df["GPS_Text_Match_Result"] == "MISMATCH").sum()))

    st.dataframe(df.head(20))

    st.download_button(
        "Download Processed CSV",
        df.to_csv(index=False).encode("utf-8"),
        "gps_checked.csv",
        "text/csv"
    )

else:
    st.info("Upload a CSV file to start")
