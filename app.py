            import io
import os
import tempfile

import chardet
import numpy as np
import pandas as pd
import streamlit as st

import gps_core as core

st.set_page_config(page_title="GPS Quality Check", layout="wide")

LAT_NAMES = ["geopoint1-latitude", "latitude", "lat", "gps-latitude"]
LON_NAMES = ["geopoint1-longitude", "longitude", "lon", "lng", "gps-longitude"]


# ---------------------------------------------------------------- loading
@st.cache_data(show_spinner=False)
def load_csv(raw: bytes) -> tuple[pd.DataFrame, str]:
    """Read CSV bytes, trying the detected encoding first."""
    detected = chardet.detect(raw[:100_000]).get("encoding")
    for enc in [e for e in (detected, "utf-8-sig", "utf-8", "cp1252", "latin1") if e]:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False), enc
        except (UnicodeDecodeError, LookupError):
            continue
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8", encoding_errors="replace", low_memory=False)
    return df, "utf-8 (with replacement)"


@st.cache_data(show_spinner=False)
def load_boundaries(raw: bytes, suffix: str):
    import geopandas as gpd

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"boundaries{suffix}")
        with open(path, "wb") as fh:
            fh.write(raw)
        return gpd.read_file(path)


@st.cache_resource
def osm_cache() -> dict:
    """Shared across sessions so repeated locations are never requested twice."""
    return {}


def find_column(columns, candidates):
    lowered = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Parameters")
near_distance = st.sidebar.number_input(
    "Near distance threshold (m) for rules 1 & 3", min_value=0, value=15, step=1
)
cluster_radius = st.sidebar.number_input(
    "Radius (m) for detecting dense clusters", min_value=1, value=50, step=1
)
min_cluster_points = st.sidebar.number_input(
    "Minimum points within cluster radius to flag cluster", min_value=2, value=10, step=1
)
with st.sidebar.expander("Outlier settings"):
    iqr_multiplier = st.number_input("IQR multiplier", min_value=0.0, value=1.5, step=0.1)
    min_village_points = st.number_input(
        "Minimum points per village for the outlier test", min_value=3, value=5, step=1
    )

st.sidebar.header("Administrative Comparison")
enable_admin = st.sidebar.checkbox("Compare with GPS-derived Province/District", value=True)
source = st.sidebar.radio(
    "Lookup source",
    ["Boundary file (fast)", "OpenStreetMap (slow)"],
    disabled=not enable_admin,
    help="A boundary file (GeoJSON, GeoPackage or zipped shapefile) is instant and "
         "works offline. OpenStreetMap needs one request per unique location.",
)
similarity_threshold = st.sidebar.slider("Name similarity threshold (%)", 70, 100, 85, 5)

boundaries, province_poly_col, district_poly_col = None, None, None
if enable_admin and source.startswith("Boundary"):
    poly_file = st.sidebar.file_uploader(
        "Admin boundaries", type=["geojson", "json", "gpkg", "zip"]
    )
    if poly_file is not None:
        try:
            boundaries = load_boundaries(poly_file.getvalue(), os.path.splitext(poly_file.name)[1])
            options = [c for c in boundaries.columns if c != "geometry"]
            province_poly_col = st.sidebar.selectbox("Province name column", options)
            district_poly_col = st.sidebar.selectbox(
                "District name column", options, index=min(1, len(options) - 1)
            )
        except Exception as exc:
            st.sidebar.error(f"Could not read boundary file: {exc}")
osm_delay = 1.0
if enable_admin and source.startswith("OpenStreetMap"):
    osm_delay = st.sidebar.number_input(
        "Delay between requests (s)", min_value=0.0, value=1.0, step=0.1,
        help="Nominatim's usage policy allows 1 request per second.",
    )

# ---------------------------------------------------------------- header
st.title("GPS Quality Check for Village-Level Data")
st.markdown("""
This app analyses GPS accuracy based on:

1. Points very near to other points (possible duplicates)
2. Outliers within the same village (using **median** village location + automatic IQR threshold)
3. Points from different villages that are unrealistically close
4. Generic GPS issues (invalid/missing/zero, dense clusters, duplicates)
5. GPS-based administrative lookup (Province/District from polygons)

**Expected columns** in your CSV:

- `Province`, `District`, `Village`, `Latitude`, `Longitude`, `KEY`

(`Geopoint1-Latitude` and `Geopoint1-Longitude` are accepted as well. `Province` and `District`
are only needed for the administrative comparison.)

**New columns added by the app:**

- `GPS_Accurate` - Yes/No flag
- `GPS_Issue_Reasons` - short machine-readable codes (for analysts)
- `GPS_Issue_Description` - clear explanation in plain language
- `GPS_Province` / `GPS_District` - GPS-derived province/district based on admin polygons
- `Nearest_Point_KEY` / `Nearest_Point_Distance_m`
- `Close_another_village_point_KEY` / `Close_another_village_point_Distance_m`
- `Conflict_Village_Name` / `Conflict_Village_KEY` / `Conflict_Village_Distance_m`
""")

uploaded = st.file_uploader("Upload CSV file with GPS data", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

with st.spinner("Reading CSV file..."):
    df, encoding = load_csv(uploaded.getvalue())
st.success(f"Loaded {len(df):,} records (encoding: {encoding})")
with st.expander("Data preview"):
    st.dataframe(df.head())

lat_col = find_column(df.columns, LAT_NAMES)
lon_col = find_column(df.columns, LON_NAMES)
required = ["Village", "KEY"] + (["Province", "District"] if enable_admin else [])
missing = [c for c in required if c not in df.columns]
if lat_col is None:
    missing.append("Latitude")
if lon_col is None:
    missing.append("Longitude")
if missing:
    st.error(f"Missing required columns: {', '.join(missing)}")
    st.info(f"Available columns: {', '.join(map(str, df.columns))}")
    st.stop()

if df["KEY"].duplicated().any():
    st.warning("Some KEY values are not unique. Nearest-point KEYs may be ambiguous.")

admin_ready = enable_admin and (
    source.startswith("OpenStreetMap") or (boundaries is not None and province_poly_col is not None)
)
if enable_admin and not admin_ready:
    st.warning("Upload an admin boundary file and pick its name columns, or switch to OpenStreetMap. "
               "Until then the administrative comparison is skipped.")

params = core.GpsParams(
    near_distance_m=float(near_distance),
    cluster_radius_m=float(cluster_radius),
    min_cluster_points=int(min_cluster_points),
    iqr_multiplier=float(iqr_multiplier),
    min_village_points=int(min_village_points),
)


# ---------------------------------------------------------------- analysis
def run_analysis() -> None:
    with st.spinner("Checking GPS quality..."):
        result = core.analyze_gps(df, lat_col, lon_col, "KEY", "Village", params)

    if admin_ready:
        lat = core.coerce_coordinates(result[lat_col])
        lon = core.coerce_coordinates(result[lon_col])
        if source.startswith("Boundary"):
            with st.spinner("Matching points to admin polygons..."):
                prov, dist = core.lookup_polygons(
                    lat, lon, boundaries, province_poly_col, district_poly_col
                )
        else:
            bar = st.progress(0.0, text="Looking up locations on OpenStreetMap...")
            prov, dist = core.lookup_osm(lat, lon, osm_cache(), osm_delay, progress=bar.progress)
            bar.empty()
        result = core.compare_admin(result, "Province", "District", prov, dist, similarity_threshold)

    result = core.finalize_quality(result, lat_col, lon_col, params)
    st.session_state["result"] = result
    st.session_state["csv"] = result.to_csv(index=False).encode("utf-8-sig")
    st.session_state["issues_csv"] = (
        result[result["GPS_Accurate"] == "No"].to_csv(index=False).encode("utf-8-sig")
    )
    st.session_state["had_admin"] = admin_ready
    st.session_state["source_id"] = (uploaded.name, uploaded.size)


if st.button("Start analysis", type="primary"):
    run_analysis()

# ---------------------------------------------------------------- results
result = st.session_state.get("result")
if result is None:
    st.stop()
if st.session_state.get("source_id") != (uploaded.name, uploaded.size):
    st.info("A new file was loaded. Run the analysis again.")
    st.stop()

total = len(result)
accurate = int((result["GPS_Accurate"] == "Yes").sum())
tab_results, tab_admin, tab_download = st.tabs(["Results", "Admin comparison", "Download"])

with tab_results:
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall GPS accuracy", f"{accurate / total * 100:.1f}%", f"{accurate:,}/{total:,}")
    c2.metric("Points with issues", f"{total - accurate:,}")
    if st.session_state["had_admin"]:
        matched = int(result["Admin_Match_Status"].eq(core.STATUS_HIGH).sum())
        c3.metric("Admin data match", f"{matched / total * 100:.1f}%")
    else:
        c3.metric("Admin data match", "N/A")

    st.subheader("Issue breakdown")
    if total - accurate:
        counts = (
            result.loc[result["GPS_Accurate"] == "No", "GPS_Issue_Reasons"]
            .str.split(",").explode().value_counts()
        )
        st.bar_chart(counts)
    else:
        st.success("All points passed the checks.")

    st.subheader("Flagged points")
    flagged_cols = ["KEY", "Village", "GPS_Accurate", "GPS_Issue_Reasons", "GPS_Issue_Description",
                    "Nearest_Point_KEY", "Nearest_Point_Distance_m", "Conflict_Village_Name"]
    flagged = result.loc[result["GPS_Accurate"] == "No", flagged_cols]
    st.dataframe(flagged.head(1000), width="stretch")
    if len(flagged) > 1000:
        st.caption(f"Showing the first 1,000 of {len(flagged):,} flagged points. Download the file for all.")

with tab_admin:
    if not st.session_state["had_admin"]:
        st.info("The administrative comparison was not run.")
    else:
        status = result["Admin_Match_Status"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("High matches", int((status == core.STATUS_HIGH).sum()))
        m2.metric("Province matches only", int((status == core.STATUS_PROVINCE_ONLY).sum()))
        m3.metric("Low matches", int((status == core.STATUS_LOW).sum()))
        m4.metric("GPS data not found", int((status == core.STATUS_NOT_FOUND).sum()))
        cols = ["KEY", "Province", "GPS_Province", "Admin_Similarity_Province",
                "District", "GPS_District", "Admin_Similarity_District", "Admin_Match_Status"]
        mismatches = result.loc[status != core.STATUS_HIGH, cols]
        st.subheader("Rows that do not fully match")
        st.dataframe(mismatches.head(1000), width="stretch")

with tab_download:
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download full results", st.session_state["csv"],
                       "gps_admin_full_results.csv", "text/csv")
    if total - accurate:
        d2.download_button("Download issues only", st.session_state["issues_csv"],
                           "gps_issues_only.csv", "text/csv")
    summary = pd.DataFrame({
        "Metric": ["Total points", "Accurate GPS points", "GPS accuracy rate", "Points with GPS issues",
                   "Invalid coordinates", "Duplicates", "Outliers", "Village conflicts", "Points in clusters"],
        "Count": [total, accurate, f"{accurate / total * 100:.1f}%", total - accurate,
                  int(result["GPS_Issue_Reasons"].str.contains("INVALID").sum()),
                  int(result["GPS_Issue_Reasons"].str.contains("DUPLICATE").sum()),
                  int(result["Is_Outlier"].sum()),
                  int(result["Conflict_Village_Distance_m"].notna().sum()),
                  int(result["Is_In_Cluster"].sum())],
    })
    if st.session_state["had_admin"]:
        extra = pd.DataFrame({
            "Metric": ["High admin matches", "Low admin matches", "GPS data not found"],
            "Count": [int((result["Admin_Match_Status"] == s).sum())
                      for s in (core.STATUS_HIGH, core.STATUS_LOW, core.STATUS_NOT_FOUND)],
        })
        summary = pd.concat([summary, extra], ignore_index=True)
    d3.download_button("Download summary", summary.to_csv(index=False).encode("utf-8-sig"),
                       "gps_analysis_summary.csv", "text/csv")
