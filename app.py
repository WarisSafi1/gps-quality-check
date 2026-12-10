import io
from pathlib import Path

import chardet
import pandas as pd
import streamlit as st

import gps_core as core

st.set_page_config(page_title="GPS Quality Check", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
BOUNDARY_SUFFIXES = (".geojson", ".json", ".gpkg", ".parquet", ".zip", ".shp", ".kml")
# Set these only if the automatic column detection picks the wrong columns.
BOUNDARY_PROVINCE_COL = None
BOUNDARY_DISTRICT_COL = None
PROVINCE_GUESSES = ["province", "prov_name", "prov_na_en", "provincename", "province_name",
                    "province_n", "adm1_en", "adm1_name", "admin1name", "shapename1", "prov"]
DISTRICT_GUESSES = ["district", "dist_name", "dist_na_en", "districtname", "district_name",
                    "district_n", "adm2_en", "adm2_name", "admin2name", "shapename", "dist", "name"]
LAT_NAMES = ["latitude", "geopoint1-latitude", "lat", "gps-latitude"]
LON_NAMES = ["longitude", "geopoint1-longitude", "lon", "lng", "gps-longitude"]
SIMILARITY_THRESHOLD = 85


# ---------------------------------------------------------------- loading
@st.cache_data(show_spinner=False)
def load_csv(raw: bytes) -> pd.DataFrame:
    detected = chardet.detect(raw[:100_000]).get("encoding")
    for enc in [e for e in (detected, "utf-8-sig", "utf-8", "cp1252", "latin1") if e]:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
        except (UnicodeDecodeError, LookupError):
            continue
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8", encoding_errors="replace", low_memory=False)


def pick_column(columns, guesses, override):
    if override:
        return override
    lowered = {str(c).lower(): c for c in columns}
    return next((lowered[g] for g in guesses if g in lowered), None)


@st.cache_resource(show_spinner=False)
def load_boundaries():
    """Built-in admin polygons from the data/ folder, or None if there are none."""
    import geopandas as gpd

    files = sorted(p for p in DATA_DIR.glob("*") if p.suffix.lower() in BOUNDARY_SUFFIXES)
    if not files:
        return None
    path = files[0]
    polys = gpd.read_parquet(path) if path.suffix.lower() == ".parquet" else gpd.read_file(path)
    cols = [c for c in polys.columns if c != polys.geometry.name]
    prov = pick_column(cols, PROVINCE_GUESSES, BOUNDARY_PROVINCE_COL)
    dist = pick_column(cols, DISTRICT_GUESSES, BOUNDARY_DISTRICT_COL)
    return {"polys": polys, "province": prov, "district": dist, "file": path.name, "columns": cols}


@st.cache_data(show_spinner=False)
def run_pipeline(raw: bytes, params: core.GpsParams, lat_col: str, lon_col: str, use_admin: bool):
    """Full analysis. Cached, so reruns (a download click, say) cost nothing."""
    df = load_csv(raw)
    result = core.analyze_gps(df, lat_col, lon_col, "KEY", "Village", params)
    if use_admin:
        b = load_boundaries()
        lat = core.coerce_coordinates(result[lat_col])
        lon = core.coerce_coordinates(result[lon_col])
        prov, dist = core.lookup_polygons(lat, lon, b["polys"], b["province"], b["district"])
        result = core.compare_admin(
            result, "Province", "District",
            prov if b["province"] else None, dist if b["district"] else None,
            SIMILARITY_THRESHOLD,
        )
    result = core.finalize_quality(result, lat_col, lon_col, params)
    full_csv = result.to_csv(index=False).encode("utf-8-sig")
    issues_csv = result[result["GPS_Accurate"] == "No"].to_csv(index=False).encode("utf-8-sig")
    return result, full_csv, issues_csv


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

**New columns added by the app:**

- `GPS_Accurate` - **Yes/No** flag
- `GPS_Issue_Reasons` - short machine-readable codes (for analysts)
- `GPS_Issue_Description` - clear explanation in plain language
- `GPS_Province` / `GPS_District` - GPS-derived province/district based on admin polygons
- `Nearest_Point_KEY` / `Nearest_Point_Distance_m`
- `Close_another_village_point_KEY` / `Close_another_village_point_Distance_m`
- `Conflict_Village_Name` / `Conflict_Village_KEY` / `Conflict_Village_Distance_m`
""")

uploaded = st.file_uploader("Upload CSV file with GPS data", type=["csv"])
if uploaded is None:
    st.stop()

raw = uploaded.getvalue()
df = load_csv(raw)
lat_col = pick_column(df.columns, LAT_NAMES, None)
lon_col = pick_column(df.columns, LON_NAMES, None)

boundaries = load_boundaries()
boundary_ok = boundaries is not None and (boundaries["province"] or boundaries["district"])
required = ["Village", "KEY"] + (["Province", "District"] if boundary_ok else [])
missing = [c for c in required if c not in df.columns]
missing += [n for n, c in (("Latitude", lat_col), ("Longitude", lon_col)) if c is None]
if missing:
    st.error(f"Missing required columns: {', '.join(missing)}")
    st.info(f"Available columns: {', '.join(map(str, df.columns))}")
    st.stop()

if boundaries is None:
    st.warning("No admin boundary file found in the data/ folder, so the Province/District "
               "comparison was skipped. The GPS checks below still ran.")
elif not boundary_ok:
    st.error(f"Could not find province or district name columns in {boundaries['file']}. "
             f"Columns: {', '.join(boundaries['columns'])}. Set BOUNDARY_PROVINCE_COL and "
             "BOUNDARY_DISTRICT_COL at the top of app.py.")

params = core.GpsParams(
    near_distance_m=float(near_distance),
    cluster_radius_m=float(cluster_radius),
    min_cluster_points=int(min_cluster_points),
)
with st.spinner(f"Checking {len(df):,} points..."):
    result, full_csv, issues_csv = run_pipeline(raw, params, lat_col, lon_col, bool(boundary_ok))

if df["KEY"].duplicated().any():
    st.warning("Some KEY values are not unique, so nearest-point KEYs may be ambiguous.")

# ---------------------------------------------------------------- results
total = len(result)
accurate = int((result["GPS_Accurate"] == "Yes").sum())
has_admin = "Admin_Match_Status" in result.columns

st.subheader("Results")
c1, c2, c3 = st.columns(3)
c1.metric("Overall GPS accuracy", f"{accurate / total * 100:.1f}%", f"{accurate:,}/{total:,}")
c2.metric("Points with issues", f"{total - accurate:,}")
if has_admin:
    high = int((result["Admin_Match_Status"] == core.STATUS_HIGH).sum())
    c3.metric("Admin data match", f"{high / total * 100:.1f}%")
else:
    c3.metric("Admin data match", "N/A")

tab_issues, tab_admin, tab_download = st.tabs(["Flagged points", "Admin comparison", "Download"])

with tab_issues:
    if total - accurate:
        counts = (result.loc[result["GPS_Accurate"] == "No", "GPS_Issue_Reasons"]
                  .str.split(",").explode().value_counts())
        st.bar_chart(counts)
        cols = ["KEY", "Village", "GPS_Issue_Reasons", "GPS_Issue_Description",
                "Nearest_Point_KEY", "Nearest_Point_Distance_m", "Conflict_Village_Name"]
        flagged = result.loc[result["GPS_Accurate"] == "No", cols]
        st.dataframe(flagged.head(1000), width="stretch")
        if len(flagged) > 1000:
            st.caption(f"Showing the first 1,000 of {len(flagged):,}. Download the file for all.")
    else:
        st.success("All points passed the checks.")

with tab_admin:
    if not has_admin:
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
        st.dataframe(result.loc[status != core.STATUS_HIGH, cols].head(1000), width="stretch")

with tab_download:
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download full results", full_csv, "gps_admin_full_results.csv", "text/csv")
    if total - accurate:
        d2.download_button("Download issues only", issues_csv, "gps_issues_only.csv", "text/csv")
    reasons = result["GPS_Issue_Reasons"]
    summary = pd.DataFrame({
        "Metric": ["Total points", "Accurate GPS points", "GPS accuracy rate", "Points with GPS issues",
                   "Invalid coordinates", "Duplicates", "Outliers", "Village conflicts", "Points in clusters"],
        "Count": [total, accurate, f"{accurate / total * 100:.1f}%", total - accurate,
                  int(reasons.str.contains("INVALID").sum()), int(reasons.str.contains("DUPLICATE").sum()),
                  int(result["Is_Outlier"].sum()), int(result["Conflict_Village_Distance_m"].notna().sum()),
                  int(result["Is_In_Cluster"].sum())],
    })
    d3.download_button("Download summary", summary.to_csv(index=False).encode("utf-8-sig"),
                       "gps_analysis_summary.csv", "text/csv")
