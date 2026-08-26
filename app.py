import streamlit as st
import pandas as pd
import numpy as np
from geopy.geocoders import Nominatim
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import time
import chardet
import re
from difflib import SequenceMatcher

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# ---------------- Sidebar Parameters ----------------
st.sidebar.header("Parameters")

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

st.sidebar.header("Administrative Comparison")
similarity_threshold = st.sidebar.slider(
    "Name similarity threshold (%)", 70, 100, 85, 5,
    help="Minimum similarity percentage between provided and GPS-derived names"
)
enable_reverse_geocoding = st.sidebar.checkbox(
    "Enable GPS-based administrative lookup", value=True,
    help="This uses OpenStreetMap to get province/district from coordinates"
)
cache_results = st.sidebar.checkbox(
    "Cache GPS lookup results", value=True,
    help="Faster processing for repeated coordinates"
)
request_delay = st.sidebar.number_input(
    "Delay between geocoding requests (seconds)", min_value=0.0, value=0.2, step=0.1,
    help="Lower = faster, but may hit Nominatim rate limits (1 req/s recommended)."
)

# ---------------- Caching Setup ----------------
if 'gps_cache' not in st.session_state:
    st.session_state.gps_cache = {}

# ---------------- Encoding Detection ----------------
def detect_encoding(file):
    raw_data = file.read(10000)
    file.seek(0)
    result = chardet.detect(raw_data)
    return result['encoding']

def read_csv_with_encoding(uploaded_file):
    try:
        encoding = detect_encoding(uploaded_file)
        try:
            df = pd.read_csv(uploaded_file, encoding=encoding)
            st.sidebar.success(f"Detected encoding: {encoding}")
            return df
        except:
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'utf-16']
            for enc in encodings:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=enc)
                    st.sidebar.warning(f"Using fallback encoding: {enc}")
                    return df
                except:
                    continue
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='utf-8', errors='replace')
            st.sidebar.warning("Using UTF-8 with error replacement")
            return df
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None

# ---------------- String Similarity ----------------
def calculate_similarity(str1, str2):
    if pd.isna(str1) or pd.isna(str2):
        return 0
    str1 = str(str1).lower().strip()
    str2 = str(str2).lower().strip()
    if str1 == str2:
        return 100
    return SequenceMatcher(None, str1, str2).ratio() * 100

# ---------------- Reverse Geocoding ----------------
@st.cache_data(ttl=3600)
def reverse_geocode(lat, lon):
    try:
        geolocator = Nominatim(user_agent="gps_quality_check", timeout=10)
        location = geolocator.reverse((lat, lon), exactly_one=True, language='en')
        if location and location.raw:
            address = location.raw.get('address', {})
            province = address.get('state', address.get('province', ''))
            district = address.get('county', address.get('district', ''))
            village = address.get('village', address.get('town', address.get('city', '')))
            return {
                'gps_province': province if province else "Not Found",
                'gps_district': district if district else "Not Found",
                'gps_village': village if village else "Not Found",
                'full_address': location.address
            }
    except Exception as e:
        st.warning(f"Geocoding failed for ({lat}, {lon}): {str(e)}")
    return {
        'gps_province': "Not Found",
        'gps_district': "Not Found",
        'gps_village': "Not Found",
        'full_address': "Not Found"
    }

def get_gps_administration(lat, lon):
    if not enable_reverse_geocoding:
        return {
            'gps_province': "Not Enabled",
            'gps_district': "Not Enabled",
            'gps_village': "Not Enabled",
            'full_address': "Reverse geocoding disabled"
        }
    cache_key = f"{lat:.6f},{lon:.6f}"
    # Check session cache (per run)
    if cache_results and cache_key in st.session_state.gps_cache:
        return st.session_state.gps_cache[cache_key]
    # Check Streamlit's disk cache
    result = reverse_geocode(lat, lon)
    if cache_results:
        st.session_state.gps_cache[cache_key] = result
    return result

# ---------------- GPS Quality Functions (Optimised) ----------------
def find_nearest_points(df, lat, lon):
    """Return nearest distance and index using KDTree."""
    valid_mask = ~(np.isnan(lat) | np.isnan(lon) | (lat == 0) | (lon == 0))
    coords_rad = np.radians(np.column_stack([lat[valid_mask], lon[valid_mask]]))
    valid_indices = np.where(valid_mask)[0]
    n = len(df)
    nearest_dist = np.full(n, np.nan)
    nearest_idx = np.full(n, -1)
    if len(coords_rad) < 2:
        return nearest_dist, nearest_idx
    nn = NearestNeighbors(n_neighbors=2, metric='haversine', algorithm='ball_tree')
    nn.fit(coords_rad)
    distances, indices = nn.kneighbors(coords_rad)
    distances_m = distances[:, 1] * 6371000
    nearest_idx_global = valid_indices[indices[:, 1]]
    nearest_dist[valid_mask] = distances_m
    nearest_idx[valid_mask] = nearest_idx_global
    return nearest_dist, nearest_idx

def detect_village_conflicts_kdtree(df, lat, lon, near_threshold):
    """Detect points from different villages within near_threshold metres."""
    n = len(df)
    conflict_key = [''] * n
    conflict_name = [''] * n
    conflict_dist = [np.nan] * n
    valid_mask = ~(np.isnan(lat) | np.isnan(lon) | (lat == 0) | (lon == 0))
    coords_rad = np.radians(np.column_stack([lat[valid_mask], lon[valid_mask]]))
    valid_indices = np.where(valid_mask)[0]
    villages = df['Village'].values
    if len(coords_rad) < 2:
        return conflict_key, conflict_name, conflict_dist
    nn = NearestNeighbors(radius=near_threshold/6371000, metric='haversine', algorithm='ball_tree')
    nn.fit(coords_rad)
    neigh_dist, neigh_ind = nn.radius_neighbors(coords_rad, sort_results=True)
    for i, idx in enumerate(valid_indices):
        village_i = villages[idx]
        for j, dist_rad in zip(neigh_ind[i], neigh_dist[i]):
            if j == i:
                continue
            global_j = valid_indices[j]
            if villages[global_j] != village_i:
                conflict_key[idx] = df.iloc[global_j]['KEY']
                conflict_name[idx] = villages[global_j]
                conflict_dist[idx] = dist_rad * 6371000
                break
    return conflict_key, conflict_name, conflict_dist

def detect_outliers_within_village(df):
    df['Is_Outlier'] = False
    df['Distance_To_Village_Center_m'] = 0.0
    for village, group in df.groupby('Village'):
        if len(group) < 3:
            continue
        lat = group['Geopoint1-Latitude'].values
        lon = group['Geopoint1-Longitude'].values
        center_lat = np.median(lat)
        center_lon = np.median(lon)
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        c_lat = np.radians(center_lat)
        c_lon = np.radians(center_lon)
        dlat = lat_rad - c_lat
        dlon = lon_rad - c_lon
        a = np.sin(dlat/2)**2 + np.cos(c_lat) * np.cos(lat_rad) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        distances = 6371000 * c
        df.loc[group.index, 'Distance_To_Village_Center_m'] = distances
        q1, q3 = np.percentile(distances, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            upper_bound = q3 + outlier_threshold * iqr
            df.loc[group.index[distances > upper_bound], 'Is_Outlier'] = True
    return df

def detect_clusters(df):
    df['Is_In_Cluster'] = False
    df['Cluster_ID'] = -1
    valid_mask = (~df['Geopoint1-Latitude'].isna() & 
                   ~df['Geopoint1-Longitude'].isna() &
                   (df['Geopoint1-Latitude'] != 0) &
                   (df['Geopoint1-Longitude'] != 0))
    valid_coords = df.loc[valid_mask, ['Geopoint1-Latitude', 'Geopoint1-Longitude']]
    if len(valid_coords) < min_points_in_cluster:
        return df
    eps_deg = cluster_radius / 111000
    try:
        coords_rad = np.radians(valid_coords.values)
        clustering = DBSCAN(eps=eps_deg, min_samples=min_points_in_cluster, 
                           metric='haversine').fit(coords_rad)
        cluster_labels = clustering.labels_
        valid_indices = valid_coords.index
        df.loc[valid_indices, 'Cluster_ID'] = cluster_labels
        df.loc[valid_indices, 'Is_In_Cluster'] = cluster_labels != -1
    except Exception as e:
        st.warning(f"Cluster detection skipped: {str(e)}")
    return df

# ---------------- Administrative Comparison ----------------
def compare_administrative_data(df):
    st.subheader("🏛️ Administrative Data Comparison")
    # Initialise columns (always, even if not processing)
    df['GPS_Province'] = "Not Checked"
    df['GPS_District'] = "Not Checked"
    df['GPS_Village'] = "Not Checked"
    df['GPS_Full_Address'] = ""
    df['Admin_Similarity_Province'] = 0.0
    df['Admin_Similarity_District'] = 0.0
    df['Admin_Similarity_Village'] = 0.0
    df['Admin_Match_Status'] = "Not Checked"

    if not enable_reverse_geocoding:
        st.warning("Reverse geocoding is disabled. Administrative comparison skipped.")
        return df

    progress_bar = st.progress(0)
    status_text = st.empty()
    total_rows = len(df)

    for idx, row in df.iterrows():
        if idx % 10 == 0:
            progress = (idx + 1) / total_rows
            progress_bar.progress(progress)
            status_text.text(f"Processing administrative lookup {idx + 1}/{total_rows}...")

        lat = row['Geopoint1-Latitude']
        lon = row['Geopoint1-Longitude']
        if pd.isna(lat) or pd.isna(lon) or lat == 0 or lon == 0:
            continue

        # Check cache before calling geocoder; if cached, no delay
        cache_key = f"{lat:.6f},{lon:.6f}"
        if cache_results and cache_key in st.session_state.gps_cache:
            gps_data = st.session_state.gps_cache[cache_key]
        else:
            gps_data = get_gps_administration(lat, lon)
            if enable_reverse_geocoding:
                time.sleep(request_delay)  # only sleep after actual network request

        df.loc[idx, 'GPS_Province'] = gps_data['gps_province']
        df.loc[idx, 'GPS_District'] = gps_data['gps_district']
        df.loc[idx, 'GPS_Village'] = gps_data['gps_village']
        df.loc[idx, 'GPS_Full_Address'] = gps_data['full_address']

        province_sim = calculate_similarity(row['Province'], gps_data['gps_province'])
        district_sim = calculate_similarity(row['District'], gps_data['gps_district'])
        village_sim = calculate_similarity(row['Village'], gps_data['gps_village'])

        df.loc[idx, 'Admin_Similarity_Province'] = province_sim
        df.loc[idx, 'Admin_Similarity_District'] = district_sim
        df.loc[idx, 'Admin_Similarity_Village'] = village_sim

        if gps_data['gps_province'] == "Not Found":
            df.loc[idx, 'Admin_Match_Status'] = "GPS Data Not Found"
        elif (province_sim >= similarity_threshold and 
              district_sim >= similarity_threshold and 
              village_sim >= similarity_threshold):
            df.loc[idx, 'Admin_Match_Status'] = "High Match"
        elif (province_sim >= similarity_threshold and 
              district_sim >= similarity_threshold):
            df.loc[idx, 'Admin_Match_Status'] = "Province-District Match"
        elif province_sim >= similarity_threshold:
            df.loc[idx, 'Admin_Match_Status'] = "Province Match Only"
        else:
            df.loc[idx, 'Admin_Match_Status'] = "Low Match"

    progress_bar.progress(1.0)
    status_text.text("✅ Administrative comparison complete!")
    return df

# ---------------- GPS Quality Assessment (Vectorised where possible) ----------------
def check_gps_quality(df):
    # Initialise columns
    df['GPS_Issue_Reasons'] = ''
    df['GPS_Issue_Description'] = ''

    # Invalid coordinates
    lat = df['Geopoint1-Latitude']
    lon = df['Geopoint1-Longitude']
    invalid = (lat.isna() | lon.isna() | (lat == 0) | (lon == 0) | 
               (abs(lat) > 90) | (abs(lon) > 180))
    df.loc[invalid, 'GPS_Issue_Reasons'] += 'INVALID,'
    df.loc[invalid, 'GPS_Issue_Description'] += 'Missing, zero, or invalid coordinates; '

    # Too close to another point (duplicate)
    dup = df['Nearest_Point_Distance_m'] <= near_distance_threshold
    dup = dup.fillna(False)
    df.loc[dup, 'GPS_Issue_Reasons'] += 'DUPLICATE,'
    df.loc[dup, 'GPS_Issue_Description'] += 'Too close to another point; '

    # Outlier
    out = df['Is_Outlier']
    df.loc[out, 'GPS_Issue_Reasons'] += 'OUTLIER,'
    df.loc[out, 'GPS_Issue_Description'] += 'Outlier within village; '

    # Village conflict
    conf = df['Conflict_Village_Distance_m'].notna()
    df.loc[conf, 'GPS_Issue_Reasons'] += 'CONFLICT,'
    df.loc[conf, 'GPS_Issue_Description'] += 'Too close to point from different village; '

    # Cluster
    clust = df['Is_In_Cluster']
    df.loc[clust, 'GPS_Issue_Reasons'] += 'CLUSTER,'
    df.loc[clust, 'GPS_Issue_Description'] += 'Part of dense point cluster; '

    # Admin mismatch (if column exists)
    if 'Admin_Match_Status' in df.columns:
        admin_bad = (df['Admin_Match_Status'].str.contains('Low Match', na=False) |
                     df['Admin_Match_Status'].str.contains('Not Found', na=False))
        df.loc[admin_bad, 'GPS_Issue_Reasons'] += 'ADMIN_MISMATCH,'
        df.loc[admin_bad, 'GPS_Issue_Description'] += 'Administrative data mismatch; '

    # Clean up trailing commas
    df['GPS_Issue_Reasons'] = df['GPS_Issue_Reasons'].str.rstrip(',')
    df['GPS_Issue_Description'] = df['GPS_Issue_Description'].str.rstrip('; ')

    # Set NONE where no issues
    no_issues = df['GPS_Issue_Reasons'] == ''
    df.loc[no_issues, 'GPS_Issue_Reasons'] = 'NONE'
    df.loc[no_issues, 'GPS_Issue_Description'] = 'No issues detected'

    df['GPS_Accurate'] = df['GPS_Issue_Reasons'] == 'NONE'
    return df

# ---------------- Main App ----------------
st.title("📍 GPS Quality & Administrative Data Check")

st.markdown("""
This app analyses GPS accuracy and compares provided administrative data with GPS-derived information.
""")

uploaded_file = st.file_uploader("Upload CSV file with GPS data", type=["csv"])

if uploaded_file is not None:
    with st.spinner("Reading CSV file..."):
        df = read_csv_with_encoding(uploaded_file)
    
    if df is not None:
        st.success(f"✅ Successfully loaded {len(df)} records")
        
        with st.expander("📋 Data Preview", expanded=True):
            st.dataframe(df.head())
        
        required_columns = ['Province', 'District', 'Village', 'Geopoint1-Latitude', 'Geopoint1-Longitude', 'KEY']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"❌ Missing required columns: {', '.join(missing_columns)}")
            st.info(f"Available columns: {', '.join(df.columns.tolist())}")
        else:
            st.subheader("Processing Options")
            col1, col2 = st.columns(2)
            with col1:
                process_gps = st.checkbox("Perform GPS Quality Analysis", value=True)
            with col2:
                process_admin = st.checkbox("Compare Administrative Data", value=True)
            
            if st.button("🚀 Start Complete Analysis", type="primary"):
                tab1, tab2, tab3, tab4 = st.tabs(["📊 GPS Analysis", "🏛️ Admin Comparison", "📈 Results", "💾 Download"])
                
                # Always initialise columns that might be used later
                df['Nearest_Point_Distance_m'] = np.nan
                df['Nearest_Point_KEY'] = ''
                df['Is_Outlier'] = False
                df['Distance_To_Village_Center_m'] = 0.0
                df['Is_In_Cluster'] = False
                df['Cluster_ID'] = -1
                df['Conflict_Village_KEY'] = ''
                df['Conflict_Village_Name'] = ''
                df['Conflict_Village_Distance_m'] = np.nan
                
                with tab1:
                    if process_gps:
                        st.subheader("GPS Quality Analysis")
                        with st.spinner("Processing GPS quality..."):
                            lat = df['Geopoint1-Latitude'].values
                            lon = df['Geopoint1-Longitude'].values
                            
                            # Nearest points
                            nearest_dist, nearest_idx = find_nearest_points(df, lat, lon)
                            df['Nearest_Point_Distance_m'] = nearest_dist
                            df['Nearest_Point_KEY'] = [df.iloc[int(idx)]['KEY'] if idx != -1 else '' for idx in nearest_idx]
                            
                            # Outliers
                            df = detect_outliers_within_village(df)
                            
                            # Clusters
                            df = detect_clusters(df)
                            
                            # Village conflicts
                            conflict_key, conflict_name, conflict_dist = detect_village_conflicts_kdtree(
                                df, lat, lon, near_distance_threshold
                            )
                            df['Conflict_Village_KEY'] = conflict_key
                            df['Conflict_Village_Name'] = conflict_name
                            df['Conflict_Village_Distance_m'] = conflict_dist
                            
                            st.success("✅ GPS quality analysis complete!")
                
                with tab2:
                    if process_admin:
                        st.subheader("Administrative Data Comparison")
                        st.info("⚠️ Note: Reverse geocoding requires internet and may be rate-limited. Large datasets will take longer.")
                        df = compare_administrative_data(df)
                        
                        st.subheader("Comparison Results")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            high_match = (df['Admin_Match_Status'] == 'High Match').sum()
                            st.metric("High Matches", high_match)
                        with col2:
                            province_match = (df['Admin_Match_Status'] == 'Province Match Only').sum()
                            st.metric("Province Matches", province_match)
                        with col3:
                            low_match = (df['Admin_Match_Status'] == 'Low Match').sum()
                            st.metric("Low Matches", low_match)
                        with col4:
                            not_found = (df['Admin_Match_Status'] == 'GPS Data Not Found').sum()
                            st.metric("GPS Data Not Found", not_found)
                        
                        st.subheader("Sample Comparisons")
                        comparison_cols = ['KEY', 'Province', 'GPS_Province', 'Admin_Similarity_Province',
                                         'District', 'GPS_District', 'Admin_Similarity_District',
                                         'Admin_Match_Status']
                        st.dataframe(df[comparison_cols].head(10))
                    else:
                        # If admin not processed, still set status
                        df['Admin_Match_Status'] = "Not Checked"
                
                with tab3:
                    st.subheader("Final Results")
                    df = check_gps_quality(df)
                    
                    col1, col2, col3 = st.columns(3)
                    accurate_count = df['GPS_Accurate'].sum()
                    total_count = len(df)
                    accuracy_percent = (accurate_count / total_count * 100) if total_count > 0 else 0
                    
                    with col1:
                        st.metric("Overall GPS Accuracy", f"{accuracy_percent:.1f}%", 
                                 f"{accurate_count}/{total_count}")
                    with col2:
                        if 'Admin_Match_Status' in df.columns:
                            admin_match = (df['Admin_Match_Status'].str.contains('Match', na=False)).sum()
                            admin_percent = (admin_match / total_count * 100) if total_count > 0 else 0
                            st.metric("Admin Data Match", f"{admin_percent:.1f}%")
                        else:
                            st.metric("Admin Data Match", "N/A")
                    with col3:
                        issue_count = total_count - accurate_count
                        st.metric("Points with Issues", issue_count)
                    
                    st.subheader("Issue Breakdown")
                    if issue_count > 0:
                        all_issues = df[df['GPS_Issue_Reasons'] != 'NONE']['GPS_Issue_Reasons'].str.split(',').explode()
                        issue_counts = all_issues.value_counts()
                        st.bar_chart(issue_counts)
                    else:
                        st.success("🎉 All points are accurate!")
                    
                    st.subheader("Processed Data Sample")
                    display_cols = ['KEY', 'Village', 'GPS_Accurate', 'GPS_Issue_Reasons', 
                                  'Admin_Match_Status', 'Nearest_Point_Distance_m']
                    st.dataframe(df[display_cols].head(10))
                
                with tab4:
                    st.subheader("Download Results")
                    csv = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.download_button(
                            label="📥 Download Full Results",
                            data=csv,
                            file_name="gps_admin_full_results.csv",
                            mime="text/csv"
                        )
                    with col2:
                        issues_df = df[df['GPS_Accurate'] == False]
                        if not issues_df.empty:
                            issues_csv = issues_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                            st.download_button(
                                label="📥 Download Issues Only",
                                data=issues_csv,
                                file_name="gps_issues_only.csv",
                                mime="text/csv"
                            )
                    with col3:
                        summary_data = {
                            'Metric': ['Total Points', 'Accurate GPS Points', 'GPS Accuracy Rate',
                                      'Points with GPS Issues', 'High Admin Matches',
                                      'Low Admin Matches', 'GPS Data Not Found',
                                      'Outliers Detected', 'Village Conflicts', 'Points in Clusters'],
                            'Count': [total_count, accurate_count, f"{accuracy_percent:.1f}%",
                                     issue_count, 
                                     (df['Admin_Match_Status'] == 'High Match').sum() if 'Admin_Match_Status' in df.columns else 0,
                                     (df['Admin_Match_Status'] == 'Low Match').sum() if 'Admin_Match_Status' in df.columns else 0,
                                     (df['Admin_Match_Status'] == 'GPS Data Not Found').sum() if 'Admin_Match_Status' in df.columns else 0,
                                     df['Is_Outlier'].sum(), 
                                     (df['Conflict_Village_Distance_m'] <= near_distance_threshold).sum(),
                                     df['Is_In_Cluster'].sum()]
                        }
                        summary_df = pd.DataFrame(summary_data)
                        summary_csv = summary_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                        st.download_button(
                            label="📥 Download Summary",
                            data=summary_csv,
                            file_name="gps_analysis_summary.csv",
                            mime="text/csv"
                        )
    else:
        st.error("Failed to read the CSV file. Please check the file format.")
else:
    st.info("📁 Please upload a CSV file to begin processing")

st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 2px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #f0f2f6; border-radius: 4px 4px 0px 0px; gap: 1px; padding-top: 10px; padding-bottom: 10px; }
    .stTabs [aria-selected="true"] { background-color: #4CAF50; color: white; }
</style>
""", unsafe_allow_html=True)
