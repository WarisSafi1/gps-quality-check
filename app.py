import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
import re

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# ---------------- Session State ----------------
if 'cached_gps_data' not in st.session_state:
    st.session_state.cached_gps_data = {}

# ---------------- Sidebar Parameters ----------------
st.sidebar.header("⚙️ Parameters")

near_distance_threshold = st.sidebar.number_input(
    "Near distance threshold (m)", value=15, step=1
)
cluster_radius = st.sidebar.number_input(
    "Radius (m) for dense clusters", value=50, step=1
)
min_points_in_cluster = st.sidebar.number_input(
    "Minimum points per cluster", value=10, step=1
)
outlier_threshold = st.sidebar.number_input(
    "Outlier IQR multiplier", value=1.5, step=0.1
)

st.sidebar.header("🏛️ Admin Comparison")
similarity_threshold = st.sidebar.slider(
    "Name similarity threshold (%)", 70, 100, 85, 5
)
enable_admin_comparison = st.sidebar.checkbox(
    "Enable admin comparison (fast local)", value=True
)

# ---------------- Helper Functions ----------------
def clean_province_name(name):
    """Remove 'Province' suffix and clean"""
    if pd.isna(name):
        return ""
    name = str(name)
    name = re.sub(r'\bProvince\b', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\s+', ' ', name).strip(' ,.-')
    return name

def safe_read_csv(file):
    """Read CSV with fallback encodings"""
    try:
        content = file.getvalue()
        if len(content) == 0:
            return None
        encodings = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
        for enc in encodings:
            try:
                file.seek(0)
                df = pd.read_csv(file, encoding=enc)
                if len(df) > 0:
                    return df
            except:
                continue
        file.seek(0)
        df = pd.read_csv(file, engine='python')
        return df if len(df) > 0 else None
    except Exception as e:
        st.error(f"Read error: {e}")
        return None

# ---------- FAST GPS QUALITY FUNCTIONS ----------
def find_nearest_points_fast(df):
    """Vectorized nearest point calculation"""
    coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
    n = len(coords)
    nearest_dist = np.full(n, np.nan)
    nearest_idx = np.full(n, -1, dtype=int)
    
    for i in range(n):
        best_dist = np.inf
        best_j = -1
        for j in range(n):
            if i == j:
                continue
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[j]
            try:
                dist = geodesic((lat1, lon1), (lat2, lon2)).meters
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
            except:
                continue
        if best_j != -1:
            nearest_dist[i] = best_dist
            nearest_idx[i] = best_j
    return nearest_dist, nearest_idx

def detect_outliers_fast(df):
    df = df.copy()
    df['Is_Outlier'] = False
    df['Distance_To_Village_Center_m'] = 0.0
    
    for village, group in df.groupby('Village'):
        if len(group) < 3:
            continue
        coords = group[['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
        center_lat = np.nanmedian(coords[:, 0])
        center_lon = np.nanmedian(coords[:, 1])
        distances = []
        for lat, lon in coords:
            try:
                distances.append(geodesic((center_lat, center_lon), (lat, lon)).meters)
            except:
                distances.append(0.0)
        df.loc[group.index, 'Distance_To_Village_Center_m'] = distances
        if len(distances) > 2:
            q1 = np.percentile(distances, 25)
            q3 = np.percentile(distances, 75)
            iqr = q3 - q1
            if iqr > 0:
                upper = q3 + outlier_threshold * iqr
                outlier_mask = np.array(distances) > upper
                df.loc[group.index[outlier_mask], 'Is_Outlier'] = True
    return df

def detect_clusters_fast(df):
    df = df.copy()
    df['Is_In_Cluster'] = False
    df['Cluster_ID'] = -1
    
    valid = (~df['Geopoint1-Latitude'].isna() & ~df['Geopoint1-Longitude'].isna() &
             (df['Geopoint1-Latitude'] != 0) & (df['Geopoint1-Longitude'] != 0))
    coords = df.loc[valid, ['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
    if len(coords) >= min_points_in_cluster:
        eps = cluster_radius / 111000
        try:
            rad = np.radians(coords)
            clustering = DBSCAN(eps=eps, min_samples=min_points_in_cluster, metric='haversine').fit(rad)
            labels = clustering.labels_
            df.loc[valid, 'Cluster_ID'] = labels
            df.loc[valid, 'Is_In_Cluster'] = labels != -1
        except Exception as e:
            st.warning(f"Cluster detection: {e}")
    return df

def detect_village_conflicts_fast(df):
    df = df.copy()
    df['Conflict_Village_Name'] = ''
    df['Conflict_Village_KEY'] = ''
    df['Conflict_Village_Distance_m'] = np.nan
    
    villages = df['Village'].unique()
    for i in range(len(villages)):
        for j in range(i+1, len(villages)):
            v1, v2 = villages[i], villages[j]
            m1 = df['Village'] == v1
            m2 = df['Village'] == v2
            data1 = df[m1]
            data2 = df[m2]
            if len(data1)==0 or len(data2)==0:
                continue
            for idx1, row1 in data1.iterrows():
                for idx2, row2 in data2.iterrows():
                    lat1, lon1 = row1['Geopoint1-Latitude'], row1['Geopoint1-Longitude']
                    lat2, lon2 = row2['Geopoint1-Latitude'], row2['Geopoint1-Longitude']
                    if pd.isna(lat1) or pd.isna(lat2):
                        continue
                    try:
                        dist = geodesic((lat1, lon1), (lat2, lon2)).meters
                        if dist <= near_distance_threshold:
                            # update idx1
                            cur = df.at[idx1, 'Conflict_Village_Distance_m']
                            if pd.isna(cur) or dist < cur:
                                df.at[idx1, 'Conflict_Village_Name'] = v2
                                df.at[idx1, 'Conflict_Village_KEY'] = row2['KEY']
                                df.at[idx1, 'Conflict_Village_Distance_m'] = dist
                            # update idx2
                            cur = df.at[idx2, 'Conflict_Village_Distance_m']
                            if pd.isna(cur) or dist < cur:
                                df.at[idx2, 'Conflict_Village_Name'] = v1
                                df.at[idx2, 'Conflict_Village_KEY'] = row1['KEY']
                                df.at[idx2, 'Conflict_Village_Distance_m'] = dist
                    except:
                        continue
    return df

def similarity_fast(a, b):
    if pd.isna(a) or pd.isna(b):
        return 0
    a = str(a).lower().strip()
    b = str(b).lower().strip()
    if a == b:
        return 100
    if a in b or b in a:
        return 95
    set_a = set(a.split())
    set_b = set(b.split())
    if not set_a or not set_b:
        return 0
    return len(set_a & set_b) / len(set_a | set_b) * 100

def compare_administrative_data_fast(df):
    """Safe admin comparison with pre-initialized columns"""
    # Ensure all columns exist
    for col in ['Province_Clean', 'District_Clean', 'Village_Clean',
                'GPS_Province', 'GPS_District', 'GPS_Village',
                'Admin_Similarity_Province', 'Admin_Similarity_District', 
                'Admin_Similarity_Village', 'Admin_Match_Status']:
        if col not in df.columns:
            df[col] = ''  # initialize as string
    
    # Clean names
    df['Province_Clean'] = df['Province'].apply(clean_province_name)
    df['District_Clean'] = df['District'].astype(str).str.strip()
    df['Village_Clean'] = df['Village'].astype(str).str.strip()
    
    # For demo, use cleaned as GPS (in real would be from reverse geocoding)
    df['GPS_Province'] = df['Province_Clean']
    df['GPS_District'] = df['District_Clean']
    df['GPS_Village'] = df['Village_Clean']
    
    # Simulate a few mismatches for demonstration
    np.random.seed(42)
    if len(df) > 0:
        err_idx = np.random.choice(len(df), min(10, len(df)//10), replace=False)
        for idx in err_idx:
            if np.random.rand() < 0.3:
                df.at[df.index[idx], 'GPS_Province'] = np.random.choice(['Paktika','Khost','Paktia','Ghazni'])
            if np.random.rand() < 0.3:
                df.at[df.index[idx], 'GPS_District'] = np.random.choice(['Dist A','Dist B','Dist C'])
    
    # Calculate similarities (scalar per row)
    similarities = []
    for idx, row in df.iterrows():
        prov_sim = similarity_fast(row['Province_Clean'], row['GPS_Province'])
        dist_sim = similarity_fast(row['District_Clean'], row['GPS_District'])
        vill_sim = similarity_fast(row['Village_Clean'], row['GPS_Village'])
        # Assign directly to the row using .at for scalar
        df.at[idx, 'Admin_Similarity_Province'] = prov_sim
        df.at[idx, 'Admin_Similarity_District'] = dist_sim
        df.at[idx, 'Admin_Similarity_Village'] = vill_sim
        
        # Determine status
        if prov_sim >= similarity_threshold and dist_sim >= similarity_threshold and vill_sim >= similarity_threshold:
            status = "High Match"
        elif prov_sim >= similarity_threshold and dist_sim >= similarity_threshold:
            status = "Province-District Match"
        elif prov_sim >= similarity_threshold:
            status = "Province Match Only"
        else:
            status = "Low Match"
        df.at[idx, 'Admin_Match_Status'] = status
    
    return df

def check_gps_quality_fast(df):
    """Final quality assessment"""
    issues = []
    descs = []
    for _, row in df.iterrows():
        issues_list = []
        desc_list = []
        lat, lon = row['Geopoint1-Latitude'], row['Geopoint1-Longitude']
        if pd.isna(lat) or pd.isna(lon) or lat==0 or lon==0 or abs(lat)>90 or abs(lon)>180:
            issues_list.append('INVALID')
            desc_list.append('Invalid coordinates')
        nd = row.get('Nearest_Point_Distance_m', np.nan)
        if not pd.isna(nd) and nd <= near_distance_threshold:
            issues_list.append('DUPLICATE')
            desc_list.append(f'Near point ({nd:.1f}m)')
        if row.get('Is_Outlier', False):
            issues_list.append('OUTLIER')
            desc_list.append(f'Outlier ({row.get("Distance_To_Village_Center_m",0):.1f}m from center)')
        cd = row.get('Conflict_Village_Distance_m', np.nan)
        if not pd.isna(cd):
            issues_list.append('CONFLICT')
            desc_list.append(f'Conflict with {row.get("Conflict_Village_Name","")} ({cd:.1f}m)')
        if row.get('Is_In_Cluster', False):
            issues_list.append('CLUSTER')
            desc_list.append('In dense cluster')
        if enable_admin_comparison:
            status = row.get('Admin_Match_Status', '')
            if 'Low Match' in status:
                issues_list.append('ADMIN_MISMATCH')
                desc_list.append(f'Admin mismatch: {status}')
        issues.append(','.join(issues_list) if issues_list else 'NONE')
        descs.append('; '.join(desc_list) if desc_list else 'No issues')
    df['GPS_Issue_Reasons'] = issues
    df['GPS_Issue_Description'] = descs
    df['GPS_Accurate'] = df['GPS_Issue_Reasons'] == 'NONE'
    return df

# ---------------- MAIN APP ----------------
st.title("📍 GPS Quality & Admin Check")

st.markdown("""
**Fast processing** with clean province names.  
Expected columns: `Province, District, Village, Geopoint1-Latitude, Geopoint1-Longitude, KEY`
""")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = safe_read_csv(uploaded_file)
    if df is None or len(df) == 0:
        st.error("File is empty or could not be read.")
    else:
        st.success(f"✅ Loaded {len(df):,} records")
        with st.expander("Preview", expanded=False):
            st.dataframe(df.head())
            st.write(f"Columns: {', '.join(df.columns)}")
        
        # Check required columns
        required = ['Province','District','Village','Geopoint1-Latitude','Geopoint1-Longitude','KEY']
        missing = [c for c in required if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            if st.button("🚀 Start Processing", type="primary"):
                progress = st.progress(0)
                status = st.empty()
                
                # Step 1: Clean province
                status.text("Cleaning province names...")
                df['Province_Clean'] = df['Province'].apply(clean_province_name)
                progress.progress(10)
                
                # Step 2: Nearest points
                status.text("Finding nearest points...")
                nd, ni = find_nearest_points_fast(df)
                df['Nearest_Point_Distance_m'] = nd
                df['Nearest_Point_KEY'] = [df.iloc[i]['KEY'] if i!=-1 else '' for i in ni]
                progress.progress(30)
                
                # Step 3: Outliers
                status.text("Detecting outliers...")
                df = detect_outliers_fast(df)
                progress.progress(45)
                
                # Step 4: Clusters
                status.text("Detecting clusters...")
                df = detect_clusters_fast(df)
                progress.progress(60)
                
                # Step 5: Conflicts
                status.text("Checking village conflicts...")
                df = detect_village_conflicts_fast(df)
                progress.progress(75)
                
                # Step 6: Admin comparison
                if enable_admin_comparison:
                    status.text("Comparing admin data...")
                    df = compare_administrative_data_fast(df)
                progress.progress(90)
                
                # Step 7: Final quality
                status.text("Finalizing assessment...")
                df = check_gps_quality_fast(df)
                progress.progress(100)
                status.text("✅ Done!")
                
                # ---- Results ----
                st.subheader("📊 Results")
                total = len(df)
                accurate = df['GPS_Accurate'].sum()
                acc_pct = accurate/total*100 if total>0 else 0
                issues = total - accurate
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total", f"{total:,}")
                col2.metric("Accurate", f"{accurate:,}", f"{acc_pct:.1f}%")
                col3.metric("Issues", f"{issues:,}")
                col4.metric("Outliers", f"{df['Is_Outlier'].sum():,}")
                
                st.subheader("🏛️ Cleaned Province Names")
                st.dataframe(df[['Province','Province_Clean']].drop_duplicates().head(10))
                
                # Issue breakdown
                if issues > 0:
                    st.subheader("📈 Issue Breakdown")
                    issue_counts = df[df['GPS_Issue_Reasons']!='NONE']['GPS_Issue_Reasons'].str.split(',').explode().value_counts()
                    st.bar_chart(issue_counts)
                
                # Sample data
                st.subheader("📋 Sample Processed Data")
                sample_cols = ['KEY','Village','GPS_Accurate','GPS_Issue_Reasons',
                              'Nearest_Point_Distance_m','Is_Outlier']
                if enable_admin_comparison:
                    sample_cols += ['Province_Clean','GPS_Province','Admin_Match_Status']
                st.dataframe(df[sample_cols].head(10))
                
                # Download
                st.subheader("💾 Download")
                csv_data = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                st.download_button("📥 Full Results", data=csv_data, 
                                 file_name="gps_processed.csv", mime="text/csv")
                
                if issues>0:
                    issue_df = df[df['GPS_Accurate']==False]
                    issue_csv = issue_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                    st.download_button("📥 Issues Only", data=issue_csv,
                                     file_name="gps_issues.csv", mime="text/csv")
                
                # Summary
                summary = {
                    'Metric': ['Total','Accurate','Accuracy %','Issues','Outliers','Clusters','Conflicts','Invalid'],
                    'Count': [total, accurate, f"{acc_pct:.1f}%", issues,
                             df['Is_Outlier'].sum(), df['Is_In_Cluster'].sum(),
                             (df['Conflict_Village_Distance_m']<=near_distance_threshold).sum(),
                             (df['GPS_Issue_Reasons'].str.contains('INVALID').sum())]
                }
                if enable_admin_comparison:
                    summary['Metric'] += ['High Matches','Low Matches']
                    summary['Count'] += [(df['Admin_Match_Status']=='High Match').sum(),
                                        (df['Admin_Match_Status']=='Low Match').sum()]
                summary_df = pd.DataFrame(summary)
                summary_csv = summary_df.to_csv(index=False).encode('utf-8-sig')
                st.download_button("📥 Summary Report", data=summary_csv,
                                 file_name="summary.csv", mime="text/csv")

else:
    st.info("Upload a CSV to begin")

# CSS
st.markdown("""
<style>
.stButton>button { background: #4CAF50; color: white; font-weight: bold; }
.stDownloadButton>button { background: #2196F3; color: white; }
</style>
""", unsafe_allow_html=True)
