import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from geopy.geocoders import Nominatim
from sklearn.cluster import DBSCAN
import time
import chardet
import re
from difflib import SequenceMatcher

st.set_page_config(page_title="GPS Quality Check", layout="wide")

# ---------------- Sidebar Parameters ----------------
st.sidebar.header("Parameters")

# GPS Quality Parameters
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

# Administrative Comparison Parameters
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

# ---------------- Caching Setup ----------------
if 'gps_cache' not in st.session_state:
    st.session_state.gps_cache = {}

# ---------------- Encoding Detection ----------------
def detect_encoding(file):
    """Detect file encoding automatically"""
    raw_data = file.read(10000)
    file.seek(0)
    result = chardet.detect(raw_data)
    return result['encoding']

def read_csv_with_encoding(uploaded_file):
    """Read CSV with automatic encoding detection"""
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
    """Calculate similarity percentage between two strings"""
    if pd.isna(str1) or pd.isna(str2):
        return 0
    str1 = str(str1).lower().strip()
    str2 = str(str2).lower().strip()
    
    # Exact match
    if str1 == str2:
        return 100
    
    # Partial match
    return SequenceMatcher(None, str1, str2).ratio() * 100

def normalize_name(name):
    """Normalize administrative names for comparison"""
    if pd.isna(name):
        return ""
    name = str(name).lower().strip()
    # Remove common suffixes
    name = re.sub(r'\b(district|province|village|town|city|county)\b', '', name)
    # Remove extra spaces and special characters
    name = re.sub(r'[^\w\s]', '', name)
    name = ' '.join(name.split())
    return name

# ---------------- Reverse Geocoding ----------------
@st.cache_data(ttl=3600)  # Cache for 1 hour
def reverse_geocode(lat, lon):
    """Get administrative information from coordinates using Nominatim"""
    try:
        geolocator = Nominatim(user_agent="gps_quality_check", timeout=10)
        location = geolocator.reverse((lat, lon), exactly_one=True, language='en')
        
        if location and location.raw:
            address = location.raw.get('address', {})
            
            # Extract administrative levels (varies by country)
            province = address.get('state', address.get('province', ''))
            district = address.get('county', address.get('district', ''))
            village = address.get('village', address.get('town', address.get('city', '')))
            
            # Clean up the names
            province = province if province else "Not Found"
            district = district if district else "Not Found"
            village = village if village else "Not Found"
            
            return {
                'gps_province': province,
                'gps_district': district,
                'gps_village': village,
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
    """Get GPS-based administrative info with caching"""
    if not enable_reverse_geocoding:
        return {
            'gps_province': "Not Enabled",
            'gps_district': "Not Enabled",
            'gps_village': "Not Enabled",
            'full_address': "Reverse geocoding disabled"
        }
    
    # Use caching if enabled
    cache_key = f"{lat:.6f},{lon:.6f}"
    if cache_results and cache_key in st.session_state.gps_cache:
        return st.session_state.gps_cache[cache_key]
    
    # Get from geocoder
    result = reverse_geocode(lat, lon)
    
    # Cache the result
    if cache_results:
        st.session_state.gps_cache[cache_key] = result
    
    return result

# ---------------- GPS Quality Functions ----------------
def calculate_distance_matrix(df):
    """Calculate distance matrix between all points efficiently"""
    coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
    n = len(coords)
    distances = np.full((n, n), np.nan)
    
    for i in range(n):
        for j in range(i + 1, n):
            try:
                if not (np.isnan(coords[i][0]) or np.isnan(coords[i][1]) or 
                        np.isnan(coords[j][0]) or np.isnan(coords[j][1])):
                    dist = geodesic(coords[i], coords[j]).meters
                    distances[i, j] = dist
                    distances[j, i] = dist
            except:
                continue
    return distances

def find_nearest_points(df, distance_matrix):
    """Find nearest points and their distances"""
    nearest_distances = []
    nearest_indices = []
    
    n = len(df)
    for i in range(n):
        valid_distances = [distance_matrix[i, j] for j in range(n) 
                          if j != i and not np.isnan(distance_matrix[i, j])]
        if valid_distances:
            min_idx = np.nanargmin([distance_matrix[i, j] if j != i else np.inf for j in range(n)])
            nearest_distances.append(distance_matrix[i, min_idx])
            nearest_indices.append(min_idx)
        else:
            nearest_distances.append(np.nan)
            nearest_indices.append(-1)
    
    return nearest_distances, nearest_indices

def detect_outliers_within_village(df):
    """Detect outliers within each village using IQR method"""
    df['Is_Outlier'] = False
    df['Distance_To_Village_Center_m'] = 0.0
    
    for village in df['Village'].unique():
        village_mask = df['Village'] == village
        village_data = df[village_mask]
        
        if len(village_data) < 3:
            continue
            
        center_lat = village_data['Geopoint1-Latitude'].median()
        center_lon = village_data['Geopoint1-Longitude'].median()
        
        distances = []
        for idx, row in village_data.iterrows():
            try:
                dist = geodesic((center_lat, center_lon), 
                               (row['Geopoint1-Latitude'], row['Geopoint1-Longitude'])).meters
                distances.append(dist)
                df.loc[idx, 'Distance_To_Village_Center_m'] = dist
            except:
                distances.append(0)
                df.loc[idx, 'Distance_To_Village_Center_m'] = 0
        
        if len(distances) > 0:
            q1 = np.percentile(distances, 25)
            q3 = np.percentile(distances, 75)
            iqr = q3 - q1
            
            if iqr > 0:
                upper_bound = q3 + outlier_threshold * iqr
                outlier_mask = [d > upper_bound for d in distances]
                outlier_indices = village_data.index[outlier_mask]
                df.loc[outlier_indices, 'Is_Outlier'] = True
    
    return df

def detect_clusters(df):
    """Detect dense clusters using DBSCAN"""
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

def detect_village_conflicts(df, distance_matrix):
    """Detect points from different villages that are too close"""
    df['Close_another_village_point_KEY'] = ''
    df['Close_another_village_point_Distance_m'] = np.nan
    df['Conflict_Village_Name'] = ''
    df['Conflict_Village_KEY'] = ''
    df['Conflict_Village_Distance_m'] = np.nan
    
    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            if (not np.isnan(distance_matrix[i, j]) and 
                distance_matrix[i, j] <= near_distance_threshold):
                
                village_i = df.iloc[i]['Village']
                village_j = df.iloc[j]['Village']
                
                if str(village_i) != str(village_j):
                    if (np.isnan(df.iloc[i]['Conflict_Village_Distance_m']) or 
                        distance_matrix[i, j] < df.iloc[i]['Conflict_Village_Distance_m']):
                        df.loc[df.index[i], 'Conflict_Village_Name'] = village_j
                        df.loc[df.index[i], 'Conflict_Village_KEY'] = df.iloc[j]['KEY']
                        df.loc[df.index[i], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]
                    
                    if (np.isnan(df.iloc[j]['Conflict_Village_Distance_m']) or 
                        distance_matrix[i, j] < df.iloc[j]['Conflict_Village_Distance_m']):
                        df.loc[df.index[j], 'Conflict_Village_Name'] = village_i
                        df.loc[df.index[j], 'Conflict_Village_KEY'] = df.iloc[i]['KEY']
                        df.loc[df.index[j], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]
    
    return df

# ---------------- Administrative Comparison ----------------
def compare_administrative_data(df):
    """Compare provided admin data with GPS-derived data"""
    st.subheader("🏛️ Administrative Data Comparison")
    
    # Initialize comparison columns
    df['GPS_Province'] = "Not Checked"
    df['GPS_District'] = "Not Checked"
    df['GPS_Village'] = "Not Checked"
    df['Admin_Similarity_Province'] = 0
    df['Admin_Similarity_District'] = 0
    df['Admin_Similarity_Village'] = 0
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
        
        # Skip invalid coordinates
        if pd.isna(lat) or pd.isna(lon) or lat == 0 or lon == 0:
            continue
        
        # Get GPS-based administration
        gps_data = get_gps_administration(lat, lon)
        
        # Store GPS-derived data
        df.loc[idx, 'GPS_Province'] = gps_data['gps_province']
        df.loc[idx, 'GPS_District'] = gps_data['gps_district']
        df.loc[idx, 'GPS_Village'] = gps_data['gps_village']
        df.loc[idx, 'GPS_Full_Address'] = gps_data['full_address']
        
        # Calculate similarities
        province_sim = calculate_similarity(row['Province'], gps_data['gps_province'])
        district_sim = calculate_similarity(row['District'], gps_data['gps_district'])
        village_sim = calculate_similarity(row['Village'], gps_data['gps_village'])
        
        df.loc[idx, 'Admin_Similarity_Province'] = province_sim
        df.loc[idx, 'Admin_Similarity_District'] = district_sim
        df.loc[idx, 'Admin_Similarity_Village'] = village_sim
        
        # Determine match status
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
        
        # Respect rate limits (1 request per second)
        if enable_reverse_geocoding and cache_results:
            time.sleep(0.2)  # Reduced for better performance with caching
    
    progress_bar.progress(1.0)
    status_text.text("✅ Administrative comparison complete!")
    
    return df

# ---------------- GPS Quality Assessment ----------------
def check_gps_quality(df):
    """Main function to check GPS quality and assign flags"""
    issues = []
    descriptions = []
    
    for idx, row in df.iterrows():
        current_issues = []
        current_descriptions = []
        
        # Check for invalid GPS
        lat = row['Geopoint1-Latitude']
        lon = row['Geopoint1-Longitude']
        
        if (pd.isna(lat) or pd.isna(lon) or lat == 0 or lon == 0 or 
            abs(lat) > 90 or abs(lon) > 180):
            current_issues.append('INVALID')
            current_descriptions.append('Missing, zero, or invalid coordinates')
        
        # Check for duplicates/near points
        nearest_dist = row.get('Nearest_Point_Distance_m', np.nan)
        if not pd.isna(nearest_dist) and nearest_dist <= near_distance_threshold:
            current_issues.append('DUPLICATE')
            current_descriptions.append(f'Too close to another point ({nearest_dist:.1f}m)')
        
        # Check for outliers
        if row.get('Is_Outlier', False):
            current_issues.append('OUTLIER')
            current_descriptions.append(f'Outlier within village ({row.get("Distance_To_Village_Center_m", 0):.1f}m from center)')
        
        # Check for village conflicts
        conflict_dist = row.get('Conflict_Village_Distance_m', np.nan)
        if not pd.isna(conflict_dist):
            current_issues.append('CONFLICT')
            current_descriptions.append(f'Too close to point from {row["Conflict_Village_Name"]} ({conflict_dist:.1f}m)')
        
        # Check for clusters
        if row.get('Is_In_Cluster', False):
            current_issues.append('CLUSTER')
            current_descriptions.append('Part of dense point cluster')
        
        # Check for administrative mismatches
        if enable_reverse_geocoding and row.get('Admin_Match_Status', 'Not Checked') != 'Not Checked':
            match_status = row['Admin_Match_Status']
            if 'Low Match' in match_status or 'Not Found' in match_status:
                current_issues.append('ADMIN_MISMATCH')
                current_descriptions.append(f'Administrative data mismatch: {match_status}')
        
        issues.append(','.join(current_issues) if current_issues else 'NONE')
        descriptions.append('; '.join(current_descriptions) if current_descriptions else 'No issues detected')
    
    df['GPS_Issue_Reasons'] = issues
    df['GPS_Issue_Description'] = descriptions
    df['GPS_Accurate'] = df['GPS_Issue_Reasons'] == 'NONE'
    
    return df

# ---------------- Main App ----------------
st.title("📍 GPS Quality & Administrative Data Check")

st.markdown("""
This app analyses GPS accuracy and compares provided administrative data with GPS-derived information:

### GPS Quality Checks:
1. **Points very near to other points** (possible duplicates)
2. **Outliers within the same village** (median village location + IQR threshold)
3. **Points from different villages that are unrealistically close**
4. **Generic GPS issues** (invalid/missing/zero, dense clusters, duplicates)

### Administrative Data Comparison:
5. **GPS-based administrative lookup** - Compares provided Province/District/Village with GPS coordinates
   - Uses OpenStreetMap for reverse geocoding
   - Calculates similarity between provided and GPS-derived names
   - Flags potential mismatches
""")

st.markdown("""
**Expected columns in your CSV:**
`Province, District, Village, Geopoint1-Latitude, Geopoint1-Longitude, KEY`
""")

st.markdown("""
**New columns added by the app:**
- `GPS_Accurate` – Yes/No flag  
- `GPS_Issue_Reasons` – short code for issues  
- `GPS_Issue_Description` – plain explanation  
- `GPS_Province / GPS_District / GPS_Village` – derived from GPS coordinates  
- `Admin_Similarity_Province/District/Village` – similarity percentages  
- `Admin_Match_Status` – match quality assessment  
- `Nearest_Point_KEY` / `Nearest_Point_Distance_m`  
- `Is_Outlier` / `Is_In_Cluster`  
- `Conflict_Village_*` – inter-village conflicts
""")

# ---------------- File Upload ----------------
uploaded_file = st.file_uploader("Upload CSV file with GPS data", type=["csv"])

if uploaded_file is not None:
    with st.spinner("Reading CSV file..."):
        df = read_csv_with_encoding(uploaded_file)
    
    if df is not None:
        st.success(f"✅ Successfully loaded {len(df)} records")
        
        # Display data preview
        with st.expander("📋 Data Preview", expanded=True):
            st.dataframe(df.head())
            
            # Show column information
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Non-Null Count': df.notna().sum(),
                'Data Type': df.dtypes.astype(str),
                'Unique Values': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(col_info)
        
        # Check required columns
        required_columns = ['Province', 'District', 'Village', 'Geopoint1-Latitude', 'Geopoint1-Longitude', 'KEY']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"❌ Missing required columns: {', '.join(missing_columns)}")
            st.info(f"Available columns: {', '.join(df.columns.tolist())}")
        else:
            # Processing options
            st.subheader("Processing Options")
            col1, col2 = st.columns(2)
            
            with col1:
                process_gps = st.checkbox("Perform GPS Quality Analysis", value=True)
            with col2:
                process_admin = st.checkbox("Compare Administrative Data", value=True)
            
            if st.button("🚀 Start Complete Analysis", type="primary"):
                # Create tabs for different processing stages
                tab1, tab2, tab3, tab4 = st.tabs(["📊 GPS Analysis", "🏛️ Admin Comparison", "📈 Results", "💾 Download"])
                
                with tab1:
                    if process_gps:
                        st.subheader("GPS Quality Analysis")
                        
                        with st.spinner("Processing GPS quality..."):
                            # Step 1: Calculate distances
                            distance_matrix = calculate_distance_matrix(df)
                            
                            # Step 2: Find nearest points
                            nearest_distances, nearest_indices = find_nearest_points(df, distance_matrix)
                            df['Nearest_Point_Distance_m'] = nearest_distances
                            df['Nearest_Point_KEY'] = [df.iloc[idx]['KEY'] if idx != -1 else '' for idx in nearest_indices]
                            
                            # Step 3: Detect outliers
                            df = detect_outliers_within_village(df)
                            
                            # Step 4: Detect clusters
                            df = detect_clusters(df)
                            
                            # Step 5: Detect village conflicts
                            df = detect_village_conflicts(df, distance_matrix)
                            
                            st.success("✅ GPS quality analysis complete!")
                    
                with tab2:
                    if process_admin:
                        st.subheader("Administrative Data Comparison")
                        st.info("⚠️ Note: Reverse geocoding requires internet and may be rate-limited. Large datasets will take longer.")
                        
                        df = compare_administrative_data(df)
                        
                        # Display comparison results
                        st.subheader("Comparison Results")
                        
                        # Summary statistics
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
                        
                        # Show sample of comparisons
                        st.subheader("Sample Comparisons")
                        comparison_cols = ['KEY', 'Province', 'GPS_Province', 'Admin_Similarity_Province',
                                         'District', 'GPS_District', 'Admin_Similarity_District',
                                         'Admin_Match_Status']
                        st.dataframe(df[comparison_cols].head(10))
                
                with tab3:
                    st.subheader("Final Results")
                    
                    # Final quality assessment
                    df = check_gps_quality(df)
                    
                    # Overall statistics
                    col1, col2, col3 = st.columns(3)
                    
                    accurate_count = df['GPS_Accurate'].sum()
                    total_count = len(df)
                    accuracy_percent = (accurate_count / total_count * 100) if total_count > 0 else 0
                    
                    with col1:
                        st.metric("Overall GPS Accuracy", f"{accuracy_percent:.1f}%", 
                                 f"{accurate_count}/{total_count}")
                    
                    with col2:
                        admin_match = (df['Admin_Match_Status'].str.contains('Match')).sum()
                        admin_percent = (admin_match / total_count * 100) if total_count > 0 else 0
                        st.metric("Admin Data Match", f"{admin_percent:.1f}%")
                    
                    with col3:
                        issue_count = total_count - accurate_count
                        st.metric("Points with Issues", issue_count)
                    
                    # Issue breakdown
                    st.subheader("Issue Breakdown")
                    if issue_count > 0:
                        all_issues = df[df['GPS_Issue_Reasons'] != 'NONE']['GPS_Issue_Reasons'].str.split(',').explode()
                        issue_counts = all_issues.value_counts()
                        st.bar_chart(issue_counts)
                    else:
                        st.success("🎉 All points are accurate!")
                    
                    # Show sample of processed data
                    st.subheader("Processed Data Sample")
                    display_cols = ['KEY', 'Village', 'GPS_Accurate', 'GPS_Issue_Reasons', 
                                  'Admin_Match_Status', 'Nearest_Point_Distance_m']
                    st.dataframe(df[display_cols].head(10))
                
                with tab4:
                    st.subheader("Download Results")
                    
                    # Prepare data for download
                    csv = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                    
                    # Download buttons
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.download_button(
                            label="📥 Download Full Results",
                            data=csv,
                            file_name="gps_admin_full_results.csv",
                            mime="text/csv",
                            help="Contains all original and new analysis columns"
                        )
                    
                    with col2:
                        # Issues only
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
                        # Summary report
                        summary_data = {
                            'Metric': ['Total Points', 'Accurate GPS Points', 'GPS Accuracy Rate',
                                      'Points with GPS Issues', 'High Admin Matches',
                                      'Low Admin Matches', 'GPS Data Not Found',
                                      'Outliers Detected', 'Village Conflicts', 'Points in Clusters'],
                            'Count': [total_count, accurate_count, f"{accuracy_percent:.1f}%",
                                     issue_count, high_match, low_match, not_found,
                                     df['Is_Outlier'].sum(), (df['Conflict_Village_Distance_m'] <= near_distance_threshold).sum(),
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
                    
                    # Show data dictionary
                    with st.expander("📖 Data Dictionary", expanded=False):
                        st.markdown("""
                        | Column | Description |
                        |--------|-------------|
                        | GPS_Accurate | Yes/No flag for overall GPS quality |
                        | GPS_Issue_Reasons | Comma-separated issue codes |
                        | GPS_Issue_Description | Plain text explanation of issues |
                        | GPS_Province/District/Village | Administrative data derived from GPS |
                        | Admin_Similarity_* | Similarity percentage (0-100) |
                        | Admin_Match_Status | Quality of administrative match |
                        | Nearest_Point_Distance_m | Distance to nearest other point |
                        | Is_Outlier | Whether point is outlier within its village |
                        | Is_In_Cluster | Whether point is in dense cluster |
                        | Conflict_Village_* | Information about nearby points from other villages |
                        """)
    else:
        st.error("Failed to read the CSV file. Please check the file format.")
else:
    st.info("📁 Please upload a CSV file to begin processing")

# Add custom styling
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4CAF50;
        color: white;
    }
</style>
""", unsafe_allow_html=True)
