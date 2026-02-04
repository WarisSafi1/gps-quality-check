import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
import io
import chardet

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

# ---------------- Encoding Detection ----------------
def detect_encoding(file):
    """Detect file encoding automatically"""
    # Read first 10KB to detect encoding
    raw_data = file.read(10000)
    file.seek(0)  # Reset file pointer
    result = chardet.detect(raw_data)
    return result['encoding']

def read_csv_with_encoding(uploaded_file):
    """Read CSV with automatic encoding detection and fallback"""
    try:
        # Try to detect encoding
        encoding = detect_encoding(uploaded_file)
        
        # Try with detected encoding
        try:
            df = pd.read_csv(uploaded_file, encoding=encoding)
            st.sidebar.success(f"Detected encoding: {encoding}")
            return df
        except:
            # Try common encodings as fallback
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'utf-16']
            for enc in encodings:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=enc)
                    st.sidebar.warning(f"Using fallback encoding: {enc}")
                    return df
                except:
                    continue
            
            # If all else fails, try without encoding specification
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='utf-8', errors='replace')
            st.sidebar.warning("Using UTF-8 with error replacement")
            return df
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None

# ---------------- Main Panel ----------------
st.title("GPS Quality Check for Village-Level Data")

st.markdown("""
This app analyses GPS accuracy based on:

1. **Points very near to other points** (possible duplicates)
2. **Outliers within the same village** (median village location + IQR threshold)
3. **Points from different villages that are unrealistically close**
4. **Generic GPS issues** (invalid/missing/zero, dense clusters, duplicates)
5. **GPS-based administrative lookup** (Province/District from polygons)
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
- `Nearest_Point_KEY` / `Nearest_Point_Distance_m`  
- `Close_another_village_point_KEY` / `Close_another_village_point_Distance_m`  
- `Conflict_Village_Name` / `Conflict_Village_KEY` / `Conflict_Village_Distance_m`
- `Is_Outlier` – Whether point is outlier within village
- `Is_In_Cluster` – Whether point is in dense cluster
""")

# ---------------- File Upload ----------------
uploaded_file = st.file_uploader("Upload CSV file with GPS data", type=["csv"])

# ---------------- Helper Functions ----------------
def calculate_distance_matrix(df):
    """Calculate distance matrix between all points efficiently"""
    coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].values
    n = len(coords)
    distances = np.full((n, n), np.nan)
    
    for i in range(n):
        for j in range(i + 1, n):
            try:
                # Check if coordinates are valid
                if not (np.isnan(coords[i][0]) or np.isnan(coords[i][1]) or 
                        np.isnan(coords[j][0]) or np.isnan(coords[j][1])):
                    dist = geodesic(coords[i], coords[j]).meters
                    distances[i, j] = dist
                    distances[j, i] = dist
            except Exception as e:
                continue
    return distances

def find_nearest_points(df, distance_matrix):
    """Find nearest points and their distances"""
    nearest_distances = []
    nearest_indices = []
    
    n = len(df)
    for i in range(n):
        # Exclude self-distance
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
            
        # Calculate village center (median)
        center_lat = village_data['Geopoint1-Latitude'].median()
        center_lon = village_data['Geopoint1-Longitude'].median()
        
        # Calculate distances to center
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
        
        # Detect outliers using IQR
        if len(distances) > 0:
            q1 = np.percentile(distances, 25)
            q3 = np.percentile(distances, 75)
            iqr = q3 - q1
            
            if iqr > 0:  # Only if there's variation
                upper_bound = q3 + outlier_threshold * iqr
                outlier_mask = [d > upper_bound for d in distances]
                outlier_indices = village_data.index[outlier_mask]
                df.loc[outlier_indices, 'Is_Outlier'] = True
    
    return df

def detect_clusters(df):
    """Detect dense clusters using DBSCAN"""
    df['Is_In_Cluster'] = False
    df['Cluster_ID'] = -1
    
    # Filter valid coordinates
    valid_mask = (~df['Geopoint1-Latitude'].isna() & 
                   ~df['Geopoint1-Longitude'].isna() &
                   (df['Geopoint1-Latitude'] != 0) &
                   (df['Geopoint1-Longitude'] != 0))
    
    valid_coords = df.loc[valid_mask, ['Geopoint1-Latitude', 'Geopoint1-Longitude']]
    
    if len(valid_coords) < min_points_in_cluster:
        return df
    
    # Convert cluster radius from meters to approximate degrees
    eps_deg = cluster_radius / 111000  # rough conversion
    
    try:
        # Use radians for haversine distance
        coords_rad = np.radians(valid_coords.values)
        clustering = DBSCAN(eps=eps_deg, min_samples=min_points_in_cluster, 
                           metric='haversine').fit(coords_rad)
        
        cluster_labels = clustering.labels_
        
        # Assign cluster information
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
                
                # Only if villages are different
                if str(village_i) != str(village_j):
                    # Update point i
                    if (np.isnan(df.iloc[i]['Conflict_Village_Distance_m']) or 
                        distance_matrix[i, j] < df.iloc[i]['Conflict_Village_Distance_m']):
                        df.loc[df.index[i], 'Conflict_Village_Name'] = village_j
                        df.loc[df.index[i], 'Conflict_Village_KEY'] = df.iloc[j]['KEY']
                        df.loc[df.index[i], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]
                    
                    # Update point j
                    if (np.isnan(df.iloc[j]['Conflict_Village_Distance_m']) or 
                        distance_matrix[i, j] < df.iloc[j]['Conflict_Village_Distance_m']):
                        df.loc[df.index[j], 'Conflict_Village_Name'] = village_i
                        df.loc[df.index[j], 'Conflict_Village_KEY'] = df.iloc[i]['KEY']
                        df.loc[df.index[j], 'Conflict_Village_Distance_m'] = distance_matrix[i, j]
    
    return df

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
        
        issues.append(','.join(current_issues) if current_issues else 'NONE')
        descriptions.append('; '.join(current_descriptions) if current_descriptions else 'No issues detected')
    
    df['GPS_Issue_Reasons'] = issues
    df['GPS_Issue_Description'] = descriptions
    df['GPS_Accurate'] = df['GPS_Issue_Reasons'] == 'NONE'
    
    return df

# ---------------- Main Processing ----------------
if uploaded_file is not None:
    with st.spinner("Reading CSV file..."):
        df = read_csv_with_encoding(uploaded_file)
    
    if df is not None:
        st.success(f"✅ Successfully loaded {len(df)} records")
        
        # Show column information
        st.sidebar.subheader("Detected Columns")
        for col in df.columns:
            st.sidebar.write(f"• {col}")
        
        # Check required columns
        required_columns = ['Province', 'District', 'Village', 'Geopoint1-Latitude', 'Geopoint1-Longitude', 'KEY']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"❌ Missing required columns: {', '.join(missing_columns)}")
            st.info(f"Available columns: {', '.join(df.columns.tolist())}")
        else:
            # Display data preview
            st.subheader("Data Preview")
            st.dataframe(df.head())
            
            # Show column statistics
            st.subheader("Column Statistics")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**GPS Coordinates:**")
                st.write(f"Latitude range: {df['Geopoint1-Latitude'].min():.6f} to {df['Geopoint1-Latitude'].max():.6f}")
                st.write(f"Longitude range: {df['Geopoint1-Longitude'].min():.6f} to {df['Geopoint1-Longitude'].max():.6f}")
                st.write(f"Missing coordinates: {df['Geopoint1-Latitude'].isna().sum()}")
            
            with col2:
                st.write("**Village Information:**")
                st.write(f"Unique villages: {df['Village'].nunique()}")
                st.write(f"Unique districts: {df['District'].nunique()}")
                st.write(f"Total records: {len(df)}")
            
            # Process the data
            process_button = st.button("🚀 Start GPS Quality Analysis")
            
            if process_button:
                with st.spinner("Processing GPS data... This may take a moment for large datasets."):
                    # Create progress bars
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Step 1: Calculate distances
                    status_text.text("Step 1/6: Calculating distances between points...")
                    distance_matrix = calculate_distance_matrix(df)
                    progress_bar.progress(15)
                    
                    # Step 2: Find nearest points
                    status_text.text("Step 2/6: Finding nearest points...")
                    nearest_distances, nearest_indices = find_nearest_points(df, distance_matrix)
                    df['Nearest_Point_Distance_m'] = nearest_distances
                    df['Nearest_Point_KEY'] = [df.iloc[idx]['KEY'] if idx != -1 else '' for idx in nearest_indices]
                    progress_bar.progress(30)
                    
                    # Step 3: Detect outliers
                    status_text.text("Step 3/6: Detecting outliers within villages...")
                    df = detect_outliers_within_village(df)
                    progress_bar.progress(45)
                    
                    # Step 4: Detect clusters
                    status_text.text("Step 4/6: Detecting dense clusters...")
                    df = detect_clusters(df)
                    progress_bar.progress(60)
                    
                    # Step 5: Detect village conflicts
                    status_text.text("Step 5/6: Checking for inter-village conflicts...")
                    df = detect_village_conflicts(df, distance_matrix)
                    progress_bar.progress(75)
                    
                    # Step 6: Final quality assessment
                    status_text.text("Step 6/6: Performing final quality assessment...")
                    df = check_gps_quality(df)
                    progress_bar.progress(100)
                    status_text.text("✅ Processing complete!")
                
                # Display results
                st.subheader("📊 Processing Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                accurate_count = df['GPS_Accurate'].sum()
                total_count = len(df)
                accuracy_percent = (accurate_count / total_count * 100) if total_count > 0 else 0
                
                with col1:
                    st.metric("Accurate GPS Points", f"{accurate_count}/{total_count}", 
                             f"{accuracy_percent:.1f}%")
                
                with col2:
                    issue_count = total_count - accurate_count
                    st.metric("Points with Issues", issue_count)
                
                with col3:
                    outlier_count = df['Is_Outlier'].sum()
                    st.metric("Outliers", outlier_count)
                
                with col4:
                    conflict_count = (df['Conflict_Village_Distance_m'] <= near_distance_threshold).sum()
                    st.metric("Village Conflicts", conflict_count)
                
                # Show issue breakdown
                st.subheader("📈 Issue Breakdown")
                if issue_count > 0:
                    # Explode the comma-separated issues
                    all_issues = df[df['GPS_Issue_Reasons'] != 'NONE']['GPS_Issue_Reasons'].str.split(',').explode()
                    issue_counts = all_issues.value_counts()
                    
                    # Create a bar chart
                    st.bar_chart(issue_counts)
                    
                    # Show issue details
                    st.subheader("🔍 Detailed Issue Summary")
                    for issue, count in issue_counts.items():
                        st.write(f"**{issue}**: {count} points")
                else:
                    st.success("🎉 All points are accurate!")
                
                # Show sample of processed data
                st.subheader("📋 Processed Data Sample")
                display_columns = ['KEY', 'Village', 'GPS_Accurate', 'GPS_Issue_Reasons', 
                                  'Nearest_Point_Distance_m', 'Is_Outlier', 'Is_In_Cluster']
                display_columns = [col for col in display_columns if col in df.columns]
                st.dataframe(df[display_columns].head(10))
                
                # Show points with issues
                if issue_count > 0:
                    with st.expander("👀 View Points with Issues", expanded=False):
                        issue_df = df[df['GPS_Accurate'] == False][['KEY', 'Village', 'GPS_Issue_Reasons', 'GPS_Issue_Description']]
                        st.dataframe(issue_df)
                
                # Download options
                st.subheader("💾 Download Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Full processed CSV
                    csv = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                    st.download_button(
                        label="Download Full Processed CSV",
                        data=csv,
                        file_name="gps_quality_checked_full.csv",
                        mime="text/csv",
                        help="Contains all original columns plus new analysis columns"
                    )
                
                with col2:
                    # Summary report
                    summary_data = {
                        'Metric': ['Total Points', 'Accurate Points', 'Accuracy Rate', 
                                  'Points with Issues', 'Outliers', 'Village Conflicts', 
                                  'Points in Clusters', 'Invalid Coordinates'],
                        'Count': [total_count, accurate_count, f"{accuracy_percent:.1f}%",
                                 issue_count, outlier_count, conflict_count,
                                 df['Is_In_Cluster'].sum(), (df['GPS_Issue_Reasons'].str.contains('INVALID').sum())]
                    }
                    summary_df = pd.DataFrame(summary_data)
                    summary_csv = summary_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                    
                    st.download_button(
                        label="Download Summary Report",
                        data=summary_csv,
                        file_name="gps_quality_summary.csv",
                        mime="text/csv",
                        help="Summary statistics of the analysis"
                    )
                
                # Export only issues
                if issue_count > 0:
                    with st.expander("📤 Export Issues Only", expanded=False):
                        issues_df = df[df['GPS_Accurate'] == False]
                        issues_csv = issues_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                        
                        st.download_button(
                            label="Download Only Points with Issues",
                            data=issues_csv,
                            file_name="gps_issues_only.csv",
                            mime="text/csv",
                            help="Contains only the points that have GPS issues"
                        )
    else:
        st.error("Failed to read the CSV file. Please check the file format and encoding.")
else:
    st.info("📁 Please upload a CSV file to begin processing")
    st.info("💡 Tip: If you get encoding errors, try saving your CSV as UTF-8 encoding in Excel or other spreadsheet software.")

# Add some styling
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #4CAF50;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stDownloadButton button {
        background-color: #2196F3;
        color: white;
    }
</style>
""", unsafe_allow_html=True)
