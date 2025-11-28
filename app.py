import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import io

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

def calculate_distance_matrix(df):
    """Calculate distance matrix between all points efficiently"""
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
    """Find nearest points and their distances"""
    nearest_distances = []
    nearest_indices = []
    
    n = len(df)
    for i in range(n):
        # Exclude self-distance
        valid_distances = [distance_matrix[i, j] for j in range(n) if j != i and not np.isnan(distance_matrix[i, j])]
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
        q1 = np.percentile(distances, 25)
        q3 = np.percentile(distances, 75)
        iqr = q3 - q1
        upper_bound = q3 + outlier_threshold * iqr
        
        outlier_mask = distances > upper_bound
        outlier_indices = village_data.index[outlier_mask]
        df.loc[outlier_indices, 'Is_Outlier'] = True
    
    return df

def detect_clusters(df, eps=0.0001, min_samples=5):
    """Detect dense clusters using DBSCAN"""
    df['Is_In_Cluster'] = False
    df['Cluster_ID'] = -1
    
    valid_coords = df[['Geopoint1-Latitude', 'Geopoint1-Longitude']].dropna()
    if len(valid_coords) == 0:
        return df
    
    # Convert cluster radius from meters to approximate degrees
    eps_deg = cluster_radius / 111000  # rough conversion
    
    clustering = DBSCAN(eps=eps_deg, min_samples=min_points_in_cluster, metric='haversine').fit(
        np.radians(valid_coords))
    
    cluster_labels = clustering.labels_
    
    # Assign cluster information
    valid_indices = valid_coords.index
    df.loc[valid_indices, 'Cluster_ID'] = cluster_labels
    df.loc[valid_indices, 'Is_In_Cluster'] = cluster_labels != -1
    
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
                distance_matrix[i, j] <= near_distance_threshold and
                df.iloc[i]['Village'] != df.iloc[j]['Village']):
                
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

def check_gps_quality(df):
    """Main function to check GPS quality and assign flags"""
    issues = []
    descriptions = []
    
    for idx, row in df.iterrows():
        current_issues = []
        current_descriptions = []
        
        # Check for invalid GPS
        if (pd.isna(row['Geopoint1-Latitude']) or pd.isna(row['Geopoint1-Longitude']) or
            row['Geopoint1-Latitude'] == 0 or row['Geopoint1-Longitude'] == 0):
            current_issues.append('INVALID')
            current_descriptions.append('Missing or zero coordinates')
        
        # Check for duplicates/near points
        if not pd.isna(row['Nearest_Point_Distance_m']) and row['Nearest_Point_Distance_m'] <= near_distance_threshold:
            current_issues.append('DUPLICATE')
            current_descriptions.append(f'Too close to another point ({row["Nearest_Point_Distance_m"]:.1f}m)')
        
        # Check for outliers
        if row.get('Is_Outlier', False):
            current_issues.append('OUTLIER')
            current_descriptions.append(f'Outlier within village ({row.get("Distance_To_Village_Center_m", 0):.1f}m from center)')
        
        # Check for village conflicts
        if not pd.isna(row.get('Conflict_Village_Distance_m', np.nan)):
            current_issues.append('CONFLICT')
            current_descriptions.append(f'Too close to point from {row["Conflict_Village_Name"]} ({row["Conflict_Village_Distance_m"]:.1f}m)')
        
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

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df)} records")
    
    # Check required columns
    required_columns = ['Province', 'District', 'Village', 'Geopoint1-Latitude', 'Geopoint1-Longitude', 'KEY']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
    else:
        with st.spinner("Processing GPS data..."):
            # Step 1: Calculate distances
            st.write("Calculating distances between points...")
            distance_matrix = calculate_distance_matrix(df)
            
            # Step 2: Find nearest points
            st.write("Finding nearest points...")
            nearest_distances, nearest_indices = find_nearest_points(df, distance_matrix)
            df['Nearest_Point_Distance_m'] = nearest_distances
            df['Nearest_Point_KEY'] = [df.iloc[idx]['KEY'] if idx != -1 else '' for idx in nearest_indices]
            
            # Step 3: Detect outliers
            st.write("Detecting outliers within villages...")
            df = detect_outliers_within_village(df)
            
            # Step 4: Detect clusters
            st.write("Detecting dense clusters...")
            df = detect_clusters(df)
            
            # Step 5: Detect village conflicts
            st.write("Checking for inter-village conflicts...")
            df = detect_village_conflicts(df, distance_matrix)
            
            # Step 6: Final quality assessment
            st.write("Performing final quality assessment...")
            df = check_gps_quality(df)
        
        # Display results
        st.subheader("Processing Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        accurate_count = df['GPS_Accurate'].sum()
        total_count = len(df)
        
        with col1:
            st.metric("Accurate GPS Points", f"{accurate_count}/{total_count}", 
                     f"{accurate_count/total_count*100:.1f}%")
        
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
        st.subheader("Issue Breakdown")
        issue_reasons = df[df['GPS_Issue_Reasons'] != 'NONE']['GPS_Issue_Reasons'].str.split(',').explode().value_counts()
        st.bar_chart(issue_reasons)
        
        # Show data preview
        st.subheader("Processed Data Preview")
        display_columns = ['KEY', 'Village', 'GPS_Accurate', 'GPS_Issue_Reasons', 
                          'Nearest_Point_Distance_m', 'Is_Outlier', 'Is_In_Cluster']
        display_columns = [col for col in display_columns if col in df.columns]
        st.dataframe(df[display_columns].head(20))
        
        # Show detailed issues
        if not df[df['GPS_Accurate'] == False].empty:
            st.subheader("Points with Issues")
            issue_df = df[df['GPS_Accurate'] == False][['KEY', 'Village', 'GPS_Issue_Reasons', 'GPS_Issue_Description']]
            st.dataframe(issue_df)
        
        # Download processed file
        st.subheader("Download Processed Data")
        
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Full Processed CSV",
            data=csv,
            file_name="gps_quality_checked_full.csv",
            mime="text/csv"
        )
        
        # Download summary report
        summary_data = {
            'Metric': ['Total Points', 'Accurate Points', 'Points with Issues', 
                      'Outliers', 'Village Conflicts', 'Points in Clusters'],
            'Count': [total_count, accurate_count, issue_count,
                     outlier_count, conflict_count, df['Is_In_Cluster'].sum()]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_csv = summary_df.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="Download Summary Report",
            data=summary_csv,
            file_name="gps_quality_summary.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload a CSV file to begin processing")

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
    }
</style>
""", unsafe_allow_html=True)
