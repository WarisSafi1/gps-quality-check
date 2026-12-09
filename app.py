st.dataframe(data.head(20), use_container_width=True)

        columns = list(data.columns)
        def choose_column(label, candidates, default_index=0):
            found = next((c for c in candidates if c in columns), None)
            index = columns.index(found) if found else min(default_index, len(columns)-1)
            return st.selectbox(label, columns, index=index)

        st.markdown("### Confirm your data columns")
        c1, c2, c3 = st.columns(3)
        with c1:
            province_col = choose_column("Province column", ["Province", "province"])
            district_col = choose_column("District column", ["District", "district"])
        with c2:
            village_col = choose_column("Village column", ["Village", "village", "GPS_Location_Name"])
            key_col = choose_column("Unique ID column", ["KEY", "key", "KEY_Unique", "ID", "id"])
        with c3:
            lat_col = choose_column("Latitude column", ["Latitude", "latitude", "lat"])
            lon_col = choose_column("Longitude column", ["Longitude", "longitude", "lon", "lng"])

        if st.button("Run GPS quality checks", type="primary", use_container_width=True):
            params = GpsParams(
                near_distance_m=float(near_distance),
                cluster_radius_m=float(cluster_radius),
                min_cluster_points=int(min_cluster_points),
                iqr_multiplier=float(iqr_multiplier),
                min_village_points=int(min_village_points),
            )
            progress = st.progress(0, text="Preparing GPS records...")
            status = st.empty()
            status.info("Running spatial checks. Large files may take longer.")
            result = analyze_gps(
                data, lat_col, lon_col, key_col, village_col, params,
                province_col=province_col, district_col=district_col,
            )
            progress.progress(75, text="Finalising quality flags...")
            result = finalize_quality(result, lat_col, lon_col, params)
            progress.progress(100, text="Checks completed.")
            status.success("GPS quality checks completed.")
            st.session_state["gps_result"] = result
            st.session_state["gps_source_name"] = uploaded.name

        if "gps_result" in st.session_state:
            result = st.session_state["gps_result"]
            if len(result) == len(data):
                st.markdown("## GPS quality results")
                total = len(result)
                accurate = int((result["GPS_Accurate"] == "Yes").sum())
                issues = total - accurate
                valid_count = int(result["Nearest_Point_Distance_m"].notna().sum())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total records", f"{total:,}")
                m2.metric("GPS valid", f"{valid_count:,}")
                m3.metric("Accurate", f"{accurate:,}")
                m4.metric("With issues", f"{issues:,}")

                issue_summary = pd.DataFrame({
                    "GPS issue": [
                        "Missing / invalid coordinates",
                        "Possible duplicates",
                        "Village outliers",
                        "Cross-village conflicts",
                        "Dense clusters",
                    ],
                    "Records": [
                        int(result["GPS_Issue_Reasons"].str.contains("INVALID").sum()),
                        int(result["GPS_Issue_Reasons"].str.contains("DUPLICATE").sum()),
                        int(result["GPS_Issue_Reasons"].str.contains("OUTLIER").sum()),
                        int(result["GPS_Issue_Reasons"].str.contains("CONFLICT").sum()),
                        int(result["GPS_Issue_Reasons"].str.contains("CLUSTER").sum()),
                    ],
                })
                st.markdown("### Issue breakdown")
                st.dataframe(issue_summary, hide_index=True, use_container_width=True)

                tab1, tab2 = st.tabs(["All records", "Records with GPS issues"])
                with tab1:
                    st.dataframe(result, use_container_width=True, height=440)
                with tab2:
                    issue_rows = result[result["GPS_Accurate"] == "No"]
                    st.dataframe(issue_rows, use_container_width=True, height=440)

                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "Download complete results (Excel)",
                        data=make_excel(result),
                        file_name="GPS_Quality_Check_Results.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                with d2:
                    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "Download results (CSV)",
                        data=csv_bytes,
                        file_name="GPS_Quality_Check_Results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

    except Exception as exc:
        st.error(f"Could not process this file: {exc}")
        st.exception(exc)
