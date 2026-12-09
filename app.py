                )
                required = [village_col, latitude_col, longitude_col, key_col]
                if any(c is None for c in required):
                    st.error("Village, Latitude, Longitude and KEY columns are required.")
                elif province_col == district_col or village_col in {latitude_col, longitude_col}:
                    st.error("Please check the column mapping. Each field must use the correct column.")
                else:
                    with st.spinner("Checking GPS coordinates and spatial patterns..."):
                        result = analyze_gps(
                            data, latitude_col, longitude_col, key_col, village_col,
                            params, province_col=province_col, district_col=district_col,
                        )
                        admin_checked = (boundaries is not None and province_field is not None
                                         and district_field is not None and bool(province_col)
                                         and bool(district_col))
                        if admin_checked:
                            lat_values = coerce_coordinates(result[latitude_col])
                            lon_values = coerce_coordinates(result[longitude_col])
                            gps_prov, gps_dist = lookup_polygons(
                                lat_values, lon_values, boundaries,
                                province_field, district_field,
                            )
                            if province_col and district_col and district_field:
                                result = compare_admin(
                                    result, province_col, district_col,
                                    gps_prov, gps_dist, threshold=85.0,
                                )
                            else:
                                result["GPS_Province"] = pd.Series(gps_prov, index=result.index).fillna("Not Found")
                                result["GPS_District"] = pd.Series(gps_dist, index=result.index).fillna("Not Found")
                                result["Admin_Match_Status"] = STATUS_NOT_CHECKED
                        else:
                            result["GPS_Province"] = "Not Checked"
                            result["GPS_District"] = "Not Checked"
                            result["Admin_Match_Status"] = STATUS_NOT_CHECKED
                        result = finalize_quality(result, latitude_col, longitude_col, params)
                    st.session_state["gps_result"] = result
                    st.session_state["gps_result_signature"] = run_signature
                    st.session_state["gps_admin_checked"] = admin_checked

            result = st.session_state.get("gps_result")
            if result is not None and st.session_state.get("gps_result_signature") == run_signature:
                st.markdown("---")
                st.markdown("### GPS quality results")
                total = len(result)
                accurate = int(result["GPS_Accurate"].eq("Yes").sum())
                with_issues = total - accurate
                valid_count = int(valid_coordinates(
                    coerce_coordinates(result[latitude_col]),
                    coerce_coordinates(result[longitude_col]),
                ).sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Total records", f"{total:,}")
                m2.metric("Accurate", f"{accurate:,}")
                m3.metric("Records with issues", f"{with_issues:,}")
                if not st.session_state.get("gps_admin_checked", False):
                    st.info(
                        "GPS_Province and GPS_District are set to Not Checked because "
                        "no administrative polygon file was supplied. The four spatial checks were completed."
                    )

                with st.expander("Issue summary", expanded=True):
                    summary = make_summary(result)
                    st.dataframe(summary, use_container_width=True, hide_index=True)
                tab_all, tab_issues = st.tabs(["All records", "Records with GPS issues"])
                with tab_all:
                    st.dataframe(result, use_container_width=True, height=420)
                with tab_issues:
                    st.dataframe(
                        result[result["GPS_Accurate"] == "No"],
                        use_container_width=True, height=420,
                    )
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "Download Excel results",
                        data=make_excel(result),
                        file_name="GPS_Quality_Check_Results.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                with d2:
                    st.download_button(
                        "Download CSV results",
                        data=result.to_csv(index=False).encode("utf-8-sig"),
                        file_name="GPS_Quality_Check_Results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")
            st.exception(exc)
