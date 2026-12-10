import numpy as np
import pandas as pd
import pytest

import gps_core as g

LAT, LON = "Geopoint1-Latitude", "Geopoint1-Longitude"
M_PER_DEG_LAT = 111_195.0  # on a 6371 km sphere


def make_df(rows):
    return pd.DataFrame(rows, columns=["KEY", "Village", LAT, LON])


def run(rows, **kw):
    params = g.GpsParams(**kw)
    out = g.analyze_gps(make_df(rows), LAT, LON, "KEY", "Village", params)
    return g.finalize_quality(out, LAT, LON, params)


def test_nearest_distance_and_key():
    out = run([("a", "V1", 10.0, 20.0), ("b", "V1", 10.001, 20.0), ("c", "V1", 10.5, 20.5)])
    assert out.loc[0, "Nearest_Point_KEY"] == "b"
    assert out.loc[0, "Nearest_Point_Distance_m"] == pytest.approx(0.001 * M_PER_DEG_LAT, rel=1e-3)
    assert out.loc[2, "Nearest_Point_KEY"] in {"a", "b"}


def test_exact_duplicates_are_each_others_nearest():
    out = run([("a", "V1", 10.0, 20.0), ("b", "V1", 10.0, 20.0), ("c", "V1", 10.0, 20.0)])
    assert (out["Nearest_Point_Distance_m"] == 0).all()
    assert (out["Nearest_Point_KEY"] != out["KEY"]).all()
    assert (out["GPS_Accurate"] == "No").all()
    assert out["GPS_Issue_Reasons"].str.contains("DUPLICATE").all()


def test_village_conflict_within_threshold_only():
    rows = [
        ("a", "V1", 10.0, 20.0),
        ("b", "V2", 10.00005, 20.0),   # about 5.6 m from a, different village
        ("c", "V3", 10.0003, 20.0),    # about 33 m from a, outside 15 m
    ]
    out = run(rows, near_distance_m=15, cluster_radius_m=50)
    assert out.loc[0, "Conflict_Village_KEY"] == "b"
    assert out.loc[0, "Conflict_Village_Name"] == "V2"
    assert out.loc[1, "Conflict_Village_KEY"] == "a"
    assert out.loc[2, "Conflict_Village_KEY"] == ""
    # Informational column still sees the 50 m neighbour.
    assert out.loc[2, "Close_another_village_point_KEY"] in {"a", "b"}
    assert "CONFLICT" in out.loc[0, "GPS_Issue_Reasons"]
    assert "CONFLICT" not in out.loc[2, "GPS_Issue_Reasons"]


def test_same_village_is_not_a_conflict():
    out = run([("a", "V1", 10.0, 20.0), ("b", " v1 ", 10.00005, 20.0)])
    assert out["Conflict_Village_KEY"].eq("").all()


def test_outlier_uses_village_median_and_iqr():
    rng = np.random.default_rng(1)
    rows = [(f"k{i}", "V1", 10 + rng.normal(0, 0.002), 20 + rng.normal(0, 0.002)) for i in range(30)]
    rows.append(("far", "V1", 10.5, 20.5))
    out = run(rows)
    assert out.set_index("KEY").loc["far", "Is_Outlier"]
    assert out["Is_Outlier"].sum() <= 4


def test_small_village_skips_outlier_test():
    out = run([("a", "V1", 10.0, 20.0), ("b", "V1", 10.001, 20.0), ("c", "V1", 11.0, 21.0)])
    assert not out["Is_Outlier"].any()


def test_cluster_radius_is_in_metres():
    # 12 points inside 20 m, 12 isolated points about 3 km apart.
    dense = [(f"d{i}", "V1", 10.0 + i * 0.00001, 20.0) for i in range(12)]
    sparse = [(f"s{i}", "V2", 11.0 + i * 0.03, 21.0) for i in range(12)]
    out = run(dense + sparse, cluster_radius_m=50, min_cluster_points=10).set_index("KEY")
    assert out.loc[[f"d{i}" for i in range(12)], "Is_In_Cluster"].all()
    assert not out.loc[[f"s{i}" for i in range(12)], "Is_In_Cluster"].any()


def test_invalid_coordinates_are_flagged_and_excluded():
    rows = [
        ("a", "V1", 10.0, 20.0),
        ("b", "V1", 10.001, 20.0),
        ("bad1", "V1", np.nan, 20.0),
        ("bad2", "V1", 0.0, 0.0),
        ("bad3", "V1", 95.0, 20.0),
    ]
    out = run(rows).set_index("KEY")
    for key in ("bad1", "bad2", "bad3"):
        assert out.loc[key, "GPS_Issue_Reasons"] == "INVALID"
        assert out.loc[key, "GPS_Accurate"] == "No"
    assert out.loc["a", "Nearest_Point_KEY"] == "b"


def test_text_coordinates_with_decimal_comma():
    df = pd.DataFrame({"KEY": ["a", "b"], "Village": ["V", "V"],
                       LAT: ["10,5", "10.5001"], LON: ["20,5", "20.5"]})
    out = g.analyze_gps(df, LAT, LON, "KEY", "Village", g.GpsParams())
    assert out["Nearest_Point_Distance_m"].notna().all()


def test_clean_points_get_none():
    out = run([("a", "V1", 10.0, 20.0), ("b", "V1", 10.01, 20.0)])
    assert (out["GPS_Issue_Reasons"] == "NONE").all()
    assert (out["GPS_Accurate"] == "Yes").all()
    assert (out["GPS_Issue_Description"] == "No issues detected").all()


def test_all_invalid_input_does_not_crash():
    out = run([("a", "V1", np.nan, np.nan), ("b", "V1", 0, 0)])
    assert (out["GPS_Accurate"] == "No").all()


# ------------------------------------------------------------------ admin
def test_normalize_name_drops_generic_words_and_accents():
    assert g.normalize_name("Kabul Province") == "kabul"
    assert g.normalize_name("Distrito de Málaga") == g.normalize_name("distrito de malaga")
    assert g.normalize_name(None) == ""


def test_name_similarity():
    a = pd.Series(["Kabul", "Herat", None, "Kandahar"])
    b = pd.Series(["Kabul Province", "Heart", "Kabul", "Not Found"])
    s = g.name_similarity(a, b)
    assert s[0] == 100
    assert 70 < s[1] < 100
    assert s[2] == 0
    assert s[3] < 50


def test_compare_admin_statuses():
    df = pd.DataFrame({
        "Province": ["Kabul", "Kabul", "Kabul", "Kabul"],
        "District": ["Paghman", "Paghman", "Paghman", "Paghman"],
    })
    prov = np.array(["Kabul", "Kabul", "Herat", None], dtype=object)
    dist = np.array(["Paghman", "Bagrami", "Injil", None], dtype=object)
    out = g.compare_admin(df, "Province", "District", prov, dist, 85)
    assert list(out["Admin_Match_Status"]) == [
        g.STATUS_HIGH, g.STATUS_PROVINCE_ONLY, g.STATUS_LOW, g.STATUS_NOT_FOUND,
    ]


def test_admin_mismatch_feeds_quality_flag():
    rows = [("a", "V1", 10.0, 20.0), ("b", "V1", 10.01, 20.0)]
    params = g.GpsParams()
    df = g.analyze_gps(make_df(rows), LAT, LON, "KEY", "Village", params)
    df["Province"], df["District"] = "P", "D"
    df = g.compare_admin(df, "Province", "District",
                         np.array(["P", "X"], dtype=object), np.array(["D", "Y"], dtype=object), 85)
    out = g.finalize_quality(df, LAT, LON, params)
    assert out.loc[0, "GPS_Accurate"] == "Yes"
    assert out.loc[1, "GPS_Issue_Reasons"] == "ADMIN_MISMATCH"


def test_polygon_lookup():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    polys = gpd.GeoDataFrame(
        {"prov": ["West", "East"], "dist": ["W1", "E1"]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=4326,
    )
    lat = np.array([5.0, 5.0, 50.0, np.nan])
    lon = np.array([5.0, 15.0, 5.0, 5.0])
    prov, dist = g.lookup_polygons(lat, lon, polys, "prov", "dist")
    assert list(prov[:2]) == ["West", "East"]
    assert list(dist[:2]) == ["W1", "E1"]
    assert pd.isna(prov[2]) and pd.isna(prov[3])


def test_polygon_lookup_without_district_column():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    polys = gpd.GeoDataFrame({"prov": ["West"]}, geometry=[box(0, 0, 10, 10)], crs=4326)
    prov, dist = g.lookup_polygons(np.array([5.0]), np.array([5.0]), polys, "prov", None)
    assert prov[0] == "West" and dist[0] is None


def test_performance_100k_points():
    import time

    rng = np.random.default_rng(0)
    n = 100_000
    df = pd.DataFrame({
        "KEY": [f"k{i}" for i in range(n)],
        "Village": rng.integers(0, 500, n).astype(str),
        LAT: 34 + rng.random(n) * 2,
        LON: 68 + rng.random(n) * 2,
    })
    t0 = time.time()
    out = g.analyze_gps(df, LAT, LON, "KEY", "Village", g.GpsParams())
    out = g.finalize_quality(out, LAT, LON, g.GpsParams())
    assert time.time() - t0 < 30
    assert len(out) == n


def test_polygon_lookup_same_column_for_both_levels():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    polys = gpd.GeoDataFrame({"name": ["West"]}, geometry=[box(0, 0, 10, 10)], crs=4326)
    prov, dist = g.lookup_polygons(np.array([5.0]), np.array([5.0]), polys, "name", "name")
    assert prov[0] == "West" and dist[0] == "West"


def test_compare_admin_skips_level_missing_from_boundaries():
    df = pd.DataFrame({"Province": ["Kabul", "Kabul"], "District": ["Paghman", "Paghman"]})
    dist = np.array(["Paghman", "Bagrami"], dtype=object)
    out = g.compare_admin(df, "Province", "District", None, dist, 85)
    assert list(out["Admin_Match_Status"]) == [g.STATUS_HIGH, g.STATUS_LOW]
    assert (out["GPS_Province"] == "Not Available").all()
