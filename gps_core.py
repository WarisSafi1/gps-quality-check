"""Core GPS quality checks. No Streamlit imports so the logic stays testable.

All distances are great-circle metres. Points are projected onto the unit
sphere (x, y, z) so a KD-tree can answer neighbour queries exactly and fast,
then chord lengths are converted back to metres.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

EARTH_RADIUS_M = 6_371_000.0

# Generic words that differ between data sources and hide real name matches.
_GENERIC_WORDS = {
    "province", "district", "city", "county", "state", "governorate",
    "municipality", "region", "prefecture", "department", "of", "the",
}

STATUS_HIGH = "High Match"
STATUS_PROVINCE_ONLY = "Province Match Only"
STATUS_LOW = "Low Match"
STATUS_NOT_FOUND = "GPS Data Not Found"
STATUS_NOT_CHECKED = "Not Checked"


@dataclass(frozen=True)
class GpsParams:
    near_distance_m: float = 15.0
    cluster_radius_m: float = 50.0
    min_cluster_points: int = 10
    iqr_multiplier: float = 1.5
    min_village_points: int = 5


# ---------------------------------------------------------------- geometry
def coerce_coordinates(series: pd.Series) -> np.ndarray:
    """Convert a column to float, accepting text and decimal commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    text = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").to_numpy(dtype=float)


def valid_coordinates(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """True where a point is finite, in range and not on a zero axis."""
    with np.errstate(invalid="ignore"):
        return (
            np.isfinite(lat) & np.isfinite(lon)
            & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
            & (lat != 0) & (lon != 0)
        )


def _to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _m_to_chord(metres: float) -> float:
    return 2.0 * np.sin(metres / (2.0 * EARTH_RADIUS_M))


def _chord_to_m(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def _haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ------------------------------------------------------------ spatial rules
def nearest_points(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (m) and local index of the nearest other point.

    Exact duplicates are handled: the query returns the point itself and its
    twin in arbitrary order, so the own index is skipped explicitly.
    """
    n = len(xyz)
    if n < 2:
        return np.full(n, np.nan), np.full(n, -1)
    dist, idx = cKDTree(xyz).query(xyz, k=2)
    first_is_other = idx[:, 0] != np.arange(n)
    nn_idx = np.where(first_is_other, idx[:, 0], idx[:, 1])
    nn_dist = np.where(first_is_other, dist[:, 0], dist[:, 1])
    return _chord_to_m(nn_dist), nn_idx


def nearest_other_village(
    xyz: np.ndarray, codes: np.ndarray, radius_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point of a different village within radius_m (local indices)."""
    n = len(xyz)
    dist = np.full(n, np.nan)
    idx = np.full(n, -1)
    if n < 2:
        return dist, idx
    pairs = cKDTree(xyz).query_pairs(_m_to_chord(radius_m), output_type="ndarray")
    if len(pairs) == 0:
        return dist, idx
    a, b = pairs[:, 0], pairs[:, 1]
    keep = (codes[a] != codes[b]) & (codes[a] >= 0) & (codes[b] >= 0)
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return dist, idx
    chord = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    chords = np.concatenate([chord, chord])
    order = np.lexsort((chords, src))  # by source point, then by distance
    src, dst, chords = src[order], dst[order], chords[order]
    first = np.r_[True, src[1:] != src[:-1]]
    dist[src[first]] = _chord_to_m(chords[first])
    idx[src[first]] = dst[first]
    return dist, idx


def village_outliers(
    lat: np.ndarray, lon: np.ndarray, codes: np.ndarray, params: GpsParams
) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the village median centre and an IQR-based outlier flag."""
    frame = pd.DataFrame({"v": codes, "lat": lat, "lon": lon})
    grouped = frame.groupby("v")
    centre_lat = grouped["lat"].transform("median").to_numpy()
    centre_lon = grouped["lon"].transform("median").to_numpy()
    frame["d"] = _haversine_m(lat, lon, centre_lat, centre_lon)
    gd = frame.groupby("v")["d"]
    q1 = gd.transform("quantile", 0.25)
    q3 = gd.transform("quantile", 0.75)
    count = gd.transform("count")
    upper = q3 + params.iqr_multiplier * (q3 - q1)
    flag = (
        (codes >= 0) & (count >= params.min_village_points)
        & ((q3 - q1) > 0) & (frame["d"] > upper)
    )
    return frame["d"].to_numpy(), flag.to_numpy()


def dense_clusters(xyz: np.ndarray, params: GpsParams) -> np.ndarray:
    """DBSCAN labels (-1 = not in a dense cluster)."""
    if len(xyz) < params.min_cluster_points:
        return np.full(len(xyz), -1)
    model = DBSCAN(
        eps=_m_to_chord(params.cluster_radius_m),
        min_samples=params.min_cluster_points,
        algorithm="kd_tree",
        n_jobs=-1,
    )
    return model.fit(xyz).labels_


def analyze_gps(
    df: pd.DataFrame, lat_col: str, lon_col: str, key_col: str,
    village_col: str, params: GpsParams,
) -> pd.DataFrame:
    """Return a copy of df with the spatial quality columns added."""
    out = df.copy()
    n = len(out)
    lat = coerce_coordinates(out[lat_col])
    lon = coerce_coordinates(out[lon_col])
    valid = valid_coordinates(lat, lon)
    vi = np.flatnonzero(valid)

    keys = out[key_col].astype(str).to_numpy(dtype=object)
    names = out[village_col].astype(str).to_numpy(dtype=object)
    norm = out[village_col].astype("string").str.strip().str.casefold()
    norm = norm.mask(norm == "")
    codes_all = pd.factorize(norm)[0]  # missing village -> -1

    out["Nearest_Point_KEY"] = ""
    out["Nearest_Point_Distance_m"] = np.nan
    out["Close_another_village_point_KEY"] = ""
    out["Close_another_village_point_Distance_m"] = np.nan
    out["Conflict_Village_KEY"] = ""
    out["Conflict_Village_Name"] = ""
    out["Conflict_Village_Distance_m"] = np.nan
    out["Is_Outlier"] = False
    out["Distance_To_Village_Center_m"] = np.nan
    out["Is_In_Cluster"] = False
    out["Cluster_ID"] = -1

    if len(vi) == 0:
        return out

    xyz = _to_xyz(lat[vi], lon[vi])
    codes = codes_all[vi]
    k_valid, v_valid = keys[vi], names[vi]

    def pick(source: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return np.where(idx >= 0, source[np.clip(idx, 0, None)], "")

    nn_dist, nn_idx = nearest_points(xyz)
    out.loc[valid, "Nearest_Point_Distance_m"] = nn_dist
    out.loc[valid, "Nearest_Point_KEY"] = pick(k_valid, nn_idx)

    radius = max(params.near_distance_m, params.cluster_radius_m)
    ov_dist, ov_idx = nearest_other_village(xyz, codes, radius)
    out.loc[valid, "Close_another_village_point_Distance_m"] = ov_dist
    out.loc[valid, "Close_another_village_point_KEY"] = pick(k_valid, ov_idx)
    conflict = ov_dist <= params.near_distance_m  # NaN compares False
    conflict_idx = np.where(conflict, ov_idx, -1)
    out.loc[valid, "Conflict_Village_Distance_m"] = np.where(conflict, ov_dist, np.nan)
    out.loc[valid, "Conflict_Village_KEY"] = pick(k_valid, conflict_idx)
    out.loc[valid, "Conflict_Village_Name"] = pick(v_valid, conflict_idx)

    dist_centre, outlier = village_outliers(lat[vi], lon[vi], codes, params)
    out.loc[valid, "Distance_To_Village_Center_m"] = dist_centre
    out.loc[valid, "Is_Outlier"] = outlier

    labels = dense_clusters(xyz, params)
    out.loc[valid, "Cluster_ID"] = labels
    out.loc[valid, "Is_In_Cluster"] = labels != -1
    return out


# ------------------------------------------------------------ name matching
def normalize_name(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    words = [w for w in text.split() if w not in _GENERIC_WORDS]
    return " ".join(words)


try:  # rapidfuzz is much faster, difflib is the fallback
    from rapidfuzz import fuzz as _fuzz

    def _ratio(a: str, b: str) -> float:
        return float(_fuzz.ratio(a, b))
except ImportError:  # pragma: no cover
    def _ratio(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0


def name_similarity(provided: pd.Series, derived: pd.Series) -> np.ndarray:
    """Similarity (0-100) per row, computed once per unique name pair."""
    pairs = pd.DataFrame({
        "a": provided.map(normalize_name).to_numpy(),
        "b": derived.map(normalize_name).to_numpy(),
    })
    group = pairs.groupby(["a", "b"], sort=False).ngroup().to_numpy()
    uniq = pairs.drop_duplicates()  # same first-appearance order as ngroup
    scores = np.array([
        0.0 if (not a or not b) else (100.0 if a == b else _ratio(a, b))
        for a, b in zip(uniq["a"], uniq["b"])
    ])
    return scores[group]


def compare_admin(
    df: pd.DataFrame, province_col: str, district_col: str,
    gps_province: np.ndarray, gps_district: np.ndarray, threshold: float,
) -> pd.DataFrame:
    """Add GPS-derived admin names, similarities and a match status."""
    out = df.copy()
    out["GPS_Province"] = pd.Series(gps_province, index=out.index).fillna("Not Found")
    out["GPS_District"] = pd.Series(gps_district, index=out.index).fillna("Not Found")
    out["Admin_Similarity_Province"] = name_similarity(out[province_col], out["GPS_Province"])
    out["Admin_Similarity_District"] = name_similarity(out[district_col], out["GPS_District"])

    prov_ok = out["Admin_Similarity_Province"] >= threshold
    dist_ok = out["Admin_Similarity_District"] >= threshold
    found = (out["GPS_Province"] != "Not Found") | (out["GPS_District"] != "Not Found")
    out["Admin_Match_Status"] = np.select(
        [~found, prov_ok & dist_ok, prov_ok],
        [STATUS_NOT_FOUND, STATUS_HIGH, STATUS_PROVINCE_ONLY],
        default=STATUS_LOW,
    )
    return out


# ------------------------------------------------------------- admin lookup
def lookup_polygons(
    lat: np.ndarray, lon: np.ndarray, boundaries, province_col: str | None,
    district_col: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Province and district names from an admin boundary GeoDataFrame."""
    import geopandas as gpd

    n = len(lat)
    prov = np.full(n, None, dtype=object)
    dist = np.full(n, None, dtype=object)
    valid = valid_coordinates(lat, lon)
    vi = np.flatnonzero(valid)
    if len(vi) == 0:
        return prov, dist
    cols = list(dict.fromkeys(c for c in (province_col, district_col) if c))
    polys = boundaries[cols + ["geometry"]]
    if polys.crs is None:
        polys = polys.set_crs(4326)
    else:
        polys = polys.to_crs(4326)
    points = gpd.GeoDataFrame(
        {"row": vi}, geometry=gpd.points_from_xy(lon[vi], lat[vi]), crs=4326
    )
    joined = gpd.sjoin(points, polys, how="left", predicate="intersects")
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()
    if province_col:
        prov[vi] = joined[province_col].to_numpy(dtype=object)
    if district_col:
        dist[vi] = joined[district_col].to_numpy(dtype=object)
    return prov, dist


def lookup_osm(
    lat: np.ndarray, lon: np.ndarray, cache: dict, delay: float = 1.0,
    progress=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Province and district from Nominatim, one request per unique location.

    Coordinates are rounded to 4 decimals (about 11 m) so repeated points share
    a request. Failed requests are not cached, so a rerun retries them.
    """
    import time
    from geopy.geocoders import Nominatim

    n = len(lat)
    prov = np.full(n, None, dtype=object)
    dist = np.full(n, None, dtype=object)
    valid = valid_coordinates(lat, lon)
    vi = np.flatnonzero(valid)
    if len(vi) == 0:
        return prov, dist

    pts = pd.DataFrame({"la": np.round(lat[vi], 4), "lo": np.round(lon[vi], 4)})
    gid = pts.groupby(["la", "lo"], sort=False).ngroup().to_numpy()
    uniq = pts.drop_duplicates()
    geolocator = Nominatim(user_agent="gps_quality_check", timeout=10)

    results = []
    total = len(uniq)
    for i, (la, lo) in enumerate(zip(uniq["la"], uniq["lo"])):
        key = f"{la:.4f},{lo:.4f}"
        if key in cache:
            value = cache[key]
        else:
            try:
                loc = geolocator.reverse((la, lo), exactly_one=True, language="en")
                addr = loc.raw.get("address", {}) if loc and loc.raw else {}
                value = (
                    addr.get("state") or addr.get("province"),
                    addr.get("county") or addr.get("district") or addr.get("state_district"),
                )
                cache[key] = value
            except Exception:
                value = None
            time.sleep(delay)
        results.append(value or (None, None))
        if progress and (i % 10 == 0 or i == total - 1):
            progress((i + 1) / total)

    res = np.array(results, dtype=object).reshape(-1, 2)
    prov[vi] = res[gid, 0]
    dist[vi] = res[gid, 1]
    return prov, dist


# ------------------------------------------------------------ final verdict
def finalize_quality(
    df: pd.DataFrame, lat_col: str, lon_col: str, params: GpsParams
) -> pd.DataFrame:
    """Combine all rules into reason codes, descriptions and the Yes/No flag."""
    out = df.copy()
    lat = coerce_coordinates(out[lat_col])
    lon = coerce_coordinates(out[lon_col])
    status = out["Admin_Match_Status"] if "Admin_Match_Status" in out else None

    rules = [
        ("INVALID", ~valid_coordinates(lat, lon),
         "Missing, zero, or invalid coordinates"),
        ("DUPLICATE", (out["Nearest_Point_Distance_m"] <= params.near_distance_m).to_numpy(),
         "Too close to another point"),
        ("OUTLIER", out["Is_Outlier"].to_numpy(), "Outlier within village"),
        ("CONFLICT", out["Conflict_Village_Distance_m"].notna().to_numpy(),
         "Too close to point from different village"),
        ("CLUSTER", out["Is_In_Cluster"].to_numpy(), "Part of dense point cluster"),
    ]
    if status is not None:
        bad = status.isin([STATUS_LOW, STATUS_NOT_FOUND]).to_numpy()
        rules.append(("ADMIN_MISMATCH", bad, "Administrative data mismatch"))

    reasons = pd.Series("", index=out.index, dtype=object)
    texts = pd.Series("", index=out.index, dtype=object)
    for code, mask, text in rules:
        mask = pd.Series(np.asarray(mask, dtype=bool), index=out.index)
        reasons = reasons.mask(mask, reasons + code + ",")
        texts = texts.mask(mask, texts + text + "; ")
    reasons = reasons.str.rstrip(",")
    texts = texts.str.rstrip("; ")
    clean = reasons == ""
    out["GPS_Issue_Reasons"] = reasons.mask(clean, "NONE")
    out["GPS_Issue_Description"] = texts.mask(clean, "No issues detected")
    out["GPS_Accurate"] = np.where(clean, "Yes", "No")
    return out
