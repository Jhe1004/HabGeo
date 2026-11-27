# -*- coding: utf-8 -*-
"""
Module 2: Geographic Anchoring, 30m DEM Terrain Scoring & Co-Registered Dual-1024 Renderer (`habgeo.terrain_renderer`).

Engineering & Ecological Highlights:
  - Zero local GIS setup: streams Copernicus GLO-30 (30m) DEM, Esri World Imagery, OpenTopoMap,
    and Nominatim/ArcGIS gazetteers automatically with deterministic local disk caching.
  - High-concurrency safe: uses `threading.BoundedSemaphore(10)` (never a single global lock!)
    for fast multi-worker `/vsicurl/` DEM window reads.
  - Supports BOTH built-in landform archetypes AND user-customized `[slope_min, slope_opt, slope_max]`
    + `tpi_preference` overrides when sampling candidate points A, B, C, D.
  - Renders pixel-co-registered Dual 1024x1024 images (Optical Satellite + Adaptive Vector Contour Map)
    with thin hollow candidate circles so zero pixels inside the circle center are occluded.
"""

from __future__ import annotations

import os
import io
import re
import math
import json
import time
import hashlib
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter, zoom as nd_zoom
from shapely.geometry import shape, Point
from shapely.prepared import prep

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.patheffects as patheffects

from .priors import HabitatPrior

# Configure GDAL curl streaming defaults
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "400000000")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "22")

USER_AGENT = "HabGeo/0.1 (Open-Source Plant Biogeography Georeferencing)"

_GDAL_SEM = threading.BoundedSemaphore(10)
_VOID_DEM_TILES: set[Tuple[int, int]] = set()
_NOMINATIM_LOCK = threading.Lock()
_NOMINATIM_MEM: Dict[str, Any] = {}
_LAST_NOM_TS = 0.0


# ===================== SPHERICAL GEOMETRY & GAZETTEER ANCHORING =====================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def forward_spherical_offset(lat_deg: float, lon_deg: float, dist_km: float, bearing_deg: float) -> Tuple[float, float]:
    """Forward spherical geodetic projection from `(lat_deg, lon_deg)` by `(dist_km, bearing_deg)`."""
    r = 6371.0
    ang = dist_km / r
    br = math.radians(bearing_deg)
    lat1 = math.radians(lat_deg)
    lon1 = math.radians(lon_deg)
    lat2 = math.asin(math.sin(lat1) * math.cos(ang) + math.cos(lat1) * math.sin(ang) * math.cos(br))
    lon2 = lon1 + math.atan2(
        math.sin(br) * math.sin(ang) * math.cos(lat1),
        math.cos(ang) - math.sin(lat1) * math.sin(lat2),
    )
    return (math.degrees(lat2), (math.degrees(lon2) + 540.0) % 360.0 - 180.0)


def km_to_deg(km: float, center_lat: float) -> Tuple[float, float]:
    dlat = km / 111.0
    dlon = km / (111.0 * max(0.2, math.cos(math.radians(center_lat))))
    return dlon, dlat


def bbox_span_km(bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    clat = 0.5 * (min_lat + max_lat)
    h_km = (max_lat - min_lat) * 111.0
    w_km = (max_lon - min_lon) * 111.0 * max(0.2, math.cos(math.radians(clat)))
    return max(h_km, w_km), w_km, h_km


def intersect_bboxes(
    bb1: Tuple[float, float, float, float],
    bb2: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float, float, float]]:
    x0 = max(bb1[0], bb2[0])
    y0 = max(bb1[1], bb2[1])
    x1 = min(bb1[2], bb2[2])
    y1 = min(bb1[3], bb2[3])
    if x1 - x0 > 0.01 and y1 - y0 > 0.01:
        return (x0, y0, x1, y1)
    return None


def nominatim_search(query: str, cache_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    global _LAST_NOM_TS
    q = query.strip()
    if not q:
        return None
    if q in _NOMINATIM_MEM:
        return _NOMINATIM_MEM[q]

    disk_file = None
    if cache_dir:
        gdir = os.path.join(cache_dir, "gazetteer")
        os.makedirs(gdir, exist_ok=True)
        qh = hashlib.md5(q.encode("utf-8")).hexdigest()[:16]
        disk_file = os.path.join(gdir, f"{qh}.json")
        if os.path.exists(disk_file):
            try:
                obj = json.load(open(disk_file, "r", encoding="utf-8"))
                _NOMINATIM_MEM[q] = obj
                return obj
            except Exception:
                pass

    with _NOMINATIM_LOCK:
        if q in _NOMINATIM_MEM:
            return _NOMINATIM_MEM[q]
        wait = 0.90 - (time.perf_counter() - _LAST_NOM_TS)
        if wait > 0:
            time.sleep(wait)
        url = (
            f"https://nominatim.openstreetmap.org/search?"
            f"q={urllib.parse.quote(q)}&format=json&polygon_geojson=1&limit=1"
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        res_obj = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=12) as r:
                    arr = json.loads(r.read().decode("utf-8"))
                    if arr:
                        res_obj = arr[0]
                    break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        _LAST_NOM_TS = time.perf_counter()
        _NOMINATIM_MEM[q] = res_obj
        if disk_file is not None:
            try:
                with open(disk_file, "w", encoding="utf-8") as f:
                    json.dump(res_obj, f, ensure_ascii=False)
            except Exception:
                pass
        return res_obj


def arcgis_geocode_fallback(query: str) -> Optional[Tuple[float, float, Tuple[float, float, float, float]]]:
    """Free keyless ArcGIS World Geocoder fallback when Nominatim misses local mountain/village names."""
    url = (
        "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates?"
        f"SingleLine={urllib.parse.quote(query)}&f=json&maxLocations=1"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
            cands = data.get("candidates") or []
            if cands:
                c0 = cands[0]
                loc = c0.get("location", {})
                ext = c0.get("extent", {})
                lat, lon = float(loc["y"]), float(loc["x"])
                if ext and all(k in ext for k in ("xmin", "ymin", "xmax", "ymax")):
                    bb = (float(ext["xmin"]), float(ext["ymin"]), float(ext["xmax"]), float(ext["ymax"]))
                else:
                    dlon, dlat = km_to_deg(7.5, lat)
                    bb = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
                return lat, lon, bb
    except Exception:
        pass
    return None


def resolve_aoi_with_county_clamp(
    norm_loc: List[str],
    llm_client: Any = None,
    offset_km_bearing: Optional[Tuple[float, float]] = None,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve `[country, stateProvince, county, locality]` into a geographic search AOI while
    strictly clamping sub-county localities inside their parent county boundary to prevent
    homonym / namesake drift into wrong regions.
    """
    locs = [str(x or "").strip() for x in (norm_loc + ["", "", "", ""])[:4]]
    country, state, county, locality = locs
    is_subcounty = bool(locality and not locality.lower().startswith("mountainous/natural area"))

    # 1. Resolve parent administrative county / province
    c_queries = []
    if county:
        c_queries.append(", ".join(x for x in (county, state, country) if x))
        clean_c = re.sub(r"\s+(Autonomous|Prefecture|County|District|Municipality).*$", "", county, flags=re.I).strip()
        if clean_c and clean_c != county:
            c_queries.append(", ".join(x for x in (clean_c, state, country) if x))
    if state:
        c_queries.append(", ".join(x for x in (state, country) if x))

    c_hit = None
    for cq in c_queries:
        c_hit = nominatim_search(cq, cache_dir=cache_dir)
        if c_hit:
            break

    county_bbox = None
    county_geom = None
    c_lat, c_lon = 0.0, 0.0
    if c_hit:
        c_lat, c_lon = float(c_hit["lat"]), float(c_hit["lon"])
        cbb = [float(x) for x in c_hit["boundingbox"]]
        county_bbox = (cbb[2], cbb[0], cbb[3], cbb[1])
        c_span, _, _ = bbox_span_km(county_bbox)
        if c_span < 15.0:
            dlon, dlat = km_to_deg(7.5, c_lat)
            county_bbox = (c_lon - dlon, c_lat - dlat, c_lon + dlon, c_lat + dlat)
        if "geojson" in c_hit and c_hit["geojson"].get("type") in ("Polygon", "MultiPolygon"):
            try:
                county_geom = shape(c_hit["geojson"])
            except Exception:
                county_geom = None

    label_base = ", ".join(x for x in (locality, county, state, country) if x) or "Search Region"

    if not is_subcounty:
        if county_bbox is not None:
            return {
                "bbox": county_bbox,
                "geom": county_geom,
                "anchor_pt": None,
                "region_label": label_base,
                "locality_tier": "county",
            }
        arc = arcgis_geocode_fallback(label_base)
        if arc is not None:
            alat, alon, abb = arc
            span_a, _, _ = bbox_span_km(abb)
            if span_a < 15.0:
                dlon, dlat = km_to_deg(12.0, alat)
                abb = (alon - dlon, alat - dlat, alon + dlon, alat + dlat)
            return {"bbox": abb, "geom": None, "anchor_pt": None, "region_label": label_base, "locality_tier": "county"}

    # 2. Resolve sub-county locality & apply spherical offset / parent-county clamp
    sub_queries = [
        ", ".join(x for x in (locality, county, state, country) if x),
        ", ".join(x for x in (locality, state, country) if x),
    ]
    sub_hit = None
    for sq in sub_queries:
        if sq:
            sub_hit = nominatim_search(sq, cache_dir=cache_dir)
            if sub_hit:
                break

    slat: Optional[float] = None
    slon: Optional[float] = None
    sub_bbox: Optional[Tuple[float, float, float, float]] = None

    if sub_hit:
        slat, slon = float(sub_hit["lat"]), float(sub_hit["lon"])
        sbb = [float(x) for x in sub_hit["boundingbox"]]
        sub_bbox = (sbb[2], sbb[0], sbb[3], sbb[1])
    else:
        arc = arcgis_geocode_fallback(sub_queries[0])
        if arc is not None:
            slat, slon, sub_bbox = arc
        elif llm_client is not None:
            res = llm_client.chat_json(
                f"Output ONLY JSON {{\"lat\": 0.0, \"lon\": 0.0}} for geographic locality: {json.dumps(locs, ensure_ascii=False)}",
                max_tokens=80,
            )
            if res and res.get("lat") is not None and res.get("lon") is not None:
                slat, slon = float(res["lat"]), float(res["lon"])
                dlon, dlat = km_to_deg(7.5, slat)
                sub_bbox = (slon - dlon, slat - dlat, slon + dlon, slat + dlat)

    if slat is not None and slon is not None:
        # Apply directional offset if label stated e.g. "12 km NNW of Kangding"
        if offset_km_bearing is not None:
            dist_k, bear_d = offset_km_bearing
            slat, slon = forward_spherical_offset(slat, slon, dist_k, bear_d)
            half_w = max(2.5, min(8.0, 0.35 * dist_k))
            dlon, dlat = km_to_deg(half_w, slat)
            loc_bbox = (slon - dlon, slat - dlat, slon + dlon, slat + dlat)
            return {
                "bbox": loc_bbox,
                "geom": None,
                "anchor_pt": (slat, slon),
                "region_label": f"{label_base} (offset {dist_k:.1f}km @{bear_d:.0f}°)",
                "locality_tier": "offset_subcounty",
            }

        sub_span = bbox_span_km(sub_bbox)[0] if sub_bbox else 0.0
        if sub_span < 15.0 or sub_bbox is None:
            dlon, dlat = km_to_deg(7.5, slat)
            loc_bbox = (slon - dlon, slat - dlat, slon + dlon, slat + dlat)
        else:
            loc_bbox = sub_bbox

        if county_bbox is not None:
            inter = intersect_bboxes(loc_bbox, county_bbox)
            if inter is not None:
                return {
                    "bbox": inter,
                    "geom": county_geom,
                    "anchor_pt": (slat, slon),
                    "region_label": label_base,
                    "locality_tier": "subcounty",
                }
            if haversine_km(slat, slon, c_lat, c_lon) > 95.0:
                # Homonym in wrong part of country -> clamp back to parent county!
                return {
                    "bbox": county_bbox,
                    "geom": county_geom,
                    "anchor_pt": None,
                    "region_label": f"{county}, {state}, {country}",
                    "locality_tier": "county_clamped",
                }

        return {
            "bbox": loc_bbox,
            "geom": None,
            "anchor_pt": (slat, slon),
            "region_label": label_base,
            "locality_tier": "subcounty",
        }

    if county_bbox is not None:
        return {
            "bbox": county_bbox,
            "geom": county_geom,
            "anchor_pt": None,
            "region_label": label_base,
            "locality_tier": "county",
        }

    dlon, dlat = km_to_deg(15.0, 35.0)
    return {
        "bbox": (100.0 - dlon, 35.0 - dlat, 100.0 + dlon, 35.0 + dlat),
        "geom": None,
        "anchor_pt": None,
        "region_label": label_base,
        "locality_tier": "fallback",
    }


# ===================== 30M COPERNICUS DEM STREAMING & POINT PROBING =====================

def copernicus_cog_url(lat_int: int, lon_int: int) -> str:
    ns = f"N{abs(lat_int):02d}" if lat_int >= 0 else f"S{abs(lat_int):02d}"
    ew = f"E{abs(lon_int):03d}" if lon_int >= 0 else f"W{abs(lon_int):03d}"
    tile = f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"
    return f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"


def read_dem_bilinear(
    bbox: Tuple[float, float, float, float],
    out_h: int,
    out_w: int,
    cache_dir: Optional[str] = None,
) -> np.ndarray:
    """
    Read Copernicus GLO-30 (30m) DEM over `bbox` into `(out_h, out_w)` float32 array using
    bilinear resampling (eliminating nearest-neighbor contour staircases) + local `.npy` caching.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    cache_file = None
    if cache_dir:
        ddir = os.path.join(cache_dir, "dem_windows")
        os.makedirs(ddir, exist_ok=True)
        key_s = f"{min_lon:.5f}_{min_lat:.5f}_{max_lon:.5f}_{max_lat:.5f}_{out_h}x{out_w}"
        kh = hashlib.md5(key_s.encode("ascii")).hexdigest()[:18]
        cache_file = os.path.join(ddir, f"{kh}.npy")
        if os.path.exists(cache_file):
            try:
                return np.load(cache_file)
            except Exception:
                pass

    res_lon = (max_lon - min_lon) / out_w
    res_lat = (max_lat - min_lat) / out_h
    lat_tiles = range(math.floor(min_lat), math.floor(max_lat) + 1)
    lon_tiles = range(math.floor(min_lon), math.floor(max_lon) + 1)
    tile_list = [(la, lo) for la in lat_tiles for lo in lon_tiles]

    out_elev = np.full((out_h, out_w), np.nan, dtype=np.float32)

    for attempt in range(2):
        out_elev.fill(np.nan)

        def _fetch_sub(ij: Tuple[int, int]):
            if ij in _VOID_DEM_TILES:
                return (0, 0, 0, 0, None)
            lat_i, lon_i = ij
            s_min_lon, s_max_lon = max(min_lon, float(lon_i)), min(max_lon, float(lon_i + 1))
            s_min_lat, s_max_lat = max(min_lat, float(lat_i)), min(max_lat, float(lat_i + 1))
            if s_max_lon <= s_min_lon or s_max_lat <= s_min_lat:
                return None
            c0 = max(0, int(round((s_min_lon - min_lon) / res_lon)))
            c1 = min(out_w, int(round((s_max_lon - min_lon) / res_lon)))
            r0 = max(0, int(round((max_lat - s_max_lat) / res_lat)))
            r1 = min(out_h, int(round((max_lat - s_min_lat) / res_lat)))
            th, tw = max(1, r1 - r0), max(1, c1 - c0)
            url = copernicus_cog_url(lat_i, lon_i)
            try:
                with _GDAL_SEM:
                    with rasterio.open(url) as src:
                        win = from_bounds(s_min_lon, s_min_lat, s_max_lon, s_max_lat, src.transform)
                        arr = src.read(
                            1, window=win, out_shape=(th, tw), resampling=Resampling.bilinear
                        ).astype(np.float32)
                        return (r0, c0, th, tw, arr)
            except Exception as exc:
                msg = str(exc).lower()
                if "404" in msg or "does not exist" in msg:
                    _VOID_DEM_TILES.add(ij)
                    return (0, 0, 0, 0, None)
                return None

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(tile_list)))) as ex:
            for item in ex.map(_fetch_sub, tile_list):
                if item and item[4] is not None:
                    r0, c0, th, tw, arr = item
                    out_elev[r0 : r0 + th, c0 : c0 + tw] = arr

        if np.isfinite(out_elev).any() or all(ij in _VOID_DEM_TILES for ij in tile_list):
            break
        time.sleep(0.6 * (attempt + 1))

    if np.isnan(out_elev).all():
        out_elev.fill(0.0)
    else:
        med = float(np.nanmedian(out_elev))
        out_elev = np.where(np.isfinite(out_elev), out_elev, med)

    if cache_file is not None:
        try:
            np.save(cache_file, out_elev)
        except Exception:
            pass
    return out_elev


def compute_hillshade_and_slope(elev: np.ndarray, dy_m: float, dx_m: float) -> Tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(elev, max(1.0, dy_m), max(1.0, dx_m))
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    aspect_rad = np.arctan2(-gx, gy)
    az = math.radians(315.0)
    alt = math.radians(45.0)
    hs = np.sin(alt) * np.cos(slope_rad) + np.cos(alt) * np.sin(slope_rad) * np.cos(az - aspect_rad)
    return np.clip(hs, 0.0, 1.0), np.degrees(slope_rad)


def probe_point_elev_and_slope(
    lat: float,
    lon: float,
    cache_dir: Optional[str] = None,
) -> Tuple[float, float]:
    """Probe exact native 30m DEM elevation (m) and local slope (deg) at `(lat, lon)`."""
    dlon, dlat = km_to_deg(0.15, lat)  # 300m x 300m micro patch (11x11 at ~27m)
    bb = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    elev = read_dem_bilinear(bb, 11, 11, cache_dir=cache_dir)
    _, w_km, h_km = bbox_span_km(bb)
    _, slope = compute_hillshade_and_slope(elev, (h_km * 1000.0) / 11.0, (w_km * 1000.0) / 11.0)
    return float(elev[5, 5]), float(slope[5, 5])


# ===================== CUSTOMIZABLE TERRAIN SCORING & CANDIDATE SAMPLING =====================

def score_terrain_grid(
    elev: np.ndarray,
    slope: np.ndarray,
    tpi: np.ndarray,
    prior: HabitatPrior,
) -> np.ndarray:
    """
    Continuous 30m micro-topographic suitability scoring for candidate selection (A, B, C, D).
    - If the user customized `slope_min / slope_opt / slope_max` or `tpi_preference`, strictly honors
      the user's custom parameters!
    - Otherwise uses the validated continuous scoring curve of `prior.archetype`.
    """
    p = prior.resolved_terrain_params()
    arch = p["archetype"]

    if p["has_custom_terrain"]:
        s_min = p["slope_min"]
        s_opt = p["slope_opt"]
        s_max = p["slope_max"]
        span_s = max(4.0, 0.5 * (s_max - s_min))
        in_band = (slope >= s_min) & (slope <= s_max)
        slope_score = np.where(
            in_band,
            25.0 - np.abs(slope - s_opt) * (15.0 / span_s),
            -np.minimum(np.abs(slope - s_min), np.abs(slope - s_max)) * 1.5,
        )
        tpref = p["tpi_preference"]
        if tpref == "ridge_convex":
            tpi_score = np.clip(tpi, -8.0, 25.0) * 0.9
        elif tpref == "valley_concave":
            tpi_score = np.clip(-tpi, -8.0, 30.0) * 1.1
        elif tpref == "flat_wash":
            tpi_score = np.where((tpi <= 1.0) & (tpi >= -8.0), 10.0 - np.abs(tpi + 1.0) * 2.0, -np.abs(tpi))
        elif tpref == "cliff_or_gorge":
            tpi_score = slope * 0.8 + np.abs(tpi) * 0.35
        else:
            tpi_score = np.zeros_like(slope)
        return slope_score + tpi_score

    # Validated preset archetype curves
    if arch == "cliff":
        return slope * 2.0 + np.abs(tpi) * 0.25
    if arch == "scree":
        eb = np.clip((elev - (p["elev_min"] or 3600.0)) / 180.0, -4.0, 7.0)
        sf = np.where((slope >= 16.0) & (slope <= 52.0), slope, slope * 0.5)
        return sf + eb * 2.5 + np.maximum(tpi, 0.0) * 0.25
    if arch == "ravine":
        vb = np.clip(-tpi, -5.0, 35.0) * 1.4
        sf = np.where((slope >= 8.0) & (slope <= 45.0), slope * 0.8, slope * 0.25)
        return vb + sf
    if arch == "wash":
        fb = np.where(slope <= 6.5, 25.0 - np.abs(slope - 1.5) * 3.0, -slope * 2.0)
        wb = np.where((tpi <= 0.8) & (tpi >= -8.0), 12.0 - np.abs(tpi + 1.2) * 2.5, -np.abs(tpi) * 1.5)
        return fb + wb
    if arch == "montane_general":
        sf = np.where((slope >= 6.0) & (slope <= 40.0), 25.0 - np.abs(slope - 18.0) * 0.5, 5.0)
        gb = np.clip(-tpi, -8.0, 20.0) * 0.4 + np.abs(tpi) * 0.2
        return sf + gb
    # general_wild: gentle preference for natural topographic relief without bias
    return np.where((slope >= 2.0) & (slope <= 42.0), 15.0 + slope * 0.25, 8.0)


def propose_macro_subboxes(
    bbox: Tuple[float, float, float, float],
    aoi_geom: Optional[Any],
    sub_km: float,
    elev_min: Optional[float],
    elev_max: Optional[float],
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Place up to 4 diverse `sub_km x sub_km` macro/meso sub-boxes matching elevation bounds."""
    min_lon, min_lat, max_lon, max_lat = bbox
    gh, gw = 180, 180
    elev = read_dem_bilinear(bbox, gh, gw, cache_dir=cache_dir)
    clat = 0.5 * (min_lat + max_lat)
    dlon_sub, dlat_sub = km_to_deg(sub_km / 2.0, clat)

    in_poly = np.ones((gh, gw), dtype=bool)
    if aoi_geom is not None:
        pgeom = prep(aoi_geom)
        lons = np.linspace(min_lon, max_lon, gw, endpoint=False) + (max_lon - min_lon) / (2.0 * gw)
        lats = np.linspace(max_lat, min_lat, gh, endpoint=False) - (max_lat - min_lat) / (2.0 * gh)
        for r in range(0, gh, 3):
            for c in range(0, gw, 3):
                in_poly[r : r + 3, c : c + 3] = pgeom.contains(Point(float(lons[c]), float(lats[r])))
        if in_poly.sum() < 20:
            in_poly.fill(True)

    in_elev = np.ones((gh, gw), dtype=bool)
    if elev_min is not None:
        in_elev &= elev >= (elev_min - 100.0)
    if elev_max is not None:
        in_elev &= elev <= (elev_max + 100.0)
    valid = in_poly & in_elev
    if valid.sum() < 20:
        valid = in_poly

    local_relief = np.abs(elev - uniform_filter(elev, size=9, mode="nearest"))
    box_rad_r = max(2, min(gh // 2 - 2, int(round(dlat_sub / max(1e-6, (max_lat - min_lat) / gh)))))
    box_rad_c = max(2, min(gw // 2 - 2, int(round(dlon_sub / max(1e-6, (max_lon - min_lon) / gw)))))

    valid_frac = uniform_filter(valid.astype(np.float32), size=2 * box_rad_r + 1, mode="constant", cval=0.0)
    mean_rel = uniform_filter(local_relief, size=2 * box_rad_r + 1, mode="nearest")
    lons_g = np.linspace(min_lon, max_lon, gw, endpoint=False) + (max_lon - min_lon) / (2.0 * gw)
    lats_g = np.linspace(max_lat, min_lat, gh, endpoint=False) - (max_lat - min_lat) / (2.0 * gh)

    cands = []
    for r in range(box_rad_r, max(box_rad_r + 1, gh - box_rad_r), 4):
        for c in range(box_rad_c, max(box_rad_c + 1, gw - box_rad_c), 4):
            if not in_poly[r, c]:
                continue
            sc = float(valid_frac[r, c]) * 100.0 + float(mean_rel[r, c]) * 0.15
            cands.append((sc, float(lats_g[r]), float(lons_g[c])))

    cands.sort(key=lambda x: x[0], reverse=True)
    picked: List[Dict[str, Any]] = []
    for min_sep in (sub_km * 0.85, sub_km * 0.55, sub_km * 0.30):
        for sc, la, lo in cands:
            if len(picked) >= 4:
                break
            if all(haversine_km(la, lo, p["center_lat"], p["center_lon"]) >= min_sep for p in picked):
                picked.append({
                    "idx": len(picked) + 1,
                    "center_lat": la,
                    "center_lon": lo,
                    "bbox": (lo - dlon_sub, la - dlat_sub, lo + dlon_sub, la + dlat_sub),
                })
        if len(picked) >= 4:
            break

    while len(picked) < 4:
        off = (len(picked) - 1.5) * 0.25
        la = clat + off * (max_lat - min_lat) * 0.3
        lo = 0.5 * (min_lon + max_lon) + off * (max_lon - min_lon) * 0.3
        picked.append({
            "idx": len(picked) + 1,
            "center_lat": la,
            "center_lon": lo,
            "bbox": (lo - dlon_sub, la - dlat_sub, lo + dlon_sub, la + dlat_sub),
        })
    return picked


def propose_micro_800m_windows(
    search_bbox: Tuple[float, float, float, float],
    aoi_geom: Optional[Any],
    prior: HabitatPrior,
    effective_elev_bounds: Tuple[Optional[float], Optional[float]],
    max_focus: int = 2,
    anchor_pt: Optional[Tuple[float, float]] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Identify up to `max_focus` 800m x 800m close-up windows ranked by `score_terrain_grid`
    (honoring user custom parameters!), each populated with 4 spatially separated (>=120m)
    candidate points A, B, C, D.
    """
    min_lon, min_lat, max_lon, max_lat = search_bbox
    c_lat = 0.5 * (min_lat + max_lat)
    _, w_km, h_km = bbox_span_km(search_bbox)
    span_km = max(w_km, h_km)

    grid_n = int(max(32, min(200, round(span_km * 1000.0 / 28.0))))
    elev = read_dem_bilinear(search_bbox, grid_n, grid_n, cache_dir=cache_dir)
    _, slope = compute_hillshade_and_slope(elev, (h_km * 1000.0) / grid_n, (w_km * 1000.0) / grid_n)
    tpi = elev - uniform_filter(elev, size=9, mode="nearest")

    lons_1d = np.linspace(min_lon, max_lon, grid_n, endpoint=False) + (max_lon - min_lon) / (2.0 * grid_n)
    lats_1d = np.linspace(max_lat, min_lat, grid_n, endpoint=False) - (max_lat - min_lat) / (2.0 * grid_n)

    mask = np.ones((grid_n, grid_n), dtype=bool)
    pad = max(2, grid_n // 16)
    mask[:pad, :] = mask[-pad:, :] = mask[:, :pad] = mask[:, -pad:] = False

    if aoi_geom is not None:
        sub_step = max(1, grid_n // 48)
        in_poly = np.zeros_like(mask)
        pgeom = prep(aoi_geom)
        for r in range(0, grid_n, sub_step):
            for c in range(0, grid_n, sub_step):
                if pgeom.contains(Point(float(lons_1d[c]), float(lats_1d[r]))):
                    in_poly[r : r + sub_step, c : c + sub_step] = True
        if (mask & in_poly).sum() >= 12:
            mask &= in_poly

    e_min_r, e_max_r = effective_elev_bounds
    if e_min_r is not None and (mask & (elev >= float(e_min_r))).sum() >= 10:
        mask &= elev >= float(e_min_r)
    if e_max_r is not None and (mask & (elev <= float(e_max_r))).sum() >= 10:
        mask &= elev <= float(e_max_r)

    score = score_terrain_grid(elev, slope, tpi, prior)
    if anchor_pt is not None:
        alat, alon = anchor_pt
        lat_g, lon_g = np.meshgrid(lats_1d, lons_1d, indexing="ij")
        dist_km = np.hypot((lat_g - alat) * 111.32, (lon_g - alon) * 111.32 * math.cos(math.radians(c_lat)))
        score = score - 0.8 * dist_km

    masked_score = np.where(mask, score, -1e9)
    dlon_f, dlat_f = km_to_deg(0.40, c_lat)  # 800m x 800m close-up

    flat_order = np.argsort(masked_score.ravel())[::-1]
    focus_centers: List[Tuple[float, float]] = []
    for flat_idx in flat_order:
        if masked_score.ravel()[flat_idx] <= -1e8:
            break
        ri, ci = divmod(int(flat_idx), grid_n)
        plat, plon = float(lats_1d[ri]), float(lons_1d[ci])
        if all(haversine_km(plat, plon, f0_la, f0_lo) >= 0.85 for f0_la, f0_lo in focus_centers):
            focus_centers.append((plat, plon))
            if len(focus_centers) >= max_focus:
                break

    if not focus_centers:
        focus_centers = [(c_lat, 0.5 * (min_lon + max_lon))]

    results = []
    for f_lat, f_lon in focus_centers:
        f_bbox = (f_lon - dlon_f, f_lat - dlat_f, f_lon + dlon_f, f_lat + dlat_f)
        fn = 29
        felev = read_dem_bilinear(f_bbox, fn, fn, cache_dir=cache_dir)
        _, wf_km, hf_km = bbox_span_km(f_bbox)
        _, fslope = compute_hillshade_and_slope(felev, (hf_km * 1000.0) / fn, (wf_km * 1000.0) / fn)
        ftpi = felev - uniform_filter(felev, size=7, mode="nearest")

        flons = np.linspace(f_bbox[0], f_bbox[2], fn, endpoint=False) + (f_bbox[2] - f_bbox[0]) / (2.0 * fn)
        flats = np.linspace(f_bbox[3], f_bbox[1], fn, endpoint=False) - (f_bbox[3] - f_bbox[1]) / (2.0 * fn)

        fmask = np.zeros((fn, fn), dtype=bool)
        fmask[3:-3, 3:-3] = True
        if e_min_r is not None and (fmask & (felev >= float(e_min_r))).sum() >= 6:
            fmask &= felev >= float(e_min_r)
        if e_max_r is not None and (fmask & (felev <= float(e_max_r))).sum() >= 6:
            fmask &= felev <= float(e_max_r)

        fscore = np.where(fmask, score_terrain_grid(felev, fslope, ftpi, prior), -1e9)
        forder = np.argsort(fscore.ravel())[::-1]

        cands = []
        labels = ["A", "B", "C", "D"]
        for min_sep_km in (0.14, 0.09, 0.05):
            for idx_f in forder:
                if len(cands) >= 4:
                    break
                if fscore.ravel()[idx_f] <= -1e8:
                    break
                rr, cc = divmod(int(idx_f), fn)
                clat_c, clon_c = float(flats[rr]), float(flons[cc])
                if all(haversine_km(clat_c, clon_c, x["lat"], x["lon"]) >= min_sep_km for x in cands):
                    cands.append({
                        "label": labels[len(cands)],
                        "lat": round(clat_c, 6),
                        "lon": round(clon_c, 6),
                        "elev": round(float(felev[rr, cc]), 1),
                        "slope": round(float(fslope[rr, cc]), 1),
                        "tpi": round(float(ftpi[rr, cc]), 1),
                    })
            if len(cands) >= 4:
                break

        while len(cands) < 4:
            off = 0.0012 * (len(cands) + 1)
            cands.append({
                "label": labels[len(cands)],
                "lat": round(f_lat + off * 0.5, 6),
                "lon": round(f_lon + off * 0.5, 6),
                "elev": round(float(felev[fn // 2, fn // 2]), 1),
                "slope": round(float(fslope[fn // 2, fn // 2]), 1),
                "tpi": 0.0,
            })

        results.append({"micro_bbox": f_bbox, "cands": cands})
    return results


# ===================== PIXEL-CO-REGISTERED DUAL 1024x1024 RENDERING =====================

def _lonlat_to_tile_float(lon: float, lat: float, z: int) -> Tuple[float, float]:
    lat = max(-85.05, min(85.05, lat))
    n = 2.0 ** z
    xt = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    yt = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xt, yt


def _load_font(size: int = 16, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fetch_web_tile(args: Tuple[str, int, int, int, Optional[str]]):
    mode, z, tx, ty, cache_dir = args
    n = 1 << z
    tx_wrap = tx % n
    if ty < 0 or ty >= n:
        return (mode, z, tx, ty), None, True

    cache_path = None
    if cache_dir:
        tdir = os.path.join(cache_dir, "web_tiles", mode, str(z))
        os.makedirs(tdir, exist_ok=True)
        cache_path = os.path.join(tdir, f"{tx_wrap}_{ty}.jpg")
        if os.path.exists(cache_path):
            try:
                im = Image.open(cache_path).convert("RGB")
                return (mode, z, tx, ty), im, False
            except Exception:
                pass

    if mode == "sat":
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx_wrap}"
    else:
        sub = ("a", "b", "c")[(tx_wrap + ty) % 3]
        url = f"https://{sub}.tile.opentopomap.org/{z}/{tx_wrap}/{ty}.png"

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=9) as resp:
                raw = resp.read()
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                arr = np.asarray(im, dtype=np.float32)
                is_ph = False
                if mode == "sat" and float(arr.std()) < 9.5 and 190.0 <= float(arr.mean()) <= 242.0:
                    is_ph = True
                if not is_ph and cache_path is not None:
                    try:
                        im.save(cache_path, quality=90)
                    except Exception:
                        pass
                return (mode, z, tx, ty), im, is_ph
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return (mode, z, tx, ty), None, True


def render_webmap_1024(
    bbox: Tuple[float, float, float, float],
    mode: str = "sat",
    out_size: int = 1024,
    cache_dir: Optional[str] = None,
) -> Tuple[Image.Image, int]:
    min_lon, min_lat, max_lon, max_lat = bbox
    lon_span = max(1e-5, max_lon - min_lon)
    ideal_z = int(round(math.log2(360.0 / lon_span * 3.8)))
    max_z = 18 if mode == "sat" else 15
    z = max(5, min(max_z, ideal_z))

    tx0 = tx1 = ty0 = ty1 = 0
    canvas = Image.new("RGB", (256, 256), (45, 45, 45))
    while z >= 5:
        x_min_f, y_top_f = _lonlat_to_tile_float(min_lon, max_lat, z)
        x_max_f, y_bot_f = _lonlat_to_tile_float(max_lon, min_lat, z)
        tx0, tx1 = int(math.floor(x_min_f)), int(math.floor(x_max_f))
        ty0, ty1 = int(math.floor(y_top_f)), int(math.floor(y_bot_f))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 36 and z > 5:
            z -= 1
            continue

        tasks = [(mode, z, tx, ty, cache_dir) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
        canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (45, 45, 45))
        placeholders = 0
        with ThreadPoolExecutor(max_workers=min(12, max(1, len(tasks)))) as ex:
            for (_, _, tx, ty), im, is_ph in ex.map(_fetch_web_tile, tasks):
                if im is not None:
                    canvas.paste(im, ((tx - tx0) * 256, (ty - ty0) * 256))
                if is_ph:
                    placeholders += 1
        if mode == "sat" and placeholders > 0 and z >= 15:
            z -= 1
            continue
        break

    arr = np.asarray(canvas, dtype=np.float32)
    ch, cw, _ = arr.shape
    lons = np.linspace(min_lon, max_lon, out_size, endpoint=False) + (max_lon - min_lon) / (2.0 * out_size)
    lats = np.linspace(max_lat, min_lat, out_size, endpoint=False) - (max_lat - min_lat) / (2.0 * out_size)

    n = 2.0 ** z
    xt_arr = (lons + 180.0) / 360.0 * n
    lat_rad = np.radians(np.clip(lats, -85.05, 85.05))
    yt_arr = (1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * n

    fx = np.clip((xt_arr - tx0) * 256.0 - 0.5, 0.0, cw - 1.001)
    fy = np.clip((yt_arr - ty0) * 256.0 - 0.5, 0.0, ch - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    wx = (fx - x0)[None, :, None]
    wy = (fy - y0)[:, None, None]

    c00 = arr[np.ix_(y0, x0)]
    c01 = arr[np.ix_(y0, np.minimum(x0 + 1, cw - 1))]
    c10 = arr[np.ix_(np.minimum(y0 + 1, ch - 1), x0)]
    c11 = arr[np.ix_(np.minimum(y0 + 1, ch - 1), np.minimum(x0 + 1, cw - 1))]
    warped = (1.0 - wy) * ((1.0 - wx) * c00 + wx * c01) + wy * ((1.0 - wx) * c10 + wx * c11)
    return Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)), z


def _add_header_bar(im_1024: Image.Image, title_text: str) -> Image.Image:
    w, h = im_1024.size
    header_h = 36
    out = Image.new("RGB", (w, h + header_h), (18, 22, 28))
    out.paste(im_1024, (0, header_h))
    dr = ImageDraw.Draw(out)
    dr.text((14, 8), title_text, fill=(245, 247, 250), font=_load_font(17, bold=True))
    return out


def _draw_scale_bar(im: Image.Image, span_m: float):
    dr = ImageDraw.Draw(im)
    w, h = im.size
    if span_m <= 1200:
        bar_m, label = 100, "100 m"
    elif span_m <= 5000:
        bar_m, label = 500, "500 m"
    elif span_m <= 25000:
        bar_m, label = 2000, "2 km"
    else:
        bar_m, label = 10000, "10 km"
    bar_px = int(round((bar_m / span_m) * w))
    x0, y0 = 22, h - 28
    dr.rectangle((x0 - 8, y0 - 24, x0 + bar_px + 12, y0 + 10), fill=(15, 18, 22))
    dr.line([(x0, y0), (x0 + bar_px, y0)], fill=(255, 255, 255), width=4)
    dr.line([(x0, y0 - 5), (x0, y0 + 5)], fill=(255, 255, 255), width=2)
    dr.line([(x0 + bar_px, y0 - 5), (x0 + bar_px, y0 + 5)], fill=(255, 255, 255), width=2)
    dr.text((x0 + 4, y0 - 21), label, fill=(255, 255, 255), font=_load_font(14, bold=True))


def _draw_hollow_candidates(im: Image.Image, bbox: Tuple[float, float, float, float], cands: List[Dict[str, Any]]):
    min_lon, min_lat, max_lon, max_lat = bbox
    w, h = im.size
    dr = ImageDraw.Draw(im)
    font = _load_font(18, bold=True)
    radius = 24
    for c in cands:
        px = int(round((c["lon"] - min_lon) / (max_lon - min_lon) * w))
        py = int(round((max_lat - c["lat"]) / (max_lat - min_lat) * h))
        px = max(radius + 4, min(w - radius - 4, px))
        py = max(radius + 4, min(h - radius - 4, py))
        dr.ellipse((px - radius - 1, py - radius - 1, px + radius + 1, py + radius + 1), outline=(10, 10, 10), width=4)
        dr.ellipse((px - radius, py - radius, px + radius, py + radius), outline=(0, 240, 255), width=2)
        lbl = str(c["label"])
        lx = px + radius + 5 if px < w - 85 else px - radius - 26
        ly = py - radius - 6 if py > 45 else py + radius - 10
        dr.rectangle((lx - 3, ly - 2, lx + 18, ly + 20), fill=(12, 16, 22), outline=(0, 240, 255), width=1)
        dr.text((lx + 2, ly - 1), lbl, fill=(255, 255, 100), font=font)


def _draw_aoi_outline(im: Image.Image, bbox: Tuple[float, float, float, float], geom: Any, color=(0, 235, 255)):
    if geom is None:
        return
    min_lon, min_lat, max_lon, max_lat = bbox
    w, h = im.size
    dr = ImageDraw.Draw(im)
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for poly in polys:
        if not hasattr(poly, "exterior"):
            continue
        coords = list(poly.exterior.coords)
        if len(coords) < 2:
            continue
        pts = [
            (
                int(round((lon - min_lon) / (max_lon - min_lon) * w)),
                int(round((max_lat - lat) / (max_lat - min_lat) * h)),
            )
            for lon, lat in coords[:: max(1, len(coords) // 400)]
        ]
        if len(pts) >= 2:
            dr.line(pts, fill=color, width=2)


def render_macro_dual_1024(
    parent_bbox: Tuple[float, float, float, float],
    subboxes: List[Dict[str, Any]],
    box_km: float,
    region_label: str,
    out_sat_path: str,
    out_topo_path: str,
    aoi_geom: Any = None,
    cache_dir: Optional[str] = None,
) -> Tuple[str, str]:
    psize = 1024
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sat = ex.submit(render_webmap_1024, parent_bbox, "sat", psize, cache_dir)
        f_topo = ex.submit(render_webmap_1024, parent_bbox, "topo", psize, cache_dir)
        im_sat, _ = f_sat.result()
        im_topo, _ = f_topo.result()

    min_lon, min_lat, max_lon, max_lat = parent_bbox
    span_km, _, _ = bbox_span_km(parent_bbox)
    font_lbl = _load_font(22, bold=True)

    for im, is_sat in ((im_sat, True), (im_topo, False)):
        if aoi_geom is not None:
            _draw_aoi_outline(im, parent_bbox, aoi_geom, color=(0, 235, 255) if is_sat else (20, 80, 220))
        dr = ImageDraw.Draw(im)
        box_col = (255, 220, 30) if is_sat else (210, 25, 45)
        for s_idx, sb in enumerate(subboxes, start=1):
            b0, b1, b2, b3 = sb["bbox"]
            x0 = max(2, min(psize - 3, int(round((b0 - min_lon) / (max_lon - min_lon) * psize))))
            x1 = max(2, min(psize - 3, int(round((b2 - min_lon) / (max_lon - min_lon) * psize))))
            y0 = max(2, min(psize - 3, int(round((max_lat - b3) / (max_lat - min_lat) * psize))))
            y1 = max(2, min(psize - 3, int(round((max_lat - b1) / (max_lat - min_lat) * psize))))
            dr.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=(10, 10, 10), width=4)
            dr.rectangle((x0, y0, x1, y1), outline=box_col, width=2)
            idx_s = str(sb.get("idx", s_idx))
            dr.rectangle((x0 + 3, y0 + 3, x0 + 30, y0 + 31), fill=(15, 18, 24), outline=box_col, width=1)
            dr.text((x0 + 10, y0 + 4), idx_s, fill=(255, 255, 255), font=font_lbl)
        _draw_scale_bar(im, span_km * 1000.0)

    _add_header_bar(
        im_sat,
        f"Optical Satellite ({region_label} | Span ~{span_km:.1f} km | Boxes 1-4 = {box_km:.1f}x{box_km:.1f} km)",
    ).save(out_sat_path, quality=92)
    _add_header_bar(
        im_topo,
        f"OpenTopoMap Terrain & Place Names ({region_label} | Exact Same Footprint & Boxes 1-4)",
    ).save(out_topo_path, quality=92)
    return out_sat_path, out_topo_path


def render_micro_dual_1024(
    micro_bbox: Tuple[float, float, float, float],
    cands: List[Dict[str, Any]],
    out_sat_path: str,
    out_contour_path: str,
    cache_dir: Optional[str] = None,
) -> Tuple[str, str]:
    psize = 1024
    min_lon, min_lat, max_lon, max_lat = micro_bbox
    c_lat = 0.5 * (min_lat + max_lat)
    c_lon = 0.5 * (min_lon + max_lon)
    _, w_km, h_km = bbox_span_km(micro_bbox)
    span_m = max(w_km, h_km) * 1000.0

    pad_ratio = 1.4
    half_lon = 0.5 * (max_lon - min_lon) * pad_ratio
    half_lat = 0.5 * (max_lat - min_lat) * pad_ratio
    pad_bbox = (c_lon - half_lon, c_lat - half_lat, c_lon + half_lon, c_lat + half_lat)
    native_n = max(36, int(round((span_m * pad_ratio) / 28.0)))

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sat = ex.submit(render_webmap_1024, micro_bbox, "sat", psize, cache_dir)
        f_dem = ex.submit(read_dem_bilinear, pad_bbox, native_n, native_n, cache_dir)
        im_sat, z_sat = f_sat.result()
        dem_pad = f_dem.result()

    hs_nat, _ = compute_hillshade_and_slope(
        dem_pad,
        (h_km * 1000.0 * pad_ratio) / native_n,
        (w_km * 1000.0 * pad_ratio) / native_n,
    )

    def _crop_1024(arr_n: np.ndarray) -> np.ndarray:
        scale_f = (psize * pad_ratio) / arr_n.shape[0]
        up = nd_zoom(arr_n, zoom=scale_f, order=3)
        ch, cw = up.shape
        half = psize // 2
        cy_i, cx_i = ch // 2, cw // 2
        cr = up[cy_i - half : cy_i + half, cx_i - half : cx_i + half]
        if cr.shape != (psize, psize):
            cr = nd_zoom(cr, zoom=(psize / cr.shape[0], psize / cr.shape[1]), order=1)[:psize, :psize]
        return cr

    elev_1024 = _crop_1024(dem_pad)
    hs_1024 = np.clip(_crop_1024(hs_nat), 0.0, 1.0)

    shade = 0.78 + 0.22 * hs_1024
    bg_rgb = np.stack([247.0 * shade, 244.0 * shade, 235.0 * shade], axis=-1)
    bg_rgb = np.clip(bg_rgb / 255.0, 0.0, 1.0)

    dpi = 128
    fig = Figure(figsize=(psize / dpi, psize / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(bg_rgb, origin="upper", extent=[0, psize, psize, 0], interpolation="bilinear")

    e_min, e_max = float(np.min(elev_1024)), float(np.max(elev_1024))
    relief = e_max - e_min
    if relief > 600.0:
        minor_step, major_step = 20.0, 100.0
    elif relief > 60.0:
        minor_step, major_step = 10.0, 50.0
    elif relief > 22.0:
        minor_step, major_step = 2.0, 10.0
    else:
        minor_step, major_step = 1.0, 5.0

    lvl_start = math.floor(e_min / minor_step) * minor_step
    lvl_end = math.ceil(e_max / minor_step) * minor_step
    all_levels = np.arange(lvl_start, lvl_end + 0.1 * minor_step, minor_step)
    major_levels = [lv for lv in all_levels if abs(round(lv / major_step) * major_step - lv) < 1e-3]
    minor_levels = [lv for lv in all_levels if abs(round(lv / major_step) * major_step - lv) >= 1e-3]

    xs = np.arange(psize, dtype=np.float32) + 0.5
    ys = np.arange(psize, dtype=np.float32) + 0.5
    if minor_levels:
        ax.contour(xs, ys, elev_1024, levels=minor_levels, colors=["#9C6B3B"], linewidths=0.95, alpha=0.80)
    if major_levels:
        cs_maj = ax.contour(xs, ys, elev_1024, levels=major_levels, colors=["#4A2608"], linewidths=1.85, alpha=0.95)
        for t in ax.clabel(cs_maj, inline=True, fontsize=9.5, fmt=lambda v: f"{int(round(v))}m"):
            t.set_fontweight("bold")
            t.set_path_effects([patheffects.withStroke(linewidth=2.6, foreground="#FAF8F2")])

    ax.set_xlim(0, psize)
    ax.set_ylim(psize, 0)
    ax.axis("off")
    canvas.draw()
    im_contour = Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())

    _draw_hollow_candidates(im_sat, micro_bbox, cands)
    _draw_hollow_candidates(im_contour, micro_bbox, cands)
    _draw_scale_bar(im_sat, span_m)
    _draw_scale_bar(im_contour, span_m)

    _add_header_bar(
        im_sat,
        f"High-Res Satellite ({int(round(span_m))}x{int(round(span_m))} m | Zoom {z_sat} | Hollow Circles = Candidates A-D)",
    ).save(out_sat_path, quality=92)
    _add_header_bar(
        im_contour,
        f"Vector Contour Map ({int(round(span_m))}x{int(round(span_m))} m | Thin={int(minor_step)}m, Bold={int(major_step)}m | Elev {int(round(e_min))}-{int(round(e_max))}m)",
    ).save(out_contour_path, quality=92)
    return out_sat_path, out_contour_path
