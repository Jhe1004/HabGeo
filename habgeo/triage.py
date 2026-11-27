# -*- coding: utf-8 -*-
"""
Module 1: Specimen Triage, Normalization & Signature Deduplication (`habgeo.triage`).

Responsibilities (strictly focused & deterministic):
  1. Load CSV / TSV / Excel / JSON occurrence tables (auto-maps GBIF Darwin Core OR simple custom columns).
  2. Optional one-command GBIF API downloader (`fetch_gbif_occurrences`) for users starting from a species name.
  3. Deterministic decontamination of:
     - Geoprivacy / coordinate-obscured records (`informationWithheld`, `dataGeneralizations`, grid rounding notes)
     - Cultivated / ex-situ living collections (botanical gardens, arboreta, greenhouses, campuses, nurseries)
  4. Parse verbatim elevation clues from label strings (e.g. "alt. 3800-4100m", "海拔1250米") for general mode.
  5. Deduplicate identical locality + GPS signatures (`sig_hash`) so 1,000 duplicate expedition sheets only invoke VLM once!
"""

from __future__ import annotations

import re
import json
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests


COLUMN_ALIASES = {
    "record_id": ["gbifID", "id", "record_id", "occurrenceID", "catalogNumber", "specimen_id"],
    "species": ["species", "scientificName", "acceptedScientificName", "taxon", "taxon_name", "物种", "学名"],
    "latitude": ["decimalLatitude", "latitude", "lat", "y", "raw_lat", "纬度"],
    "longitude": ["decimalLongitude", "longitude", "lon", "lng", "long", "x", "raw_lon", "经度"],
    "uncertainty_m": ["coordinateUncertaintyInMeters", "uncertainty", "uncertainty_m", "coord_uncertainty", "误差"],
    "country": ["country", "countryCode", "国家"],
    "stateProvince": ["stateProvince", "province", "state", "region", "省", "省份"],
    "county": ["county", "district", "subregion", "县", "区县"],
    "municipality": ["municipality", "city", "town", "市", "乡镇"],
    "locality": ["locality", "specificLocality", "采集地", "小地名", "地点"],
    "verbatimLocality": ["verbatimLocality", "raw_locality", "label_locality", "原始采集地"],
    "verbatimElevation": ["verbatimElevation", "elevation", "altitude", "minimumElevationInMeters", "海拔"],
    "habitat": ["habitat", "verbatimHabitat", "microhabitat", "生境"],
    "occurrenceRemarks": ["occurrenceRemarks", "remarks", "notes", "fieldNotes", "备注"],
    "establishmentMeans": ["establishmentMeans", "degreeOfEstablishment", "cultivationStatus"],
    "institutionCode": ["institutionCode", "collectionCode", "馆代码"],
    "basisOfRecord": ["basisOfRecord", "record_type"],
    "informationWithheld": ["informationWithheld"],
    "dataGeneralizations": ["dataGeneralizations"],
}

CULTIVATED_KEYWORDS = (
    "botanical garden", "botanic garden", "jardim botânico", "jardin botanique", "botanischer garten",
    "orto botanico", "arboretum", "cultivated", "greenhouse", "glasshouse", "conservatory", "nursery",
    "planted", "hortus", "ex situ", "living collection", "植物园", "树木园", "栽培", "引种", "温室", "苗圃", "校园栽培",
)

GEOPRIVACY_KEYWORDS = (
    "coordinate uncertainty increased",
    "coordinates generalized",
    "coordinates obscured",
    "locality and coordinates withheld",
    "sensitive species",
    "geoprivacy",
    "obscured for conservation",
    "generalized to",
    "rounded to",
)


@dataclass
class NormalizedRecord:
    row_index: int
    record_id: str
    species: str
    raw_lat: Optional[float]
    raw_lon: Optional[float]
    raw_lat_str: str
    uncertainty_m: Optional[float]
    country: str
    stateProvince: str
    county: str
    municipality: str
    locality: str
    verbatimLocality: str
    verbatimElevation: str
    parsed_label_elev: Optional[Tuple[float, float]]
    habitat: str
    occurrenceRemarks: str
    establishmentMeans: str
    institutionCode: str
    basisOfRecord: str
    informationWithheld: str
    dataGeneralizations: str
    sig_hash: str
    triage_status: str  # "PASS_TO_ANCHOR" | "REJECT_GEOPRIVACY" | "REJECT_CULTIVATED" | "REJECT_NO_LOCATION_INFO"
    triage_reason: str


def _safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null", "<na>") else s


def _safe_float(val: Any) -> Optional[float]:
    s = _safe_str(val)
    if not s:
        return None
    try:
        v = float(s)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def parse_label_elevation_m(text_blob: str) -> Optional[Tuple[float, float]]:
    """Extract [min_elev_m, max_elev_m] from specimen label elevation or habitat text."""
    if not text_blob:
        return None
    s = text_blob.lower().replace(",", "")
    # Range in meters: e.g. "3600-4200 m", "海拔 1200~1500米"
    m_rng = re.search(r"(\d{2,4}(?:\.\d+)?)\s*(?:-|–|—|~|to|至)\s*(\d{2,4}(?:\.\d+)?)\s*(?:m\b|meters?|metres?|米|公尺)", s)
    if m_rng:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
        lo, hi = min(a, b), max(a, b)
        if 0.0 <= lo <= 6500.0 and hi <= 7000.0:
            return (max(0.0, lo - 120.0), hi + 120.0)
    # Feet conversion if explicitly ft/feet
    m_ft = re.search(r"(\d{3,5})\s*(?:-|–|~|to)?\s*(\d{3,5})?\s*(?:ft\.?\b|feet\b)", s)
    if m_ft:
        a = float(m_ft.group(1)) * 0.3048
        b = float(m_ft.group(2)) * 0.3048 if m_ft.group(2) else a
        lo, hi = min(a, b), max(a, b)
        if 0.0 <= lo <= 6500.0:
            return (max(0.0, lo - 150.0), hi + 150.0)
    # Single meter value: e.g. "2450 m" or pure number in verbatimElevation field
    m_single = re.search(r"(?:alt\.?|elev\.?|海拔)?\s*(\d{2,4}(?:\.\d+)?)\s*(?:m\b|meters?|metres?|米|公尺)", s)
    if m_single:
        v = float(m_single.group(1))
        if 0.0 <= v <= 6500.0:
            return (max(0.0, v - 200.0), v + 200.0)
    if re.fullmatch(r"\d{2,4}(?:\.\d+)?", s.strip()):
        v = float(s.strip())
        if 0.0 <= v <= 6500.0:
            return (max(0.0, v - 200.0), v + 200.0)
    return None


def parse_offset_displacement(text_blob: str) -> Optional[Tuple[float, float]]:
    """
    Parse directional offset phrases like '12 km NNW of Kangding' or '5 miles E of Lone Pine'.
    Returns `(distance_km, bearing_deg_from_north)` if found, else `None`.
    """
    if not text_blob:
        return None
    dirs = {
        "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
        "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
        "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
        "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
        "NORTH": 0.0, "NORTHEAST": 45.0, "EAST": 90.0, "SOUTHEAST": 135.0,
        "SOUTH": 180.0, "SOUTHWEST": 225.0, "WEST": 270.0, "NORTHWEST": 315.0,
    }
    pat = re.compile(
        r"\b(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|mi\.?|miles?)\s+"
        r"(?:air\s+|by\s+road\s+)?"
        r"(N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW|NORTH|NORTHEAST|EAST|SOUTHEAST|SOUTH|SOUTHWEST|WEST|NORTHWEST)\s+of\b",
        flags=re.I,
    )
    m = pat.search(text_blob)
    if not m:
        return None
    dist = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("mi"):
        dist *= 1.60934
    if dist <= 0.1 or dist > 150.0:
        return None
    bearing = dirs[m.group(3).upper()]
    return (dist, bearing)


def load_occurrence_dataframe(input_path: str) -> pd.DataFrame:
    """Read CSV, TSV (standard GBIF download `.csv` is often tab-delimited!), XLSX, or JSON."""
    low = input_path.lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(input_path)
    if low.endswith(".json"):
        data = json.load(open(input_path, "r", encoding="utf-8"))
        return pd.DataFrame(data if isinstance(data, list) else data.get("results", []))
    if low.endswith(".tsv"):
        return pd.read_csv(input_path, sep="\t", low_memory=False)
    # Auto-detect comma vs tab for `.csv` (GBIF Simple Darwin Core `.csv` uses `\t`)
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
    sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
    return pd.read_csv(input_path, sep=sep, low_memory=False)


def _resolve_col_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    col_lookup = {c.strip().lower(): c for c in columns}
    mapping: Dict[str, Optional[str]] = {}
    for target, aliases in COLUMN_ALIASES.items():
        matched = None
        for a in aliases:
            if a.lower() in col_lookup:
                matched = col_lookup[a.lower()]
                break
        mapping[target] = matched
    return mapping


def triage_records(
    df: pd.DataFrame,
    default_species: str = "",
    natural_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> List[NormalizedRecord]:
    """
    Normalize input DataFrame, filter cultivated & geoprivacy-obscured records deterministically,
    and compute deduplication signature hashes (`sig_hash`).
    """
    col_map = _resolve_col_mapping(list(df.columns))

    def _get(row: Any, field_key: str) -> Any:
        cname = col_map.get(field_key)
        return row[cname] if cname is not None else None

    out: List[NormalizedRecord] = []
    for idx, (_, row) in enumerate(df.iterrows()):
        rec_id = _safe_str(_get(row, "record_id")) or f"row_{idx + 1}"
        sp = _safe_str(_get(row, "species")) or default_species or "Target species"
        raw_lat_str = _safe_str(_get(row, "latitude"))
        rlat = _safe_float(raw_lat_str)
        rlon = _safe_float(_get(row, "longitude"))
        if rlat is not None and rlon is not None:
            if not (-90.0 <= rlat <= 90.0 and -180.0 <= rlon <= 180.0) or (abs(rlat) < 1e-4 and abs(rlon) < 1e-4):
                rlat, rlon = None, None

        runc = _safe_float(_get(row, "uncertainty_m"))
        country = _safe_str(_get(row, "country"))
        state = _safe_str(_get(row, "stateProvince"))
        county = _safe_str(_get(row, "county"))
        muni = _safe_str(_get(row, "municipality"))
        loc = _safe_str(_get(row, "locality"))
        vloc = _safe_str(_get(row, "verbatimLocality"))
        velev = _safe_str(_get(row, "verbatimElevation"))
        hab = _safe_str(_get(row, "habitat"))
        rem = _safe_str(_get(row, "occurrenceRemarks"))
        est = _safe_str(_get(row, "establishmentMeans"))
        inst = _safe_str(_get(row, "institutionCode"))
        basis = _safe_str(_get(row, "basisOfRecord"))
        iw = _safe_str(_get(row, "informationWithheld"))
        dg = _safe_str(_get(row, "dataGeneralizations"))

        parsed_elev = parse_label_elevation_m(f"{velev} ; {hab} ; {loc} ; {vloc}")

        sig_tuple = (
            sp,
            country, state, county, muni, loc, vloc, velev, hab, rem[:200],
            est, inst, basis,
            round(rlat, 5) if rlat is not None else None,
            round(rlon, 5) if rlon is not None else None,
            round(runc, 0) if runc is not None else None,
            iw, dg,
        )
        sig_hash = hashlib.md5(json.dumps(sig_tuple, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]

        # Gate 1: Geoprivacy / Deliberately obscured coordinates
        priv_blob = f"{iw} | {dg} | {rem}".lower()
        is_priv = bool(iw.strip() or dg.strip()) or any(k in priv_blob for k in GEOPRIVACY_KEYWORDS)
        if is_priv:
            out.append(NormalizedRecord(
                row_index=idx, record_id=rec_id, species=sp, raw_lat=rlat, raw_lon=rlon,
                raw_lat_str=raw_lat_str, uncertainty_m=runc, country=country, stateProvince=state,
                county=county, municipality=muni, locality=loc, verbatimLocality=vloc,
                verbatimElevation=velev, parsed_label_elev=parsed_elev, habitat=hab,
                occurrenceRemarks=rem, establishmentMeans=est, institutionCode=inst,
                basisOfRecord=basis, informationWithheld=iw, dataGeneralizations=dg,
                sig_hash=sig_hash, triage_status="REJECT_GEOPRIVACY",
                triage_reason="Geoprivacy / coordinate generalization detected in metadata.",
            ))
            continue

        # Gate 2: Cultivated / Botanical Garden / Ex-situ living specimen
        cult_blob = f"{est} | {inst} | {loc} | {vloc} | {hab} | {rem}".lower()
        is_cult = (
            basis.upper() == "LIVING_SPECIMEN"
            or est.lower() in ("cultivated", "introduced", "managed", "invasive")
            or any(kw in cult_blob for kw in CULTIVATED_KEYWORDS)
        )
        if is_cult:
            out.append(NormalizedRecord(
                row_index=idx, record_id=rec_id, species=sp, raw_lat=rlat, raw_lon=rlon,
                raw_lat_str=raw_lat_str, uncertainty_m=runc, country=country, stateProvince=state,
                county=county, municipality=muni, locality=loc, verbatimLocality=vloc,
                verbatimElevation=velev, parsed_label_elev=parsed_elev, habitat=hab,
                occurrenceRemarks=rem, establishmentMeans=est, institutionCode=inst,
                basisOfRecord=basis, informationWithheld=iw, dataGeneralizations=dg,
                sig_hash=sig_hash, triage_status="REJECT_CULTIVATED",
                triage_reason="Cultivated / botanical garden / living collection specimen.",
            ))
            continue

        # Gate 3: Check usable locality text OR usable in-range coordinates
        has_fine_text = bool(county or muni or loc or vloc)
        in_bbox = True
        if natural_bbox is not None and rlat is not None and rlon is not None:
            min_x, min_y, max_x, max_y = natural_bbox
            in_bbox = (min_x - 2.0 <= rlon <= max_x + 2.0) and (min_y - 2.0 <= rlat <= max_y + 2.0)

        coord_usable = (
            rlat is not None
            and rlon is not None
            and in_bbox
            and (runc is None or runc < 15000.0)
        )

        if not has_fine_text and not coord_usable:
            out.append(NormalizedRecord(
                row_index=idx, record_id=rec_id, species=sp, raw_lat=rlat, raw_lon=rlon,
                raw_lat_str=raw_lat_str, uncertainty_m=runc, country=country, stateProvince=state,
                county=county, municipality=muni, locality=loc, verbatimLocality=vloc,
                verbatimElevation=velev, parsed_label_elev=parsed_elev, habitat=hab,
                occurrenceRemarks=rem, establishmentMeans=est, institutionCode=inst,
                basisOfRecord=basis, informationWithheld=iw, dataGeneralizations=dg,
                sig_hash=sig_hash, triage_status="REJECT_NO_LOCATION_INFO",
                triage_reason="Missing sub-provincial locality text and missing/out-of-range coordinates.",
            ))
            continue

        out.append(NormalizedRecord(
            row_index=idx, record_id=rec_id, species=sp, raw_lat=rlat, raw_lon=rlon,
            raw_lat_str=raw_lat_str, uncertainty_m=runc, country=country, stateProvince=state,
            county=county, municipality=muni, locality=loc, verbatimLocality=vloc,
            verbatimElevation=velev, parsed_label_elev=parsed_elev, habitat=hab,
            occurrenceRemarks=rem, establishmentMeans=est, institutionCode=inst,
            basisOfRecord=basis, informationWithheld=iw, dataGeneralizations=dg,
            sig_hash=sig_hash, triage_status="PASS_TO_ANCHOR",
            triage_reason="Passed initial triage.",
        ))

    return out


def fetch_gbif_occurrences(species_name: str, limit: int = 600, output_csv: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience helper: directly query GBIF Occurrence API by scientific name (both georeferenced
    AND un-georeferenced herbarium sheets with locality text!) and save to CSV.
    """
    match_resp = requests.get(
        "https://api.gbif.org/v1/species/match",
        params={"name": species_name, "verbose": "false"},
        timeout=20,
    )
    match_resp.raise_for_status()
    usage_key = match_resp.json().get("usageKey")
    if not usage_key:
        raise ValueError(f"GBIF species match not found for '{species_name}'.")

    rows: List[Dict[str, Any]] = []
    offset = 0
    page_size = min(300, max(1, limit))
    keep_fields = [
        "gbifID", "species", "scientificName", "decimalLatitude", "decimalLongitude",
        "coordinateUncertaintyInMeters", "country", "stateProvince", "county", "municipality",
        "locality", "verbatimLocality", "verbatimElevation", "habitat", "occurrenceRemarks",
        "establishmentMeans", "institutionCode", "basisOfRecord", "informationWithheld", "dataGeneralizations",
        "year", "recordedBy",
    ]
    while len(rows) < limit:
        r = requests.get(
            "https://api.gbif.org/v1/occurrence/search",
            params={"taxonKey": usage_key, "limit": min(page_size, limit - len(rows)), "offset": offset},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        batch = data.get("results") or []
        if not batch:
            break
        for item in batch:
            rows.append({k: item.get(k) for k in keep_fields})
        offset += len(batch)
        if data.get("endOfRecords"):
            break

    df = pd.DataFrame(rows)
    if output_csv:
        df.to_csv(output_csv, index=False, encoding="utf-8")
    return df
