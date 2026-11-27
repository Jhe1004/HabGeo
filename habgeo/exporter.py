# -*- coding: utf-8 -*-
"""
Module 4: Orthogonal Confidence Calibration & Three-Artifact Exporter (`habgeo.exporter`).

Outputs strictly THREE crystal-clear files for every run:
  1. `{prefix}_maxent_ready.csv`  : Pure 3-column (`species,longitude,latitude`) clean occurrence table
                                    ready to drag-and-drop into MaxEnt / biomod2 / Wallace!
  2. `{prefix}_audit_full.csv`    : Complete row-by-row provenance table (accept/reject status, displacement,
                                    30m DEM elevation & slope, `confidence_score`, rounds used, VLM observation).
  3. `{prefix}_visual_report.html`: Standalone interactive Leaflet visual inspection web report so researchers
                                    can click any accepted/rejected record on the map and inspect the co-registered
                                    Dual 1024x1024 Satellite + Contour verification images!
"""

from __future__ import annotations

import os
import json
import math
import base64
from typing import Any, Dict, List, Optional
import pandas as pd
from PIL import Image
import io

from .triage import NormalizedRecord
from .terrain_renderer import haversine_km


def compute_orthogonal_confidence(locality_tier: str, rounds_used: int, focus_idx: int = 1) -> float:
    """
    Compute orthogonal confidence score `Conf = sqrt(S_loc * S_vis)` in `[0, 1]`:
      - `S_loc`: intrinsic geographic specificity of the specimen record
      - `S_vis`: convergence directness of the posterior visual verification loop
    """
    tier = (locality_tier or "").lower()
    if "exact_raw_gps_insitu" in tier:
        s_loc = 1.00
    elif "point_window" in tier:
        s_loc = 0.92
    elif "offset" in tier or "subcounty_direct" in tier or "subcounty_primary" in tier:
        s_loc = 0.84
    elif "subcounty" in tier:
        s_loc = 0.76
    else:
        # Coarse county-only record
        s_loc = 0.56

    if rounds_used <= 1 and focus_idx <= 1:
        s_vis = 1.00
    elif rounds_used <= 1:
        s_vis = 0.90
    elif rounds_used == 2:
        s_vis = 0.76
    else:
        s_vis = 0.62

    return round(math.sqrt(s_loc * s_vis), 3)


def _make_thumbnail_data_uri(img_path: Optional[str], max_px: int = 440) -> str:
    if not img_path or not os.path.exists(img_path):
        return ""
    try:
        with Image.open(img_path) as im:
            im_c = im.convert("RGB")
            im_c.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            im_c.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def export_all_outputs(
    records: List[NormalizedRecord],
    sig_results: Dict[str, Dict[str, Any]],
    output_dir: str,
    prefix: str,
    min_confidence: float = 0.0,
    embed_report_thumbnails: bool = True,
    max_embedded_thumbnails: int = 120,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    maxent_csv = os.path.join(output_dir, f"{prefix}_maxent_ready.csv")
    audit_csv = os.path.join(output_dir, f"{prefix}_audit_full.csv")
    report_html = os.path.join(output_dir, f"{prefix}_visual_report.html")

    maxent_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    report_items: List[Dict[str, Any]] = []
    embedded_count = 0

    for rec in records:
        if rec.triage_status != "PASS_TO_ANCHOR":
            audit_rows.append({
                "record_id": rec.record_id,
                "species": rec.species,
                "final_status": rec.triage_status,
                "final_longitude": None,
                "final_latitude": None,
                "confidence_score": 0.0,
                "kept_raw_insitu": False,
                "displacement_km": None,
                "elev_30m": None,
                "slope_30m_deg": None,
                "rounds_used": 0,
                "locality_tier": "filtered_triage",
                "raw_longitude": rec.raw_lon,
                "raw_latitude": rec.raw_lat,
                "uncertainty_m": rec.uncertainty_m,
                "locality_summary": " | ".join(x for x in (rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality) if x),
                "visual_or_reject_note": rec.triage_reason,
                "sat_image_path": "",
                "contour_image_path": "",
            })
            continue

        sres = sig_results.get(rec.sig_hash) or {"accepted": False, "rounds_used": 0, "rejection_reason": "Missing result"}
        if sres.get("accepted") and sres.get("final_result") is not None:
            fin = sres["final_result"]
            flon = float(fin["lon"])
            flat = float(fin["lat"])
            ltier = str(fin.get("locality_tier") or "county")
            r_used = int(sres.get("rounds_used") or 1)
            f_idx = int(fin.get("focus_idx") or 1)
            conf = compute_orthogonal_confidence(ltier, r_used, f_idx)
            disp_km = (
                round(haversine_km(rec.raw_lat, rec.raw_lon, flat, flon), 3)
                if (rec.raw_lat is not None and rec.raw_lon is not None)
                else None
            )
            status_str = "ACCEPTED" if conf >= min_confidence else "FILTERED_LOW_CONFIDENCE"
            if conf >= min_confidence:
                maxent_rows.append({
                    "species": rec.species,
                    "longitude": round(flon, 6),
                    "latitude": round(flat, 6),
                })

            sat_p = str(fin.get("sat_image") or "")
            cnt_p = str(fin.get("contour_image") or "")
            audit_rows.append({
                "record_id": rec.record_id,
                "species": rec.species,
                "final_status": status_str,
                "final_longitude": round(flon, 6),
                "final_latitude": round(flat, 6),
                "confidence_score": conf,
                "kept_raw_insitu": bool(fin.get("kept_raw_insitu", False)),
                "displacement_km": disp_km,
                "elev_30m": fin.get("elev"),
                "slope_30m_deg": fin.get("slope"),
                "rounds_used": r_used,
                "locality_tier": ltier,
                "raw_longitude": rec.raw_lon,
                "raw_latitude": rec.raw_lat,
                "uncertainty_m": rec.uncertainty_m,
                "locality_summary": " | ".join(x for x in (rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality) if x),
                "visual_or_reject_note": sres.get("visual_observation", ""),
                "sat_image_path": sat_p,
                "contour_image_path": cnt_p,
            })

            sat_uri = ""
            cnt_uri = ""
            if embed_report_thumbnails and embedded_count < max_embedded_thumbnails:
                sat_uri = _make_thumbnail_data_uri(sat_p)
                cnt_uri = _make_thumbnail_data_uri(cnt_p)
                if sat_uri:
                    embedded_count += 1

            report_items.append({
                "record_id": rec.record_id,
                "species": rec.species,
                "status": status_str,
                "lat": round(flat, 6),
                "lon": round(flon, 6),
                "raw_lat": rec.raw_lat,
                "raw_lon": rec.raw_lon,
                "conf": conf,
                "elev": fin.get("elev"),
                "slope": fin.get("slope"),
                "insitu": bool(fin.get("kept_raw_insitu", False)),
                "locality": " · ".join(x for x in (rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality) if x),
                "note": sres.get("visual_observation", ""),
                "sat_uri": sat_uri,
                "cnt_uri": cnt_uri,
            })
        else:
            audit_rows.append({
                "record_id": rec.record_id,
                "species": rec.species,
                "final_status": "REJECTED_VISUAL_OR_RANGE",
                "final_longitude": None,
                "final_latitude": None,
                "confidence_score": 0.0,
                "kept_raw_insitu": False,
                "displacement_km": None,
                "elev_30m": None,
                "slope_30m_deg": None,
                "rounds_used": int(sres.get("rounds_used") or 0),
                "locality_tier": "rejected",
                "raw_longitude": rec.raw_lon,
                "raw_latitude": rec.raw_lat,
                "uncertainty_m": rec.uncertainty_m,
                "locality_summary": " | ".join(x for x in (rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality) if x),
                "visual_or_reject_note": sres.get("rejection_reason") or sres.get("visual_observation") or "Rejected",
                "sat_image_path": "",
                "contour_image_path": "",
            })

    # Deduplicate identical coordinates in MaxEnt ready CSV to avoid pseudo-replication
    if maxent_rows:
        mdf = pd.DataFrame(maxent_rows).drop_duplicates(subset=["species", "longitude", "latitude"])
    else:
        mdf = pd.DataFrame(columns=["species", "longitude", "latitude"])
    mdf.to_csv(maxent_csv, index=False, encoding="utf-8")

    adf = pd.DataFrame(audit_rows)
    adf.to_csv(audit_csv, index=False, encoding="utf-8")

    _write_visual_html_report(report_html, prefix, adf, report_items)

    summary = {
        "total_input_records": len(records),
        "maxent_ready_points": len(mdf),
        "accepted_records": int((adf["final_status"] == "ACCEPTED").sum()) if len(adf) else 0,
        "rejected_cultivated": int((adf["final_status"] == "REJECT_CULTIVATED").sum()) if len(adf) else 0,
        "rejected_geoprivacy": int((adf["final_status"] == "REJECT_GEOPRIVACY").sum()) if len(adf) else 0,
        "rejected_visual_or_range": int((adf["final_status"] == "REJECTED_VISUAL_OR_RANGE").sum()) if len(adf) else 0,
        "maxent_ready_csv": maxent_csv,
        "audit_full_csv": audit_csv,
        "visual_report_html": report_html,
    }
    return summary


def _write_visual_html_report(html_path: str, prefix: str, adf: pd.DataFrame, items: List[Dict[str, Any]]):
    n_tot = len(adf)
    n_acc = int((adf["final_status"] == "ACCEPTED").sum()) if n_tot else 0
    n_rej = n_tot - n_acc
    items_json = json.dumps(items, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>HabGeo 视觉核验交互审计报告 — {prefix}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; display: flex; height: 100vh; overflow: hidden; }}
  #sidebar {{ width: 440px; background: #1e293b; border-right: 1px solid #334155; display: flex; flex-direction: column; }}
  .hdr {{ padding: 16px 18px; border-bottom: 1px solid #334155; background: #0f172a; }}
  .hdr h1 {{ font-size: 16px; font-weight: 700; color: #38bdf8; margin-bottom: 6px; }}
  .stats {{ display: flex; gap: 10px; font-size: 12px; color: #cbd5e1; }}
  .badge {{ padding: 3px 8px; border-radius: 99px; font-weight: 600; }}
  .b-acc {{ background: rgba(16,185,129,0.2); color: #34d399; }}
  .b-rej {{ background: rgba(244,63,94,0.2); color: #fb7185; }}
  #detail {{ padding: 14px 18px; overflow-y: auto; flex: 1; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 12px; font-size: 13px; line-height: 1.5; }}
  .dual-imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .dual-imgs img {{ width: 100%; border-radius: 6px; border: 1px solid #475569; cursor: zoom-in; }}
  #map {{ flex: 1; height: 100vh; }}
  .rec-list-item {{ padding: 8px 10px; border-bottom: 1px solid #334155; cursor: pointer; font-size: 12px; }}
  .rec-list-item:hover {{ background: #334155; }}
</style>
</head>
<body>
<div id="sidebar">
  <div class="hdr">
    <h1>HabGeo 视觉核验报告 · {prefix}</h1>
    <div class="stats">
      <span>总记录: <b>{n_tot}</b></span>
      <span class="badge b-acc">通过核验: {n_acc}</span>
      <span class="badge b-rej">剔除污染/存疑: {n_rej}</span>
    </div>
  </div>
  <div id="detail">
    <div class="card">点击右侧地图上的任意生境锚定点（或下方列表），即可查看 <b>30m 地形参数</b>、<b>正交可信度评分</b> 以及 <b>双 1024×1024 光学卫星 + 等高线核验实景图</b>。</div>
    <div id="selected-box"></div>
    <div id="list-box"></div>
  </div>
</div>
<div id="map"></div>
<script>
const ITEMS = {items_json};
const map = L.map('map').setView([30, 105], 4);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
  maxZoom: 18, attribution: 'Esri World Imagery'
}}).addTo(map);

const bounds = [];
const listBox = document.getElementById('list-box');
const selBox = document.getElementById('selected-box');

function showItem(it) {{
  let imgsHtml = '';
  if (it.sat_uri || it.cnt_uri) {{
    imgsHtml = `<div class="dual-imgs">
      ${{it.sat_uri ? `<div><div style="font-size:11px;color:#94a3b8;margin-bottom:3px;">1024×1024 卫星核验图</div><img src="${{it.sat_uri}}" onclick="window.open(this.src)"/></div>` : ''}}
      ${{it.cnt_uri ? `<div><div style="font-size:11px;color:#94a3b8;margin-bottom:3px;">1024×1024 等高线图</div><img src="${{it.cnt_uri}}" onclick="window.open(this.src)"/></div>` : ''}}
    </div>`;
  }}
  selBox.innerHTML = `<div class="card" style="border-color:#38bdf8;">
    <div style="font-weight:700;color:#38bdf8;margin-bottom:4px;">#${{it.record_id}} · <i>${{it.species}}</i></div>
    <div><b>最终坐标:</b> ${{it.lat}}, ${{it.lon}} ${{it.insitu ? '<span class="badge b-acc">原位零位移GPS</span>' : ''}}</div>
    <div><b>30m 海拔 / 坡度:</b> ${{it.elev ?? '-'}} m / ${{it.slope ?? '-'}}° · <b>可信度 Conf:</b> ${{it.conf}}</div>
    <div><b>采集地描述:</b> ${{it.locality || '-'}}</div>
    <div style="margin-top:6px;color:#cbd5e1;"><b>AI 视觉判读依据:</b> ${{it.note || '-'}}</div>
    ${{imgsHtml}}
  </div>`;
  map.setView([it.lat, it.lon], 14);
}}

ITEMS.forEach((it, idx) => {{
  const col = it.insitu ? '#10b981' : '#38bdf8';
  const m = L.circleMarker([it.lat, it.lon], {{
    radius: 7, fillColor: col, color: '#0f172a', weight: 1.5, fillOpacity: 0.92
  }}).addTo(map);
  m.on('click', () => showItem(it));
  bounds.push([it.lat, it.lon]);

  const row = document.createElement('div');
  row.className = 'rec-list-item';
  row.innerHTML = `<b>#${{it.record_id}}</b> · Conf <b>${{it.conf}}</b> · ${{it.elev ?? '-'}}m · <span style="color:#94a3b8">${{it.locality.slice(0, 38)}}</span>`;
  row.onclick = () => showItem(it);
  listBox.appendChild(row);
}});

if (bounds.length > 0) {{
  map.fitBounds(bounds, {{padding: [40, 40], maxZoom: 12}});
  showItem(ITEMS[0]);
}}
</script>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
