# -*- coding: utf-8 -*-
"""
Module 3: Posterior-Guided Multimodal Visual Verifier (`habgeo.verifier`).

Responsibilities:
  1. High-precision raw GPS zero-displacement check:
     If a record carries an accurate GPS (`uncertainty <= 250m` or `>= 4` decimal places) that passes
     Round 1 micro-habitat visual inspection AND satisfies elevation + `insitu_min_slope` bounds on
     native 30m DEM, preserve its exact original GPS coordinates (`0 m` displacement!).
  2. Multi-scale visual zooming (`L > 65 km` Macro -> `> 7.5 km` Meso -> `800 x 800 m` Micro)
     using co-registered Dual 1024x1024 Satellite + Contour images.
  3. Injects the researcher's custom `HabitatPrior` (custom elevation, custom visual cues, custom
     exclusions, custom native range) directly into the visual decision prompts.
  4. Up to `max_rounds` (default 3) posterior-guided re-anchoring rounds; outputs explicit `REJECTED`
     if all plausible interpretations fail visual verification.
"""

from __future__ import annotations

import os
import json
import threading
from typing import Any, Dict, List, Optional, Tuple

from .priors import HabitatPrior
from .llm_client import MultimodalLLMClient
from .triage import NormalizedRecord, parse_offset_displacement
from . import terrain_renderer as tr


class VisualVerifier:
    def __init__(
        self,
        llm_client: MultimodalLLMClient,
        image_dir: str,
        cache_dir: Optional[str] = None,
        max_rounds: int = 3,
    ):
        self.llm = llm_client
        self.image_dir = image_dir
        self.cache_dir = cache_dir
        self.max_rounds = max_rounds
        os.makedirs(self.image_dir, exist_ok=True)
        self._vis_cache: Dict[Any, Any] = {}
        self._cache_lock = threading.Lock()

    @staticmethod
    def _effective_elev_bounds(
        rec: NormalizedRecord,
        prior: HabitatPrior,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Combine user prior elevation bounds with specimen label elevation if prior left unconstrained."""
        e_min, e_max = prior.elev_min, prior.elev_max
        if e_min is None and e_max is None and rec.parsed_label_elev is not None:
            return rec.parsed_label_elev
        return e_min, e_max

    @staticmethod
    def _is_high_precision_raw_gps(rec: NormalizedRecord) -> bool:
        if rec.raw_lat is None or rec.raw_lon is None:
            return False
        if rec.uncertainty_m is not None:
            return rec.uncertainty_m <= 250.0
        if "." in rec.raw_lat_str:
            dec_places = len(rec.raw_lat_str.split(".")[-1].rstrip("0"))
            return dec_places >= 4
        return False

    def _propose_hypothesis(
        self,
        rec: NormalizedRecord,
        prior: HabitatPrior,
        failed_history: List[Dict[str, Any]],
        round_num: int,
    ) -> Dict[str, Any]:
        in_bbox = True
        if prior.natural_bbox is not None and rec.raw_lat is not None and rec.raw_lon is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            in_bbox = (min_x - 2.0 <= rec.raw_lon <= max_x + 2.0) and (min_y - 2.0 <= rec.raw_lat <= max_y + 2.0)

        raw_usable = (
            rec.raw_lat is not None
            and rec.raw_lon is not None
            and in_bbox
            and (rec.uncertainty_m is None or rec.uncertainty_m < 5000.0)
        )

        clues = {
            "country": rec.country,
            "stateProvince": rec.stateProvince,
            "county": rec.county,
            "municipality": rec.municipality,
            "locality": rec.locality,
            "verbatimLocality": rec.verbatimLocality,
            "verbatimElevation": rec.verbatimElevation,
            "habitat_on_label": rec.habitat,
            "occurrenceRemarks": rec.occurrenceRemarks[:240],
            "raw_decimalLatitude": rec.raw_lat if raw_usable else None,
            "raw_decimalLongitude": rec.raw_lon if raw_usable else None,
            "coordinateUncertaintyInMeters": rec.uncertainty_m,
        }
        hist_txt = "None (Round 1)." if not failed_history else json.dumps(failed_history, ensure_ascii=False)

        prompt = (
            "Output ONLY a single valid JSON object (no markdown fences).\n\n"
            f"You are a specialist plant biogeographer running Round {round_num} (of max {self.max_rounds}) "
            "of a posterior-guided georeferencing loop.\n"
            f"Target species: {rec.species} {f'({prior.common_name})' if prior.common_name else ''}\n"
            f"Native geographic distribution rule: {prior.resolved_range_text()}\n"
            f"Required habitat & elevation rule: {prior.resolved_habitat_summary()}\n\n"
            f"Specimen record clues:\n{json.dumps(clues, ensure_ascii=False)}\n\n"
            f"Failed visual inspection history from earlier rounds:\n{hist_txt}\n\n"
            "Instructions:\n"
            "1. Output `\"status\": \"GIVE_UP\"` if the record is cultivated/introduced, clearly outside native wild range, "
            "lacks sub-provincial locality info AND lacks usable raw coordinates, or all plausible locations already failed.\n"
            "2. Otherwise output `\"status\": \"PROPOSE\"` with a wild location hypothesis not repeating `failed_history`:\n"
            "   - `\"target_type\": \"point_window\"` (`center_lat`, `center_lon`, `window_km` in 1.2..3.6) if testing a specific GPS, DMS, or named peak/pass/gorge/temple.\n"
            "   - `\"target_type\": \"place_hierarchy\"` (`norm_loc`: `[country, stateProvince, county, specific_locality_or_empty]`, plus fallback `center_lat`, `center_lon`, `window_km`: 16.0) if searching an administrative county or broader mountain range.\n\n"
            "Reply strictly as JSON:\n"
            "{\"status\": \"PROPOSE\", \"target_type\": \"place_hierarchy\", \"center_lat\": 30.0, \"center_lon\": 102.0, "
            "\"window_km\": 15.0, \"norm_loc\": [\"Country\", \"Province\", \"County\", \"Locality\"], \"hypothesis_summary\": \"short reason\"}"
        )
        res = self.llm.chat_json(prompt, image_paths=None, max_tokens=260)
        return res or {"status": "GIVE_UP", "hypothesis_summary": "LLM timeout or invalid response"}

    def _vlm_macro_select(
        self,
        sat_path: str,
        topo_path: str,
        region_label: str,
        span_km: float,
        box_km: float,
        species: str,
        prior: HabitatPrior,
    ) -> Tuple[int, int, str]:
        prompt = (
            "Output ONLY a single valid JSON object (no markdown fences).\n\n"
            f"You are visually inspecting {region_label} (span ~{span_km:.1f} km) for wild habitat of {species}.\n"
            "Image 1: 1024x1024 Optical Satellite image.\n"
            "Image 2: 1024x1024 OpenTopoMap (place names, rivers, contour lines, elevations) of the exact same footprint.\n"
            f"Sub-boxes `1`, `2`, `3`, `4` ({box_km:.1f}x{box_km:.1f} km each) are marked identically on both images.\n"
            f"Target habitat & elevation requirement: {prior.resolved_habitat_summary()}\n"
            f"Must avoid: {prior.resolved_negative_exclusions()}\n\n"
            "If ALL 4 boxes completely lack plausible wild landform/elevation (e.g., pure urban basin, ocean, flat cropland), "
            "output `\"best_box\": 0`.\n"
            "Otherwise select `best_box` (`1`..`4`) and optional `backup_box` (`1`..`4` or `0`).\n"
            "Reply strictly as JSON: {\"best_box\": 1, \"backup_box\": 2, \"observed\": \"concise visual observation\"}"
        )
        res = self.llm.chat_json(prompt, image_paths=[sat_path, topo_path], max_tokens=200)
        if not res:
            return 0, 0, "VLM timeout"
        return int(res.get("best_box", 0) or 0), int(res.get("backup_box", 0) or 0), str(res.get("observed", ""))

    def _vlm_micro_select(
        self,
        sat_path: str,
        contour_path: str,
        cands: List[Dict[str, Any]],
        species: str,
        prior: HabitatPrior,
    ) -> Tuple[str, str]:
        cand_meta = ", ".join(f"{c['label']}(~{int(round(c['elev']))}m, slope {c['slope']:.1f}°)" for c in cands)
        prompt = (
            "Output ONLY a single valid JSON object (no markdown fences).\n\n"
            f"You are a field botanist inspecting an 800x800 m close-up to select the best wild microhabitat for {species}, "
            "or reject (`\"NONE\"`) if all candidates fall in non-habitat.\n"
            f"Image 1: High-Res 1024x1024 Optical Satellite image with hollow cyan circles A, B, C, D ({cand_meta}).\n"
            "Image 2: Vector-Rendered 1024x1024 Contour Map of the exact same 800x800 m area.\n\n"
            f"Target Species Habitat Requirement: {prior.resolved_habitat_summary()}\n"
            f"Positive Visual Criteria (User/Flora Prior): {prior.resolved_positive_cues()}\n"
            f"Strict Exclusions (MUST REJECT if inside/touching): {prior.resolved_negative_exclusions()}\n\n"
            "EVALUATION RULES:\n"
            "1. SELECT the single best candidate (\"A\", \"B\", \"C\", or \"D\") whenever at least one circle sits in a genuine "
            "natural wild setting matching the elevation and positive visual criteria above. (Real wild habitats naturally show "
            "mixed textures; do not over-reject genuine wild mountain/desert habitats.)\n"
            "2. Output `\"NONE\"` ONLY IF ALL FOUR candidates clearly fail (e.g., buildings, farmland, roads, water, quarries, "
            "wrong elevation band, or incompatible landform/surface).\n\n"
            "Reply strictly as JSON:\n"
            "{\"best\": \"A\", \"observed_landscape\": \"concise factual description of satellite texture and contours\"}"
        )
        res = self.llm.chat_json(prompt, image_paths=[sat_path, contour_path], max_tokens=240)
        if not res:
            return "NONE", "VLM timeout"
        pick = str(res.get("best", "NONE")).strip().upper()
        if pick not in ("A", "B", "C", "D"):
            pick = "NONE"
        return pick, str(res.get("observed_landscape", ""))

    def _verify_800m_windows(
        self,
        rec: NormalizedRecord,
        prior: HabitatPrior,
        search_bbox: Tuple[float, float, float, float],
        aoi_geom: Any,
        anchor_pt: Optional[Tuple[float, float]],
        tag_id: str,
        max_focus: int = 2,
        cache_key: Any = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        if cache_key is not None:
            with self._cache_lock:
                if cache_key in self._vis_cache:
                    return self._vis_cache[cache_key]

        eff_elev = self._effective_elev_bounds(rec, prior)
        focus_list = tr.propose_micro_800m_windows(
            search_bbox=search_bbox,
            aoi_geom=aoi_geom,
            prior=prior,
            effective_elev_bounds=eff_elev,
            max_focus=max_focus,
            anchor_pt=anchor_pt,
            cache_dir=self.cache_dir,
        )

        obs_all = []
        out_val: Tuple[bool, Optional[Dict[str, Any]], str] = (False, None, "")
        for idx_f, fw in enumerate(focus_list, start=1):
            sat_p = os.path.join(self.image_dir, f"{tag_id}_F{idx_f}_sat.jpg")
            cnt_p = os.path.join(self.image_dir, f"{tag_id}_F{idx_f}_cnt.jpg")
            tr.render_micro_dual_1024(fw["micro_bbox"], fw["cands"], sat_p, cnt_p, cache_dir=self.cache_dir)
            pick, obs = self._vlm_micro_select(sat_p, cnt_p, fw["cands"], rec.species, prior)
            if pick in ("A", "B", "C", "D"):
                chosen = next((c for c in fw["cands"] if c["label"] == pick), fw["cands"][0])
                out_val = (
                    True,
                    {
                        **chosen,
                        "focus_idx": idx_f,
                        "sat_image": sat_p,
                        "contour_image": cnt_p,
                    },
                    obs,
                )
                break
            obs_all.append(f"Focus{idx_f}: {obs}")

        if not out_val[0]:
            out_val = (False, None, " ; ".join(obs_all))

        if cache_key is not None:
            with self._cache_lock:
                self._vis_cache[cache_key] = out_val
        return out_val

    def _execute_hypothesis_visual(
        self,
        rec: NormalizedRecord,
        prior: HabitatPrior,
        hyp: Dict[str, Any],
        tag_prefix: str,
        round_num: int,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        rid = f"{tag_prefix}_R{round_num}"
        ttype = str(hyp.get("target_type") or "place_hierarchy")
        clat = hyp.get("center_lat")
        clon = hyp.get("center_lon")
        w_km = float(hyp.get("window_km") or 2.2)

        if prior.natural_bbox is not None and clat is not None and clon is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            if not (min_x - 1.5 <= float(clon) <= max_x + 1.5 and min_y - 1.5 <= float(clat) <= max_y + 1.5):
                return False, None, f"Coordinate ({clat}, {clon}) outside native range bbox."

        eff_e_min, eff_e_max = self._effective_elev_bounds(rec, prior)

        # Mode A: Point Window
        if ttype == "point_window" and clat is not None and clon is not None:
            clat_f, clon_f = float(clat), float(clon)
            half_km = max(0.50, min(2.0, w_km / 2.0))
            q_la = round(clat_f / 0.005) * 0.005
            q_lo = round(clon_f / 0.005) * 0.005
            ckey = (rec.species, prior.mode, prior.archetype, round(q_la, 4), round(q_lo, 4), round(half_km, 1))
            dlon, dlat = tr.km_to_deg(half_km, q_la)
            s_bbox = (q_lo - dlon, q_la - dlat, q_lo + dlon, q_la + dlat)
            n_foc = 1 if half_km <= 0.80 else 2
            ok, chosen, obs = self._verify_800m_windows(
                rec, prior, s_bbox, None, (clat_f, clon_f), rid, max_focus=n_foc, cache_key=ckey
            )
            if ok and chosen is not None:
                return True, {**chosen, "round_accepted": round_num, "locality_tier": "point_window"}, obs
            return False, None, f"Point window {half_km*2:.1f}km around ({clat_f:.4f},{clon_f:.4f}) REJECTED: {obs}"

        # Mode B: Place Hierarchy (County / Sub-county / Directional Offset)
        norm_loc = hyp.get("norm_loc") or [rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality]
        offset_info = parse_offset_displacement(f"{rec.locality} ; {rec.verbatimLocality}")
        aoi = tr.resolve_aoi_with_county_clamp(
            norm_loc, llm_client=self.llm, offset_km_bearing=offset_info, cache_dir=self.cache_dir
        )
        cur_bbox = aoi["bbox"]
        aoi_geom = aoi["geom"]
        region_label = aoi["region_label"]
        loc_tier = aoi.get("locality_tier", "county")

        if prior.natural_bbox is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            cx, cy = 0.5 * (cur_bbox[0] + cur_bbox[2]), 0.5 * (cur_bbox[1] + cur_bbox[3])
            if not (min_x - 1.5 <= cx <= max_x + 1.5 and min_y - 1.5 <= cy <= max_y + 1.5):
                if clat is not None and clon is not None and (min_x - 1.0 <= float(clon) <= max_x + 1.0 and min_y - 1.0 <= float(clat) <= max_y + 1.0):
                    dlon, dlat = tr.km_to_deg(7.5, float(clat))
                    cur_bbox = (float(clon) - dlon, float(clat) - dlat, float(clon) + dlon, float(clat) + dlat)
                    aoi_geom = None
                else:
                    return False, None, f"Resolved gazetteer {norm_loc} ({cy:.3f},{cx:.3f}) outside native range."

        span_km, _, _ = tr.bbox_span_km(cur_bbox)
        if span_km > 65.0:
            sub28 = tr.propose_macro_subboxes(cur_bbox, aoi_geom, 28.0, eff_e_min, eff_e_max, cache_dir=self.cache_dir)
            s_p = os.path.join(self.image_dir, f"{rid}_L3_sat.jpg")
            t_p = os.path.join(self.image_dir, f"{rid}_L3_topo.jpg")
            tr.render_macro_dual_1024(cur_bbox, sub28, 28.0, region_label, s_p, t_p, aoi_geom=aoi_geom, cache_dir=self.cache_dir)
            b_pick, _, obs_l3 = self._vlm_macro_select(s_p, t_p, region_label, span_km, 28.0, rec.species, prior)
            if b_pick not in (1, 2, 3, 4):
                return False, None, f"Macro {region_label} REJECTED: {obs_l3}"
            cur_bbox = sub28[b_pick - 1]["bbox"]

        cur_span_km, _, _ = tr.bbox_span_km(cur_bbox)
        cand_meso_boxes = []
        if cur_span_km > 7.5:
            box_w = 5.0 if cur_span_km <= 32.0 else 8.0
            sub_meso = tr.propose_macro_subboxes(cur_bbox, aoi_geom, box_w, eff_e_min, eff_e_max, cache_dir=self.cache_dir)
            s_p = os.path.join(self.image_dir, f"{rid}_L2_sat.jpg")
            t_p = os.path.join(self.image_dir, f"{rid}_L2_topo.jpg")
            tr.render_macro_dual_1024(cur_bbox, sub_meso, box_w, region_label, s_p, t_p, aoi_geom=aoi_geom, cache_dir=self.cache_dir)
            b_pick, b_bak, obs_l2 = self._vlm_macro_select(s_p, t_p, region_label, cur_span_km, box_w, rec.species, prior)
            if b_pick not in (1, 2, 3, 4):
                return False, None, f"Meso {region_label} REJECTED: {obs_l2}"
            cand_meso_boxes.append(("primary", sub_meso[b_pick - 1]["bbox"]))
            if b_bak in (1, 2, 3, 4) and b_bak != b_pick:
                cand_meso_boxes.append(("backup", sub_meso[b_bak - 1]["bbox"]))
        else:
            cand_meso_boxes.append(("direct", cur_bbox))

        obs_notes = []
        for tag, w_box in cand_meso_boxes:
            bx_key = (rec.species, prior.mode, prior.archetype, round(w_box[0], 3), round(w_box[1], 3), round(w_box[2], 3))
            ok, chosen, obs = self._verify_800m_windows(
                rec, prior, w_box, aoi_geom, aoi.get("anchor_pt"), f"{rid}_{tag}", max_focus=2, cache_key=bx_key
            )
            if ok and chosen is not None:
                return True, {**chosen, "round_accepted": round_num, "locality_tier": f"{loc_tier}_{tag}"}, obs
            obs_notes.append(f"[{tag}]: {obs}")

        return False, None, f"All 800m windows in {region_label} REJECTED: {' | '.join(obs_notes)}"

    def verify_unique_signature(self, rec: NormalizedRecord, prior: HabitatPrior) -> Dict[str, Any]:
        """Run full <=3-round verification + zero-displacement raw GPS preservation for one unique signature."""
        tag_prefix = f"hg_{rec.sig_hash}"
        trace: List[Dict[str, Any]] = []
        failed_history: List[Dict[str, Any]] = []
        start_round = 1

        in_bbox = True
        if prior.natural_bbox is not None and rec.raw_lat is not None and rec.raw_lon is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            in_bbox = (min_x - 2.0 <= rec.raw_lon <= max_x + 2.0) and (min_y - 2.0 <= rec.raw_lat <= max_y + 2.0)

        has_fine_text = bool(rec.county or rec.municipality or rec.locality or rec.verbatimLocality)
        tparams = prior.resolved_terrain_params()
        eff_e_min, eff_e_max = self._effective_elev_bounds(rec, prior)

        # Direct Round 1 check if record has plausible raw coordinates (< 2.5 km uncertainty)
        if rec.raw_lat is not None and rec.raw_lon is not None and in_bbox and (rec.uncertainty_m is None or rec.uncertainty_m < 2500.0):
            high_prec = self._is_high_precision_raw_gps(rec)
            w_km = 1.6 if high_prec else 2.2
            hyp_r1 = {
                "status": "PROPOSE",
                "target_type": "point_window",
                "center_lat": rec.raw_lat,
                "center_lon": rec.raw_lon,
                "window_km": w_km,
                "norm_loc": [rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality],
                "hypothesis_summary": f"Round 1 visual verification of raw GPS ({rec.raw_lat}, {rec.raw_lon}).",
            }
            ok, chosen, obs = self._execute_hypothesis_visual(rec, prior, hyp_r1, tag_prefix, 1)
            trace.append({"round": 1, "decision": "ACCEPTED" if ok else "VISUAL_REJECTED", "observation": obs})

            if ok and chosen is not None:
                # Zero-displacement preservation check for high-precision raw GPS!
                if high_prec:
                    raw_elev, raw_slope = tr.probe_point_elev_and_slope(rec.raw_lat, rec.raw_lon, cache_dir=self.cache_dir)
                    elev_ok = (
                        (eff_e_min is None or raw_elev >= eff_e_min - 50.0)
                        and (eff_e_max is None or raw_elev <= eff_e_max + 50.0)
                    )
                    slope_ok = raw_slope >= tparams["insitu_min_slope"]
                    if elev_ok and slope_ok:
                        chosen = {
                            **chosen,
                            "lat": round(float(rec.raw_lat), 6),
                            "lon": round(float(rec.raw_lon), 6),
                            "elev": round(raw_elev, 1),
                            "slope": round(raw_slope, 1),
                            "kept_raw_insitu": True,
                            "locality_tier": "exact_raw_gps_insitu",
                        }
                    else:
                        chosen["kept_raw_insitu"] = False
                else:
                    chosen["kept_raw_insitu"] = False

                return {
                    "accepted": True,
                    "rounds_used": 1,
                    "final_result": chosen,
                    "visual_observation": obs,
                    "rejection_reason": "",
                    "trace": trace,
                }

            if not has_fine_text:
                return {
                    "accepted": False,
                    "rounds_used": 1,
                    "final_result": None,
                    "visual_observation": obs,
                    "rejection_reason": f"Raw GPS rejected and no fine locality text: {obs}",
                    "trace": trace,
                }

            failed_history.append({"round": 1, "tested_gps": [rec.raw_lat, rec.raw_lon], "visual_finding": obs})
            start_round = 2

        for r_idx in range(start_round, self.max_rounds + 1):
            hyp = self._propose_hypothesis(rec, prior, failed_history, r_idx)
            if str(hyp.get("status", "GIVE_UP")).upper() != "PROPOSE":
                reason = str(hyp.get("hypothesis_summary") or "LLM gave up")
                trace.append({"round": r_idx, "decision": "GIVE_UP", "observation": reason})
                return {
                    "accepted": False,
                    "rounds_used": r_idx,
                    "final_result": None,
                    "visual_observation": "",
                    "rejection_reason": reason,
                    "trace": trace,
                }

            ok, chosen, obs = self._execute_hypothesis_visual(rec, prior, hyp, tag_prefix, r_idx)
            trace.append({"round": r_idx, "decision": "ACCEPTED" if ok else "VISUAL_REJECTED", "observation": obs})
            if ok and chosen is not None:
                chosen["kept_raw_insitu"] = False
                return {
                    "accepted": True,
                    "rounds_used": r_idx,
                    "final_result": chosen,
                    "visual_observation": obs,
                    "rejection_reason": "",
                    "trace": trace,
                }

            failed_history.append({
                "round": r_idx,
                "tested_hypothesis": hyp.get("norm_loc") or [hyp.get("center_lat"), hyp.get("center_lon")],
                "visual_finding": obs,
            })

        last_obs = trace[-1]["observation"] if trace else "All rounds failed"
        return {
            "accepted": False,
            "rounds_used": self.max_rounds,
            "final_result": None,
            "visual_observation": last_obs,
            "rejection_reason": f"Rejected after {self.max_rounds} visual rounds: {last_obs}",
            "trace": trace,
        }
