# -*- coding: utf-8 -*-
"""
Zero-API-Key AI Agent Session Controller (`habgeo.agent_session`).

Allows researchers who already subscribe to multimodal coding/research AI agents
(e.g., Claude Code, OpenAI Codex CLI, Google Antigravity / Gemini CLI, Cursor)
to run the complete HabGeo workflow WITHOUT purchasing or configuring any separate
developer API key.

All deterministic GIS/DEM operations—triage of cultivated & geoprivacy records,
county-clamped gazetteer lookup, 30-m Copernicus DEM bilinear streaming, slope/TPI
scoring, Dual 1024x1024 optical satellite + adaptive contour rendering, zero-displacement
field GPS retention, and orthogonal confidence calibration—run locally via Python,
while the user's own AI agent inspects the rendered map pairs and submits decisions.
"""

from __future__ import annotations

import os
import json
import shutil
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .priors import HabitatPrior, load_prior_file, save_prior_file
from .triage import (
    NormalizedRecord,
    load_occurrence_dataframe,
    parse_offset_displacement,
    triage_records,
)
from .verifier import VisualVerifier
from .exporter import export_all_outputs
from . import terrain_renderer as tr


SESSION_FILENAME = "agent_session.json"


def get_bundled_skill_markdown() -> str:
    """Read the bundled SKILL.md shipped inside the `habgeo` package."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "skill_data", "SKILL.md"),
        os.path.join(os.path.dirname(here), "skills", "habgeo", "SKILL.md"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read()
    raise FileNotFoundError("Bundled SKILL.md not found in habgeo installation.")


def install_agent_skill(target: str = "all", custom_dir: Optional[str] = None) -> List[str]:
    """
    Install the bundled `habgeo` SKILL.md into standard local AI agent skill directories.
    Supported targets: `claude`, `codex`, `gemini`, `antigravity`, `agents`, `all`, or `custom_dir`.
    """
    content = get_bundled_skill_markdown()
    home = os.path.expanduser("~")
    installed: List[str] = []

    if custom_dir:
        dest_dir = os.path.abspath(os.path.expanduser(custom_dir))
        if os.path.basename(dest_dir) != "habgeo":
            dest_dir = os.path.join(dest_dir, "habgeo")
        os.makedirs(dest_dir, exist_ok=True)
        out_p = os.path.join(dest_dir, "SKILL.md")
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(content)
        installed.append(out_p)
        return installed

    target_map = {
        "claude": os.path.join(home, ".claude", "skills", "habgeo", "SKILL.md"),
        "codex": os.path.join(home, ".codex", "skills", "habgeo", "SKILL.md"),
        "agents": os.path.join(home, ".agents", "skills", "habgeo", "SKILL.md"),
        "gemini": os.path.join(home, ".gemini", "skills", "habgeo", "SKILL.md"),
        "antigravity": os.path.join(home, ".gemini", "config", "skills", "habgeo", "SKILL.md"),
    }

    keys = list(target_map.keys()) if target == "all" else [target]
    for k in keys:
        if k not in target_map:
            raise ValueError(f"Unknown skill target '{k}'. Choose from: {', '.join(target_map.keys())} or 'all'.")
        p = target_map[k]
        parent_root = os.path.dirname(os.path.dirname(p))
        # For `all`, install into `.agents/skills` plus any agent root whose config folder exists on disk
        if target == "all" and k not in ("agents", "claude") and not os.path.exists(os.path.dirname(parent_root)):
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        installed.append(p)

    return installed


class AgentGeorefSession:
    """Stateful, resumable, zero-API-key georeferencing session driven by an external AI agent."""

    def __init__(self, output_dir: str):
        self.output_dir = os.path.abspath(output_dir)
        self.session_path = os.path.join(self.output_dir, SESSION_FILENAME)
        self.cache_dir = os.path.join(self.output_dir, ".habgeo_cache")
        self.image_dir = os.path.join(self.output_dir, "verification_images")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)

    @staticmethod
    def _record_to_dict(r: NormalizedRecord) -> Dict[str, Any]:
        d = asdict(r)
        if r.parsed_label_elev is not None:
            d["parsed_label_elev"] = [float(r.parsed_label_elev[0]), float(r.parsed_label_elev[1])]
        return d

    @staticmethod
    def _record_from_dict(d: Dict[str, Any]) -> NormalizedRecord:
        d2 = dict(d)
        ple = d2.get("parsed_label_elev")
        if ple is not None and isinstance(ple, (list, tuple)) and len(ple) == 2:
            d2["parsed_label_elev"] = (float(ple[0]), float(ple[1]))
        else:
            d2["parsed_label_elev"] = None
        return NormalizedRecord(**d2)

    def save_state(self, state: Dict[str, Any]) -> None:
        tmp = self.session_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.session_path)

    def load_state(self) -> Dict[str, Any]:
        if not os.path.exists(self.session_path):
            raise FileNotFoundError(
                f"No agent session found in '{self.output_dir}'. Run `habgeo agent init` first."
            )
        with open(self.session_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def init_session(
        self,
        input_path: str,
        prior: HabitatPrior,
        prefix: str = "",
        max_rounds: int = 3,
        min_confidence: float = 0.0,
        batch_size: int = 5,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        if os.path.exists(self.session_path) and not overwrite:
            state = self.load_state()
            return self.next_batch(batch_size=batch_size, state=state)

        abs_in = os.path.abspath(input_path)
        run_prefix = prefix or os.path.splitext(os.path.basename(abs_in))[0]
        used_prior_path = os.path.join(self.output_dir, f"{run_prefix}_used_prior.yaml")
        save_prior_file(prior, used_prior_path)

        df = load_occurrence_dataframe(abs_in)
        default_sp = prior.species if prior.species != "Unknown species" else ""
        records = triage_records(df, default_species=default_sp, natural_bbox=prior.natural_bbox)

        unique_records: Dict[str, NormalizedRecord] = {}
        for r in records:
            if r.triage_status == "PASS_TO_ANCHOR" and r.sig_hash not in unique_records:
                unique_records[r.sig_hash] = r

        tasks: Dict[str, Dict[str, Any]] = {}
        for sh, rec in unique_records.items():
            tasks[sh] = self._create_initial_task_entry(rec, prior, max_rounds=max_rounds)

        state: Dict[str, Any] = {
            "input_path": abs_in,
            "output_dir": self.output_dir,
            "prefix": run_prefix,
            "max_rounds": int(max_rounds),
            "min_confidence": float(min_confidence),
            "used_prior_yaml": used_prior_path,
            "prior": prior.to_dict(),
            "records": [self._record_to_dict(r) for r in records],
            "tasks": tasks,
            "exported_summary": None,
        }
        self.save_state(state)
        return self.next_batch(batch_size=batch_size, state=state)

    def _create_initial_task_entry(
        self,
        rec: NormalizedRecord,
        prior: HabitatPrior,
        max_rounds: int,
    ) -> Dict[str, Any]:
        in_bbox = True
        if prior.natural_bbox is not None and rec.raw_lat is not None and rec.raw_lon is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            in_bbox = (min_x - 2.0 <= rec.raw_lon <= max_x + 2.0) and (min_y - 2.0 <= rec.raw_lat <= max_y + 2.0)

        has_plausible_raw = (
            rec.raw_lat is not None
            and rec.raw_lon is not None
            and in_bbox
            and (rec.uncertainty_m is None or rec.uncertainty_m < 2500.0)
        )
        high_prec = VisualVerifier._is_high_precision_raw_gps(rec)

        entry: Dict[str, Any] = {
            "sig_hash": rec.sig_hash,
            "record_id": rec.record_id,
            "species": rec.species,
            "status": "PENDING",  # PENDING | ACCEPTED | REJECTED
            "round_num": 1,
            "max_rounds": max_rounds,
            "has_plausible_raw_r1": bool(has_plausible_raw),
            "high_prec_raw": bool(high_prec),
            "has_fine_text": bool(rec.county or rec.municipality or rec.locality or rec.verbatimLocality),
            "tested_centers": [],
            "failed_history": [],
            "trace": [],
            "active_step": None,  # Prepared lazily when requested in batch so `init` stays fast on large CSVs
            "final_result": None,
            "visual_observation": "",
            "rejection_reason": "",
        }
        return entry

    def _prepare_round_hypothesis(
        self,
        task: Dict[str, Any],
        rec: NormalizedRecord,
        prior: HabitatPrior,
        hyp: Dict[str, Any],
    ) -> None:
        """Materialize maps and candidate boxes/points for `hyp` without any LLM API calls."""
        r_num = int(task["round_num"])
        rid = f"hg_{rec.sig_hash}_R{r_num}"
        ttype = str(hyp.get("target_type") or "place_hierarchy")
        clat = hyp.get("center_lat")
        clon = hyp.get("center_lon")
        w_km = float(hyp.get("window_km") or 2.2)

        if prior.natural_bbox is not None and clat is not None and clon is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            if not (min_x - 1.5 <= float(clon) <= max_x + 1.5 and min_y - 1.5 <= float(clat) <= max_y + 1.5):
                self._handle_round_failure(
                    task, rec, prior, f"Coordinate ({clat}, {clon}) outside native range bbox {prior.natural_bbox}."
                )
                return

        eff_elev = VisualVerifier._effective_elev_bounds(rec, prior)

        # Case A: Direct Point Window (e.g. Round 1 raw GPS check or Agent-supplied landmark coordinate)
        if ttype == "point_window" and clat is not None and clon is not None:
            clat_f, clon_f = float(clat), float(clon)
            half_km = max(0.50, min(3.0, w_km / 2.0))
            dlon, dlat = tr.km_to_deg(half_km, clat_f)
            s_bbox = (clon_f - dlon, clat_f - dlat, clon_f + dlon, clat_f + dlat)
            n_foc = 1 if (r_num == 1 and task.get("high_prec_raw") and half_km <= 0.85) else 2
            raw_windows = tr.propose_micro_800m_windows(
                search_bbox=s_bbox,
                aoi_geom=None,
                prior=prior,
                effective_elev_bounds=eff_elev,
                max_focus=n_foc + len(task["tested_centers"]),
                anchor_pt=(clat_f, clon_f),
                cache_dir=self.cache_dir,
            )
            windows = self._filter_untested_windows(raw_windows, task["tested_centers"])[:n_foc]
            if not windows:
                windows = raw_windows[:1]
            self._activate_micro_queue(
                task=task,
                windows=windows,
                tag_prefix=rid,
                locality_tier=str(hyp.get("locality_tier") or "point_window"),
                is_raw_gps_check=bool(hyp.get("is_raw_gps_check", False)),
                region_label=str(hyp.get("hypothesis_summary") or f"Point window ({clat_f:.4f}, {clon_f:.4f})"),
            )
            return

        # Case B: Place Hierarchy (County / Sub-county / Directional Offset)
        norm_loc = hyp.get("norm_loc") or [
            rec.country,
            rec.stateProvince,
            rec.county,
            rec.locality or rec.verbatimLocality,
        ]
        loc_blob = " ; ".join(str(x) for x in norm_loc[2:] if x) or f"{rec.locality} ; {rec.verbatimLocality}"
        offset_info = parse_offset_displacement(loc_blob)
        aoi = tr.resolve_aoi_with_county_clamp(
            norm_loc, llm_client=None, offset_km_bearing=offset_info, cache_dir=self.cache_dir
        )

        # If gazetteer fell back to dummy global default and Agent gave fallback center_lat/lon, use it
        if aoi.get("locality_tier") == "fallback":
            if clat is not None and clon is not None:
                clat_f, clon_f = float(clat), float(clon)
                half_w = max(2.0, min(12.0, w_km / 2.0))
                dlon, dlat = tr.km_to_deg(half_w, clat_f)
                aoi = {
                    "bbox": (clon_f - dlon, clat_f - dlat, clon_f + dlon, clat_f + dlat),
                    "geom": None,
                    "anchor_pt": (clat_f, clon_f),
                    "region_label": ", ".join(x for x in norm_loc if x) or f"({clat_f:.4f}, {clon_f:.4f})",
                    "locality_tier": "subcounty",
                }
            else:
                # Ask the AI Agent to supply coordinates or alternate modern county/town spelling
                task["active_step"] = {
                    "stage": "await_hypothesis",
                    "round_num": r_num,
                    "reason": f"Open gazetteers could not resolve locality {norm_loc}. Propose coordinates or modern administrative names, or GIVE_UP.",
                }
                return

        cur_bbox = tuple(float(x) for x in aoi["bbox"])
        aoi_geom = aoi["geom"]
        region_label = str(aoi["region_label"])
        loc_tier = str(aoi.get("locality_tier", "county"))

        if prior.natural_bbox is not None:
            min_x, min_y, max_x, max_y = prior.natural_bbox
            cx, cy = 0.5 * (cur_bbox[0] + cur_bbox[2]), 0.5 * (cur_bbox[1] + cur_bbox[3])
            if not (min_x - 1.5 <= cx <= max_x + 1.5 and min_y - 1.5 <= cy <= max_y + 1.5):
                self._handle_round_failure(
                    task, rec, prior, f"Resolved region {region_label} ({cy:.3f}, {cx:.3f}) outside native range."
                )
                return

        span_km, _, _ = tr.bbox_span_km(cur_bbox)
        eff_e_min, eff_e_max = eff_elev

        if span_km > 65.0:
            sub28 = tr.propose_macro_subboxes(
                cur_bbox, aoi_geom, 28.0, eff_e_min, eff_e_max, cache_dir=self.cache_dir
            )
            s_p = os.path.join(self.image_dir, f"{rid}_L3_sat.jpg")
            t_p = os.path.join(self.image_dir, f"{rid}_L3_topo.jpg")
            tr.render_macro_dual_1024(
                cur_bbox, sub28, 28.0, region_label, s_p, t_p, aoi_geom=aoi_geom, cache_dir=self.cache_dir
            )
            task["active_step"] = {
                "stage": "macro_l3",
                "round_num": r_num,
                "region_label": region_label,
                "locality_tier": loc_tier,
                "span_km": round(span_km, 1),
                "box_km": 28.0,
                "subboxes": sub28,
                "sat_image": s_p,
                "topo_image": t_p,
                "anchor_pt": list(aoi["anchor_pt"]) if aoi.get("anchor_pt") else None,
            }
            return

        if span_km > 7.5:
            box_w = 5.0 if span_km <= 32.0 else 8.0
            sub_meso = tr.propose_macro_subboxes(
                cur_bbox, aoi_geom, box_w, eff_e_min, eff_e_max, cache_dir=self.cache_dir
            )
            s_p = os.path.join(self.image_dir, f"{rid}_L2_sat.jpg")
            t_p = os.path.join(self.image_dir, f"{rid}_L2_topo.jpg")
            tr.render_macro_dual_1024(
                cur_bbox, sub_meso, box_w, region_label, s_p, t_p, aoi_geom=aoi_geom, cache_dir=self.cache_dir
            )
            task["active_step"] = {
                "stage": "meso_l2",
                "round_num": r_num,
                "region_label": region_label,
                "locality_tier": loc_tier,
                "span_km": round(span_km, 1),
                "box_km": box_w,
                "subboxes": sub_meso,
                "sat_image": s_p,
                "topo_image": t_p,
                "anchor_pt": list(aoi["anchor_pt"]) if aoi.get("anchor_pt") else None,
            }
            return

        # Direct <= 7.5 km search area -> render 800x800 m micro windows immediately
        raw_windows = tr.propose_micro_800m_windows(
            search_bbox=cur_bbox,
            aoi_geom=aoi_geom,
            prior=prior,
            effective_elev_bounds=eff_elev,
            max_focus=2 + len(task["tested_centers"]),
            anchor_pt=aoi.get("anchor_pt"),
            cache_dir=self.cache_dir,
        )
        windows = self._filter_untested_windows(raw_windows, task["tested_centers"])[:2]
        if not windows:
            windows = raw_windows[:1]
        self._activate_micro_queue(
            task=task,
            windows=windows,
            tag_prefix=f"{rid}_direct",
            locality_tier=f"{loc_tier}_direct",
            is_raw_gps_check=False,
            region_label=region_label,
        )

    @staticmethod
    def _filter_untested_windows(
        windows: List[Dict[str, Any]],
        tested_centers: List[List[float]],
    ) -> List[Dict[str, Any]]:
        out = []
        for fw in windows:
            mb = fw["micro_bbox"]
            clat = 0.5 * (mb[1] + mb[3])
            clon = 0.5 * (mb[0] + mb[2])
            if all(tr.haversine_km(clat, clon, tc[0], tc[1]) >= 0.65 for tc in tested_centers):
                out.append(fw)
        return out

    def _activate_micro_queue(
        self,
        task: Dict[str, Any],
        windows: List[Dict[str, Any]],
        tag_prefix: str,
        locality_tier: str,
        is_raw_gps_check: bool,
        region_label: str,
        backup_meso_bboxes: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        fw0 = windows[0]
        sat_p = os.path.join(self.image_dir, f"{tag_prefix}_F1_sat.jpg")
        cnt_p = os.path.join(self.image_dir, f"{tag_prefix}_F1_cnt.jpg")
        tr.render_micro_dual_1024(fw0["micro_bbox"], fw0["cands"], sat_p, cnt_p, cache_dir=self.cache_dir)
        task["active_step"] = {
            "stage": "micro",
            "round_num": int(task["round_num"]),
            "region_label": region_label,
            "locality_tier": locality_tier,
            "is_raw_gps_check": is_raw_gps_check,
            "tag_prefix": tag_prefix,
            "focus_idx": 1,
            "current_window": fw0,
            "remaining_windows": windows[1:],
            "backup_meso_bboxes": backup_meso_bboxes or [],
            "sat_image": sat_p,
            "contour_image": cnt_p,
        }

    def _ensure_task_prepared(
        self,
        task: Dict[str, Any],
        rec: NormalizedRecord,
        prior: HabitatPrior,
    ) -> None:
        if task["status"] != "PENDING" or task.get("active_step") is not None:
            return
        if task["round_num"] == 1 and task.get("has_plausible_raw_r1"):
            w_km = 1.6 if task.get("high_prec_raw") else 2.2
            hyp = {
                "target_type": "point_window",
                "center_lat": rec.raw_lat,
                "center_lon": rec.raw_lon,
                "window_km": w_km,
                "is_raw_gps_check": True,
                "locality_tier": "point_window",
                "hypothesis_summary": f"Round 1 visual check of raw GPS ({rec.raw_lat}, {rec.raw_lon})",
            }
            self._prepare_round_hypothesis(task, rec, prior, hyp)
        else:
            hyp = {
                "target_type": "place_hierarchy",
                "norm_loc": [rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality],
                "hypothesis_summary": "Gazetteer lookup from specimen locality text",
            }
            self._prepare_round_hypothesis(task, rec, prior, hyp)

    def _handle_round_failure(
        self,
        task: Dict[str, Any],
        rec: NormalizedRecord,
        prior: HabitatPrior,
        obs_reason: str,
        next_hypothesis: Optional[Dict[str, Any]] = None,
    ) -> None:
        r_num = int(task["round_num"])
        task["trace"].append({"round": r_num, "decision": "VISUAL_REJECTED", "observation": obs_reason})
        task["failed_history"].append({"round": r_num, "visual_finding": obs_reason})
        task["active_step"] = None

        if not task.get("has_fine_text") or r_num >= int(task["max_rounds"]):
            task["status"] = "REJECTED"
            task["rounds_used"] = r_num
            task["visual_observation"] = obs_reason
            task["rejection_reason"] = f"Rejected after round {r_num}: {obs_reason}"
            return

        # Advance to next round
        was_raw_r1 = (r_num == 1 and task.get("has_plausible_raw_r1"))
        task["round_num"] = r_num + 1

        if next_hypothesis:
            self._prepare_round_hypothesis(task, rec, prior, next_hypothesis)
        elif was_raw_r1:
            # Automatically transition from rejected raw GPS to specimen text locality in Round 2!
            hyp_r2 = {
                "target_type": "place_hierarchy",
                "norm_loc": [rec.country, rec.stateProvince, rec.county, rec.locality or rec.verbatimLocality],
                "hypothesis_summary": "Round 2 fallback from rejected raw GPS to label locality text",
            }
            self._prepare_round_hypothesis(task, rec, prior, hyp_r2)
        else:
            task["active_step"] = {
                "stage": "await_hypothesis",
                "round_num": task["round_num"],
                "reason": (
                    f"Round {r_num} windows failed ({obs_reason}). Propose an alternative landmark/sub-area "
                    f"for Round {task['round_num']} (or pass pick='AUTO_EXPAND' to sample alternate county terrain, or 'GIVE_UP')."
                ),
            }

    def format_prompt_item(
        self,
        task: Dict[str, Any],
        rec: NormalizedRecord,
        prior: HabitatPrior,
    ) -> Dict[str, Any]:
        step = task["active_step"]
        stage = step["stage"]
        clues = {
            "country": rec.country,
            "stateProvince": rec.stateProvince,
            "county": rec.county,
            "municipality": rec.municipality,
            "locality": rec.locality,
            "verbatimLocality": rec.verbatimLocality,
            "verbatimElevation": rec.verbatimElevation,
            "habitat_on_label": rec.habitat,
            "raw_latitude": rec.raw_lat,
            "raw_longitude": rec.raw_lon,
            "uncertainty_m": rec.uncertainty_m,
        }
        base_info = {
            "sig_hash": task["sig_hash"],
            "record_id": task["record_id"],
            "species": task["species"],
            "round": f"{task['round_num']}/{task['max_rounds']}",
            "stage": stage,
            "specimen_clues": {k: v for k, v in clues.items() if v not in ("", None)},
            "habitat_requirement": prior.resolved_habitat_summary(),
            "positive_visual_cues": prior.resolved_positive_cues(),
            "negative_exclusions": prior.resolved_negative_exclusions(),
        }
        if stage in ("macro_l3", "meso_l2"):
            base_info.update({
                "region_label": step["region_label"],
                "span_km": step["span_km"],
                "subbox_size_km": step["box_km"],
                "images_to_inspect": [step["sat_image"], step["topo_image"]],
                "valid_picks": ["1", "2", "3", "4", "0"],
                "instruction": (
                    f"Inspect both 1024x1024 images (Optical Satellite + Topo Map) for {step['region_label']}. "
                    "Choose the sub-box ('1'..'4') containing the most promising wild landform/elevation, "
                    "plus optional `backup_box` ('1'..'4'), or '0' if all 4 boxes are pure urban/farmland/water."
                ),
            })
        elif stage == "micro":
            cands = step["current_window"]["cands"]
            base_info.update({
                "region_label": step["region_label"],
                "focus_window_index": step["focus_idx"],
                "images_to_inspect": [step["sat_image"], step["contour_image"]],
                "candidates": cands,
                "valid_picks": ["A", "B", "C", "D", "NONE", "GIVE_UP"],
                "instruction": (
                    "Inspect both co-registered 1024x1024 images (Optical Satellite + Adaptive Contour Map). "
                    "Select 'A', 'B', 'C', or 'D' if that hollow circle sits in genuine wild habitat matching "
                    "elevation, slope, and positive visual cues while avoiding all negative exclusions. "
                    "Select 'NONE' if all four circles fall on buildings, roads, farmland, water, or wrong landform."
                ),
            })
        elif stage == "await_hypothesis":
            base_info.update({
                "failed_history": task["failed_history"],
                "reason": step["reason"],
                "valid_picks": ["PROPOSE", "AUTO_EXPAND", "GIVE_UP"],
                "instruction": (
                    "Provide an alternative wild location hypothesis (`center_lat`, `center_lon`, `window_km` "
                    "or `norm_loc`: [country, province, county, locality]) with `pick='PROPOSE'`, "
                    "or `pick='AUTO_EXPAND'` to search remaining county terrain, or `pick='GIVE_UP'` if unresolvable."
                ),
            })
        return base_info

    def next_batch(
        self,
        batch_size: int = 5,
        state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        st = state or self.load_state()
        prior = HabitatPrior.from_dict(st["prior"])
        rec_by_hash = {
            r["sig_hash"]: self._record_from_dict(r)
            for r in st["records"]
            if r["triage_status"] == "PASS_TO_ANCHOR"
        }

        pending_items: List[Dict[str, Any]] = []
        for sh, task in st["tasks"].items():
            if task["status"] != "PENDING":
                continue
            rec = rec_by_hash[sh]
            self._ensure_task_prepared(task, rec, prior)
            if task["status"] == "PENDING" and task.get("active_step") is not None:
                pending_items.append(self.format_prompt_item(task, rec, prior))
                if len(pending_items) >= max(1, batch_size):
                    break

        total_tasks = len(st["tasks"])
        n_acc = sum(1 for t in st["tasks"].values() if t["status"] == "ACCEPTED")
        n_rej = sum(1 for t in st["tasks"].values() if t["status"] == "REJECTED")
        n_rem = total_tasks - n_acc - n_rej

        if n_rem == 0 and st.get("exported_summary") is None:
            st["exported_summary"] = self._export_from_state(st)

        self.save_state(st)

        triage_counts: Dict[str, int] = {}
        for r in st["records"]:
            ts = r["triage_status"]
            triage_counts[ts] = triage_counts.get(ts, 0) + 1

        return {
            "session_dir": self.output_dir,
            "total_input_rows": len(st["records"]),
            "triage_breakdown": triage_counts,
            "unique_wild_tasks": total_tasks,
            "accepted_tasks": n_acc,
            "rejected_tasks": n_rej,
            "remaining_tasks": n_rem,
            "next_tasks": pending_items,
            "exported_summary": st.get("exported_summary"),
        }

    def apply_decisions(
        self,
        decisions: List[Dict[str, Any]],
        batch_size: int = 5,
    ) -> Dict[str, Any]:
        st = self.load_state()
        prior = HabitatPrior.from_dict(st["prior"])
        rec_by_hash = {
            r["sig_hash"]: self._record_from_dict(r)
            for r in st["records"]
            if r["triage_status"] == "PASS_TO_ANCHOR"
        }

        applied_log: List[Dict[str, Any]] = []

        for dec in decisions:
            sh = str(dec.get("sig_hash") or dec.get("task") or "").strip()
            if sh not in st["tasks"]:
                applied_log.append({"sig_hash": sh, "error": "Unknown sig_hash"})
                continue
            task = st["tasks"][sh]
            if task["status"] != "PENDING":
                applied_log.append({"sig_hash": sh, "info": f"Already {task['status']}"})
                continue

            rec = rec_by_hash[sh]
            self._ensure_task_prepared(task, rec, prior)
            step = task.get("active_step")
            if not step:
                continue

            stage = step["stage"]
            pick = str(dec.get("pick") or dec.get("choice") or "").strip().upper()
            note = str(dec.get("note") or dec.get("observed") or "").strip()

            if pick == "GIVE_UP":
                task["status"] = "REJECTED"
                task["rounds_used"] = int(task["round_num"])
                task["visual_observation"] = note
                task["rejection_reason"] = note or "Agent marked record unresolvable (GIVE_UP)."
                task["trace"].append({"round": task["round_num"], "decision": "GIVE_UP", "observation": note})
                task["active_step"] = None
                applied_log.append({"sig_hash": sh, "new_status": "REJECTED"})
                continue

            if stage in ("macro_l3", "meso_l2"):
                if pick in ("0", "NONE", "REJECT"):
                    self._handle_round_failure(
                        task, rec, prior, f"{stage} rejected: {note or 'No wild habitat in boxes 1-4'}",
                        next_hypothesis=dec.get("next_hypothesis"),
                    )
                    applied_log.append({"sig_hash": sh, "new_status": task["status"], "round": task["round_num"]})
                    continue

                if pick not in ("1", "2", "3", "4"):
                    applied_log.append({"sig_hash": sh, "error": f"Invalid pick '{pick}' for {stage}; expected 1..4 or 0."})
                    continue

                b_idx = int(pick) - 1
                chosen_bb = tuple(float(x) for x in step["subboxes"][b_idx]["bbox"])
                eff_elev = VisualVerifier._effective_elev_bounds(rec, prior)
                eff_e_min, eff_e_max = eff_elev
                rid = f"hg_{sh}_R{task['round_num']}"
                anchor_pt = tuple(step["anchor_pt"]) if step.get("anchor_pt") else None

                if stage == "macro_l3":
                    # Zoom from 28km L3 box into 8km L2 meso sub-boxes
                    sub_meso = tr.propose_macro_subboxes(
                        chosen_bb, None, 8.0, eff_e_min, eff_e_max, cache_dir=self.cache_dir
                    )
                    s_p = os.path.join(self.image_dir, f"{rid}_L2_sat.jpg")
                    t_p = os.path.join(self.image_dir, f"{rid}_L2_topo.jpg")
                    tr.render_macro_dual_1024(
                        chosen_bb, sub_meso, 8.0, step["region_label"], s_p, t_p, aoi_geom=None, cache_dir=self.cache_dir
                    )
                    task["active_step"] = {
                        "stage": "meso_l2",
                        "round_num": int(task["round_num"]),
                        "region_label": step["region_label"],
                        "locality_tier": step["locality_tier"],
                        "span_km": 28.0,
                        "box_km": 8.0,
                        "subboxes": sub_meso,
                        "sat_image": s_p,
                        "topo_image": t_p,
                        "anchor_pt": step.get("anchor_pt"),
                    }
                    applied_log.append({"sig_hash": sh, "transition": "macro_l3 -> meso_l2"})
                else:
                    # Zoom from L2 meso box into 800x800m micro windows
                    backup_list: List[Dict[str, Any]] = []
                    bak_raw = str(dec.get("backup_box") or "").strip()
                    if bak_raw in ("1", "2", "3", "4") and int(bak_raw) != int(pick):
                        backup_list.append({
                            "tag": "backup",
                            "bbox": list(step["subboxes"][int(bak_raw) - 1]["bbox"]),
                        })

                    raw_win = tr.propose_micro_800m_windows(
                        search_bbox=chosen_bb,
                        aoi_geom=None,
                        prior=prior,
                        effective_elev_bounds=eff_elev,
                        max_focus=2 + len(task["tested_centers"]),
                        anchor_pt=anchor_pt,
                        cache_dir=self.cache_dir,
                    )
                    wins = self._filter_untested_windows(raw_win, task["tested_centers"])[:2]
                    if not wins:
                        wins = raw_win[:1]
                    self._activate_micro_queue(
                        task=task,
                        windows=wins,
                        tag_prefix=f"{rid}_primary",
                        locality_tier=f"{step['locality_tier']}_primary",
                        is_raw_gps_check=False,
                        region_label=step["region_label"],
                        backup_meso_bboxes=backup_list,
                    )
                    applied_log.append({"sig_hash": sh, "transition": "meso_l2 -> micro"})

            elif stage == "micro":
                cur_win = step["current_window"]
                mb = cur_win["micro_bbox"]
                w_center = [round(0.5 * (mb[1] + mb[3]), 6), round(0.5 * (mb[0] + mb[2]), 6)]

                if pick in ("A", "B", "C", "D"):
                    cands = cur_win["cands"]
                    chosen = dict(next((c for c in cands if c["label"] == pick), cands[0]))
                    chosen["focus_idx"] = int(step["focus_idx"])
                    chosen["sat_image"] = step["sat_image"]
                    chosen["contour_image"] = step["contour_image"]
                    chosen["round_accepted"] = int(task["round_num"])
                    chosen["locality_tier"] = step["locality_tier"]
                    chosen["kept_raw_insitu"] = False

                    # Zero-displacement check if Round 1 high-precision raw field GPS!
                    if step.get("is_raw_gps_check") and task.get("high_prec_raw") and rec.raw_lat is not None and rec.raw_lon is not None:
                        tparams = prior.resolved_terrain_params()
                        eff_e_min, eff_e_max = VisualVerifier._effective_elev_bounds(rec, prior)
                        raw_elev, raw_slope = tr.probe_point_elev_and_slope(
                            rec.raw_lat, rec.raw_lon, cache_dir=self.cache_dir
                        )
                        elev_ok = (
                            (eff_e_min is None or raw_elev >= eff_e_min - 50.0)
                            and (eff_e_max is None or raw_elev <= eff_e_max + 50.0)
                        )
                        slope_ok = raw_slope >= tparams["insitu_min_slope"]
                        if elev_ok and slope_ok:
                            chosen.update({
                                "lat": round(float(rec.raw_lat), 6),
                                "lon": round(float(rec.raw_lon), 6),
                                "elev": round(raw_elev, 1),
                                "slope": round(raw_slope, 1),
                                "kept_raw_insitu": True,
                                "locality_tier": "exact_raw_gps_insitu",
                            })

                    task["status"] = "ACCEPTED"
                    task["rounds_used"] = int(task["round_num"])
                    task["final_result"] = chosen
                    task["visual_observation"] = note or f"Verified candidate {pick} on paired satellite and contour maps."
                    task["trace"].append({"round": task["round_num"], "decision": "ACCEPTED", "observation": task["visual_observation"]})
                    task["active_step"] = None
                    applied_log.append({
                        "sig_hash": sh,
                        "new_status": "ACCEPTED",
                        "lat": chosen["lat"],
                        "lon": chosen["lon"],
                        "kept_raw_insitu": chosen["kept_raw_insitu"],
                    })

                elif pick in ("NONE", "REJECT", "0"):
                    task["tested_centers"].append(w_center)
                    rem_wins = step.get("remaining_windows") or []
                    bak_boxes = step.get("backup_meso_bboxes") or []

                    if rem_wins:
                        nxt_w = rem_wins[0]
                        nxt_idx = int(step["focus_idx"]) + 1
                        sat_p = os.path.join(self.image_dir, f"{step['tag_prefix']}_F{nxt_idx}_sat.jpg")
                        cnt_p = os.path.join(self.image_dir, f"{step['tag_prefix']}_F{nxt_idx}_cnt.jpg")
                        tr.render_micro_dual_1024(nxt_w["micro_bbox"], nxt_w["cands"], sat_p, cnt_p, cache_dir=self.cache_dir)
                        step["focus_idx"] = nxt_idx
                        step["current_window"] = nxt_w
                        step["remaining_windows"] = rem_wins[1:]
                        step["sat_image"] = sat_p
                        step["contour_image"] = cnt_p
                        applied_log.append({"sig_hash": sh, "transition": f"micro F{nxt_idx - 1} -> F{nxt_idx}"})
                    elif bak_boxes:
                        b0 = bak_boxes[0]
                        eff_elev = VisualVerifier._effective_elev_bounds(rec, prior)
                        raw_win = tr.propose_micro_800m_windows(
                            search_bbox=tuple(float(x) for x in b0["bbox"]),
                            aoi_geom=None,
                            prior=prior,
                            effective_elev_bounds=eff_elev,
                            max_focus=2 + len(task["tested_centers"]),
                            anchor_pt=None,
                            cache_dir=self.cache_dir,
                        )
                        wins = self._filter_untested_windows(raw_win, task["tested_centers"])[:2]
                        if wins:
                            base_tier = step["locality_tier"].replace("_primary", "")
                            rid = f"hg_{sh}_R{task['round_num']}_backup"
                            self._activate_micro_queue(
                                task=task,
                                windows=wins,
                                tag_prefix=rid,
                                locality_tier=f"{base_tier}_backup",
                                is_raw_gps_check=False,
                                region_label=step["region_label"],
                                backup_meso_bboxes=bak_boxes[1:],
                            )
                            applied_log.append({"sig_hash": sh, "transition": "primary -> backup meso box"})
                        else:
                            self._handle_round_failure(
                                task, rec, prior, note or "All primary and backup 800m windows failed.",
                                next_hypothesis=dec.get("next_hypothesis"),
                            )
                            applied_log.append({"sig_hash": sh, "new_status": task["status"], "round": task["round_num"]})
                    else:
                        self._handle_round_failure(
                            task, rec, prior, note or "All 800m candidate circles failed visual verification.",
                            next_hypothesis=dec.get("next_hypothesis"),
                        )
                        applied_log.append({"sig_hash": sh, "new_status": task["status"], "round": task["round_num"]})
                else:
                    applied_log.append({"sig_hash": sh, "error": f"Invalid micro pick '{pick}'; expected A/B/C/D/NONE/GIVE_UP."})

            elif stage == "await_hypothesis":
                if pick == "AUTO_EXPAND":
                    hyp_auto = {
                        "target_type": "place_hierarchy",
                        "norm_loc": [rec.country, rec.stateProvince, rec.county, ""],
                        "hypothesis_summary": f"Round {task['round_num']} expanded parent-county terrain search",
                    }
                    self._prepare_round_hypothesis(task, rec, prior, hyp_auto)
                    applied_log.append({"sig_hash": sh, "transition": "await_hypothesis -> county expansion"})
                elif pick == "PROPOSE" or dec.get("center_lat") is not None or dec.get("norm_loc") is not None:
                    hyp_custom = {
                        "target_type": dec.get("target_type") or ("point_window" if dec.get("center_lat") is not None else "place_hierarchy"),
                        "center_lat": dec.get("center_lat"),
                        "center_lon": dec.get("center_lon"),
                        "window_km": dec.get("window_km") or 3.0,
                        "norm_loc": dec.get("norm_loc"),
                        "hypothesis_summary": note or f"Agent Round {task['round_num']} hypothesis",
                    }
                    self._prepare_round_hypothesis(task, rec, prior, hyp_custom)
                    applied_log.append({"sig_hash": sh, "transition": "await_hypothesis -> custom hypothesis"})
                else:
                    applied_log.append({"sig_hash": sh, "error": "Provide pick='PROPOSE' (with center_lat/lon or norm_loc), 'AUTO_EXPAND', or 'GIVE_UP'."})

        self.save_state(st)
        res = self.next_batch(batch_size=batch_size, state=st)
        res["applied_decisions"] = applied_log
        return res

    def export_results(self, min_confidence: Optional[float] = None) -> Dict[str, Any]:
        st = self.load_state()
        if min_confidence is not None:
            st["min_confidence"] = float(min_confidence)
        summary = self._export_from_state(st)
        st["exported_summary"] = summary
        self.save_state(st)
        return summary

    def _export_from_state(self, st: Dict[str, Any]) -> Dict[str, Any]:
        records = [self._record_from_dict(r) for r in st["records"]]
        sig_results: Dict[str, Dict[str, Any]] = {}
        ckpt_path = os.path.join(self.output_dir, f"{st['prefix']}_checkpoint.jsonl")

        with open(ckpt_path, "w", encoding="utf-8") as ck_f:
            for sh, t in st["tasks"].items():
                item = {
                    "sig_hash": sh,
                    "species": t["species"],
                    "record_id": t["record_id"],
                    "accepted": t["status"] == "ACCEPTED",
                    "rounds_used": int(t.get("rounds_used") or t.get("round_num") or 1),
                    "final_result": t.get("final_result"),
                    "visual_observation": t.get("visual_observation", ""),
                    "rejection_reason": t.get("rejection_reason", ""),
                    "trace": t.get("trace", []),
                }
                sig_results[sh] = item
                ck_f.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary = export_all_outputs(
            records=records,
            sig_results=sig_results,
            output_dir=self.output_dir,
            prefix=st["prefix"],
            min_confidence=float(st.get("min_confidence") or 0.0),
        )
        summary["used_prior_yaml"] = st["used_prior_yaml"]
        summary["mode"] = "agent_skill_zero_api_key"
        return summary
