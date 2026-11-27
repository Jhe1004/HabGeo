# -*- coding: utf-8 -*-
"""
Species Habitat Prior System for HabGeo (`habgeo.priors`).

Supports THREE seamless modes so users retain 100% ecological autonomy:
  1. `general` (Zero-config Wild Mode):
     No species card required. Uses per-record label elevation (if any) and excludes
     anthropogenic/aquatic non-habitats (buildings, cropland, roads, quarries, open water).
  2. `preset` (Quick Archetype Card):
     User picks one of 5 validated landform archetypes (`cliff`, `scree`, `ravine`, `wash`,
     `montane_general`) + `[elev_min, elev_max]`. Optional AI Flora drafter can pre-fill this.
  3. `custom` (Expert Autonomous Prior / Override Mode):
     Researchers often have first-hand field knowledge that differs from published Floras.
     Users can freely add, override, or create from scratch ANY ecological constraint:
       - Custom elevation bounds `[elev_min, elev_max]`
       - Custom 30m slope preference `[slope_min, slope_opt, slope_max]` & in-situ GPS min slope
       - Custom topographic position preference (`ridge_convex`, `valley_concave`, `flat_wash`, `any`)
       - Custom native geographic range description & optional `[min_lon, min_lat, max_lon, max_lat]` bbox
       - Custom natural-language `positive_visual_cues` & `negative_exclusions` (in Chinese or English)
         injected directly into the 1024x1024 Satellite + Contour visual verifier!
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import yaml


DEFAULT_NEGATIVE_EXCLUSIONS = (
    "urban/town/village buildings, botanical gardens, arboreta, campuses, paved highways/parking lots, "
    "intensive cropland/farmland terraces, commercial plantations, open-pit quarries/mines, and open water bodies"
)

# Built-in 5 validated landform archetypes (users can pick one directly OR override any field!)
ARCHETYPE_PRESETS: Dict[str, Dict[str, Any]] = {
    "general_wild": {
        "name_zh": "通用自然生境（不限特定微地貌）",
        "name_en": "General Wild Habitat (Broad-spectrum)",
        "habitat_summary": "Natural wild terrestrial vegetation matching label elevation; strictly outside towns, farmland, quarries, and open water.",
        "slope_min": 0.0,
        "slope_opt": 15.0,
        "slope_max": 65.0,
        "tpi_preference": "any",
        "insitu_min_slope": 0.0,
        "positive_visual_cues": (
            "Natural wild vegetation cover (forest, shrubland, natural grassland, rocky slope, or desert scrub) "
            "consistent with the regional landscape and elevation."
        ),
    },
    "cliff": {
        "name_zh": "悬崖峭壁 / 峡谷岩壁裂隙（石灰岩/花岗岩绝壁专性种）",
        "name_en": "Steep Cliff & Gorge Escarpment",
        "habitat_summary": "Steep exposed bedrock cliffs, vertical gorge walls, rocky ledges, and cliff crevices.",
        "slope_min": 24.0,
        "slope_opt": 42.0,
        "slope_max": 85.0,
        "tpi_preference": "cliff_or_gorge",
        "insitu_min_slope": 20.0,
        "positive_visual_cues": (
            "On the 1024x1024 Satellite image: Inside or immediately touching the hollow circle, clearly visible "
            "natural exposed bedrock cliff faces, rocky crags, or steep canyon rock walls — NOT unbroken gentle closed forest canopy. "
            "On the 1024x1024 Contour image: Tightly converged contour lines forming a steep natural cliff/escarpment band."
        ),
    },
    "scree": {
        "name_zh": "高山流石滩 / 冰缘碎石坡与寒漠山脊",
        "name_en": "Alpine Periglacial Scree & Talus Ridge",
        "habitat_summary": "High-alpine frost-shattered scree slopes, talus cones, and barren rocky ridges above treeline.",
        "slope_min": 15.0,
        "slope_opt": 32.0,
        "slope_max": 55.0,
        "tpi_preference": "ridge_convex",
        "insitu_min_slope": 8.0,
        "positive_visual_cues": (
            "On the 1024x1024 Satellite image: Barren high-alpine scree, talus, or frost-shattered gravel/rock debris "
            "above treeline (grey/brown bare shattered rock texture) — NOT closed forest, lush valley pasture, or pure glacier ice/lakes. "
            "On the 1024x1024 Contour image: High-elevation steep rocky mountain slopes or ridges."
        ),
    },
    "ravine": {
        "name_zh": "深切溪谷 / 阴湿沟谷森林（喜湿峡谷乔灌草）",
        "name_en": "Incised Montane Stream Ravine & Moist Valley Forest",
        "habitat_summary": "Moist montane forests or shrublands lining incised mountain streams, sheltered valleys, and ravines.",
        "slope_min": 8.0,
        "slope_opt": 25.0,
        "slope_max": 48.0,
        "tpi_preference": "valley_concave",
        "insitu_min_slope": 3.0,
        "positive_visual_cues": (
            "On the 1024x1024 Satellite image: Natural moist montane forest or riparian canyon vegetation lining an "
            "incised mountain stream valley, sheltered ravine, or lower gorge wall — NOT cleared terraced farmland or valley towns. "
            "On the 1024x1024 Contour image: V-shaped incised valley/ravine floor or sheltered lower slope within target elevation."
        ),
    },
    "wash": {
        "name_zh": "荒漠戈壁浅冲沟 / 季节性干河床与洪积扇",
        "name_en": "Arid Desert Gravel Plain & Ephemeral Dry Wash",
        "habitat_summary": "Arid desert gravel plains crossed by shallow ephemeral dry washes, braided runoff channels, and gentle outwash fans.",
        "slope_min": 0.2,
        "slope_opt": 1.8,
        "slope_max": 7.5,
        "tpi_preference": "flat_wash",
        "insitu_min_slope": 0.0,
        "positive_visual_cues": (
            "On the 1024x1024 Satellite image: Natural arid gravel plains crossed by shallow ephemeral dry washes or "
            "braided sandy-gravelly runoff channels (often with sparse desert scrub along the wash) — NOT towns, salt mines, highways, or mobile dune crests. "
            "On the 1024x1024 Contour image: Gentle gravel plain / shallow concave wash with widely spaced fine contours."
        ),
    },
    "montane_general": {
        "name_zh": "山地 / 亚高山坡地、冰斗与林灌草甸通用",
        "name_en": "Montane & Subalpine Slopes / Cirques / Forests",
        "habitat_summary": "Montane to subalpine slopes, glacial cirques, boulder slopes, mountain forests, shrublands, or meadows.",
        "slope_min": 5.0,
        "slope_opt": 20.0,
        "slope_max": 45.0,
        "tpi_preference": "any",
        "insitu_min_slope": 0.0,
        "positive_visual_cues": (
            "On the 1024x1024 Satellite image: Genuine natural montane/subalpine habitat (native mountain forest, "
            "subalpine shrubland/meadow, rocky cirque slope, or boulder margin) — NOT lowland pasture, commercial timber clearcuts, or roads/buildings."
        ),
    },
}


def list_archetypes() -> List[Dict[str, Any]]:
    """Return human-readable list of built-in landform archetypes for CLI / WebUI."""
    out = []
    for key, val in ARCHETYPE_PRESETS.items():
        out.append({"key": key, **val})
    return out


@dataclass
class HabitatPrior:
    """
    Unified Species Habitat Prior Card.
    Combines quick preset convenience with full user-defined customizability.
    Every custom field provided by the user takes strict priority over preset defaults!
    """
    species: str = "Unknown species"
    common_name: str = ""
    mode: str = "general"  # "general" | "preset" | "custom"
    archetype: str = "general_wild"  # Base archetype key in ARCHETYPE_PRESETS

    # 1. Elevation constraints (meters above sea level; None = unconstrained / use specimen label)
    elev_min: Optional[float] = None
    elev_max: Optional[float] = None

    # 2. Geographic native range prior (optional; prevents cross-continentcultivated/typo leakage)
    natural_range_text: str = ""
    # Optional [min_lon, min_lat, max_lon, max_lat] bounding box
    natural_bbox: Optional[Tuple[float, float, float, float]] = None

    # 3. User-customizable 30m micro-topography parameters (None = inherit from `archetype`)
    slope_min: Optional[float] = None
    slope_opt: Optional[float] = None
    slope_max: Optional[float] = None
    # "any" | "ridge_convex" | "valley_concave" | "flat_wash" | "cliff_or_gorge"
    tpi_preference: Optional[str] = None
    # Minimum 30m DEM slope (deg) required to keep a high-precision raw GPS at zero displacement
    insitu_min_slope: Optional[float] = None

    # 4. User-customizable ecological & visual instructions (Chinese or English; overrides/augments Flora!)
    habitat_description: str = ""
    positive_visual_cues: str = ""
    negative_exclusions: str = DEFAULT_NEGATIVE_EXCLUSIONS
    source_note: str = "User-defined / Preset"

    def resolved_terrain_params(self) -> Dict[str, Any]:
        """Return effective 30m DEM scoring parameters, prioritizing user custom values over archetype defaults."""
        base = ARCHETYPE_PRESETS.get(self.archetype, ARCHETYPE_PRESETS["general_wild"])
        return {
            "archetype": self.archetype,
            "elev_min": float(self.elev_min) if self.elev_min is not None else None,
            "elev_max": float(self.elev_max) if self.elev_max is not None else None,
            "slope_min": float(self.slope_min) if self.slope_min is not None else float(base["slope_min"]),
            "slope_opt": float(self.slope_opt) if self.slope_opt is not None else float(base["slope_opt"]),
            "slope_max": float(self.slope_max) if self.slope_max is not None else float(base["slope_max"]),
            "tpi_preference": self.tpi_preference or base["tpi_preference"],
            "insitu_min_slope": (
                float(self.insitu_min_slope)
                if self.insitu_min_slope is not None
                else float(base["insitu_min_slope"])
            ),
            "has_custom_terrain": any(
                x is not None for x in (self.slope_min, self.slope_opt, self.slope_max, self.tpi_preference)
            ),
        }

    def resolved_habitat_summary(self) -> str:
        """Human/LLM-readable summary of required habitat & elevation."""
        base = ARCHETYPE_PRESETS.get(self.archetype, ARCHETYPE_PRESETS["general_wild"])
        desc = self.habitat_description.strip() or base["habitat_summary"]
        if self.elev_min is not None and self.elev_max is not None:
            elev_str = f"Required elevation band: {int(round(self.elev_min))}–{int(round(self.elev_max))} m."
        elif self.elev_min is not None:
            elev_str = f"Required elevation: >= {int(round(self.elev_min))} m."
        elif self.elev_max is not None:
            elev_str = f"Required elevation: <= {int(round(self.elev_max))} m."
        else:
            elev_str = "Elevation: follow specimen verbatim elevation if stated on label."
        return f"{desc} ({elev_str})"

    def resolved_positive_cues(self) -> str:
        """Effective visual cues for 1024x1024 Satellite + Contour verification."""
        base = ARCHETYPE_PRESETS.get(self.archetype, ARCHETYPE_PRESETS["general_wild"])
        if self.positive_visual_cues and self.positive_visual_cues.strip():
            return self.positive_visual_cues.strip()
        return base["positive_visual_cues"]

    def resolved_negative_exclusions(self) -> str:
        if self.negative_exclusions and self.negative_exclusions.strip():
            return self.negative_exclusions.strip()
        return DEFAULT_NEGATIVE_EXCLUSIONS

    def resolved_range_text(self) -> str:
        if self.natural_range_text and self.natural_range_text.strip():
            return self.natural_range_text.strip()
        return "Consistent with known wild biogeographic distribution (reject obvious overseas/botanical garden introductions)."

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.natural_bbox is not None:
            d["natural_bbox"] = [float(x) for x in self.natural_bbox]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HabitatPrior":
        if not data:
            return cls()
        d = dict(data)
        bb = d.get("natural_bbox")
        if bb is not None and isinstance(bb, (list, tuple)) and len(bb) == 4:
            d["natural_bbox"] = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        else:
            d["natural_bbox"] = None

        for num_field in ("elev_min", "elev_max", "slope_min", "slope_opt", "slope_max", "insitu_min_slope"):
            val = d.get(num_field)
            if val in ("", None):
                d[num_field] = None
            else:
                d[num_field] = float(val)

        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


def save_prior_file(prior: HabitatPrior, path: str) -> str:
    """Save a HabitatPrior card to a clean human-editable YAML or JSON file."""
    payload = prior.to_dict()
    if path.lower().endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    else:
        header = (
            "# HabGeo Species Habitat Prior Card (Editable!)\n"
            "# Tip: You can use a quick preset (`archetype` + `elev_min`/`elev_max`), OR freely customize\n"
            "# any field below (`habitat_description`, `positive_visual_cues`, `slope_min/opt/max`, `tpi_preference`,\n"
            "# `natural_range_text`, `natural_bbox`) based on your own field botanical expertise!\n\n"
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(header)
            yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    return path


def load_prior_file(path: str) -> HabitatPrior:
    """Load a HabitatPrior card from YAML or JSON."""
    with open(path, "r", encoding="utf-8") as f:
        if path.lower().endswith(".json"):
            data = json.load(f)
        else:
            data = yaml.safe_load(f) or {}
    return HabitatPrior.from_dict(data)


def draft_prior_with_llm(species_name: str, llm_client: Any, user_field_notes: str = "") -> HabitatPrior:
    """
    Helper to draft an editable HabitatPrior card from authoritative Flora knowledge
    AND optional researcher's own field notes (`user_field_notes`).
    If `user_field_notes` conflicts with standard Flora, the prompt explicitly prioritizes the user's field observation!
    """
    notes_clause = ""
    if user_field_notes.strip():
        notes_clause = (
            f"\nIMPORTANT USER FIELD KNOWLEDGE (MUST TAKE STRICT PRIORITY OVER PUBLISHED FLORA WHERE DIFFERENT):\n"
            f"\"{user_field_notes.strip()}\"\n"
        )

    prompt = (
        "Output ONLY a single valid JSON object (no markdown fences).\n"
        f"Draft a structured HabGeo habitat prior card for the plant species: {species_name}.\n"
        f"{notes_clause}\n"
        "Choose `archetype` from: [\"cliff\", \"scree\", \"ravine\", \"wash\", \"montane_general\", \"general_wild\"].\n"
        "Choose `tpi_preference` from: [\"any\", \"ridge_convex\", \"valley_concave\", \"flat_wash\", \"cliff_or_gorge\"].\n"
        "Provide realistic `elev_min`, `elev_max` (meters), `natural_range_text`, optional `natural_bbox` "
        "([min_lon, min_lat, max_lon, max_lat] covering native range with ~1 deg buffer), `habitat_description`, "
        "and specific `positive_visual_cues` describing what should be seen on 1024x1024 satellite imagery and 10m contour maps.\n"
        "JSON schema:\n"
        "{\n"
        "  \"species\": \"...\",\n"
        "  \"common_name\": \"...\",\n"
        "  \"mode\": \"custom\",\n"
        "  \"archetype\": \"montane_general\",\n"
        "  \"elev_min\": 500,\n"
        "  \"elev_max\": 2500,\n"
        "  \"natural_range_text\": \"...\",\n"
        "  \"natural_bbox\": [100.0, 20.0, 120.0, 35.0],\n"
        "  \"tpi_preference\": \"any\",\n"
        "  \"habitat_description\": \"...\",\n"
        "  \"positive_visual_cues\": \"...\",\n"
        "  \"negative_exclusions\": \"...\",\n"
        "  \"source_note\": \"AI draft (editable by researcher)\"\n"
        "}"
    )
    res = llm_client.chat_json(prompt, image_paths=None, max_tokens=600)
    if not res:
        return HabitatPrior(species=species_name, mode="preset", archetype="montane_general")
    res["species"] = res.get("species") or species_name
    res["mode"] = "custom" if user_field_notes.strip() else "preset"
    return HabitatPrior.from_dict(res)
