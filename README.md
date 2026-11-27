<div align="center">

# HabGeo

**Habitat-Grounded Multimodal Georeferencing and Microhabitat Decontamination for Species Occurrence Data**

[![CI](https://github.com/Jhe1004/HabGeo/actions/workflows/ci.yml/badge.svg)](https://github.com/Jhe1004/HabGeo/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](./LICENSE)
[![MaxEnt Ready](https://img.shields.io/badge/Output-MaxEnt%20Ready%20CSV-0284c7)](#standard-three-artifact-output)

**English** | **[简体中文 (README_zh.md)](./README_zh.md)**

</div>

---

## Overview

**HabGeo** (`habgeo`) is an easy-to-use, modular Python toolkit and local visual workbench designed to transform noisy, heterogeneous biodiversity occurrence records (such as raw **GBIF** exports and un-georeferenced herbarium sheets) into clean, microhabitat-verified coordinates directly ready for **MaxEnt** and high-resolution **Species Distribution Modeling (SDM)**.

More than half of digitized natural history specimens lack geographic coordinates, while georeferenced records frequently suffer from **cultivated botanical garden plantings**, **geoprivacy grid generalizations**, **administrative town-hall centroids**, or **roadside/valley-bottom GPS offsets** that severely distort fine-scale ecological niche models. Meanwhile, pure-text Large Language Models (LLMs) guessing coordinates from text alone cannot see actual terrain or land cover, often placing alpine or cliff endemics onto towns, farmland, or gentle forested valleys.

**HabGeo** solves this with a focused, zero-GIS-setup pipeline: it couples **county-clamped gazetteer anchoring**, **native 30 m Copernicus DEM micro-topographic scoring**, and a **posterior-guided Vision-Language Model (VLM) verification loop** over pixel-co-registered **Dual 1024×1024 Optical Satellite + Vector Contour maps**.

---

## Key Features

- **Zero Local GIS Preparation**: Automatically streams and locally caches global **30 m Copernicus GLO-30 DEM**, **Esri World Imagery**, **OpenTopoMap**, and administrative polygons (`Nominatim` / `ArcGIS`). Users never need to download multi-gigabyte rasters or shapefiles.
- **Bring Your Own VLM API *or* Existing AI Agent Subscription (Zero Extra Cost)**: Run high-concurrency batch jobs with **OpenRouter**, **Gemini**, **DashScope**, **OpenAI**, or **local vLLM/Ollama**, **OR** install the built-in **Agent Skill (`habgeo agent install-skill`)** so your existing subscribed AI agent (Claude Code, OpenAI Codex CLI, Gemini CLI / Antigravity, Cursor) drives the entire visual verification loop locally **without any developer API key**.
- **Dual-Track Species Habitat Priors (Quick Presets + Full Researcher Autonomy)**:
  1. **General Wild Mode (Zero-Config)**: Batch-clean multi-species datasets with zero species-specific inputs—automatically extracts label elevations and rejects urban buildings, farmland, roads, quarries, and open water.
  2. **Quick Preset Card**: Select one of **6 validated landform archetypes** (`cliff`, `scree`, `ravine`, `wash`, `montane_general`, `general_wild`) plus `[elev_min, elev_max]`, with optional 1-click AI Flora drafting.
  3. **Custom Expert Prior Mode (Full Override)**: Field botanists and taxonomists often understand a species' true microhabitat better than generalized *Flora* descriptions. Researchers can freely define or override **elevation bounds**, **continuous 30 m slope preference curves (`[slope_min, slope_opt, slope_max]`)**, **topographic position (`TPI`)**, **in-situ GPS minimum slope**, and **natural-language satellite/contour visual criteria** (in English or Chinese).
- **Zero-Displacement Preservation for Accurate Field GPS**: High-precision raw GPS records (`uncertainty <= 250 m`) that pass Round 1 visual habitat verification and 30 m DEM elevation/slope checks are preserved at **exact `0 m` displacement**.
- **Crystal-Clear Dual Entry Points**: Use either the **bilingual single-page Web Workbench (`habgeo ui`)** for interactive runs or the **high-concurrency CLI (`habgeo run`)** for server batch processing.

---

## Four-Module Sequential Architecture

HabGeo strictly separates responsibilities into **four clean, sequential modules** with zero bloated side dependencies:

```mermaid
flowchart LR
    IN["Raw CSV / XLSX\nor GBIF Species Name"] --> M1["1. Triage & Dedup\n(habgeo.triage)"]
    PRIOR["Habitat Prior Card\nGeneral / Preset / Custom"] --> M2
    PRIOR --> M3
    M1 -->|"Wild candidate\nsignatures"| M2["2. Anchor & 30m DEM\n(habgeo.terrain_renderer)"]
    M2 -->|"Dual 1024x1024\nSat + Contour Maps"| M3["3. Visual Verifier\n(habgeo.verifier)"]
    M3 -->|"<= 3 Rounds\nRe-anchor if failed"| M2
    M3 -->|"Verified wild points\n+ Rejected noise"| M4["4. Confidence & Export\n(habgeo.exporter)"]
    M4 --> OUT1["*_maxent_ready.csv"]
    M4 --> OUT2["*_audit_full.csv"]
    M4 --> OUT3["*_visual_report.html"]
```

| Module | Source File | Core Responsibility |
| :--- | :--- | :--- |
| **1. Triage & Deduplication** | `habgeo/triage.py` | Auto-maps Darwin Core or custom column headers; deterministically removes cultivated specimens (`LIVING_SPECIMEN`, botanical gardens) and geoprivacy-obscured records; deduplicates identical locality/GPS signatures (`sig_hash`) with `.jsonl` checkpoint resume. |
| **2. Anchoring & 30 m Terrain Renderer** | `habgeo/terrain_renderer.py` | Forward spherical geodetic projection for directional offsets (e.g., `"12 km NNW of..."`); parent-county polygon clamping to prevent homonym drift; `BoundedSemaphore` high-concurrency streaming of bilinear **30 m Copernicus DEM**; continuous micro-topographic candidate sampling (`A–D`); pixel-aligned **Dual 1024×1024 Satellite + Adaptive Contour** rendering with unobstructed hollow circles. |
| **3. Multimodal Visual Verifier** | `habgeo/verifier.py` | Zero-displacement check for accurate raw GPS; multi-scale zooming (`Macro > 65 km` → `Meso > 7.5 km` → `Micro 800×800 m`) up to 3 posterior-guided rounds; enforces explicit `REJECTED` gating when all candidates fail ecological criteria. |
| **4. Confidence & Exporter** | `habgeo/exporter.py` | Computes orthogonal confidence score $\text{Conf} = \sqrt{S_{\text{loc}} \cdot S_{\text{vis}}} \in [0, 1]$ and exports the three standard output files plus the locked `*_used_prior.yaml` card. |

---

## Installation

Requires **Python 3.9+** (`macOS`, `Linux`, or `Windows`).

```bash
git clone https://github.com/Jhe1004/HabGeo.git
cd HabGeo
pip install -e .
```

Verify installation:

```bash
habgeo --help
habgeo prior --list
```

---

## Quick Start

### Option A: Local Visual Web Workbench (No Coding Required)

Launch the built-in bilingual (**English / 简体中文**) web interface:

```bash
habgeo ui
```

Your browser will automatically open `http://127.0.0.1:8765`:
1. **Step 1 — VLM API Setup**: Select your provider (`OpenRouter`, `Gemini`, `DashScope`, `OpenAI`, or `Local vLLM`) and paste your API key.
2. **Step 2 — Input Data**: Upload a `.csv` / `.tsv` / `.xlsx` table, **or** type a scientific name (e.g., `Saussurea medusa`) to fetch raw occurrences directly from **GBIF**.
3. **Step 3 — Species Habitat Knowledge**: Switch freely among **① General Wild Mode**, **② Quick Preset Card**, or **③ Expert Autonomous Custom Mode** (export/import `.yaml` cards anytime).
4. **Step 4 — Run & Inspect**: Watch live progress and Dual 1024×1024 verification previews, then download your MaxEnt-ready CSV, full audit CSV, and interactive HTML map in one click.

---

### Option B: Command-Line Interface (`habgeo`)

Set your API key once via environment variable (or pass `--api-key` directly):

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

#### 1. Try the Included Sample Dataset (30-Second Smoke Test)
```bash
habgeo run \
  -i examples/sample_occurrences.csv \
  -o ./demo_output \
  --prior examples/custom_expert_prior_en.yaml \
  --provider openrouter \
  --model "qwen/qwen3-vl-235b-a22b-instruct" \
  -w 4
```

#### 2. Download Raw Occurrences Directly from GBIF (Optional)
```bash
habgeo fetch-gbif "Saussurea medusa" -n 500 -o saussurea_gbif_raw.csv
```

#### 3. Mode 1 — Multi-Species General Wild Decontamination (Zero Prior Needed)
```bash
habgeo run -i mixed_herbarium_sheet.csv -o ./out_general -w 12
```

#### 4. Mode 2 — Quick Preset Card (1 Landform Archetype + Elevation Band)
```bash
habgeo run -i saussurea_gbif_raw.csv -o ./out_saussurea \
  --species "Saussurea medusa" \
  --archetype scree \
  --elev-min 3500 --elev-max 5600 \
  -w 12
```

#### 5. Mode 3 — Researcher Autonomous Custom Prior (YAML Card or Direct CLI Overrides)

Researchers can create a blank customizable card (`habgeo prior --create`), draft an initial card from *Flora* + personal field notes (`habgeo prior --draft`), or pass custom field rules directly on the CLI:

```bash
# Draft an editable YAML card prioritizing your own field observations over published Flora:
habgeo prior --draft "Clematis acerifolia" \
  --field-notes "In my field surveys it never grows under closed forest canopy; strictly vertical pale limestone cliffs 150-1350 m" \
  -o my_clematis_prior.yaml

# Run with your customized YAML card:
habgeo run -i clematis_raw.csv -o ./out_clematis --prior my_clematis_prior.yaml -w 12

# Or override 30m terrain & visual verification rules directly via CLI flags:
habgeo run -i my_species.csv -o ./out_custom \
  --species "Target specialist species" \
  --archetype ravine \
  --elev-min 800 --elev-max 1600 \
  --slope-range 18,32,55 \
  --tpi valley_concave \
  --insitu-min-slope 12 \
  --positive-cues "Must sit along moist red-sandstone stream gorges at evergreen broad-leaved forest margins; never on dry pine ridges" \
  --negative-cues "Urban buildings, tea terraces, commercial Cunninghamia plantations, wind-farm access roads"
```

---

### Option C: Zero-API-Key AI Agent Skill Mode (Use Your Existing AI Subscription)

Already subscribe to **Claude Code**, **OpenAI Codex CLI**, **Gemini CLI / Antigravity**, or **Cursor** and don't want to buy a separate pay-as-you-go API key? Install the built-in **HabGeo Agent Skill** in one command:

```bash
habgeo agent install-skill
```

*(Or copy `skills/habgeo/SKILL.md` into `.claude/skills/habgeo/SKILL.md` or `.agents/skills/habgeo/SKILL.md`.)*

Then simply ask your AI agent in natural language:
> *"Use the habgeo skill to georeference `examples/sample_occurrences.csv` for Clematis acerifolia (cliff preset, 250–1300 m) into `./agent_out`."*

Behind the scenes, your AI agent executes HabGeo's deterministic local GIS/DEM engine (`habgeo agent init` → `habgeo agent decide` → `habgeo agent export`), visually inspects each co-registered `1024×1024` satellite + contour map pair using its own multimodal vision, and outputs the exact same verified `*_maxent_ready.csv` and `*_audit_full.csv` tables—at **zero extra API cost**.

---

## Python API Usage

```python
from habgeo import LLMConfig, HabitatPrior, HabGeoPipeline, PipelineRunOptions

llm_cfg = LLMConfig.from_env_or_args(
    provider="openrouter",
    model="google/gemini-2.5-pro",  # or "qwen/qwen3-vl-235b-a22b-instruct"
)

# Either use a quick preset OR customize any ecological / 30m topographic rule:
prior = HabitatPrior(
    species="Clematis acerifolia",
    mode="custom",
    archetype="cliff",
    elev_min=150,
    elev_max=1350,
    slope_min=24.0,
    slope_opt=45.0,
    slope_max=85.0,
    tpi_preference="cliff_or_gorge",
    insitu_min_slope=22.0,
    positive_visual_cues=(
        "Exposed pale-grey limestone cliff faces or steep canyon rock walls inside/touching the hollow circle; "
        "tightly converged 10m contour lines."
    ),
)

pipeline = HabGeoPipeline(llm_config=llm_cfg, prior=prior)
summary = pipeline.run(
    PipelineRunOptions(
        input_path="examples/sample_occurrences.csv",
        output_dir="./output_clematis",
        prefix="clematis",
        workers=8,
        min_confidence=0.65,
    )
)
print("Clean MaxEnt points:", summary["maxent_ready_points"], "->", summary["maxent_ready_csv"])
```

---

## Species Habitat Prior Reference (`YAML` / `HabitatPrior`)

Every custom parameter supplied by the researcher takes **strict precedence** over built-in archetype defaults:

| Field | Type | Built-in Options / Format | Description |
| :--- | :--- | :--- | :--- |
| `species` | `str` | `"Saussurea medusa"` | Target scientific name |
| `mode` | `str` | `"general"` \| `"preset"` \| `"custom"` | Prior operating mode |
| `archetype` | `str` | `"general_wild"`, `"cliff"`, `"scree"`, `"ravine"`, `"wash"`, `"montane_general"` | Base landform archetype |
| `elev_min`, `elev_max` | `float \| null` | Meters above sea level (e.g., `3500`, `5600`) | Allowed wild elevation band (`null` falls back to specimen label elevation) |
| `slope_min`, `slope_opt`, `slope_max` | `float \| null` | Degrees on native 30 m DEM (e.g., `24.0, 45.0, 85.0`) | Custom continuous 30 m slope suitability curve for candidate sampling |
| `tpi_preference` | `str \| null` | `"any"`, `"cliff_or_gorge"`, `"ridge_convex"`, `"valley_concave"`, `"flat_wash"` | Topographic Position Index (ridge vs. valley/ravine) preference |
| `insitu_min_slope` | `float \| null` | Degrees (e.g., `20.0` for cliff endemics) | Minimum 30 m slope required to retain a high-precision raw GPS at zero displacement |
| `habitat_description` | `str` | Free text (English or Chinese) | Researcher's overall microhabitat definition overriding published *Flora* |
| `positive_visual_cues` | `str` | Free text (English or Chinese) | Exact visual texture & contour patterns required inside the 800 m hollow circle |
| `negative_exclusions` | `str` | Free text (English or Chinese) | Anthropogenic or incompatible land-cover types to strictly reject |
| `natural_range_text` | `str` | Free text | Native biogeographic distribution rule (blocks overseas/cultivated introductions) |
| `natural_bbox` | `[float × 4] \| null` | `[min_lon, min_lat, max_lon, max_lat]` | Optional geographic bounding envelope of native range |

---

## Supported VLM Providers & Input Formats

### Supported Multimodal API Providers
| `--provider` | Environment Variable | Example `--model` | Notes |
| :--- | :--- | :--- | :--- |
| `openrouter` *(default)* | `OPENROUTER_API_KEY` | `google/gemini-2.5-pro`, `qwen/qwen3-vl-235b-a22b-instruct`, `openai/gpt-4o` | Unified access to closed & open-weights VLMs |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-pro`, `gemini-2.5-flash` | Google official Gemini REST API |
| `dashscope` | `DASHSCOPE_API_KEY` | `qwen-vl-max`, `qwen2.5-vl-72b-instruct` | Alibaba Cloud Bailian OpenAI-compatible API |
| `openai` | `OPENAI_API_KEY` | `gpt-4o`, `gpt-4.1` | OpenAI official API |
| `openai_compatible` | `HABGEO_API_KEY` *(optional)* | Local model name + `--base-url http://localhost:8000/v1` | Self-hosted `vLLM`, `Ollama`, `LM Studio`, etc. |

### Automatic Input Table Column Recognition
HabGeo directly reads **GBIF Darwin Core** exports (tab-delimited `.csv`/`.tsv`) as well as custom `.csv`/`.xlsx`/`.json` tables without renaming columns:
- **Species**: `species`, `scientificName`, `taxon`, `物种`, `学名`
- **Coordinates & Uncertainty** *(optional)*: `decimalLatitude` / `lat` / `纬度`, `decimalLongitude` / `lon` / `经度`, `coordinateUncertaintyInMeters` / `uncertainty_m`
- **Locality & Habitat Clues**: `country`, `stateProvince`, `county`, `municipality`, `locality`, `verbatimLocality`, `verbatimElevation`, `habitat`, `occurrenceRemarks`
- **Decontamination Metadata** *(optional)*: `establishmentMeans`, `institutionCode`, `basisOfRecord`, `informationWithheld`, `dataGeneralizations`

---

## Standard Three-Artifact Output

Every run writes a clean, self-contained set of outputs into `--output-dir`:

1. **`{prefix}_maxent_ready.csv`** — Pure 3-column table (`species,longitude,latitude`), spatially deduplicated and directly compatible with **MaxEnt**, `biomod2`, `ENMeval`, and `Wallace`.
2. **`{prefix}_audit_full.csv`** — Complete record-by-record audit log reporting `final_status`, `confidence_score` ($\text{Conf} \in [0, 1]$), `kept_raw_insitu`, `displacement_km`, `elev_30m`, `slope_30m_deg`, `rounds_used`, and the VLM's visual observation note.
3. **`{prefix}_visual_report.html`** — Standalone interactive Leaflet satellite web map allowing researchers and reviewers to click any point and inspect its co-registered **Dual 1024×1024 Satellite + Vector Contour** verification images.
4. **`{prefix}_used_prior.yaml`** — Exact snapshot of the `HabitatPrior` card used for the run, ensuring 100% scientific reproducibility.

---

## License

Released under the [MIT License](./LICENSE).
