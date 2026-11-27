---
name: habgeo
description: Zero-API-key habitat-grounded georeferencing and decontamination of plant specimen records using HabGeo. Activate whenever the user wants to georeference herbarium sheets, clean GBIF plant occurrences, verify specimen GPS coordinates on satellite and contour maps, or run HabGeo using their own subscribed AI agent without a separate model API key.
---

# HabGeo Agent Skill (Zero-API-Key Vision-Guided Georeferencing)

This skill lets your AI agent execute the complete **HabGeo** specimen georeferencing and decontamination workflow **using your existing AI agent's built-in multimodal vision**, requiring **zero external developer API keys or extra token charges**.

All GIS and topographic calculations—excluding cultivated botanical garden sheets and geoprivacy-coarsened records, resolving county-bounded place names, streaming 30-m Copernicus GLO-30 elevation tiles, computing slope and topographic position index (TPI), rendering co-registered `1,024 × 1,024` optical satellite and contour maps, preserving verified wild GPS points (`≤ 250 m`) at zero displacement, and computing calibrated confidence scores—run locally via the `habgeo` CLI.

---

## Prerequisites Check

Verify `habgeo` is installed in the active Python environment:

```bash
habgeo --help
```

If `habgeo` is not yet installed, install it from the local repository or GitHub:

```bash
pip install -e .
# or: pip install git+https://github.com/Jhe1004/HabGeo.git
```

---

## Step-by-Step Workflow

### Step 1: Confirm Input Table and Species Habitat Criteria

1. Identify the input occurrence file (`.csv`, `.tsv`, `.xlsx`, or `.json`)—or download raw GBIF occurrences first if the researcher only gave a species name:
   ```bash
   habgeo fetch-gbif "Clematis acerifolia" -n 300 -o raw_gbif.csv
   ```
2. Determine the habitat criteria mode:
   - **General multi-species batch** (no species-specific criteria needed): omit `--archetype` / `--prior`; HabGeo reads verbatim elevation from each label and excludes urban, agricultural, and aquatic surfaces.
   - **Landform preset**: combine `--species "<Name>"`, `--elev-min <m>`, `--elev-max <m>`, and `--archetype` from:
     - `cliff` (steep bedrock cliffs, gorges, crevices)
     - `scree` (alpine frost-shattered scree slopes & ridges)
     - `ravine` (incised moist stream ravines & valley forests)
     - `wash` (arid desert gravel plains & ephemeral washes)
     - `montane_general` (montane/subalpine slopes, cirques, forests, meadows)
   - **Custom researcher criteria**: pass `--prior <card.yaml>` or CLI overrides (`--slope-range`, `--tpi`, `--habitat-desc`, `--positive-cues`, `--negative-cues`, `--bbox`). Researchers' first-hand field criteria always take priority over generalized flora descriptions.

---

### Step 2: Initialize the Local Agent Session (Zero API Key)

Run `habgeo agent init` to screen cultivated/geoprivacy records, deduplicate identical locality strings, and render the first batch of paired `1,024 × 1,024` maps:

```bash
habgeo agent init \
  -i <input_occurrences.csv> \
  -o <output_dir> \
  --species "Clematis acerifolia" \
  --archetype cliff \
  --elev-min 250 \
  --elev-max 1300 \
  --batch-size 5
```

*(Or pass `--prior <prior.yaml>` instead of CLI flags.)*

The command prints a JSON payload containing:
- `triage_breakdown`: counts of automatically excluded cultivated/geoprivacy rows and unique wild signatures.
- `remaining_tasks`: number of unique signatures awaiting visual inspection.
- `next_tasks`: list of prepared tasks, each containing `sig_hash`, `stage`, `specimen_clues`, `habitat_requirement`, `positive_visual_cues`, `negative_exclusions`, and `images_to_inspect` (exact local file paths to the two `1,024 × 1,024` images).

---

### Step 3: Visually Inspect Paired Maps & Submit Decisions

Loop until `remaining_tasks == 0`:

1. **Always inspect BOTH images** listed in `images_to_inspect` for each task using your native image-reading tool (`read_file` / `view_image`):
   - **Image 1**: `1,024 × 1,024` high-resolution optical satellite photograph.
   - **Image 2**: Pixel-aligned `1,024 × 1,024` contour + hillshade (or topographic) map of the exact same ground footprint.

2. **Apply strict botanical & topographic criteria** based on `stage`:
   - **When `stage` is `"macro_l3"` or `"meso_l2"`** (regional zoom over a large county or mountain range, numbered boxes `1`, `2`, `3`, `4`):
     - Pick `"1"`, `"2"`, `"3"`, or `"4"` (plus optional `"backup_box"`) corresponding to the sub-box with genuine wild relief, target elevation contours, and natural cover matching the specimen locality clues.
     - Pick `"0"` only if all four sub-boxes lie entirely in urban basins, intensive farmland, or open water.
   - **When `stage` is `"micro"`** (`800 m × 800 m` close-up with thin hollow circles `A`, `B`, `C`, `D`):
     - Check what lies **inside and immediately touching** each hollow circle on both the satellite image and the contour map, alongside the 30-m elevation and slope listed in `candidates`.
     - **Negative exclusions (strictly reject)**: buildings, rooftops, paved highways/roads, terraced farmland/cropland, commercial plantations, quarries/mines, reservoirs, or open water.
     - **Positive criteria**: select the single best circle (`"A"`, `"B"`, `"C"`, or `"D"`) sitting on genuine wild landform matching `positive_visual_cues` (e.g., exposed bedrock with tightly packed contours for `cliff`; barren high-alpine talus above treeline for `scree`; incised V-shaped wooded stream valley for `ravine`; shallow braided desert runoff channel for `wash`).
     - **Reject window (`"NONE"`)**: if all four circles `A–D` fall on human infrastructure, farmland, water, or incompatible terrain, output `"NONE"`. HabGeo will automatically advance to the next candidate window or next round (up to 3 rounds).
     - **Unresolvable (`"GIVE_UP"`)**: if the label is clearly cultivated/introduced or too vague to locate reliably, output `"GIVE_UP"` rather than guessing false precision.
   - **When `stage` is `"await_hypothesis"`** (rare historical/local place name not found in open gazetteers, or an earlier round failed):
     - Use your geographical knowledge of the specimen label to supply `pick: "PROPOSE"` with either `"norm_loc": ["Country", "Province", "County", "Modern_Locality"]` or `"center_lat": ..., "center_lon": ..., "window_km": 3.0`; or pass `pick: "AUTO_EXPAND"` to sample remaining wild terrain within the parent county; or `pick: "GIVE_UP"`.

3. **Submit your batch of decisions** via `habgeo agent decide`:

```bash
habgeo agent decide -o <output_dir> --decisions-json '[
  {"sig_hash": "a1b2c3d4e5f6", "pick": "B", "note": "Steep exposed limestone cliff face at 640 m with tightly packed contours, away from valley road"},
  {"sig_hash": "f6e5d4c3b2a1", "pick": "2", "backup_box": "4", "note": "Box 2 covers steep gorge ridges at 500-900 m"}
]'
```

*(For a single task, you can also run: `habgeo agent decide -o <output_dir> --task <sig_hash> --pick A --note "..."`)*

`habgeo agent decide` immediately returns the updated JSON with the next prepared map pairs (`next_tasks`). Repeat inspection and `decide` until `remaining_tasks == 0`.

---

### Step 4: Deliver Verified Coordinates & Summary

Once `remaining_tasks == 0`, HabGeo automatically computes calibrated confidence scores $\mathrm{Conf} = \sqrt{S_{\mathrm{loc}} \cdot S_{\mathrm{vis}}} \in [0, 1]$ and writes the output files into `<output_dir>` (you can also re-export anytime with `habgeo agent export -o <output_dir> --min-confidence 0.6`):

1. `<prefix>_maxent_ready.csv`: Clean `species,longitude,latitude` verified wild coordinates ready for species distribution or niche modelling.
2. `<prefix>_audit_full.csv`: Full provenance table with accept/reject flags, zero-displacement field GPS flags, 30-m elevation & slope, confidence scores, and your visual observations.
3. `<prefix>_used_prior.yaml`: Exact habitat criteria record for reproducibility.

Report the screening and verification counts clearly to the researcher along with paths to the exported coordinate tables.
