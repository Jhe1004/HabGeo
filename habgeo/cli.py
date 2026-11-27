# -*- coding: utf-8 -*-
"""
Command-Line Interface for HabGeo (`habgeo.cli`).

Provides FIVE clear subcommands:
  1. `habgeo run`        : End-to-end specimen screening & vision-guided georeferencing via VLM API or local server.
  2. `habgeo agent`      : Zero-API-key mode & built-in Skill installer for researchers using an existing AI agent
                           subscription (Claude Code, Codex, Gemini CLI / Antigravity, Cursor, etc.).
  3. `habgeo prior`      : List built-in landform presets, create an editable YAML template, or draft a species card.
  4. `habgeo fetch-gbif` : Download raw occurrence records directly from GBIF by scientific name.
  5. `habgeo ui`         : Launch the local single-page visual web workbench in browser.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from typing import Any, Dict, List, Optional, Tuple

from .priors import (
    ARCHETYPE_PRESETS,
    HabitatPrior,
    list_archetypes,
    load_prior_file,
    save_prior_file,
    draft_prior_with_llm,
)
from .llm_client import LLMConfig, MultimodalLLMClient
from .triage import fetch_gbif_occurrences
from .pipeline import HabGeoPipeline, PipelineRunOptions
from .agent_session import AgentGeorefSession, install_agent_skill


def _parse_bbox(s: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not s:
        return None
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must have 4 comma-separated numbers: min_lon,min_lat,max_lon,max_lat")
    return (parts[0], parts[1], parts[2], parts[3])


def _parse_slope_range(s: Optional[str]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not s:
        return None, None, None
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) == 2:
        return parts[0], 0.5 * (parts[0] + parts[1]), parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise ValueError("--slope-range must be 'min,max' or 'min,opt,max' in degrees (e.g. '20,38,70').")


def _add_prior_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prior", default="", help="Path to a saved YAML/JSON HabitatPrior card (can still be overridden by flags below)")
    parser.add_argument("--species", default="", help="Target species scientific name")
    parser.add_argument("--archetype", default="general_wild", choices=list(ARCHETYPE_PRESETS.keys()), help="Quick landform archetype preset")
    parser.add_argument("--elev-min", type=float, default=None, help="Minimum wild elevation in meters")
    parser.add_argument("--elev-max", type=float, default=None, help="Maximum wild elevation in meters")
    parser.add_argument("--habitat-desc", default="", help="[Custom] Your own habitat description overriding published Flora")
    parser.add_argument("--positive-cues", default="", help="[Custom] Positive visual cues required on 1024x1024 satellite + contour maps")
    parser.add_argument("--negative-cues", default="", help="[Custom] Specific land-cover/disturbance types to reject")
    parser.add_argument("--slope-range", default="", help="[Custom] 30m DEM slope preference 'min,opt,max' or 'min,max' in degrees (e.g. '22,40,75')")
    parser.add_argument("--tpi", default="", choices=["", "any", "ridge_convex", "valley_concave", "flat_wash", "cliff_or_gorge"], help="[Custom] Topographic position preference")
    parser.add_argument("--insitu-min-slope", type=float, default=None, help="[Custom] Min 30m slope (deg) to keep raw high-precision GPS in-situ")
    parser.add_argument("--range-text", default="", help="[Custom] Native geographic distribution text rule")
    parser.add_argument("--bbox", default="", help="[Custom] Native bounding box 'min_lon,min_lat,max_lon,max_lat'")


def _build_prior_from_args(args: argparse.Namespace) -> HabitatPrior:
    if args.prior:
        prior = load_prior_file(args.prior)
    else:
        has_any_custom = any([
            args.habitat_desc,
            args.positive_cues,
            args.negative_cues,
            args.slope_range,
            args.tpi,
            args.insitu_min_slope is not None,
            args.range_text,
            args.bbox,
        ])
        has_preset = (args.archetype != "general_wild") or (args.elev_min is not None) or (args.elev_max is not None)
        mode = "custom" if has_any_custom else ("preset" if has_preset else "general")
        prior = HabitatPrior(
            species=args.species or "Unknown species",
            mode=mode,
            archetype=args.archetype,
        )

    if args.species:
        prior.species = args.species
    if args.archetype and (not args.prior or args.archetype != "general_wild"):
        prior.archetype = args.archetype
    if args.elev_min is not None:
        prior.elev_min = args.elev_min
    if args.elev_max is not None:
        prior.elev_max = args.elev_max
    if args.bbox:
        prior.natural_bbox = _parse_bbox(args.bbox)
        prior.mode = "custom"
    if args.range_text:
        prior.natural_range_text = args.range_text
        prior.mode = "custom"
    if args.slope_range:
        s_min, s_opt, s_max = _parse_slope_range(args.slope_range)
        prior.slope_min, prior.slope_opt, prior.slope_max = s_min, s_opt, s_max
        prior.mode = "custom"
    if args.tpi:
        prior.tpi_preference = args.tpi
        prior.mode = "custom"
    if args.insitu_min_slope is not None:
        prior.insitu_min_slope = args.insitu_min_slope
        prior.mode = "custom"
    if args.habitat_desc:
        prior.habitat_description = args.habitat_desc
        prior.mode = "custom"
    if args.positive_cues:
        prior.positive_visual_cues = args.positive_cues
        prior.mode = "custom"
    if args.negative_cues:
        prior.negative_exclusions = args.negative_cues
        prior.mode = "custom"
    return prior


def _cmd_run(args: argparse.Namespace) -> int:
    llm_cfg = LLMConfig.from_env_or_args(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    if not llm_cfg.api_key and llm_cfg.provider != "openai_compatible":
        print(
            "[ERROR] Missing API Key! Pass `--api-key YOUR_KEY`, set `OPENROUTER_API_KEY` / `HABGEO_API_KEY`, "
            "or use `habgeo agent` to run without an API key via your AI agent subscription.",
            file=sys.stderr,
        )
        return 2

    prior = _build_prior_from_args(args)
    prefix = args.prefix or os.path.splitext(os.path.basename(args.input))[0]
    opts = PipelineRunOptions(
        input_path=args.input,
        output_dir=args.output_dir,
        prefix=prefix,
        workers=args.workers,
        max_rounds=args.max_rounds,
        min_confidence=args.min_confidence,
        resume=not args.no_resume,
    )

    print(f"=== HabGeo | Provider={llm_cfg.provider} | Model={llm_cfg.model} ===")
    print(f"    Prior Mode : {prior.mode} (Archetype={prior.archetype}, Elev={prior.elev_min}..{prior.elev_max} m)")
    print(f"    Input File : {opts.input_path}")
    print(f"    Output Dir : {opts.output_dir}\n")

    def _on_progress(ev):
        msg = ev.get("message", "")
        if msg:
            print(f"  {msg}", flush=True)

    pipe = HabGeoPipeline(llm_config=llm_cfg, prior=prior)
    summary = pipe.run(opts, progress_callback=_on_progress)

    print("\n=== HabGeo Completed Successfully ===")
    print(f"  1. MaxEnt-Ready CSV : {summary['maxent_ready_csv']}  ({summary['maxent_ready_points']} clean points)")
    print(f"  2. Full Audit CSV   : {summary['audit_full_csv']}  ({summary['total_input_records']} total rows)")
    print(f"  3. Visual HTML Map  : {summary['visual_report_html']}")
    print(f"  4. Saved Prior Card : {summary['used_prior_yaml']}")
    return 0


def _cmd_agent_install_skill(args: argparse.Namespace) -> int:
    paths = install_agent_skill(target=args.target, custom_dir=args.dir or None)
    print(json.dumps({"installed_skill_paths": paths}, ensure_ascii=False, indent=2))
    return 0


def _cmd_agent_init(args: argparse.Namespace) -> int:
    prior = _build_prior_from_args(args)
    sess = AgentGeorefSession(args.output_dir)
    payload = sess.init_session(
        input_path=args.input,
        prior=prior,
        prefix=args.prefix,
        max_rounds=args.max_rounds,
        min_confidence=args.min_confidence,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_agent_next(args: argparse.Namespace) -> int:
    sess = AgentGeorefSession(args.output_dir)
    payload = sess.next_batch(batch_size=args.batch_size)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_agent_decide(args: argparse.Namespace) -> int:
    decisions: List[Dict[str, Any]] = []
    if args.decisions_file:
        with open(args.decisions_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            decisions.extend(loaded if isinstance(loaded, list) else [loaded])
    if args.decisions_json:
        loaded = json.loads(args.decisions_json)
        decisions.extend(loaded if isinstance(loaded, list) else [loaded])
    if args.task:
        single: Dict[str, Any] = {
            "sig_hash": args.task,
            "pick": args.pick,
            "note": args.note,
            "backup_box": args.backup_box,
        }
        if args.center_lat is not None and args.center_lon is not None:
            single["center_lat"] = args.center_lat
            single["center_lon"] = args.center_lon
            single["window_km"] = args.window_km
        if args.norm_loc:
            single["norm_loc"] = [x.strip() for x in args.norm_loc.split("|")]
        decisions.append(single)

    if not decisions:
        print(
            "[ERROR] Provide `--decisions-json '[...]'`, `--decisions-file path.json`, or `--task <sig_hash> --pick <choice>`.",
            file=sys.stderr,
        )
        return 2

    sess = AgentGeorefSession(args.output_dir)
    payload = sess.apply_decisions(decisions=decisions, batch_size=args.batch_size)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_agent_export(args: argparse.Namespace) -> int:
    sess = AgentGeorefSession(args.output_dir)
    summary = sess.export_results(min_confidence=args.min_confidence)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_prior(args: argparse.Namespace) -> int:
    if args.list:
        print("Available Built-in Landform Archetypes (can be used directly OR customized):")
        for item in list_archetypes():
            print(f"  - {item['key']:<16} : {item['name_zh']} | {item['name_en']}")
            print(f"      Default slope: [{item['slope_min']}°, opt {item['slope_opt']}°, max {item['slope_max']}°], TPI={item['tpi_preference']}")
        return 0

    out_path = args.output or "species_prior.yaml"
    if args.draft:
        llm_cfg = LLMConfig.from_env_or_args(
            provider=args.provider, model=args.model, api_key=args.api_key, base_url=args.base_url
        )
        if not llm_cfg.api_key and llm_cfg.provider != "openai_compatible":
            print("[ERROR] `--draft` requires an API key (`--api-key` or `OPENROUTER_API_KEY`).", file=sys.stderr)
            return 2
        client = MultimodalLLMClient(llm_cfg)
        print(f"Drafting editable prior card for '{args.draft}'...")
        prior = draft_prior_with_llm(args.draft, client, user_field_notes=args.field_notes or "")
        save_prior_file(prior, out_path)
        print(f"Saved AI-drafted prior card to: {out_path}")
        print("You can freely open and edit any parameter in this YAML file before running `habgeo run --prior`!")
        return 0

    sp = args.species or "Your species name"
    arch = args.archetype or "montane_general"
    base = ARCHETYPE_PRESETS.get(arch, ARCHETYPE_PRESETS["montane_general"])
    template = HabitatPrior(
        species=sp,
        mode="custom",
        archetype=arch,
        elev_min=500.0,
        elev_max=2500.0,
        slope_min=base["slope_min"],
        slope_opt=base["slope_opt"],
        slope_max=base["slope_max"],
        tpi_preference=base["tpi_preference"],
        insitu_min_slope=base["insitu_min_slope"],
        habitat_description=base["habitat_summary"],
        positive_visual_cues=base["positive_visual_cues"],
        source_note="Custom researcher prior card",
    )
    save_prior_file(template, out_path)
    print(f"Created customizable habitat prior template at: {out_path}")
    return 0


def _cmd_fetch_gbif(args: argparse.Namespace) -> int:
    out_csv = args.output or f"{args.species.lower().replace(' ', '_')}_gbif_raw.csv"
    print(f"Querying GBIF Occurrence API for '{args.species}' (limit={args.limit})...")
    df = fetch_gbif_occurrences(args.species, limit=args.limit, output_csv=out_csv)
    print(f"Downloaded {len(df)} raw GBIF records -> {out_csv}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from .webui import launch_web_ui
    launch_web_ui(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="habgeo",
        description="HabGeo: Habitat-grounded multimodal georeferencing & decontamination for plant specimen records.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. `habgeo run`
    prun = sub.add_parser("run", help="Run HabGeo filtering & visual georeferencing via VLM API or local server")
    prun.add_argument("-i", "--input", required=True, help="Input occurrence CSV / TSV / XLSX / JSON file")
    prun.add_argument("-o", "--output-dir", default="./habgeo_output", help="Output directory (default: ./habgeo_output)")
    prun.add_argument("--prefix", default="", help="Filename prefix for the output files")
    prun.add_argument("--provider", default="openrouter", choices=["openrouter", "gemini", "dashscope", "openai", "openai_compatible"])
    prun.add_argument("--model", default="", help="Multimodal VLM model ID (e.g., google/gemini-2.5-pro, qwen/qwen3-vl-235b-a22b-instruct)")
    prun.add_argument("--api-key", default="", help="API key (or set OPENROUTER_API_KEY / HABGEO_API_KEY)")
    prun.add_argument("--base-url", default="", help="Custom OpenAI-compatible base URL (e.g., local vLLM/Ollama)")
    _add_prior_cli_args(prun)
    prun.add_argument("-w", "--workers", type=int, default=8, help="Parallel worker threads (default: 8)")
    prun.add_argument("--max-rounds", type=int, default=3, help="Max posterior visual verification rounds (default: 3)")
    prun.add_argument("--min-confidence", type=float, default=0.0, help="Min confidence [0-1] for *_maxent_ready.csv")
    prun.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start fresh")
    prun.set_defaults(func=_cmd_run)

    # 2. `habgeo agent` (Zero-API-Key AI Agent Skill Mode)
    pagent = sub.add_parser(
        "agent",
        help="Zero-API-key mode & Skill installer for subscribed AI agents (Claude Code, Codex, Gemini, Cursor)",
    )
    asub = pagent.add_subparsers(dest="agent_action", required=True)

    pa_inst = asub.add_parser("install-skill", help="Install the bundled habgeo SKILL.md into local AI agent skill directories")
    pa_inst.add_argument(
        "--target",
        default="all",
        choices=["all", "claude", "codex", "agents", "gemini", "antigravity"],
        help="Target agent platform (default: all detected)",
    )
    pa_inst.add_argument("--dir", default="", help="Optional custom directory path to write habgeo/SKILL.md")
    pa_inst.set_defaults(func=_cmd_agent_install_skill)

    pa_init = asub.add_parser("init", help="Initialize a zero-API-key session, screen records, and render initial paired maps")
    pa_init.add_argument("-i", "--input", required=True, help="Input occurrence CSV / TSV / XLSX / JSON file")
    pa_init.add_argument("-o", "--output-dir", default="./habgeo_agent_out", help="Session & output directory")
    pa_init.add_argument("--prefix", default="", help="Filename prefix for exported files")
    _add_prior_cli_args(pa_init)
    pa_init.add_argument("--max-rounds", type=int, default=3, help="Max verification rounds per unique signature (default: 3)")
    pa_init.add_argument("--min-confidence", type=float, default=0.0, help="Min confidence [0-1] for *_maxent_ready.csv")
    pa_init.add_argument("--batch-size", type=int, default=5, help="Number of pending tasks to prepare per step (default: 5)")
    pa_init.add_argument("--overwrite", action="store_true", help="Reset any existing session in --output-dir")
    pa_init.set_defaults(func=_cmd_agent_init)

    pa_next = asub.add_parser("next", help="Fetch the next batch of pending tasks and their paired 1024x1024 image paths")
    pa_next.add_argument("-o", "--output-dir", default="./habgeo_agent_out", help="Session directory")
    pa_next.add_argument("--batch-size", type=int, default=5, help="Batch size (default: 5)")
    pa_next.set_defaults(func=_cmd_agent_next)

    pa_dec = asub.add_parser("decide", help="Record AI agent visual inspection decisions and advance/export session")
    pa_dec.add_argument("-o", "--output-dir", default="./habgeo_agent_out", help="Session directory")
    pa_dec.add_argument("--decisions-json", default="", help="JSON array/object of decisions: '[{\"sig_hash\":\"...\",\"pick\":\"A\",\"note\":\"...\"}]'")
    pa_dec.add_argument("--decisions-file", default="", help="Path to JSON file containing decisions")
    pa_dec.add_argument("--task", default="", help="Single-task sig_hash")
    pa_dec.add_argument("--pick", default="", help="Single-task choice: A/B/C/D/NONE/GIVE_UP (micro) or 1..4/0 (macro/meso)")
    pa_dec.add_argument("--backup-box", default="", help="Optional backup sub-box (1..4) for meso stage")
    pa_dec.add_argument("--note", default="", help="Concise visual observation note")
    pa_dec.add_argument("--center-lat", type=float, default=None, help="Optional hypothesis latitude for await_hypothesis")
    pa_dec.add_argument("--center-lon", type=float, default=None, help="Optional hypothesis longitude for await_hypothesis")
    pa_dec.add_argument("--window-km", type=float, default=3.0, help="Optional search window km for point hypothesis")
    pa_dec.add_argument("--norm-loc", default="", help="Optional pipe-separated 'Country|Province|County|Locality' for await_hypothesis")
    pa_dec.add_argument("--batch-size", type=int, default=5, help="Next batch size to return (default: 5)")
    pa_dec.set_defaults(func=_cmd_agent_decide)

    pa_exp = asub.add_parser("export", help="Export verified coordinates and audit tables from current session state")
    pa_exp.add_argument("-o", "--output-dir", default="./habgeo_agent_out", help="Session directory")
    pa_exp.add_argument("--min-confidence", type=float, default=None, help="Optional minimum confidence threshold override")
    pa_exp.set_defaults(func=_cmd_agent_export)

    # 3. `habgeo prior`
    pprior = sub.add_parser("prior", help="List presets, create custom prior YAML template, or AI-draft a species card")
    pprior.add_argument("--list", action="store_true", help="List the 6 built-in landform archetypes")
    pprior.add_argument("--create", action="store_true", help="Create an editable custom YAML prior card template")
    pprior.add_argument("--draft", default="", metavar="SPECIES", help="Draft an editable prior card using LLM + optional --field-notes")
    pprior.add_argument("--field-notes", default="", help="Your own field habitat observations (takes priority over Flora when drafting!)")
    pprior.add_argument("--species", default="", help="Species name when using --create")
    pprior.add_argument("--archetype", default="montane_general", choices=list(ARCHETYPE_PRESETS.keys()))
    pprior.add_argument("-o", "--output", default="species_prior.yaml", help="Output YAML/JSON path")
    pprior.add_argument("--provider", default="openrouter")
    pprior.add_argument("--model", default="")
    pprior.add_argument("--api-key", default="")
    pprior.add_argument("--base-url", default="")
    pprior.set_defaults(func=_cmd_prior)

    # 4. `habgeo fetch-gbif`
    pgbif = sub.add_parser("fetch-gbif", help="Download raw species occurrences directly from GBIF API")
    pgbif.add_argument("species", help="Scientific name (e.g. 'Saussurea medusa')")
    pgbif.add_argument("-n", "--limit", type=int, default=500, help="Max records to download (default: 500)")
    pgbif.add_argument("-o", "--output", default="", help="Output CSV path")
    pgbif.set_defaults(func=_cmd_fetch_gbif)

    # 5. `habgeo ui`
    pui = sub.add_parser("ui", help="Launch the local visual Web Workbench in browser")
    pui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    pui.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    pui.add_argument("--no-browser", action="store_true", help="Do not auto-open system browser")
    pui.set_defaults(func=_cmd_ui)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
