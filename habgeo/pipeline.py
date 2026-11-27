# -*- coding: utf-8 -*-
"""
Top-Level Sequential Orchestrator (`habgeo.pipeline`).

Connects the 4 crystal-clear modules end-to-end:
  Module 1 (`triage`) -> Module 2 (`terrain_renderer`) -> Module 3 (`verifier`) -> Module 4 (`exporter`)
Supports `.jsonl` checkpoint resume, parallel worker threads, and live progress callbacks.
"""

from __future__ import annotations

import os
import json
import threading
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Optional

from .priors import HabitatPrior
from .llm_client import LLMConfig, MultimodalLLMClient
from .triage import load_occurrence_dataframe, triage_records, NormalizedRecord
from .verifier import VisualVerifier
from .exporter import export_all_outputs


@dataclass
class PipelineRunOptions:
    input_path: str
    output_dir: str
    prefix: str = "habgeo_result"
    workers: int = 8
    max_rounds: int = 3
    min_confidence: float = 0.0
    resume: bool = True
    cache_dir: Optional[str] = None


class HabGeoPipeline:
    def __init__(
        self,
        llm_config: LLMConfig,
        prior: Optional[HabitatPrior] = None,
    ):
        self.llm_config = llm_config
        self.llm_client = MultimodalLLMClient(llm_config)
        self.prior = prior or HabitatPrior(mode="general", archetype="general_wild")

    def run(
        self,
        opts: PipelineRunOptions,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        os.makedirs(opts.output_dir, exist_ok=True)
        cache_dir = opts.cache_dir or os.path.join(opts.output_dir, ".habgeo_cache")
        img_dir = os.path.join(opts.output_dir, "verification_images")
        ckpt_path = os.path.join(opts.output_dir, f"{opts.prefix}_checkpoint.jsonl")

        # Save the exact HabitatPrior card used for full scientific reproducibility!
        from .priors import save_prior_file
        used_prior_path = os.path.join(opts.output_dir, f"{opts.prefix}_used_prior.yaml")
        save_prior_file(self.prior, used_prior_path)

        # ---- MODULE 1: TRIAGE & DEDUPLICATION ----
        df = load_occurrence_dataframe(opts.input_path)
        default_sp = self.prior.species if self.prior.species != "Unknown species" else ""
        records = triage_records(df, default_species=default_sp, natural_bbox=self.prior.natural_bbox)

        unique_sigs: Dict[str, NormalizedRecord] = {}
        for r in records:
            if r.triage_status == "PASS_TO_ANCHOR" and r.sig_hash not in unique_sigs:
                unique_sigs[r.sig_hash] = r

        done_sigs: Dict[str, Dict[str, Any]] = {}
        if opts.resume and os.path.exists(ckpt_path):
            with open(ckpt_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            obj = json.loads(line)
                            done_sigs[obj["sig_hash"]] = obj
                        except Exception:
                            pass

        todo_hashes = [sh for sh in unique_sigs if sh not in done_sigs]
        total_unique = len(unique_sigs)

        if progress_callback:
            progress_callback({
                "phase": "triage_done",
                "total_rows": len(records),
                "unique_tasks": total_unique,
                "completed_tasks": len(done_sigs),
                "accepted_so_far": sum(1 for v in done_sigs.values() if v.get("accepted")),
                "message": f"已完成标本初筛：共 {len(records)} 条记录，去重后 {total_unique} 个独立核验点位（已完成 {len(done_sigs)} 个）。",
            })

        # ---- MODULES 2 & 3: TERRAIN ANCHORING + VISUAL VERIFICATION LOOP ----
        verifier = VisualVerifier(
            llm_client=self.llm_client,
            image_dir=img_dir,
            cache_dir=cache_dir,
            max_rounds=opts.max_rounds,
        )

        ckpt_lock = threading.Lock()
        completed_n = len(done_sigs)

        def _worker(sh: str) -> Dict[str, Any]:
            rec = unique_sigs[sh]
            res = verifier.verify_unique_signature(rec, self.prior)
            return {"sig_hash": sh, "species": rec.species, "record_id": rec.record_id, **res}

        if todo_hashes:
            with ThreadPoolExecutor(max_workers=max(1, opts.workers)) as ex:
                fut_map = {ex.submit(_worker, sh): sh for sh in todo_hashes}
                for fut in as_completed(fut_map):
                    item = fut.result()
                    with ckpt_lock:
                        with open(ckpt_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        done_sigs[item["sig_hash"]] = item
                        completed_n += 1
                        acc_cnt = sum(1 for v in done_sigs.values() if v.get("accepted"))
                        if progress_callback:
                            fin = item.get("final_result") or {}
                            progress_callback({
                                "phase": "verifying",
                                "total_rows": len(records),
                                "unique_tasks": total_unique,
                                "completed_tasks": completed_n,
                                "accepted_so_far": acc_cnt,
                                "latest_item": {
                                    "record_id": item.get("record_id"),
                                    "accepted": item.get("accepted"),
                                    "lat": fin.get("lat"),
                                    "lon": fin.get("lon"),
                                    "elev": fin.get("elev"),
                                    "sat_image": fin.get("sat_image"),
                                    "contour_image": fin.get("contour_image"),
                                    "note": item.get("visual_observation") or item.get("rejection_reason"),
                                },
                                "message": f"[{completed_n}/{total_unique}] 已核验 #{item.get('record_id')} -> {'通过' if item.get('accepted') else '剔除'}",
                            })

        # ---- MODULE 4: CONFIDENCE CALIBRATION & EXPORT ----
        summary = export_all_outputs(
            records=records,
            sig_results=done_sigs,
            output_dir=opts.output_dir,
            prefix=opts.prefix,
            min_confidence=opts.min_confidence,
        )
        summary["used_prior_yaml"] = used_prior_path
        summary["llm_calls_used"] = self.llm_client.call_count

        if progress_callback:
            progress_callback({
                "phase": "finished",
                "total_rows": len(records),
                "unique_tasks": total_unique,
                "completed_tasks": total_unique,
                "accepted_so_far": summary["accepted_records"],
                "summary": summary,
                "message": f"全部完成！输出干净 MaxEnt 点位 {summary['maxent_ready_points']} 条。",
            })
        return summary
