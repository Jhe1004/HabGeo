"""
HabGeo: Habitat-grounded multimodal georeferencing and specimen decontamination.

Core architecture (4 clean, sequential modules):
  1. Triage (`habgeo.triage`)            : Input normalization, cultivated/geoprivacy filtering & signature deduplication
  2. Terrain & Anchor (`habgeo.terrain_renderer`) : County-clamped gazetteer anchoring, 30m Copernicus DEM scoring & Dual-1024 rendering
  3. Visual Verifier (`habgeo.verifier`) : In-situ GPS check & <=3-round posterior visual verification loop
  4. Exporter (`habgeo.exporter`)        : Orthogonal confidence calibration & MaxEnt-ready + HTML visual audit export
"""

__version__ = "0.1.0"

from .priors import (
    ARCHETYPE_PRESETS,
    HabitatPrior,
    list_archetypes,
    load_prior_file,
    save_prior_file,
    draft_prior_with_llm,
)
from .llm_client import LLMConfig, MultimodalLLMClient
from .pipeline import HabGeoPipeline, PipelineRunOptions
from .agent_session import AgentGeorefSession, install_agent_skill

__all__ = [
    "__version__",
    "ARCHETYPE_PRESETS",
    "HabitatPrior",
    "list_archetypes",
    "load_prior_file",
    "save_prior_file",
    "draft_prior_with_llm",
    "LLMConfig",
    "MultimodalLLMClient",
    "HabGeoPipeline",
    "PipelineRunOptions",
    "AgentGeorefSession",
    "install_agent_skill",
]
