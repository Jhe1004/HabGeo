# -*- coding: utf-8 -*-
"""
Zero-Dependency Local Visual Workbench (`habgeo.webui`) — Bilingual (English & 简体中文).

Runs on Python's built-in `ThreadingHTTPServer` so users never face FastAPI/Flask/Node version conflicts.
Features a 1-click `English | 简体中文` toggle in the top header and a crystal-clear 4-step workflow:
  1. Model API Setup (OpenRouter / Gemini / DashScope / OpenAI / Local vLLM)
  2. Data Input (Upload CSV/XLSX OR 1-click fetch from GBIF by species name)
  3. Species Habitat Knowledge (3 seamless tabs: General / Quick Preset Card / Expert Autonomous Custom)
  4. Parallel Execution + Live Dual-1024 Satellite/Contour Preview + 1-Click Download of the 3 Outputs!
"""

from __future__ import annotations

import os
import json
import time
import uuid
import base64
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Any, Dict

import yaml

from .priors import (
    HabitatPrior,
    list_archetypes,
    draft_prior_with_llm,
)
from .llm_client import LLMConfig, MultimodalLLMClient
from .triage import fetch_gbif_occurrences
from .pipeline import HabGeoPipeline, PipelineRunOptions


_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_WORKSPACE_ROOT = os.path.abspath("./habgeo_runs")


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HabGeo · Habitat-Grounded Georeferencing Workbench</title>
<style>
  :root {
    --bg: #0b1120; --panel: #151f32; --panel2: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --accent2: #0284c7;
    --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 16px 28px; border-bottom: 1px solid var(--border); background: #0f172a; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 19px; color: var(--accent); letter-spacing: 0.3px; }
  .lang-switch { display: flex; gap: 6px; background: var(--panel); padding: 4px; border-radius: 8px; border: 1px solid var(--border); }
  .lang-btn { border: none; background: transparent; color: var(--muted); padding: 5px 11px; border-radius: 6px; cursor: pointer; font-size: 12.5px; font-weight: 600; }
  .lang-btn.active { background: var(--accent2); color: #fff; }
  .container { max-width: 1180px; margin: 22px auto; padding: 0 20px 60px; display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 20px; }
  @media (max-width: 960px) { .container { grid-template-columns: 1fr; } }
  .step-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }
  .step-title { font-size: 15px; font-weight: 700; margin: 0 0 12px; display: flex; align-items: center; gap: 8px; color: #e2e8f0; }
  .step-num { background: var(--accent2); color: #fff; width: 22px; height: 22px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; }
  label { display: block; font-size: 12.5px; color: var(--muted); margin: 10px 0 4px; font-weight: 600; }
  input[type=text], input[type=password], input[type=number], select, textarea {
    width: 100%; padding: 8px 11px; border-radius: 7px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); font-size: 13px; outline: none;
  }
  textarea { resize: vertical; min-height: 64px; font-family: inherit; }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 12px; background: #0f172a; padding: 5px; border-radius: 9px; border: 1px solid var(--border); }
  .tab-btn { flex: 1; padding: 8px 10px; border: none; border-radius: 6px; background: transparent; color: var(--muted); cursor: pointer; font-size: 12.5px; font-weight: 600; transition: 0.15s; }
  .tab-btn.active { background: var(--accent2); color: #fff; }
  .btn { padding: 9px 15px; border-radius: 8px; border: 1px solid transparent; font-weight: 600; font-size: 13px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 6px; }
  .btn-primary { background: linear-gradient(135deg, #0ea5e9, #0284c7); color: #fff; width: 100%; font-size: 14.5px; padding: 12px; }
  .btn-secondary { background: var(--panel2); border-color: var(--border); color: var(--text); }
  .btn-secondary:hover { border-color: var(--accent); }
  .hint { font-size: 12px; color: var(--muted); margin-top: 5px; }
  .progress-bar-bg { width: 100%; height: 10px; background: #0f172a; border-radius: 99px; overflow: hidden; margin: 10px 0; border: 1px solid var(--border); }
  .progress-bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #10b981); width: 0%; transition: width 0.3s; }
  .preview-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  .preview-grid img { width: 100%; border-radius: 8px; border: 1px solid var(--border); }
  .dl-box a { display: block; padding: 10px 12px; margin-top: 8px; background: #0f172a; border: 1px solid #10b981; border-radius: 8px; color: #34d399; text-decoration: none; font-size: 13px; font-weight: 600; }
  .dl-box a:hover { background: rgba(16,185,129,0.12); }
  .pill-note { background: rgba(56,189,248,0.1); border-left: 3px solid var(--accent); padding: 8px 12px; font-size: 12px; color: #cbd5e1; border-radius: 0 6px 6px 0; margin-bottom: 10px; }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="hdrTitle">HabGeo · Habitat-Grounded Multimodal Georeferencing</h1>
    <div id="hdrSub" style="font-size:12.5px; color:var(--muted);">Zero Local GIS · Quick Presets &amp; Expert Custom Priors · MaxEnt-Ready Output</div>
  </div>
  <div class="lang-switch">
    <button class="lang-btn active" id="langEn" onclick="setLang('en')">English</button>
    <button class="lang-btn" id="langZh" onclick="setLang('zh')">简体中文</button>
  </div>
</header>

<div class="container">
  <div>
    <!-- STEP 1 -->
    <div class="step-card">
      <div class="step-title"><span class="step-num">1</span> <span data-i18n="s1_title">Vision-Language Model API Setup</span></div>
      <div class="row2">
        <div>
          <label data-i18n="lbl_provider">API Provider</label>
          <select id="provider" onchange="onProviderChange()">
            <option value="openrouter">OpenRouter (Gemini / Qwen-VL / GPT)</option>
            <option value="gemini">Google Official Gemini API</option>
            <option value="dashscope">Alibaba DashScope (Bailian Qwen-VL)</option>
            <option value="openai">OpenAI Official API</option>
            <option value="openai_compatible">Custom OpenAI-Compatible (Local vLLM / Ollama)</option>
          </select>
        </div>
        <div>
          <label data-i18n="lbl_model">Model ID</label>
          <input type="text" id="model" value="qwen/qwen3-vl-235b-a22b-instruct"/>
        </div>
      </div>
      <div class="row2">
        <div>
          <label data-i18n="lbl_apikey">API Key (kept strictly in local memory)</label>
          <input type="password" id="apiKey" placeholder="Paste API Key (or leave blank if set in environment)"/>
        </div>
        <div>
          <label data-i18n="lbl_baseurl">Custom Base URL (only for local vLLM / Ollama)</label>
          <input type="text" id="baseUrl" placeholder="e.g. http://localhost:8000/v1"/>
        </div>
      </div>
    </div>

    <!-- STEP 2 -->
    <div class="step-card">
      <div class="step-title"><span class="step-num">2</span> <span data-i18n="s2_title">Occurrence Data Input</span></div>
      <label data-i18n="lbl_upload">Option A: Upload CSV / TSV / Excel file (auto-detects GBIF or custom headers)</label>
      <input type="file" id="fileInput" accept=".csv,.tsv,.xlsx,.xls,.json" style="padding:6px;"/>
      <div class="hint" data-i18n="lbl_gbif_hint">Or Option B: Enter a scientific name to fetch raw records directly from GBIF:</div>
      <div style="display:flex; gap:8px; margin-top:6px;">
        <input type="text" id="gbifSpecies" placeholder="e.g. Saussurea medusa or Clematis acerifolia"/>
        <input type="number" id="gbifLimit" value="300" style="width:110px;"/>
        <button class="btn btn-secondary" onclick="fetchGbifNow()" id="btnGbif" style="white-space:nowrap;" data-i18n="btn_gbif">Fetch GBIF</button>
      </div>
      <div id="dataStatus" class="hint" style="color:#34d399; margin-top:6px;"></div>
    </div>

    <!-- STEP 3 -->
    <div class="step-card">
      <div class="step-title"><span class="step-num">3</span> <span data-i18n="s3_title">Species Habitat Prior (Quick Preset vs. Full User Custom)</span></div>
      <div class="tabs">
        <button class="tab-btn" id="tab-general" onclick="setPriorTab('general')" data-i18n="tab_gen">① General Wild Mode</button>
        <button class="tab-btn active" id="tab-preset" onclick="setPriorTab('preset')" data-i18n="tab_pre">② Quick Preset Card</button>
        <button class="tab-btn" id="tab-custom" onclick="setPriorTab('custom')" data-i18n="tab_cus">③ Expert Custom / Override</button>
      </div>

      <div id="pane-general" style="display:none;">
        <div class="pill-note" data-i18n="note_gen">
          <b>Zero-Config Broad-Spectrum Mode:</b> Ideal for multi-species batches. Uses specimen label elevations automatically, filters cultivated/obscured records, and avoids buildings, farmland, roads, quarries, and open water.
        </div>
      </div>

      <div id="pane-species-common">
        <div class="row2">
          <div>
            <label data-i18n="lbl_sp">Target Species Name</label>
            <input type="text" id="priorSpecies" placeholder="e.g. Clematis acerifolia"/>
          </div>
          <div>
            <label data-i18n="lbl_arch">Base Landform Archetype</label>
            <select id="archetype" onchange="onArchetypeChange()"></select>
          </div>
        </div>
        <div class="row2">
          <div>
            <label data-i18n="lbl_emin">Min Elevation elev_min (m, optional)</label>
            <input type="number" id="elevMin" placeholder="e.g. 150"/>
          </div>
          <div>
            <label data-i18n="lbl_emax">Max Elevation elev_max (m, optional)</label>
            <input type="number" id="elevMax" placeholder="e.g. 1350"/>
          </div>
        </div>

        <div style="margin-top:12px; padding:10px 12px; background:#0f172a; border:1px dashed var(--border); border-radius:8px;">
          <div style="font-size:12px; color:#cbd5e1; margin-bottom:6px;" data-i18n="lbl_draft_help">
            Optional AI Helper: Enter your own field notes (or leave blank to consult Flora) to draft an editable prior card:
          </div>
          <div style="display:flex; gap:8px;">
            <input type="text" id="draftNotes" placeholder="Optional field knowledge: e.g., strictly vertical limestone cliffs 150-1350m, never under closed forest"/>
            <button class="btn btn-secondary" onclick="draftPriorAI()" id="btnDraft" style="white-space:nowrap;" data-i18n="btn_draft">AI Draft Card</button>
          </div>
        </div>
      </div>

      <div id="pane-custom" style="display:none; margin-top:12px; border-top:1px solid var(--border); padding-top:12px;">
        <div class="pill-note" data-i18n="note_cus">
          <b>Full Researcher Autonomy:</b> When your field understanding differs from published Floras, any custom 30m terrain parameter or visual rule entered below strictly overrides preset defaults!
        </div>

        <label data-i18n="lbl_habdesc">Custom Habitat Description (English or Chinese)</label>
        <textarea id="customHabDesc" placeholder="e.g. Obligate chasmophyte on near-vertical limestone cliffs; never on gentle closed-canopy forest slopes"></textarea>

        <label data-i18n="lbl_poscues">Positive Satellite &amp; Contour Visual Criteria (injected into Dual 1024×1024 verifier)</label>
        <textarea id="customPosCues" placeholder="e.g. Visible pale-grey exposed bedrock cliff faces inside/touching the hollow circle; tightly converged 10m contour lines"></textarea>

        <label data-i18n="lbl_negcues">Negative Exclusions (strictly rejected)</label>
        <input type="text" id="customNegCues" value="urban/village buildings, botanical gardens, cropland/terraces, commercial plantations, quarries/mines, roads/parking lots, open water"/>

        <div class="row3">
          <div>
            <label data-i18n="lbl_smin">Min Slope (°)</label>
            <input type="number" id="slopeMin" step="0.5" placeholder="24"/>
          </div>
          <div>
            <label data-i18n="lbl_sopt">Optimal Slope (°)</label>
            <input type="number" id="slopeOpt" step="0.5" placeholder="45"/>
          </div>
          <div>
            <label data-i18n="lbl_smax">Max Slope (°)</label>
            <input type="number" id="slopeMax" step="0.5" placeholder="85"/>
          </div>
        </div>

        <div class="row2">
          <div>
            <label data-i18n="lbl_tpi">Topographic Position (TPI) Preference</label>
            <select id="tpiPref">
              <option value="any">Any (any)</option>
              <option value="cliff_or_gorge">Steep Cliff / Gorge (cliff_or_gorge)</option>
              <option value="ridge_convex">Exposed Ridge / Convex Slope (ridge_convex)</option>
              <option value="valley_concave">Incised Ravine / Concave Valley (valley_concave)</option>
              <option value="flat_wash">Gentle Dry Wash (flat_wash)</option>
            </select>
          </div>
          <div>
            <label data-i18n="lbl_insitu">In-Situ Raw GPS Min Slope (°)</label>
            <input type="number" id="insituMinSlope" step="0.5" placeholder="e.g. 20 for cliff endemics, 0 otherwise"/>
          </div>
        </div>

        <div class="row2">
          <div>
            <label data-i18n="lbl_range">Native Geographic Range Rule</label>
            <input type="text" id="rangeText" placeholder="e.g. Endemic to Taihang Mountains (Beijing, Hebei, Henan, Shanxi)"/>
          </div>
          <div>
            <label data-i18n="lbl_bbox">Optional Native BBox (min_lon,min_lat,max_lon,max_lat)</label>
            <input type="text" id="naturalBbox" placeholder="e.g. 113.0,34.8,116.8,40.5"/>
          </div>
        </div>

        <div style="display:flex; gap:10px; margin-top:12px;">
          <button class="btn btn-secondary" onclick="exportPriorYaml()" data-i18n="btn_export_yaml">Export Custom Card (.yaml)</button>
          <label class="btn btn-secondary" style="margin:0; cursor:pointer;">
            <span data-i18n="btn_import_yaml">Import Card (.yaml/.json)</span>
            <input type="file" accept=".yaml,.yml,.json" style="display:none;" onchange="importPriorYaml(event)"/>
          </label>
        </div>
      </div>
    </div>

    <!-- RUN -->
    <div class="step-card">
      <div class="row3" style="margin-bottom:14px;">
        <div>
          <label data-i18n="lbl_workers">Parallel Workers</label>
          <input type="number" id="workers" value="8" min="1" max="32"/>
        </div>
        <div>
          <label data-i18n="lbl_rounds">Max Visual Rounds</label>
          <input type="number" id="maxRounds" value="3" min="1" max="4"/>
        </div>
        <div>
          <label data-i18n="lbl_minconf">Min Confidence [0–1]</label>
          <input type="number" id="minConf" value="0.0" step="0.05" min="0" max="1"/>
        </div>
      </div>
      <button class="btn btn-primary" id="btnRun" onclick="startPipeline()" data-i18n="btn_run">Start HabGeo Visual Georeferencing &amp; Decontamination</button>
    </div>
  </div>

  <!-- RIGHT COLUMN -->
  <div>
    <div class="step-card" style="position:sticky; top:20px;">
      <div class="step-title"><span class="step-num">4</span> <span data-i18n="s4_title">Live Verification Progress &amp; 3-Artifact Export</span></div>
      <div id="statusText" style="font-size:13.5px; color:#cbd5e1;" data-i18n="status_idle">Waiting to start…</div>
      <div class="progress-bar-bg"><div class="progress-bar-fill" id="progFill"></div></div>
      <div id="counters" class="hint"></div>

      <div id="livePreview" style="display:none; margin-top:14px; border-top:1px solid var(--border); padding-top:12px;">
        <div style="font-size:12.5px; font-weight:700; color:var(--accent);" id="prevTitle">Latest Verified Sample</div>
        <div style="font-size:12px; color:#cbd5e1; margin-top:4px;" id="prevNote"></div>
        <div class="preview-grid">
          <div>
            <div class="hint">1024×1024 Optical Satellite</div>
            <img id="prevSat" src="" alt="Satellite"/>
          </div>
          <div>
            <div class="hint">1024×1024 Vector Contour</div>
            <img id="prevCnt" src="" alt="Contour"/>
          </div>
        </div>
      </div>

      <div id="downloadSection" class="dl-box" style="display:none; margin-top:16px; border-top:1px solid var(--border); padding-top:14px;">
        <div style="font-size:14px; font-weight:700; color:#34d399; margin-bottom:6px;" data-i18n="dl_done">Completed! Download your 3 standard outputs:</div>
        <a id="dlMaxent" href="#" target="_blank" data-i18n="dl_1">1. Download MaxEnt-Ready CSV (*_maxent_ready.csv)</a>
        <a id="dlAudit" href="#" target="_blank" data-i18n="dl_2">2. Download Full Audit Table (*_audit_full.csv)</a>
        <a id="dlReport" href="#" target="_blank" data-i18n="dl_3">3. Open Interactive Visual Map (*_visual_report.html)</a>
        <a id="dlPrior" href="#" target="_blank" style="border-color:#38bdf8; color:#38bdf8;" data-i18n="dl_4">4. Download Reproducible Prior Card (*_used_prior.yaml)</a>
      </div>
    </div>
  </div>
</div>

<script>
const I18N = {
  en: {
    hdrTitle: 'HabGeo · Habitat-Grounded Multimodal Georeferencing',
    hdrSub: 'Zero Local GIS · Quick Presets & Expert Custom Priors · MaxEnt-Ready Output',
    s1_title: 'Vision-Language Model API Setup',
    lbl_provider: 'API Provider', lbl_model: 'Model ID',
    lbl_apikey: 'API Key (kept strictly in local memory)',
    lbl_baseurl: 'Custom Base URL (only for local vLLM / Ollama)',
    s2_title: 'Occurrence Data Input',
    lbl_upload: 'Option A: Upload CSV / TSV / Excel file (auto-detects GBIF or custom headers)',
    lbl_gbif_hint: 'Or Option B: Enter a scientific name to fetch raw records directly from GBIF:',
    btn_gbif: 'Fetch GBIF',
    s3_title: 'Species Habitat Prior (Quick Preset vs. Full User Custom)',
    tab_gen: '① General Wild Mode', tab_pre: '② Quick Preset Card', tab_cus: '③ Expert Custom / Override',
    note_gen: '<b>Zero-Config Broad-Spectrum Mode:</b> Ideal for multi-species batches. Uses specimen label elevations automatically, filters cultivated/obscured records, and avoids buildings, farmland, roads, quarries, and open water.',
    lbl_sp: 'Target Species Name', lbl_arch: 'Base Landform Archetype',
    lbl_emin: 'Min Elevation elev_min (m, optional)', lbl_emax: 'Max Elevation elev_max (m, optional)',
    lbl_draft_help: 'Optional AI Helper: Enter your own field notes (or leave blank to consult Flora) to draft an editable prior card:',
    btn_draft: 'AI Draft Card',
    note_cus: '<b>Full Researcher Autonomy:</b> When your field understanding differs from published Floras, any custom 30m terrain parameter or visual rule entered below strictly overrides preset defaults!',
    lbl_habdesc: 'Custom Habitat Description (English or Chinese)',
    lbl_poscues: 'Positive Satellite & Contour Visual Criteria (injected into Dual 1024×1024 verifier)',
    lbl_negcues: 'Negative Exclusions (strictly rejected)',
    lbl_smin: 'Min Slope (°)', lbl_sopt: 'Optimal Slope (°)', lbl_smax: 'Max Slope (°)',
    lbl_tpi: 'Topographic Position (TPI) Preference',
    lbl_insitu: 'In-Situ Raw GPS Min Slope (°)',
    lbl_range: 'Native Geographic Range Rule',
    lbl_bbox: 'Optional Native BBox (min_lon,min_lat,max_lon,max_lat)',
    btn_export_yaml: 'Export Custom Card (.yaml)', btn_import_yaml: 'Import Card (.yaml/.json)',
    lbl_workers: 'Parallel Workers', lbl_rounds: 'Max Visual Rounds', lbl_minconf: 'Min Confidence [0–1]',
    btn_run: 'Start HabGeo Visual Georeferencing & Decontamination',
    s4_title: 'Live Verification Progress & 3-Artifact Export',
    status_idle: 'Waiting to start…',
    dl_done: 'Completed! Download your 3 standard outputs:',
    dl_1: '1. Download MaxEnt-Ready CSV (*_maxent_ready.csv)',
    dl_2: '2. Download Full Audit Table (*_audit_full.csv)',
    dl_3: '3. Open Interactive Visual Map (*_visual_report.html)',
    dl_4: '4. Download Reproducible Prior Card (*_used_prior.yaml)'
  },
  zh: {
    hdrTitle: 'HabGeo · 生境锚定多模态分布点视觉校准工作台',
    hdrSub: '免本地 GIS 图层 · 极简预设卡片与专家自主先验双轨支持 · 一键导出 MaxEnt 标准表',
    s1_title: '视觉大模型 API 配置',
    lbl_provider: '接口平台 (Provider)', lbl_model: '模型名称 (Model ID)',
    lbl_apikey: 'API Key（仅保存在本机内存，不上传第三方）',
    lbl_baseurl: '自定义 Base URL（仅本地 vLLM / Ollama 填写）',
    s2_title: '待处理标本 / 分布数据输入',
    lbl_upload: '方式 A：上传本地 CSV / TSV / Excel 表格（自动识别 GBIF 原始表或自定义列名）',
    lbl_gbif_hint: '或 方式 B：输入物种拉丁学名，直接从 GBIF 在线拉取原始记录：',
    btn_gbif: '从 GBIF 拉取',
    s3_title: '物种生境先验设置（支持极简卡片 & 专家完全自定义）',
    tab_gen: '① 通用免填模式', tab_pre: '② 极简预设卡片', tab_cus: '③ 专家自主自定义 / 覆写',
    note_gen: '<b>多物种批量广谱模式：</b>无需填写特定物种生境参数。软件自动读取每条标本标签自带海拔，剔除植物园栽培与隐私模糊记录，并在卫星影像上避开城镇建筑、农田、道路、矿坑与开放水体。',
    lbl_sp: '目标物种学名 (Species)', lbl_arch: '微地貌基础原型 (Archetype)',
    lbl_emin: '最低海拔下限 elev_min (m，可留空)', lbl_emax: '最高海拔上限 elev_max (m，可留空)',
    lbl_draft_help: '可选智能辅助：输入您的个人野外认知备注（或留空参考植物志），一键生成可自由修改的生境先验初稿：',
    btn_draft: '智能生成初稿',
    note_cus: '<b>专家自主定义最高优先权：</b>当您对物种生境的野外理解与《植物志》不同时，在此填写的任何地形参数或遥感判读描述都将<b>严格覆盖默认预设</b>，直接驱动 30m DEM 候选采样与 1024×1024 视觉核验！',
    lbl_habdesc: '自主生境总体描述（中英文均可）',
    lbl_poscues: '正面遥感与等高线视觉判读准则（直接注入双 1024×1024 视觉核验器）',
    lbl_negcues: '负面排除干扰地物',
    lbl_smin: '允许最缓坡度 (°)', lbl_sopt: '最优坡度峰值 (°)', lbl_smax: '允许最陡坡度 (°)',
    lbl_tpi: '微地形凹凸偏好 (TPI)',
    lbl_insitu: '原始高精度 GPS 原位保留最低坡度 (°)',
    lbl_range: '自然地理分布范围说明（拦截异地引种）',
    lbl_bbox: '选填自然分布外包框 (min_lon,min_lat,max_lon,max_lat)',
    btn_export_yaml: '导出当前自定义卡片 (.yaml)', btn_import_yaml: '导入已有卡片 (.yaml/.json)',
    lbl_workers: '并行线程数', lbl_rounds: '最大视觉复核轮数', lbl_minconf: '最低输出可信度 [0–1]',
    btn_run: '开始运行 HabGeo 筛选与视觉生境校准',
    s4_title: '实时核验进度与标准三件套导出',
    status_idle: '等待启动任务…',
    dl_done: '校准完成！点击直接下载/查看标准结果：',
    dl_1: '1. 下载 MaxEnt 直接可用坐标表 (*_maxent_ready.csv)',
    dl_2: '2. 下载完整逐条审计溯源表 (*_audit_full.csv)',
    dl_3: '3. 打开交互式视觉核验地图 (*_visual_report.html)',
    dl_4: '4. 下载本次运行锁定的生境先验卡片 (*_used_prior.yaml)'
  }
};

let LANG = 'en';
let ARCHETYPES = [];
let CURRENT_TAB = 'preset';
let UPLOADED_SERVER_PATH = '';
let ACTIVE_JOB_ID = '';

function setLang(lang) {
  LANG = lang;
  document.getElementById('langEn').classList.toggle('active', lang === 'en');
  document.getElementById('langZh').classList.toggle('active', lang === 'zh');
  const dict = I18N[lang];
  document.getElementById('hdrTitle').textContent = dict.hdrTitle;
  document.getElementById('hdrSub').textContent = dict.hdrSub;
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.getAttribute('data-i18n');
    if (dict[k]) el.innerHTML = dict[k];
  });
  renderArchetypeSelect();
}

function renderArchetypeSelect() {
  const sel = document.getElementById('archetype');
  const curVal = sel.value || 'montane_general';
  sel.innerHTML = '';
  ARCHETYPES.forEach(a => {
    const opt = document.createElement('option');
    opt.value = a.key;
    opt.textContent = (LANG === 'zh') ? a.name_zh : a.name_en;
    if (a.key === curVal) opt.selected = true;
    sel.appendChild(opt);
  });
  onArchetypeChange();
}

async function initPage() {
  const r = await fetch('/api/archetypes');
  ARCHETYPES = await r.json();
  renderArchetypeSelect();
}

function onProviderChange() {
  const p = document.getElementById('provider').value;
  const defaults = {
    openrouter: 'qwen/qwen3-vl-235b-a22b-instruct',
    gemini: 'gemini-2.5-pro',
    dashscope: 'qwen-vl-max',
    openai: 'gpt-4o',
    openai_compatible: 'qwen-vl-max'
  };
  document.getElementById('model').value = defaults[p] || 'gpt-4o';
}

function setPriorTab(tab) {
  CURRENT_TAB = tab;
  ['general', 'preset', 'custom'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('active', t === tab);
  });
  document.getElementById('pane-general').style.display = (tab === 'general') ? 'block' : 'none';
  document.getElementById('pane-species-common').style.display = (tab === 'general') ? 'none' : 'block';
  document.getElementById('pane-custom').style.display = (tab === 'custom') ? 'block' : 'none';
}

function onArchetypeChange() {
  const key = document.getElementById('archetype').value;
  const a = ARCHETYPES.find(x => x.key === key);
  if (!a) return;
  if (!document.getElementById('customHabDesc').value) {
    document.getElementById('customHabDesc').placeholder = a.habitat_summary;
  }
  if (!document.getElementById('customPosCues').value) {
    document.getElementById('customPosCues').placeholder = a.positive_visual_cues;
  }
  document.getElementById('slopeMin').placeholder = a.slope_min;
  document.getElementById('slopeOpt').placeholder = a.slope_opt;
  document.getElementById('slopeMax').placeholder = a.slope_max;
  document.getElementById('tpiPref').value = a.tpi_preference || 'any';
  document.getElementById('insituMinSlope').placeholder = a.insitu_min_slope;
}

function collectPriorObject() {
  if (CURRENT_TAB === 'general') {
    return { mode: 'general', archetype: 'general_wild', species: document.getElementById('priorSpecies').value || 'Unknown species' };
  }
  const bbStr = document.getElementById('naturalBbox').value.trim();
  let bb = null;
  if (bbStr) {
    const parts = bbStr.split(',').map(x => parseFloat(x.trim()));
    if (parts.length === 4 && parts.every(x => !isNaN(x))) bb = parts;
  }
  const obj = {
    species: document.getElementById('priorSpecies').value.trim() || 'Target species',
    mode: CURRENT_TAB,
    archetype: document.getElementById('archetype').value,
    elev_min: document.getElementById('elevMin').value !== '' ? parseFloat(document.getElementById('elevMin').value) : null,
    elev_max: document.getElementById('elevMax').value !== '' ? parseFloat(document.getElementById('elevMax').value) : null,
  };
  if (CURRENT_TAB === 'custom') {
    obj.habitat_description = document.getElementById('customHabDesc').value.trim();
    obj.positive_visual_cues = document.getElementById('customPosCues').value.trim();
    obj.negative_exclusions = document.getElementById('customNegCues').value.trim();
    obj.slope_min = document.getElementById('slopeMin').value !== '' ? parseFloat(document.getElementById('slopeMin').value) : null;
    obj.slope_opt = document.getElementById('slopeOpt').value !== '' ? parseFloat(document.getElementById('slopeOpt').value) : null;
    obj.slope_max = document.getElementById('slopeMax').value !== '' ? parseFloat(document.getElementById('slopeMax').value) : null;
    obj.tpi_preference = document.getElementById('tpiPref').value;
    obj.insitu_min_slope = document.getElementById('insituMinSlope').value !== '' ? parseFloat(document.getElementById('insituMinSlope').value) : null;
    obj.natural_range_text = document.getElementById('rangeText').value.trim();
    obj.natural_bbox = bb;
  }
  return obj;
}

function applyPriorToForm(p) {
  setPriorTab(p.mode || 'custom');
  if (p.species) document.getElementById('priorSpecies').value = p.species;
  if (p.archetype) document.getElementById('archetype').value = p.archetype;
  document.getElementById('elevMin').value = p.elev_min ?? '';
  document.getElementById('elevMax').value = p.elev_max ?? '';
  document.getElementById('customHabDesc').value = p.habitat_description || '';
  document.getElementById('customPosCues').value = p.positive_visual_cues || '';
  if (p.negative_exclusions) document.getElementById('customNegCues').value = p.negative_exclusions;
  document.getElementById('slopeMin').value = p.slope_min ?? '';
  document.getElementById('slopeOpt').value = p.slope_opt ?? '';
  document.getElementById('slopeMax').value = p.slope_max ?? '';
  if (p.tpi_preference) document.getElementById('tpiPref').value = p.tpi_preference;
  document.getElementById('insituMinSlope').value = p.insitu_min_slope ?? '';
  document.getElementById('rangeText').value = p.natural_range_text || '';
  document.getElementById('naturalBbox').value = Array.isArray(p.natural_bbox) ? p.natural_bbox.join(',') : '';
}

async function draftPriorAI() {
  const sp = document.getElementById('priorSpecies').value.trim() || document.getElementById('gbifSpecies').value.trim();
  if (!sp) { alert(LANG === 'zh' ? '请先填写目标物种学名！' : 'Please enter a species scientific name first.'); return; }
  const btn = document.getElementById('btnDraft');
  btn.disabled = true;
  try {
    const resp = await fetch('/api/draft-prior', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        species: sp,
        field_notes: document.getElementById('draftNotes').value,
        provider: document.getElementById('provider').value,
        model: document.getElementById('model').value,
        api_key: document.getElementById('apiKey').value,
        base_url: document.getElementById('baseUrl').value
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Draft failed');
    data.mode = 'custom';
    applyPriorToForm(data);
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
  }
}

async function exportPriorYaml() {
  const p = collectPriorObject();
  const resp = await fetch('/api/prior-to-yaml', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(p)
  });
  const txt = await resp.text();
  const blob = new Blob([txt], {type: 'text/yaml;charset=utf-8'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (p.species || 'species').toLowerCase().replace(/\s+/g, '_') + '_prior.yaml';
  a.click();
}

async function importPriorYaml(ev) {
  const f = ev.target.files[0];
  if (!f) return;
  const text = await f.text();
  const resp = await fetch('/api/yaml-to-prior', {
    method: 'POST', headers: {'Content-Type': 'text/plain;charset=utf-8'}, body: text
  });
  const data = await resp.json();
  if (resp.ok) {
    data.mode = 'custom';
    applyPriorToForm(data);
  } else {
    alert(data.error || 'Invalid YAML');
  }
}

document.getElementById('fileInput').addEventListener('change', async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const b64 = reader.result.split(',')[1];
    const resp = await fetch('/api/upload-data', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({filename: f.name, content_b64: b64})
    });
    const d = await resp.json();
    if (resp.ok) {
      UPLOADED_SERVER_PATH = d.server_path;
      document.getElementById('dataStatus').textContent =
        LANG === 'zh' ? `已加载文件：${f.name}（共 ${d.rows} 条记录）` : `Loaded ${f.name} (${d.rows} records)`;
    } else {
      alert(d.error);
    }
  };
  reader.readAsDataURL(f);
});

async function fetchGbifNow() {
  const sp = document.getElementById('gbifSpecies').value.trim();
  if (!sp) { alert(LANG === 'zh' ? '请输入物种拉丁学名！' : 'Enter a scientific name.'); return; }
  const btn = document.getElementById('btnGbif');
  btn.disabled = true;
  try {
    const resp = await fetch('/api/fetch-gbif', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({species: sp, limit: parseInt(document.getElementById('gbifLimit').value || '300')})
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || 'GBIF error');
    UPLOADED_SERVER_PATH = d.server_path;
    if (!document.getElementById('priorSpecies').value) document.getElementById('priorSpecies').value = sp;
    document.getElementById('dataStatus').textContent =
      LANG === 'zh' ? `已从 GBIF 拉取 ${d.rows} 条原始记录 (${sp})` : `Fetched ${d.rows} raw GBIF records for ${sp}`;
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
  }
}

async function startPipeline() {
  if (!UPLOADED_SERVER_PATH) {
    alert(LANG === 'zh' ? '请先在步骤 2 上传表格或从 GBIF 拉取记录！' : 'Please upload a file or fetch GBIF records in Step 2 first!');
    return;
  }
  document.getElementById('downloadSection').style.display = 'none';
  document.getElementById('btnRun').disabled = true;

  const payload = {
    input_path: UPLOADED_SERVER_PATH,
    llm: {
      provider: document.getElementById('provider').value,
      model: document.getElementById('model').value,
      api_key: document.getElementById('apiKey').value,
      base_url: document.getElementById('baseUrl').value
    },
    prior: collectPriorObject(),
    workers: parseInt(document.getElementById('workers').value || '8'),
    max_rounds: parseInt(document.getElementById('maxRounds').value || '3'),
    min_confidence: parseFloat(document.getElementById('minConf').value || '0')
  };

  const resp = await fetch('/api/start-run', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  const d = await resp.json();
  if (!resp.ok) {
    document.getElementById('btnRun').disabled = false;
    alert(d.error || 'Failed to start');
    return;
  }
  ACTIVE_JOB_ID = d.job_id;
  pollJob();
}

async function pollJob() {
  if (!ACTIVE_JOB_ID) return;
  const r = await fetch('/api/job-status?job_id=' + encodeURIComponent(ACTIVE_JOB_ID));
  const j = await r.json();
  document.getElementById('statusText').textContent = j.message || j.state;
  const tot = j.unique_tasks || 0;
  const done = j.completed_tasks || 0;
  const pct = tot > 0 ? Math.round((done / tot) * 100) : (j.state === 'done' ? 100 : 5);
  document.getElementById('progFill').style.width = pct + '%';
  document.getElementById('counters').textContent =
    LANG === 'zh'
      ? `总记录: ${j.total_rows || 0} | 独立核验任务: ${done}/${tot} | 已通过核验: ${j.accepted_so_far || 0}`
      : `Total rows: ${j.total_rows || 0} | Unique tasks: ${done}/${tot} | Accepted: ${j.accepted_so_far || 0}`;

  if (j.latest_item && j.latest_item.sat_url) {
    document.getElementById('livePreview').style.display = 'block';
    document.getElementById('prevTitle').textContent =
      `#${j.latest_item.record_id} (${j.latest_item.accepted ? 'ACCEPTED' : 'REJECTED'})`;
    document.getElementById('prevNote').textContent = j.latest_item.note || '';
    document.getElementById('prevSat').src = j.latest_item.sat_url;
    document.getElementById('prevCnt').src = j.latest_item.cnt_url;
  }

  if (j.state === 'done' && j.summary) {
    document.getElementById('btnRun').disabled = false;
    document.getElementById('progFill').style.width = '100%';
    document.getElementById('downloadSection').style.display = 'block';
    document.getElementById('dlMaxent').href = '/api/file?path=' + encodeURIComponent(j.summary.maxent_ready_csv);
    document.getElementById('dlAudit').href = '/api/file?path=' + encodeURIComponent(j.summary.audit_full_csv);
    document.getElementById('dlReport').href = '/api/file?path=' + encodeURIComponent(j.summary.visual_report_html) + '&inline=1';
    document.getElementById('dlPrior').href = '/api/file?path=' + encodeURIComponent(j.summary.used_prior_yaml);
    return;
  }
  if (j.state === 'error') {
    document.getElementById('btnRun').disabled = false;
    alert('Error: ' + j.error);
    return;
  }
  setTimeout(pollJob, 1200);
}

initPage();
</script>
</body>
</html>
"""


class _HabGeoWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any):
        return

    def _send_json(self, obj: Any, status: int = 200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length > 0 else b""

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/archetypes":
            self._send_json(list_archetypes())
            return

        if parsed.path == "/api/job-status":
            qs = parse_qs(parsed.query)
            jid = (qs.get("job_id") or [""])[0]
            with _JOBS_LOCK:
                job = _JOBS.get(jid)
                if not job:
                    self._send_json({"error": "Job not found"}, 404)
                    return
                self._send_json(job)
            return

        if parsed.path == "/api/file":
            qs = parse_qs(parsed.query)
            fpath = os.path.abspath((qs.get("path") or [""])[0])
            inline = (qs.get("inline") or ["0"])[0] == "1"
            if not fpath.startswith(_WORKSPACE_ROOT) or not os.path.isfile(fpath):
                self._send_json({"error": "Access denied or file missing"}, 403)
                return
            ext = os.path.splitext(fpath)[1].lower()
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".csv": "text/csv; charset=utf-8",
                ".yaml": "text/yaml; charset=utf-8",
                ".jpg": "image/jpeg",
                ".png": "image/png",
            }.get(ext, "application/octet-stream")
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if not inline and ext in (".csv", ".yaml"):
                self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(fpath)}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        body = self._read_body()

        if parsed.path == "/api/upload-data":
            try:
                data = json.loads(body.decode("utf-8"))
                os.makedirs(os.path.join(_WORKSPACE_ROOT, "uploads"), exist_ok=True)
                safe_name = f"{int(time.time())}_{os.path.basename(data['filename'])}"
                dst = os.path.join(_WORKSPACE_ROOT, "uploads", safe_name)
                with open(dst, "wb") as f:
                    f.write(base64.b64decode(data["content_b64"]))
                from .triage import load_occurrence_dataframe
                df = load_occurrence_dataframe(dst)
                self._send_json({"server_path": dst, "rows": len(df)})
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        if parsed.path == "/api/fetch-gbif":
            try:
                data = json.loads(body.decode("utf-8"))
                sp = str(data["species"]).strip()
                lim = int(data.get("limit") or 300)
                os.makedirs(os.path.join(_WORKSPACE_ROOT, "uploads"), exist_ok=True)
                slug = sp.lower().replace(" ", "_")
                dst = os.path.join(_WORKSPACE_ROOT, "uploads", f"{int(time.time())}_{slug}_gbif.csv")
                df = fetch_gbif_occurrences(sp, limit=lim, output_csv=dst)
                self._send_json({"server_path": dst, "rows": len(df)})
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        if parsed.path == "/api/draft-prior":
            try:
                data = json.loads(body.decode("utf-8"))
                cfg = LLMConfig.from_env_or_args(
                    provider=data.get("provider", "openrouter"),
                    model=data.get("model", ""),
                    api_key=data.get("api_key", ""),
                    base_url=data.get("base_url", ""),
                )
                if not cfg.api_key and cfg.provider != "openai_compatible":
                    self._send_json({"error": "Missing API Key in Step 1."}, 400)
                    return
                client = MultimodalLLMClient(cfg)
                prior = draft_prior_with_llm(
                    species_name=data["species"],
                    llm_client=client,
                    user_field_notes=data.get("field_notes", ""),
                )
                self._send_json(prior.to_dict())
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        if parsed.path == "/api/prior-to-yaml":
            data = json.loads(body.decode("utf-8"))
            prior = HabitatPrior.from_dict(data)
            txt = yaml.safe_dump(prior.to_dict(), allow_unicode=True, sort_keys=False)
            raw = txt.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/yaml; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/yaml-to-prior":
            try:
                txt = body.decode("utf-8")
                obj = yaml.safe_load(txt) or {}
                prior = HabitatPrior.from_dict(obj)
                self._send_json(prior.to_dict())
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        if parsed.path == "/api/start-run":
            try:
                data = json.loads(body.decode("utf-8"))
                llm_d = data.get("llm") or {}
                cfg = LLMConfig.from_env_or_args(
                    provider=llm_d.get("provider", "openrouter"),
                    model=llm_d.get("model", ""),
                    api_key=llm_d.get("api_key", ""),
                    base_url=llm_d.get("base_url", ""),
                )
                if not cfg.api_key and cfg.provider != "openai_compatible":
                    self._send_json({"error": "Missing API Key! Please provide an API Key in Step 1."}, 400)
                    return

                prior = HabitatPrior.from_dict(data.get("prior") or {})
                job_id = uuid.uuid4().hex[:10]
                out_dir = os.path.join(_WORKSPACE_ROOT, f"job_{int(time.time())}_{job_id}")
                prefix = (prior.species or "habgeo").lower().replace(" ", "_")

                opts = PipelineRunOptions(
                    input_path=data["input_path"],
                    output_dir=out_dir,
                    prefix=prefix,
                    workers=int(data.get("workers") or 8),
                    max_rounds=int(data.get("max_rounds") or 3),
                    min_confidence=float(data.get("min_confidence") or 0.0),
                    cache_dir=os.path.join(_WORKSPACE_ROOT, "shared_cache"),
                )

                with _JOBS_LOCK:
                    _JOBS[job_id] = {
                        "job_id": job_id,
                        "state": "running",
                        "message": "Initializing HabGeo pipeline...",
                        "total_rows": 0,
                        "unique_tasks": 0,
                        "completed_tasks": 0,
                        "accepted_so_far": 0,
                        "latest_item": None,
                        "summary": None,
                    }

                def _bg():
                    try:
                        pipe = HabGeoPipeline(llm_config=cfg, prior=prior)

                        def _cb(ev: Dict[str, Any]):
                            with _JOBS_LOCK:
                                jb = _JOBS[job_id]
                                jb["message"] = ev.get("message", "")
                                jb["total_rows"] = ev.get("total_rows", jb["total_rows"])
                                jb["unique_tasks"] = ev.get("unique_tasks", jb["unique_tasks"])
                                jb["completed_tasks"] = ev.get("completed_tasks", jb["completed_tasks"])
                                jb["accepted_so_far"] = ev.get("accepted_so_far", jb["accepted_so_far"])
                                li = ev.get("latest_item")
                                if li and li.get("sat_image") and os.path.exists(li["sat_image"]):
                                    jb["latest_item"] = {
                                        "record_id": li.get("record_id"),
                                        "accepted": li.get("accepted"),
                                        "note": li.get("note"),
                                        "sat_url": f"/api/file?path={li['sat_image']}&inline=1",
                                        "cnt_url": f"/api/file?path={li['contour_image']}&inline=1",
                                    }

                        summary = pipe.run(opts, progress_callback=_cb)
                        with _JOBS_LOCK:
                            _JOBS[job_id]["state"] = "done"
                            _JOBS[job_id]["summary"] = summary
                    except Exception as exc:
                        with _JOBS_LOCK:
                            _JOBS[job_id]["state"] = "error"
                            _JOBS[job_id]["error"] = str(exc)

                threading.Thread(target=_bg, daemon=True).start()
                self._send_json({"job_id": job_id})
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        self._send_json({"error": "Unknown endpoint"}, 404)


def launch_web_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True):
    os.makedirs(_WORKSPACE_ROOT, exist_ok=True)
    url = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), _HabGeoWebHandler)
    print(f"HabGeo Visual Workbench is running at: {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HabGeo Web Workbench.")
        server.server_close()
