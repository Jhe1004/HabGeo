# -*- coding: utf-8 -*-
"""
Unified Multimodal LLM Client (`habgeo.llm_client`).

Supports user-supplied API credentials out of the box with zero heavy SDK bloat:
  - OpenRouter (`provider="openrouter"`, e.g. `google/gemini-2.5-pro`, `qwen/qwen3-vl-235b-a22b-instruct`, `openai/gpt-4o`)
  - Google Official Gemini REST API (`provider="gemini"`, e.g. `gemini-2.5-pro`, `gemini-2.5-flash`)
  - Alibaba DashScope / Bailian (`provider="dashscope"`, OpenAI-compatible endpoint)
  - Any OpenAI-compatible endpoint (`provider="openai_compatible"`, e.g. OpenAI, DeepSeek, Moonshot, local vLLM / Ollama)

Automatically handles thread-local HTTP connection pooling, exponential backoff retries,
and reasoning/thinking models that emit `reasoning_content` before final JSON output.
"""

from __future__ import annotations

import os
import re
import json
import time
import base64
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import requests


PROVIDER_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "openai_compatible": "https://api.openai.com/v1/chat/completions",
}


@dataclass
class LLMConfig:
    provider: str = "openrouter"  # "openrouter" | "gemini" | "dashscope" | "openai" | "openai_compatible"
    model: str = "qwen/qwen3-vl-235b-a22b-instruct"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.0
    timeout_s: float = 90.0
    max_retries: int = 4

    @classmethod
    def from_env_or_args(
        cls,
        provider: str = "openrouter",
        model: str = "",
        api_key: str = "",
        base_url: str = "",
    ) -> "LLMConfig":
        prov = (provider or os.environ.get("HABGEO_PROVIDER") or "openrouter").strip().lower()
        key = (
            api_key
            or os.environ.get("HABGEO_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        default_models = {
            "openrouter": "qwen/qwen3-vl-235b-a22b-instruct",
            "gemini": "gemini-2.5-pro",
            "dashscope": "qwen-vl-max",
            "openai": "gpt-4o",
            "openai_compatible": "qwen-vl-max",
        }
        mdl = (model or os.environ.get("HABGEO_MODEL") or default_models.get(prov, "gpt-4o")).strip()
        burl = (base_url or os.environ.get("HABGEO_BASE_URL") or "").strip()
        return cls(provider=prov, model=mdl, api_key=key, base_url=burl)


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", str(raw_text), flags=re.I).strip()
    # Try direct parse first
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Find outermost balanced {...} or last JSON block
    candidates = []
    depth = 0
    start_idx = -1
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    candidates.append(cleaned[start_idx : idx + 1])
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


class MultimodalLLMClient:
    """Thread-safe multimodal JSON client supporting images + text across major VLM APIs."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._tls = threading.local()
        self.call_count = 0
        self._stat_lock = threading.Lock()

    def _session(self) -> requests.Session:
        if not hasattr(self._tls, "session"):
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return self._tls.session

    def _resolve_openai_url(self) -> str:
        if self.config.base_url:
            u = self.config.base_url.rstrip("/")
            if not u.endswith("/chat/completions"):
                u = u + "/chat/completions"
            return u
        return PROVIDER_BASE_URLS.get(self.config.provider, PROVIDER_BASE_URLS["openrouter"])

    @staticmethod
    def _encode_image(path: str) -> tuple[str, str]:
        mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return mime, b64

    def chat_json(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        max_tokens: int = 320,
    ) -> Optional[Dict[str, Any]]:
        with self._stat_lock:
            self.call_count += 1

        if self.config.provider == "gemini" and not self.config.base_url:
            return self._call_google_gemini_native(prompt, image_paths=image_paths, max_tokens=max_tokens)
        return self._call_openai_compatible(prompt, image_paths=image_paths, max_tokens=max_tokens)

    def _call_google_gemini_native(
        self,
        prompt: str,
        image_paths: Optional[List[str]],
        max_tokens: int,
    ) -> Optional[Dict[str, Any]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.model}:generateContent?key={self.config.api_key}"
        )
        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for ip in image_paths or []:
            mime, b64 = self._encode_image(ip)
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": max(max_tokens, 1024),
                "responseMimeType": "application/json",
            },
        }
        sess = self._session()
        for attempt in range(self.config.max_retries):
            try:
                resp = sess.post(url, json=payload, timeout=self.config.timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    if cands:
                        p_list = cands[0].get("content", {}).get("parts", [])
                        txt = "".join(p.get("text", "") for p in p_list if not p.get("thought"))
                        parsed = _extract_json_object(txt)
                        if parsed is not None:
                            return parsed
                elif resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(12.0, 2.0 * (attempt + 1)))
                    continue
            except Exception:
                pass
            time.sleep(1.2 * (attempt + 1))
        return None

    def _call_openai_compatible(
        self,
        prompt: str,
        image_paths: Optional[List[str]],
        max_tokens: int,
    ) -> Optional[Dict[str, Any]]:
        url = self._resolve_openai_url()
        if image_paths:
            content: Any = [{"type": "text", "text": prompt}]
            for ip in image_paths:
                mime, b64 = self._encode_image(ip)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                })
        else:
            content = prompt

        # Reasoning models (e.g., kimi-k2.5/k3, gemini-thinking, o1/o3/qvq) need higher token budget
        mdl_low = self.config.model.lower()
        is_thinking = any(k in mdl_low for k in ("thinking", "kimi", "reasoner", "qvq", "o1", "o3", "o4", "r1"))
        eff_tokens = max(max_tokens, 1400) if is_thinking else max_tokens

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": eff_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/habgeo/habgeo",
            "X-Title": "HabGeo",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        sess = self._session()
        for attempt in range(self.config.max_retries):
            try:
                resp = sess.post(url, json=payload, headers=headers, timeout=self.config.timeout_s)
                if resp.status_code == 200:
                    msg = resp.json()["choices"][0]["message"]
                    txt = msg.get("content") or ""
                    if isinstance(txt, list):
                        txt = "".join(p.get("text", "") for p in txt if isinstance(p, dict))
                    parsed = _extract_json_object(str(txt))
                    if parsed is not None:
                        return parsed
                    # Fallback if JSON was emitted at end of reasoning field
                    rc = msg.get("reasoning") or msg.get("reasoning_content") or ""
                    parsed_r = _extract_json_object(str(rc))
                    if parsed_r is not None:
                        return parsed_r
                elif resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(12.0, 2.0 * (attempt + 1)))
                    continue
            except Exception:
                pass
            time.sleep(1.2 * (attempt + 1))
        return None
