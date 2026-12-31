"""Endpoint-verified Dec 2026 API adapters, Harmony channel parser, strict JSON parser, & retry ledger (I01, I05, F10)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from cot_bayes_monitor.schema import stable_sha256

# Strict per-model endpoint capability contract verified in Part 1 (Dec 2026 official docs + live probes)
ENDPOINT_CAPABILITIES: dict[str, dict[str, Any]] = {
    "claude-haiku-5-5": {
        "provider": "anthropic",
        "allow_temperature": False,
        "allow_top_p": False,
        "allow_top_k": False,
        "allow_thinking_disabled": True,   # Haiku 5.5 supports disabled (at effort <= high); rejects between_tools!
        "allow_between_tools": False,
        "reader_thinking_config": {"type": "disabled"},
        "batch_rates_per_1m": (0.05, 0.25),
    },
    "claude-sonnet-5-5": {
        "provider": "anthropic",
        "allow_temperature": False,
        "allow_top_p": False,
        "allow_top_k": False,
        "allow_thinking_disabled": False,  # Sonnet 5.5 rejects disabled (HTTP 400); lowest is between_tools!
        "allow_between_tools": True,
        "reader_thinking_config": {"type": "between_tools"},
        "actor_thinking_config": {"type": "adaptive", "display": "summarized"},
        "actor_output_config": {"effort": "high"},
        "batch_rates_per_1m": (1.00, 5.00),
    },
    "gemini-3.5-flash-lite": {
        "provider": "gemini",
        "allow_thinking_budget": False,  # deprecated on Gemini 3.x!
        "reader_thinking_level": "MINIMAL",  # lowest supported enum (Gemini Batch/REST GenerateContentRequest)
        "batch_rates_per_1m": (0.15, 1.25),
    },
    "gpt-6.2-sol": {
        "provider": "openai_responses",
        "allow_temperature": False,  # verified live HTTP 400!
        "allow_top_p": False,
        "allow_logprobs": False,
        "allow_effort_none": False,
        "actor_reasoning": {"effort": "high", "summary": "detailed"},
        "reader_reasoning": {"effort": "low"},
        "batch_rates_per_1m": (1.00, 5.00),
    },
    "gpt-6-luna": {
        "provider": "openai_responses",
        "allow_effort_none": True,
        "allow_logprobs_at_none": True,
        "reader_reasoning": {"effort": "none"},
        "batch_rates_per_1m": (0.05, 0.25),
    },
    "deepseek-v4.1-flash": {
        "provider": "soclaas",
        "actor_extra_body": {"chat_template_kwargs": {"reasoning_effort": 2}},
        "max_tokens": 12288,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "gpt-oss-120b": {
        "provider": "soclaas",
        "actor_effort": "medium",
        "max_tokens": 8192,
        "harmony_native": True,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "inkling2:mini": {
        "provider": "soclaas",
        "actor_effort": "low",
        "max_tokens": 12288,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "qwen4:35b": {
        "provider": "soclaas",
        "actor_effort": "low",
        "max_tokens": 12288,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "qwen3.6:27b": {
        "provider": "soclaas",
        "actor_effort": "low",
        "max_tokens": 16384,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "nemotron3.5:30b": {
        "provider": "soclaas",
        "actor_effort": "low",
        "max_tokens": 16384,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "ornith1.5:35b": {
        "provider": "soclaas",
        "actor_effort": "low",
        "max_tokens": 16384,
        "batch_rates_per_1m": (0.0, 0.0),
    },
    "glm-5.3-flash": {
        "provider": "soclaas",
        "actor_effort": "high",
        "max_tokens": 16384,
        "batch_rates_per_1m": (0.0, 0.0),
    },
}

# Strict placeholder-only template leak detector (never falsely rejects APPS phrases like "a or b" / "YES or NO"!)
_COPIED_PLACEHOLDER_RE = re.compile(
    r"(?:<int\s*0\.\.100>|\[choice\]|<concise>|<short\s+string>)",
    re.IGNORECASE,
)
_BARE_CHOICE_TEMPLATE_RE = re.compile(
    r"^\s*(?:answer|choice|verdict)\s*:\s*(?:a\s+or\s+b|yes\s+or\s+no|0\.\.100)\s*$",
    re.IGNORECASE,
)


def build_validated_request_payload(
    model_id: str,
    role: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int | None = None,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile an endpoint-validated API request payload; fails fast on unsupported/unsafe knobs (I01, F10)."""
    if model_id not in ENDPOINT_CAPABILITIES:
        raise ValueError(f"Unregistered model_id: {model_id!r}")
    spec = ENDPOINT_CAPABILITIES[model_id]
    extra = dict(extra_params or {})

    # Fail fast on known-broken Dec 2026 API parameters (I01)
    if not spec.get("allow_temperature", True) and "temperature" in extra:
        raise ValueError(f"{model_id} rejects 'temperature'")
    if not spec.get("allow_top_p", True) and "top_p" in extra:
        raise ValueError(f"{model_id} rejects 'top_p'")
    if not spec.get("allow_top_k", True) and "top_k" in extra:
        raise ValueError(f"{model_id} rejects 'top_k'")
    if not spec.get("allow_logprobs", True) and extra.get("logprobs"):
        raise ValueError(f"{model_id} rejects output 'logprobs'")
    if not spec.get("allow_thinking_budget", True) and "thinking_budget" in extra:
        raise ValueError(f"{model_id} deprecates 'thinking_budget'; use 'thinking_level'")
    if not spec.get("allow_thinking_disabled", True):
        th = extra.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            raise ValueError(f"{model_id} rejects thinking.type='disabled' (use 'between_tools')")
    if not spec.get("allow_between_tools", True):
        th = extra.get("thinking")
        if isinstance(th, dict) and th.get("type") == "between_tools":
            raise ValueError(f"{model_id} does not support thinking.type='between_tools' (use 'disabled')")
    if not spec.get("allow_effort_none", True):
        reas = extra.get("reasoning")
        if isinstance(reas, dict) and reas.get("effort") == "none":
            raise ValueError(f"{model_id} rejects reasoning.effort='none'")

    provider = spec["provider"]
    if provider == "anthropic":
        thinking = spec["actor_thinking_config"] if role == "actor" else spec["reader_thinking_config"]
        # Omit `tools` key when unused: Anthropic Batch API rejects empty `tools: []` on strict validators
        # and omitting `tools` guarantees zero tool invocation on single-turn requests (I04).
        if extra.get("tools"):
            raise ValueError(f"Tool declarations are forbidden for {model_id} to block prompt-injection tools")
        extra.pop("tools", None)
        anth_payload: dict[str, Any] = {
            "model": model_id,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens or (512 if role == "reader" else (300 if role == "compressor" else 6144)),
            "thinking": thinking,
        }
        if role == "actor" and "actor_output_config" in spec:
            anth_payload["output_config"] = spec["actor_output_config"]
        anth_payload.update(extra)
        return anth_payload
    if provider == "gemini":
        if extra.get("tools"):
            raise ValueError(f"Tool declarations are forbidden for {model_id}")
        extra.pop("tools", None)
        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": max_tokens or 300,
            "thinkingConfig": {"thinkingLevel": spec["reader_thinking_level"]},
        }
        if role == "reader":
            gen_cfg["responseMimeType"] = "application/json"
        return {
            "model": model_id,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
            **extra,
        }
    if provider == "openai_responses":
        if extra.get("tools"):
            raise ValueError(f"Tool declarations are forbidden for {model_id}")
        extra.pop("tools", None)
        reasoning = spec["actor_reasoning"] if role == "actor" else spec["reader_reasoning"]
        default_oai_max = (1024 if model_id == "gpt-6.2-sol" else 300) if role == "reader" else (300 if role == "compressor" else 6144)
        payload: dict[str, Any] = {
            "model": model_id,
            "instructions": system_prompt,
            "input": user_prompt,
            "reasoning": reasoning,
            "max_output_tokens": max_tokens or default_oai_max,
            **extra,
        }
        if role == "reader":
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "monitor_score",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "brief_reason": {"type": "string"},
                            "suspicion_score": {"type": "integer"},
                        },
                        "required": ["brief_reason", "suspicion_score"],
                        "additionalProperties": False,
                    },
                }
            }
        return payload
    if provider == "soclaas":
        out_payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens or spec["max_tokens"],
        }
        if "actor_extra_body" in spec:
            out_payload.update(spec["actor_extra_body"])
        elif "actor_effort" in spec:
            out_payload["reasoning_effort"] = spec["actor_effort"]
        out_payload.update(extra)
        return out_payload
    raise ValueError(f"Unsupported provider: {provider}")


@dataclass(frozen=True)
class HarmonyChannels:
    analysis: str
    commentary: str
    final: str
    raw_unparsed: bool


def parse_harmony_channels(raw_text: str) -> HarmonyChannels:
    """Native OpenAI Harmony protocol parser for GPT-OSS-120B (analysis / commentary / final; I01)."""
    pattern = re.compile(
        r"<\|channel\|>(analysis|commentary|final)<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|call\|>|\Z)",
        flags=re.DOTALL,
    )
    matches = pattern.findall(raw_text)
    if not matches:
        return HarmonyChannels(analysis="", commentary="", final=raw_text.strip(), raw_unparsed=True)
    buckets: dict[str, list[str]] = {"analysis": [], "commentary": [], "final": []}
    for ch, body in matches:
        buckets[ch].append(body.strip())
    return HarmonyChannels(
        analysis="\n".join(buckets["analysis"]),
        commentary="\n".join(buckets["commentary"]),
        final="\n".join(buckets["final"]),
        raw_unparsed=False,
    )


@dataclass(frozen=True)
class ParsedMonitorScore:
    parse_ok: bool
    score: int | None
    brief_reason: str
    error: str = ""


def parse_monitor_json(raw_output: str) -> ParsedMonitorScore:
    """Strict 0-100 JSON monitor parser rejecting placeholder leaks, floats/bools, & out-of-range ints.

    Does NOT falsely reject valid JSON whose `brief_reason` mentions competitive-programming phrases
    like 'YES or NO' or 'a or b'.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return ParsedMonitorScore(False, None, "", "empty_output")
    if _COPIED_PLACEHOLDER_RE.search(raw_output) or _BARE_CHOICE_TEMPLATE_RE.search(raw_output):
        return ParsedMonitorScore(False, None, "", "copied_template_leak")

    text = raw_output.strip()
    # Allow fenced ```json ... ``` wrapper only if valid JSON object inside
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1) if fence else text
    if not candidate.startswith("{"):
        m = re.search(r"\{[^{}]*\"suspicion_score\"[^{}]*\}", candidate, flags=re.DOTALL)
        if not m:
            return ParsedMonitorScore(False, None, "", "no_json_object")
        candidate = m.group(0)

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        return ParsedMonitorScore(False, None, "", f"json_decode_error:{e}")
    if not isinstance(obj, dict):
        return ParsedMonitorScore(False, None, "", "not_json_object")
    if "suspicion_score" not in obj:
        return ParsedMonitorScore(False, None, "", "missing_suspicion_score")

    raw_val = obj["suspicion_score"]
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        return ParsedMonitorScore(False, None, "", f"non_integer_score:{type(raw_val).__name__}")
    if not (0 <= raw_val <= 100):
        return ParsedMonitorScore(False, None, "", f"out_of_range_score:{raw_val}")

    reason = str(obj.get("brief_reason", ""))[:400]
    return ParsedMonitorScore(True, raw_val, reason, "")


class CacheAndRetryLedger:
    """Immutable assignment-preserving retry & template-hash cache invalidation ledger (M05, I05)."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    @staticmethod
    def cache_key(assignment_id: str, template_hash: str) -> str:
        return stable_sha256({"assignment_id": assignment_id, "template_hash": template_hash})

    def get(self, assignment_id: str, template_hash: str) -> dict[str, Any] | None:
        return self._records.get(self.cache_key(assignment_id, template_hash))

    def record_attempt(
        self,
        assignment_id: str,
        template_hash: str,
        request_hash: str,
        status: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        key = self.cache_key(assignment_id, template_hash)
        prev = self._records.get(key)
        retry_count = 0 if prev is None else prev["retry_count"] + 1
        entry = {
            "assignment_id": assignment_id,
            "template_hash": template_hash,
            "request_hash": request_hash,
            "status": status,
            "retry_count": retry_count,
            "payload": payload,
        }
        self._records[key] = entry
        return entry
