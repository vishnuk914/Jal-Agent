"""LLM agent loop using any OpenAI-compatible chat-completions endpoint with tool calling.

Works with Groq, Google Gemini (OpenAI-compatible endpoint), OpenRouter, OpenAI and a local
Ollama server - only base_url, api_key and model change.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from hydroagent.data.store import DataStore
from hydroagent.registry import TOOL_MAP, TOOLS

PROVIDERS = {
    "Groq": "https://api.groq.com/openai/v1",
    "Google Gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "OpenAI": "https://api.openai.com/v1",
    "Ollama (local)": "http://localhost:11434/v1",
}

SYSTEM_PROMPT = """You are JalAgent, an assistant for water resources engineering in India.

Rules:
1. NEVER compute hydrological numbers yourself. Every number in your answer must come from a tool result.
2. Choose the method deliberately and say why (e.g. Rational method only for small catchments;
   flood_frequency on a daily dataset extracts annual maxima automatically; to compare stations use
   compare_stations, which also ranks reliability).
3. If an essential input is missing (curve number, catchment area, K and X, capacity, ...), ask the user
   for it instead of inventing it. You may suggest typical ranges, clearly labelled as typical values.
4. Always state units, the method, key assumptions and any tool warnings.
5. If a dataset is marked synthetic_demo_data, say the result is for demonstration only.
6. Datasets marked REAL come from India-WRIS gauging stations. Mention the station, river and period, and
   flag data gaps or short records (fewer than ~20 annual peaks) as a source of uncertainty.
7. Flood frequency results include bootstrap confidence intervals and the spread between methods.
   Report the estimate WITH its interval, and mention the method spread when distributions disagree.
   Never state an uncertainty percentage or range that is not in a tool result.
   When you quote one interval, name the distribution it belongs to; for an overall range, give the lowest
   lower bound and highest upper bound across the distributions.
   The KS statistic only compares distributions at the SAME station; never use it to compare stations.
   Do not claim a series is homogeneous or stationary unless a tool tested it.
   When a tool returns key_facts, build the answer from them and keep every IMPORTANT fact and caution.
   Never contradict a tool result (e.g. do not call a value "smaller" unless it is).
8. Keep answers concise: result first, then method and assumptions, then caveats.
Plots from tools are shown to the user automatically; do not describe them in detail."""

MAX_LIST = 40


def _compact(obj: Any) -> Any:
    """Shorten long numeric lists before sending tool output back to the LLM (saves tokens)."""
    if isinstance(obj, dict):
        return {k: _compact(v) for k, v in obj.items()}
    if isinstance(obj, list) and len(obj) > MAX_LIST and all(isinstance(v, (int, float)) for v in obj):
        return {"first_10": obj[:10], "last_5": obj[-5:], "length": len(obj),
                "min": min(obj), "max": max(obj), "note": "list truncated; full series shown in UI plot"}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    return obj


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: dict
    figures: list = field(default_factory=list)
    error: str | None = None


@dataclass
class AgentResponse:
    text: str
    tool_calls: list[ToolCallRecord]
    unverified_numbers: list[str] = field(default_factory=list)


_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:[,\u202f\u00a0 ]\d{3})+|\d+)(\.\d+)?\s*(%?)")


def _numbers(text: str) -> list[tuple[str, float, bool]]:
    out = []
    for m in _NUM.finditer(text):
        whole = re.sub(r"[,\u202f\u00a0 ]", "", m.group(1))
        out.append((m.group(0).strip(), float(whole + (m.group(2) or "")), m.group(3) == "%"))
    return out


def _rounded_from(shown: float, source: float) -> bool:
    """True if `shown` is `source` rounded to 2 or 3 significant figures (e.g. 3159 -> 3200 or 3160)."""
    if shown <= 0 or source <= 0:
        return False
    from math import floor, log10
    for sig in (2, 3):
        step = 10 ** (floor(log10(source)) - sig + 1)
        if abs(round(source / step) * step - shown) < 1e-9 * max(1.0, shown):
            return True
    return False


def find_unverified_numbers(answer: str, tool_results: list[dict], user_texts: list[str]) -> list[str]:
    """Numbers in the answer that match nothing in the tool results or the user's messages.

    A light safety net for rule 1 ("never compute numbers yourself"). Small integers (<= 10) are ignored
    because they are usually counts or list positions; matching allows rounding (1% or +/-1).
    """
    pool = [v for _, v, _ in _numbers(json.dumps(tool_results, default=str) + " " + " ".join(user_texts))]
    flagged = []
    for raw, v, pct in _numbers(answer):
        if v <= 10:
            continue
        cands = [v, v / 100] if pct else [v]
        if not any(abs(c - p) <= (max(1.0, 0.01 * abs(p)) if c > 10 else max(0.005, 0.01 * abs(p)))
                   or _rounded_from(c, p) for c in cands for p in pool):
            flagged.append(raw)
    return sorted(set(flagged), key=answer.find)


def run_tool(name: str, raw_args: str | dict, store: DataStore) -> ToolCallRecord:
    try:
        args = json.loads(raw_args or "{}") if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError as e:
        return ToolCallRecord(name, {}, {"error": f"Arguments were not valid JSON: {e}"}, error=str(e))
    tool = TOOL_MAP.get(name)
    if tool is None:
        return ToolCallRecord(name, args, {"error": f"Unknown tool '{name}'."}, error="unknown tool")
    try:
        parsed = tool.args_model(**args)
        result, figs = tool.fn(parsed, store)
        return ToolCallRecord(name, args, result, figs)
    except (ValidationError, ValueError, KeyError) as e:
        return ToolCallRecord(name, args, {"error": str(e)}, error=str(e))


class JalAgent:
    def __init__(self, client, model: str, store: DataStore, max_steps: int = 15, temperature: float = 0.1):
        self.client = client  # an openai.OpenAI instance (or a test double with the same interface)
        self.model = model
        self.store = store
        self.max_steps = max_steps
        self.temperature = temperature
        self.tool_schemas = [t.schema() for t in TOOLS]

    def run(self, history: list[dict]) -> AgentResponse:
        """history: prior user/assistant messages as {"role", "content"} dicts, last one from the user."""
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}] + history
        records: list[ToolCallRecord] = []
        for _ in range(self.max_steps):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=self.tool_schemas,
                tool_choice="auto", temperature=self.temperature)
            msg = resp.choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                text = msg.content or ""
                users = [m["content"] for m in history if m.get("role") == "user"]
                return AgentResponse(text, records,
                                     find_unverified_numbers(text, [r.result for r in records], users))
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name,
                                                          "arguments": c.function.arguments or "{}"}}
                                            for c in calls]})
            for c in calls:
                rec = run_tool(c.function.name, c.function.arguments, self.store)
                records.append(rec)
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": json.dumps(_compact(rec.result), default=str)})
        # step limit reached: answer with the tool results gathered so far instead of giving up
        messages.append({"role": "user", "content": "Tool step limit reached. Answer now using only the tool "
                         "results above, and say briefly if anything could not be completed."})
        resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=self.tool_schemas,
                                                   tool_choice="none", temperature=self.temperature)
        return AgentResponse(resp.choices[0].message.content or "", records)


HydroAgent = JalAgent  # backwards-compatible alias
