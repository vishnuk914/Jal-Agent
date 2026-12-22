"""Export and import of chat sessions and datasets (kept separate from the UI so it can be tested)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

SESSION_FORMAT = "jalagent-session"
SESSION_VERSION = 1
MAX_SESSION_BYTES = 5_000_000
MAX_MESSAGES = 200


def _clean_tool(t: dict) -> dict:
    """Keep only JSON-safe parts of a tool call (Plotly figures are dropped)."""
    return {"name": str(t.get("name", "")), "arguments": t.get("arguments", {}),
            "result": t.get("result", {}), "error": t.get("error")}


def session_to_json(messages: list[dict], app_name: str = "JalAgent") -> str:
    payload = {
        "format": SESSION_FORMAT,
        "version": SESSION_VERSION,
        "app": app_name,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "messages": [{"role": m["role"], "content": m.get("content", ""),
                      "tools": [_clean_tool(t) for t in m.get("tools", [])],
                      "unverified": list(m.get("unverified", []))} for m in messages],
    }
    return json.dumps(payload, indent=2, default=str)


def session_from_json(raw: bytes | str) -> list[dict]:
    """Parse and validate a saved session. Raises ValueError with a readable message if it is not valid."""
    if isinstance(raw, bytes):
        if len(raw) > MAX_SESSION_BYTES:
            raise ValueError("Session file is too large (limit 5 MB).")
        raw = raw.decode("utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Not a valid JSON file: {e}") from e
    if not isinstance(data, dict) or data.get("format") != SESSION_FORMAT:
        raise ValueError("This is not a JalAgent session file.")
    msgs = data.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("The session file contains no messages.")
    out = []
    for m in msgs[:MAX_MESSAGES]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        tools = [_clean_tool(t) for t in m.get("tools", []) if isinstance(t, dict)]
        for t in tools:
            t["figures"] = []
        out.append({"role": m["role"], "content": str(m.get("content", "")), "tools": tools,
                     "unverified": [str(u) for u in m.get("unverified", [])]})
    if not out:
        raise ValueError("The session file contains no valid messages.")
    return out


def chat_to_markdown(messages: list[dict], app_name: str = "JalAgent") -> str:
    """A readable report of the conversation: questions, answers, tools used and key facts."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# {app_name} analysis report", "", f"_Exported {now}. Numbers come from tested hydrology "
             "tools; estimates are for learning and screening, not for design use._", ""]
    q = 0
    for m in messages:
        if m["role"] == "user":
            q += 1
            lines += [f"## Question {q}", "", m.get("content", ""), ""]
            continue
        tools = m.get("tools", [])
        if tools:
            lines.append("**Tools used:** " + ", ".join(f"`{t.get('name')}`" for t in tools))
            lines.append("")
        facts = [f for t in tools for f in (t.get("result") or {}).get("key_facts", [])]
        if facts:
            lines += ["**Key facts computed by the tools:**", ""] + [f"- {f}" for f in facts] + [""]
        lines += ["### Answer", "", m.get("content", ""), ""]
        if m.get("unverified"):
            lines += ["> ⚠️ Number check: these values did not match any tool result: "
                      + ", ".join(m["unverified"]), ""]
    return "\n".join(lines)


def dataset_to_csv(series: pd.Series, units: str = "") -> str:
    name = series.index.name or ("date" if isinstance(series.index, pd.DatetimeIndex) else "index")
    col = f"value_{units}".replace("/", "_per_").replace(" ", "_") if units else "value"
    return series.rename(col).rename_axis(name).to_csv()
