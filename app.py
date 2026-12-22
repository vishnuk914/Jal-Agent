"""JalAgent - Streamlit app.

Run locally:   streamlit run app.py
Deploy:        see README.md (Streamlit Community Cloud, key stored in Secrets).
"""
from __future__ import annotations

import json
from datetime import datetime

import streamlit as st
from openai import OpenAI

import plotly.graph_objects as go

from hydroagent import APP_NAME
from hydroagent.agent import PROVIDERS, JalAgent
from hydroagent.export import chat_to_markdown, dataset_to_csv, session_from_json, session_to_json
from hydroagent.registry import TOOLS
from hydroagent.data.store import default_store, read_csv_series

st.set_page_config(page_title=f"{APP_NAME} · AI for Indian rivers", page_icon="💧", layout="wide")

GITHUB_URL = "https://github.com/vishnuk914/Jal-Agent"

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .hero {background: linear-gradient(120deg, #0b3d5c 0%, #0e7490 55%, #22a6b3 100%);
         color: #fff; border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;}
  .hero h1 {color: #fff; font-size: 2.4rem; margin: 0 0 6px 0; padding: 0;}
  .hero p {color: #e6f6f8; font-size: 1.05rem; margin: 0 0 14px 0; max-width: 760px;}
  .badge {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.35);
          color: #fff; border-radius: 999px; padding: 4px 12px; margin: 4px 6px 0 0; font-size: .85rem;}
  .card {background: #fff; border: 1px solid #e3eef2; border-radius: 14px; padding: 14px 16px; margin-bottom: 10px;
         box-shadow: 0 1px 3px rgba(11,61,92,.06);}
  .card h4 {margin: 0 0 2px 0; color: #0b3d5c; font-size: 1.05rem;}
  .card .river {color: #5b7a88; font-size: .9rem;}
  .card .stats {margin: 8px 0 6px 0; font-size: .92rem; color: #1f3b47;}
  .card .note {font-size: .82rem; color: #5b7a88;}
  .tag {display: inline-block; border-radius: 6px; padding: 1px 8px; font-size: .75rem; font-weight: 600; margin-left: 6px;}
  .tag-ok {background: #dcfce7; color: #166534;} .tag-warn {background: #fef3c7; color: #92400e;}
  .tag-bad {background: #fee2e2; color: #991b1b;}
  .section-title {font-weight: 700; color: #0b3d5c; margin: 6px 0 4px 0;}
  .footer {color: #7b919b; font-size: .85rem; text-align: center; margin-top: 28px;}
  div[data-testid="stButton"] button {justify-content: flex-start; text-align: left; height: auto;}
  div[data-testid="stButton"] button * {white-space: normal !important; overflow: visible !important;
                                        text-overflow: clip !important; text-align: left;}
  div[data-testid="stMetric"] {background: #f0f7fa; border-radius: 12px; padding: 10px 14px;}
</style>
""", unsafe_allow_html=True)

MAX_QUESTIONS_PER_SESSION = 25
EXAMPLES = {
    "🌊 Real Kerala river data": [
        "What datasets are available?",
        "Describe the real Arangali station data: period, gaps, average flow and the biggest flood.",
        "How does the August 2018 Kerala flood peak at Arangali compare with the estimated 100-year flood?",
        "Compare the 100-year flood estimates at arangali, thumpamon and kondazhy. Which is most reliable?",
    ],
    "🧮 Engineering calculations": [
        "A 150 mm storm falls on a catchment with CN 75 under wet conditions. How much runoff is generated?",
        "Route this inflow through a reach with K = 12 h, X = 0.2, dt = 6 h: 10, 20, 50, 60, 55, 45, 35, 27, 20, 15, 13, 11, 10",
        "Convert the daily flow to monthly volumes in MCM and simulate a 200 MCM reservoir with 30 MCM monthly demand.",
        "How much runoff does a 100 mm storm produce?",
    ],
}


def secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, default)
    except Exception:  # no secrets file locally
        return default


# ---------------- Session state ----------------
if "store" not in st.session_state:
    st.session_state.store = default_store()
if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "tools": [...]}
if "questions" not in st.session_state:
    st.session_state.questions = 0

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown(f"## 💧 {APP_NAME}")
    st.caption("AI agent for water resources engineering")
    server_model = secret("LLM_MODEL", "")
    server_key = secret("LLM_API_KEY", "")
    with st.expander("⚙️ Model settings", expanded=not (server_model and server_key)):
        default_provider = secret("LLM_PROVIDER", "Groq")
        providers = list(PROVIDERS)
        provider = st.selectbox("Provider", providers,
                                index=providers.index(default_provider) if default_provider in providers else 0)
        model = st.text_input("Model name", value=server_model,
                              help="A tool-calling capable model from your provider's model list.")
        user_key = st.text_input("API key (optional)", type="password",
                                 help="Leave empty to use the app owner's key.")
    api_key = user_key or server_key or ("ollama" if provider.startswith("Ollama") else "")
    if model and api_key:
        st.success(f"Model ready: `{model}`", icon="✅")

    with st.expander("📂 Add your own data"):
        up = st.file_uploader("CSV with a date (or year) column and a value column", type=["csv"])
        c1, c2 = st.columns(2)
        up_name = c1.text_input("Dataset name", value="my_data")
        up_units = c2.text_input("Units", value="m3/s")
        if up is not None and st.button("Add dataset", width="stretch"):
            try:
                ds = read_csv_series(up.getvalue(), up_name.strip().replace(" ", "_"), units=up_units)
                st.session_state.store.add(ds)
                st.success(f"Added '{ds.name}' ({ds.series.size} rows)")
            except ValueError as e:
                st.error(str(e))
    with st.expander("🗂️ Loaded datasets"):
        for d in st.session_state.store.list():
            tag = "synthetic" if d["synthetic_demo_data"] else "REAL"
            st.markdown(f"**{d['name']}** · {tag} · n={d['count']}  \n<small>{d['description']}</small>",
                        unsafe_allow_html=True)

    export_box = st.container()  # filled at the end of the script, after any new answer is added

    if st.button("🧹 Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(f"[⭐ Source code on GitHub]({GITHUB_URL})  \n"
                "<small>Data: India-WRIS / Central Water Commission, via HydroSwift</small>",
                unsafe_allow_html=True)

# ---------------- Main ----------------
st.markdown(f"""
<div class="hero">
  <h1>💧 {APP_NAME}</h1>
  <p>Ask water resources questions in plain English. The AI picks the method; tested hydrology code does
     every calculation on real Indian river data, and every number is checked before you see it.</p>
  <span class="badge">🛰️ Real India-WRIS gauges</span>
  <span class="badge">🧪 Unit-tested hydrology tools</span>
  <span class="badge">🔎 Number check on every answer</span>
  <span class="badge">📊 Interactive charts</span>
</div>
""", unsafe_allow_html=True)


def station_map(stations: list[dict]) -> go.Figure:
    lat = [s["latitude"] for s in stations]
    lon = [s["longitude"] for s in stations]
    hover = [f"<b>{s['name']}</b><br>{s['river']} river<br>dataset: {s['dataset']}" for s in stations]
    common = dict(lat=lat, lon=lon, text=[s["name"] for s in stations], hovertext=hover, hoverinfo="text",
                  mode="markers+text", textposition="middle right",
                  textfont=dict(size=14, color="#0b3d5c"))
    pad = 0.6
    bounds = dict(west=min(lon) - pad, east=max(lon) + pad, south=min(lat) - pad, north=max(lat) + pad)
    center = dict(lat=(bounds["south"] + bounds["north"]) / 2, lon=(bounds["west"] + bounds["east"]) / 2)
    marker = dict(size=18, color="#0e7490", opacity=0.9)
    if hasattr(go, "Scattermap"):  # plotly >= 5.24 (MapLibre, no token needed)
        fig = go.Figure(go.Scattermap(**common, marker=marker))
        fig.update_layout(map=dict(style="carto-positron", center=center, zoom=7))
    else:
        fig = go.Figure(go.Scattermapbox(**common, marker=marker))
        fig.update_layout(mapbox=dict(style="carto-positron", center=center, zoom=7))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def station_tag(s: dict) -> str:
    notes = s.get("notes", "").lower()
    if s.get("unreliable_peak_years"):
        return '<span class="tag tag-bad">missed a flood peak</span>'
    if "short record" in notes:
        return '<span class="tag tag-warn">short record</span>'
    return '<span class="tag tag-ok">good record</span>'


stations = st.session_state.store.stations()
summaries = {s["dataset"]: st.session_state.store.get(s["dataset"]).summary() for s in stations}

if stations:
    m1, m2, m3, m4 = st.columns(4)
    biggest = max(stations, key=lambda s: summaries[s["dataset"]]["max"])
    m1.metric("Real gauging stations", len(stations), help="India-WRIS / CWC daily discharge")
    m2.metric("Days of observations", f"{sum(v['count'] for v in summaries.values()):,}")
    m3.metric(f"Largest flow · {biggest['name']}, {summaries[biggest['dataset']].get('date_of_max', '')}",
              f"{summaries[biggest['dataset']]['max']:,.0f} m³/s")
    m4.metric("Hydrology tools", len(TOOLS), help="Flood frequency, runoff, routing, reservoirs and more")

with st.expander("📍 Stations on the map and how it works", expanded=not st.session_state.messages):
    left, right = st.columns([3, 2], gap="large")
    with left:
        if stations:
            st.plotly_chart(station_map(stations), width="stretch", config={"scrollZoom": True})
        else:
            st.info("No real stations loaded yet. Add files to the stations/ folder.")
    with right:
        for s in stations:
            d = summaries[s["dataset"]]
            st.markdown(f"""<div class="card">
                <h4>{s['name']}{station_tag(s)}</h4>
                <div class="river">{s['river']} river · <code>{s['dataset']}</code></div>
                <div class="stats">📅 {d['start'][:4]}–{d['end'][:4]} &nbsp;·&nbsp; 🌊 peak <b>{d['max']:,.0f} m³/s</b>
                    on {d.get('date_of_max', '?')}</div>
                <div class="note">{s.get('notes', '')}</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)
    h1, h2, h3, h4 = st.columns(4)
    h1.markdown("**1 · Ask**  \nType a question in plain English.")
    h2.markdown("**2 · Plan**  \nThe AI picks a hydrology tool and its inputs.")
    h3.markdown("**3 · Compute**  \nTested Python code runs the calculation.")
    h4.markdown("**4 · Explain**  \nThe AI explains the result; numbers are checked.")


def render_tools(tools: list[dict], key: str = "") -> None:
    facts = [f for t in tools for f in (t.get("result") or {}).get("key_facts", [])]
    if facts:  # computed in code, shown verbatim so the reader never depends on the model's wording
        st.info("**Key facts computed by the tool**\n\n" + "\n".join(f"- {f}" for f in facts))
    for i, t in enumerate(tools):
        label = f"🔧 {t['name']}" + (" — error" if t.get("error") else "")
        with st.expander(label, expanded=False):
            st.markdown("**Arguments**")
            st.code(json.dumps(t["arguments"], indent=2), language="json")
            st.markdown("**Result**")
            st.code(json.dumps(t["result"], indent=2, default=str)[:6000], language="json")
            st.download_button("⬇️ Full result (JSON)", json.dumps(t["result"], indent=2, default=str),
                               file_name=f"{t['name']}_result.json", mime="application/json",
                               key=f"dl_{key}_{i}", on_click="ignore")
        for fig in t.get("figures", []):
            st.plotly_chart(fig, width="stretch")


def render_check(unverified: list[str]) -> None:
    if unverified:
        st.warning("⚠️ Number check: these values in the answer do not match any tool result, so the "
                   "language model may have made them up: " + ", ".join(f"`{n}`" for n in unverified))


def render_export() -> None:
    with st.expander("💾 Export & import"):
        msgs = st.session_state.messages
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        st.markdown("**This conversation**")
        st.download_button("📄 Report (Markdown)", chat_to_markdown(msgs, APP_NAME),
                           file_name=f"jalagent_report_{stamp}.md", mime="text/markdown",
                           width="stretch", disabled=not msgs, on_click="ignore")
        st.download_button("🗄️ Session file (JSON)", session_to_json(msgs, APP_NAME),
                           file_name=f"jalagent_session_{stamp}.json", mime="application/json",
                           width="stretch", disabled=not msgs, on_click="ignore",
                           help="Save the chat with all tool results; import it later to continue.")
        st.markdown("**Continue a saved session**")
        saved = st.file_uploader("Session file (.json)", type=["json"], key="session_upload")
        if saved is not None and st.button("Load session", width="stretch"):
            try:
                st.session_state.messages = session_from_json(saved.getvalue())
                st.success(f"Loaded {len(st.session_state.messages)} messages.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        st.markdown("**Download a dataset**")
        names = [d["name"] for d in st.session_state.store.list()]
        pick = st.selectbox("Dataset", names, label_visibility="collapsed")
        if pick:
            ds = st.session_state.store.get(pick)
            st.download_button(f"⬇️ {pick}.csv", dataset_to_csv(ds.series, ds.units), file_name=f"{pick}.csv",
                               mime="text/csv", width="stretch", on_click="ignore")


AVATARS = {"user": "🧑‍💻", "assistant": "💧"}

for n, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        if m.get("tools"):
            render_tools(m["tools"], key=f"h{n}")
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_check(m.get("unverified", []))

if not st.session_state.messages:
    st.markdown('<div class="section-title">Try a question</div>', unsafe_allow_html=True)
    cols = st.columns(2, gap="large")
    for col, (group, questions) in zip(cols, EXAMPLES.items()):
        with col:
            st.markdown(f"**{group}**")
            for i, ex in enumerate(questions):
                if st.button(ex, key=f"ex{group}{i}", width="stretch"):
                    st.session_state.pending = ex
                    st.rerun()

prompt = st.chat_input("Ask a hydrology question…") or st.session_state.pop("pending", None)

if prompt:
    if not api_key or not model:
        st.warning("Set a model name and API key under ⚙️ Model settings in the sidebar first.")
        with export_box:
            render_export()
        st.stop()
    if st.session_state.questions >= MAX_QUESTIONS_PER_SESSION:
        st.warning("Question limit for this session reached. Refresh the page to start over.")
        with export_box:
            render_export()
        st.stop()
    st.session_state.questions += 1
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    # Ask for gzip only: avoids brotli decoding errors on systems with an old 'brotli' package
    client = OpenAI(base_url=PROVIDERS[provider], api_key=api_key,
                    default_headers={"Accept-Encoding": "gzip, deflate"})
    agent = JalAgent(client, model, st.session_state.store)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Choosing a method and running hydrology tools…"):
            try:
                out = agent.run(history)
                text = out.text
                unverified = out.unverified_numbers
                tools = [{"name": r.name, "arguments": r.arguments, "result": r.result,
                          "figures": r.figures, "error": r.error} for r in out.tool_calls]
            except Exception as e:  # surface provider/auth errors in the UI
                text, tools, unverified = f"⚠️ The model call failed: `{type(e).__name__}: {e}`", [], []
        render_tools(tools, key=f"new{len(st.session_state.messages)}")
        st.markdown(text)
        render_check(unverified)
    st.session_state.messages.append({"role": "assistant", "content": text, "tools": tools,
                                      "unverified": unverified})

with export_box:
    render_export()

st.markdown(f'<div class="footer">Built by Vishnu · <a href="{GITHUB_URL}">GitHub</a> · '
            'Data: India-WRIS / CWC · Estimates are for learning and screening, not for design use</div>',
            unsafe_allow_html=True)
