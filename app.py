"""JalAgent - Streamlit app.

Run locally:   streamlit run app.py
Deploy:        see README.md (Streamlit Community Cloud, key stored in Secrets).
"""
from __future__ import annotations

import json

import streamlit as st
from openai import OpenAI

import plotly.graph_objects as go

from hydroagent import APP_NAME
from hydroagent.agent import PROVIDERS, JalAgent
from hydroagent.data.store import default_store, read_csv_series

st.set_page_config(page_title=APP_NAME, page_icon="💧", layout="wide")

MAX_QUESTIONS_PER_SESSION = 25
EXAMPLES = [
    "What datasets are available?",
    "Describe the real Arangali station data: period, gaps, average flow and the biggest flood.",
    "Extract annual maxima from arangali, then estimate the 25-, 50- and 100-year floods. Which distribution fits best?",
    "How does the August 2018 Kerala flood peak at Arangali compare with the estimated 100-year flood?",
    "A 150 mm storm falls on a catchment with CN 75 under wet conditions. How much runoff is generated?",
    "Route this inflow through a reach with K = 12 h, X = 0.2, dt = 6 h: 10, 20, 50, 60, 55, 45, 35, 27, 20, 15, 13, 11, 10",
    "Convert the daily flow to monthly volumes in MCM and simulate a 200 MCM reservoir with 30 MCM monthly demand.",
]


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
    st.header("Model")
    default_provider = secret("LLM_PROVIDER", "Groq")
    providers = list(PROVIDERS)
    provider = st.selectbox("Provider", providers,
                            index=providers.index(default_provider) if default_provider in providers else 0)
    model = st.text_input("Model name", value=secret("LLM_MODEL", ""),
                          help="A tool-calling capable model from your provider's model list.")
    server_key = secret("LLM_API_KEY", "")
    user_key = st.text_input("API key", type="password",
                             help="Leave empty to use the app owner's key (if configured).")
    api_key = user_key or server_key or ("ollama" if provider.startswith("Ollama") else "")

    st.header("Data")
    up = st.file_uploader("Upload CSV (date or year column + value column)", type=["csv"])
    c1, c2 = st.columns(2)
    up_name = c1.text_input("Dataset name", value="my_data")
    up_units = c2.text_input("Units", value="m3/s")
    if up is not None and st.button("Add dataset"):
        try:
            ds = read_csv_series(up.getvalue(), up_name.strip().replace(" ", "_"), units=up_units)
            st.session_state.store.add(ds)
            st.success(f"Added '{ds.name}' ({ds.series.size} rows)")
        except ValueError as e:
            st.error(str(e))
    with st.expander("Loaded datasets", expanded=False):
        for d in st.session_state.store.list():
            tag = " · synthetic" if d["synthetic_demo_data"] else " · REAL"
            st.markdown(f"**{d['name']}** ({d['units']}, n={d['count']}{tag})  \n{d['description']}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main ----------------
st.title(f"💧 {APP_NAME}")
st.caption("An AI agent for water resources engineering on Indian river data. Ask in plain English: the language "
           "model picks the method, and every number comes from tested hydrology code, not from the model.")


def station_map(stations: list[dict]) -> go.Figure:
    lat = [s["latitude"] for s in stations]
    lon = [s["longitude"] for s in stations]
    text = [f"<b>{s['name']}</b><br>{s['river']} river<br>dataset: {s['dataset']}" for s in stations]
    common = dict(lat=lat, lon=lon, text=[s["name"] for s in stations], hovertext=text, hoverinfo="text",
                  mode="markers+text", textposition="top right")
    center = dict(lat=sum(lat) / len(lat), lon=sum(lon) / len(lon))
    if hasattr(go, "Scattermap"):  # plotly >= 5.24 (MapLibre, no token needed)
        fig = go.Figure(go.Scattermap(**common, marker=dict(size=14, color="#1f77b4")))
        fig.update_layout(map=dict(style="open-street-map", center=center, zoom=7))
    else:
        fig = go.Figure(go.Scattermapbox(**common, marker=dict(size=14, color="#1f77b4")))
        fig.update_layout(mapbox=dict(style="open-street-map", center=center, zoom=7))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=0, b=0))
    return fig


stations = st.session_state.store.stations()
with st.expander(f"📍 Real gauging stations ({len(stations)}) and how it works",
                 expanded=not st.session_state.messages):
    left, right = st.columns([3, 2])
    with left:
        if stations:
            st.plotly_chart(station_map(stations), width="stretch")
        else:
            st.info("No real stations loaded yet. Add files to the stations/ folder.")
    with right:
        for s in stations:
            ds = st.session_state.store.get(s["dataset"]).summary()
            st.markdown(f"**{s['name']}** · {s['river']} river  \n"
                        f"`{s['dataset']}` · {ds['start'][:4]}–{ds['end'][:4]} · "
                        f"peak {ds['max']:.0f} m³/s on {ds.get('date_of_max', '?')}  \n"
                        f"<small>{s.get('notes', '')}</small>", unsafe_allow_html=True)
        st.markdown("**How it works**  \n"
                    "1. You ask a question in plain English.  \n"
                    "2. The LLM chooses a hydrology tool and its inputs.  \n"
                    "3. Tested Python code runs the calculation on the data.  \n"
                    "4. The LLM explains the result, method and assumptions.  \n"
                    "Open the 🔧 panels under each answer to check every input and output.")


def render_tools(tools: list[dict]) -> None:
    facts = [f for t in tools for f in (t.get("result") or {}).get("key_facts", [])]
    if facts:  # computed in code, shown verbatim so the reader never depends on the model's wording
        st.info("**Key facts computed by the tool**\n\n" + "\n".join(f"- {f}" for f in facts))
    for t in tools:
        label = f"🔧 {t['name']}" + (" — error" if t.get("error") else "")
        with st.expander(label, expanded=False):
            st.markdown("**Arguments**")
            st.code(json.dumps(t["arguments"], indent=2), language="json")
            st.markdown("**Result**")
            st.code(json.dumps(t["result"], indent=2, default=str)[:6000], language="json")
        for fig in t.get("figures", []):
            st.plotly_chart(fig, width="stretch")


def render_check(unverified: list[str]) -> None:
    if unverified:
        st.warning("⚠️ Number check: these values in the answer do not match any tool result, so the "
                   "language model may have made them up: " + ", ".join(f"`{n}`" for n in unverified))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("tools"):
            render_tools(m["tools"])
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_check(m.get("unverified", []))

if not st.session_state.messages:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
            st.session_state.pending = ex
            st.rerun()

prompt = st.chat_input("Ask a hydrology question…") or st.session_state.pop("pending", None)

if prompt:
    if not api_key or not model:
        st.warning("Set a provider, model name and API key in the sidebar first.")
        st.stop()
    if st.session_state.questions >= MAX_QUESTIONS_PER_SESSION:
        st.warning("Question limit for this session reached. Refresh the page to start over.")
        st.stop()
    st.session_state.questions += 1
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    # Ask for gzip only: avoids brotli decoding errors on systems with an old 'brotli' package
    client = OpenAI(base_url=PROVIDERS[provider], api_key=api_key,
                    default_headers={"Accept-Encoding": "gzip, deflate"})
    agent = JalAgent(client, model, st.session_state.store)
    with st.chat_message("assistant"):
        with st.spinner("Thinking and running hydrology tools…"):
            try:
                out = agent.run(history)
                text = out.text
                unverified = out.unverified_numbers
                tools = [{"name": r.name, "arguments": r.arguments, "result": r.result,
                          "figures": r.figures, "error": r.error} for r in out.tool_calls]
            except Exception as e:  # surface provider/auth errors in the UI
                text, tools, unverified = f"⚠️ The model call failed: `{type(e).__name__}: {e}`", [], []
        render_tools(tools)
        st.markdown(text)
        render_check(unverified)
    st.session_state.messages.append({"role": "assistant", "content": text, "tools": tools,
                                      "unverified": unverified})
