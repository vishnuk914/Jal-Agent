# 💧 JalAgent

An LLM agent for water resources engineering. Ask questions in plain English ("What is the 100-year
flood at this gauge?") and the agent picks a hydrology method, runs **tested Python code** on the
data, and explains the result with its assumptions. The language model only plans and explains; it
never calculates the numbers itself.

## Features

| Tool | Method |
|---|---|
| `flood_frequency` | Gumbel EV-I (finite-sample yn/Sn), Log-Pearson III, GEV (MLE, shape bounded to ±0.5), KS goodness of fit, bootstrap confidence intervals and spread between methods; extracts annual maxima automatically from daily data |
| `annual_maxima` | Water-year annual maximum series from daily data, drops incomplete years |
| `resample_dataset` | Monthly or annual sum/mean/max, flow (m³/s) to volume (MCM) |
| `compare_stations` | One return period at 2–6 stations: every method's estimate and interval, record length, coverage, cautions, and a reliability ranking computed in code (number of peaks, agreement between methods and interval width; stations missing a known flood peak are not ranked; KS is not compared across stations) |
| `scs_cn_runoff` | SCS Curve Number with AMC I/II/III conversion and adjustable Ia/S ratio |
| `rational_peak` | Rational method, optional Kirpich time of concentration |
| `unit_hydrograph` | D-hour unit hydrograph convolution with baseflow |
| `muskingum_route` | Muskingum channel routing with stability check |
| `reservoir_simulation` | Mass balance under standard operating policy, with reliability, spill and deficits |

There are 41 unit tests. Gumbel's yn/Sn values are checked against the standard textbook table,
the Muskingum coefficients against a worked example, and the reservoir simulation for water balance.

## Project structure

```
hydroagent/
  tools/        pure hydrology functions (no LLM): frequency, runoff, hydrograph, reservoir
  data/store.py dataset store, CSV loader, synthetic sample data
  registry.py   tool schemas (pydantic) + wrappers that return results and Plotly figures
  agent.py      provider-agnostic tool-calling loop (any OpenAI-compatible API)
app.py          Streamlit demo
tests/          pytest suite (tools + agent with a fake LLM)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

In the sidebar, choose a provider, enter a **tool-calling** model name from that provider's model
list, and add your API key. Free options:

- **Groq**: free API key at console.groq.com; pick a Llama or Qwen model that supports tool use.
- **Google Gemini**: free API key at aistudio.google.com; use a Gemini Flash model.
- **Ollama**: fully local and free. Install Ollama, `ollama pull` a tool-capable model (e.g. a
  Qwen 2.5/3 or Llama 3.1+ variant), choose "Ollama (local)" and leave the key empty.

## Deploy a free live demo (Streamlit Community Cloud)

1. Push this folder to a **public GitHub repo**. Never commit API keys; `.gitignore` already
   excludes `.streamlit/secrets.toml` and `data/`.
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**, and select the repo, the
   branch and `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   LLM_PROVIDER = "Groq"
   LLM_MODEL = "<a tool-calling model id from your provider>"
   LLM_API_KEY = "<your key>"
   ```
4. Deploy. You get a public `*.streamlit.app` URL to put on your resume and LinkedIn.

The app caps each browser session at 25 questions so a public link can't use up your free quota.
Visitors can also paste their own key in the sidebar.

## Export and import

From the sidebar (**💾 Export & import**) you can:
- download the conversation as a **Markdown report** (questions, answers, tools used and key facts);
- save the whole session as a **JSON file** and load it later to continue;
- download any dataset, including ones the app creates (e.g. `arangali_annual_max`), as **CSV**;
- download each tool's full result as JSON from its 🔧 panel. Charts can be saved as PNG with the camera icon.

## Built-in real data

The app loads real gauging stations from `stations/` automatically (listed in `stations/stations.json`):

| Dataset | Station | River | Record | Source |
|---|---|---|---|---|
| `arangali` | Arangali (011-SWRDKOCHI) | Chalakudy, Kerala | 2015–2026, daily | India-WRIS / CWC via HydroSwift |
| `kondazhy` | Kondazhy (029-SWRDKOCHI) | Gayatri (Bharathapuzha), Kerala | 2019–2026, daily, gaps | India-WRIS / CWC via HydroSwift |
| `thumpamon` | Thumpamon (020-SWRDKOCHI) | Achankovil, Kerala | 2015–2026, daily | India-WRIS / CWC via HydroSwift |

**Data quality.** Every station is checked with `prepare_station.py` before it is added: zero readings
between high flows are removed as missing values, and implausible annual peaks are flagged. Kallooppara
(Manimala) was rejected because it records impossible flows (around 7,000 m³/s alternating with 0) in
October 2018. Thumpamon has no data during the August 2018 flood, so its 2018 water year is excluded
from annual maxima through `unreliable_peak_years` in `stations.json`.

The record includes the August 2018 Kerala flood (1,889 m³/s on 15 Aug 2018). Annual maxima are
taken by water year (June–May), and a year is kept if its flood season (June–November) is at least
50% recorded, so dry-season gaps do not drop flood years. To add a station, see `stations/README.md`.

## Using real data

The bundled datasets are **synthetic** and only there for trying the demo. For real analysis:

- **Streamflow:** India-WRIS (unclassified CWC stations, mostly Peninsular basins). Export to CSV with
  a date column and a discharge column, then upload it in the sidebar.
- **Rainfall:** IMD 0.25° gridded daily rainfall via `pip install imdlib`. Extract a catchment-average
  series, save it as CSV, and upload it.

CSV format: the first date/year column becomes the index and the first numeric column becomes the
values. Day-first dates (`01-06-2020`) are supported.

## Roadmap

- [ ] Benchmark of ~150 hydrology questions comparing a plain LLM, an LLM with a Python interpreter, JalAgent, and JalAgent with retrieval
- [ ] Retrieval over CWC guidelines for design-standard questions
- [ ] Direct IMD loader tool and basin map
- [ ] Unit hydrograph derivation from observed storms, S-curve conversion
