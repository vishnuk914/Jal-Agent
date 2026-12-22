"""In-memory dataset store shared by the agent tools and the UI.

A dataset is a pandas Series indexed by date (or by year for annual series) plus metadata.
Real data comes in as CSV (e.g. downloaded from India-WRIS or prepared from IMD grids with
`imdlib`). The bundled sample datasets are SYNTHETIC and only for trying the demo.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    name: str
    series: pd.Series
    units: str = ""
    description: str = ""
    synthetic: bool = False
    meta: dict = field(default_factory=dict)  # station details for real data: river, code, lat/lon, source

    def summary(self) -> dict:
        s = self.series.dropna()
        idx = s.index
        out = {
            "name": self.name,
            "description": self.description,
            "units": self.units,
            "synthetic_demo_data": self.synthetic,
            "count": int(s.size),
            "start": str(idx.min()) if len(idx) else None,
            "end": str(idx.max()) if len(idx) else None,
            "inferred_frequency": _infer_freq(s),
            "missing_values": int(self.series.isna().sum()),
            "min": round(float(s.min()), 3) if s.size else None,
            "mean": round(float(s.mean()), 3) if s.size else None,
            "max": round(float(s.max()), 3) if s.size else None,
        }
        if s.size and isinstance(idx, pd.DatetimeIndex):
            out["date_of_max"] = str(s.idxmax().date())
            span_days = (idx.max().normalize() - idx.min().normalize()).days + 1
            out["days_with_data_pct"] = round(100 * idx.normalize().nunique() / span_days, 1)
        if self.meta:
            out["station"] = {k: v for k, v in self.meta.items() if k != "annual_max_info"}
        return out


def _infer_freq(s: pd.Series) -> str:
    if isinstance(s.index, pd.DatetimeIndex) and s.size > 2:
        return pd.infer_freq(s.index[:50]) or "irregular"
    return "annual (year index)" if s.size else "unknown"


@dataclass
class DataStore:
    datasets: dict[str, Dataset] = field(default_factory=dict)

    def add(self, ds: Dataset) -> None:
        self.datasets[ds.name] = ds

    def get(self, name: str) -> Dataset:
        if name not in self.datasets:
            raise KeyError(f"No dataset named '{name}'. Available: {list(self.datasets)}")
        return self.datasets[name]

    def list(self) -> list[dict]:
        return [{"name": d.name, "description": d.description, "units": d.units,
                 "count": int(d.series.size), "synthetic_demo_data": d.synthetic,
                 **({"river": d.meta.get("river"), "source": d.meta.get("source")} if d.meta else {})}
                for d in self.datasets.values()]

    def stations(self) -> list[dict]:
        """Real gauging stations (datasets that carry coordinates)."""
        return [{"dataset": d.name, **d.meta} for d in self.datasets.values()
                if "latitude" in d.meta and "longitude" in d.meta]


def _parse_dates(vals: pd.Series) -> pd.Series:
    """ISO dates (2015-01-13) first, then day-first Indian style (13-01-2015); keep the better parse."""
    s = vals.astype(str).str.strip()
    iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
    if iso.notna().mean() > 0.9:
        return iso
    dmy = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    return dmy if dmy.notna().mean() >= iso.notna().mean() else iso


def read_csv_series(raw: bytes | str, name: str, units: str = "", description: str = "") -> Dataset:
    """Parse a two-column style CSV: a date (or year) column and a numeric value column.

    The first column that parses as dates/years is used as the index and the first other
    numeric column as values.
    """
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    df = pd.read_csv(io.StringIO(text), comment="#")
    if df.shape[1] < 2:
        raise ValueError("CSV needs at least two columns: date/year and value.")
    idx_col, idx = None, None
    for col in df.columns:
        vals = df[col]
        if pd.api.types.is_integer_dtype(vals) and vals.between(1800, 2200).all():
            idx_col, idx = col, pd.Index(vals.astype(int), name="year")
            break
        if pd.api.types.is_numeric_dtype(vals):
            continue  # numbers are values, never dates
        parsed = _parse_dates(vals)
        if parsed.notna().mean() > 0.9:
            idx_col, idx = col, pd.DatetimeIndex(parsed, name="date")
            break
    if idx_col is None:
        raise ValueError("Could not find a date or year column.")
    value_cols = [c for c in df.columns if c != idx_col and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
    if not value_cols:
        raise ValueError("Could not find a numeric value column.")
    vcol = value_cols[0]
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values, index=idx, name=vcol)
    s = s[s.index.notna()].sort_index()
    return Dataset(name=name, series=s, units=units, description=description or f"Uploaded column '{vcol}'")


def sample_store(seed: int = 42) -> DataStore:
    """Synthetic datasets so the demo works out of the box. NOT real observations."""
    rng = np.random.default_rng(seed)
    store = DataStore()

    years = np.arange(1981, 2021)
    peaks = np.round(rng.gumbel(loc=1800, scale=650, size=years.size).clip(min=300), 1)
    store.add(Dataset("sample_annual_peaks", pd.Series(peaks, index=pd.Index(years, name="year")),
                      units="m3/s", synthetic=True,
                      description="SYNTHETIC annual maximum discharge at a hypothetical gauge (40 years)"))

    dates = pd.date_range("2011-01-01", "2020-12-31", freq="D")
    doy = dates.dayofyear.values
    monsoon = np.exp(-0.5 * ((doy - 200) / 35) ** 2)  # peaks around mid-July
    wet = rng.random(dates.size) < (0.05 + 0.6 * monsoon)
    rain = np.where(wet, rng.gamma(0.8, 8 + 30 * monsoon), 0.0).round(1)
    store.add(Dataset("sample_daily_rainfall", pd.Series(rain, index=dates, name="rain_mm"),
                      units="mm/day", synthetic=True,
                      description="SYNTHETIC daily catchment rainfall with a June-September monsoon"))

    # simple linear-reservoir transformation of rainfall to flow for a 1200 km^2 catchment
    area_km2, k, c = 1200, 0.85, 0.45
    q = np.zeros(dates.size)
    for t in range(1, dates.size):
        q[t] = k * q[t - 1] + (1 - k) * c * rain[t] * area_km2 * 1000 / 86400
    q = (q + 8).round(2)
    store.add(Dataset("sample_daily_flow", pd.Series(q, index=dates, name="flow_m3s"),
                      units="m3/s", synthetic=True,
                      description="SYNTHETIC daily discharge for a hypothetical 1200 km2 catchment"))
    return store


STATIONS_DIR = Path(__file__).resolve().parents[2] / "stations"


def load_stations(store: DataStore, folder: Path = STATIONS_DIR) -> DataStore:
    """Load every real station listed in stations/stations.json (one CSV per station).

    To add a station: save its cleaned daily CSV (date, discharge_m3s) in stations/ and add an entry
    to stations.json with the file name, name, river, code, latitude and longitude.
    """
    index = folder / "stations.json"
    if not index.exists():
        return store
    for entry in json.loads(index.read_text(encoding="utf-8")):
        path = folder / entry["file"]
        if not path.exists():
            continue
        ds = read_csv_series(path.read_bytes(), entry["dataset"], units=entry.get("units", "m3/s"))
        ds.description = (f"REAL daily discharge, {entry['name']} gauge on the {entry['river']} river "
                          f"({entry.get('source', 'India-WRIS')})")
        ds.meta = {k: entry[k] for k in ("name", "river", "code", "latitude", "longitude", "source", "basin", "notes", "unreliable_peak_years")
                   if k in entry}
        store.add(ds)
    return store


def default_store() -> DataStore:
    """Real stations first (if present), then the synthetic sample datasets."""
    store = load_stations(DataStore())
    for ds in sample_store().datasets.values():
        store.add(ds)
    return store
