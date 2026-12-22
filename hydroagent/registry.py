"""Tool registry: pydantic argument schemas + wrappers that the LLM can call.

Each wrapper takes validated args and the DataStore, and returns (result_dict, figures).
Figures are Plotly objects shown in the UI; only result_dict is sent back to the LLM.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from hydroagent.data.store import DataStore, Dataset
from hydroagent.tools import frequency as fq
from hydroagent.tools import hydrograph as hg
from hydroagent.tools import reservoir as rs
from hydroagent.tools import runoff as ro


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel, DataStore], tuple[dict, list]]

    def schema(self) -> dict:
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        for p in params.get("properties", {}).values():
            p.pop("title", None)
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": params}}


def _values(dataset: Optional[str], values: Optional[list[float]], store: DataStore) -> tuple[list[float], str]:
    if dataset:
        ds = store.get(dataset)
        return ds.series.dropna().astype(float).tolist(), ds.name
    if values:
        return [float(v) for v in values], "values supplied in the question"
    raise ValueError("Provide either a dataset name or a list of values.")


# ---------------- Argument models ----------------
class NoArgs(BaseModel):
    pass


class DatasetArg(BaseModel):
    dataset: str = Field(description="Dataset name, as returned by list_datasets.")


class AnnualMaxArgs(BaseModel):
    dataset: str = Field(description="Name of a daily (or sub-annual) dataset.")
    water_year_start_month: int = Field(6, ge=1, le=12,
                                        description="First month of the water year (6 = June, typical for Indian monsoon).")
    min_coverage: float = Field(0.5, ge=0, le=1,
                                description="Keep a water year only if at least this fraction of flood-season days have data.")
    flood_season_months: list[int] = Field(default_factory=lambda: [6, 7, 8, 9, 10, 11],
                                           description="Months in which annual peaks occur (default June-November, Indian monsoons). "
                                                       "Coverage is checked only in these months, so gaps in the dry season do not drop a year.")
    exclude_years: list[int] = Field(default_factory=list,
                                     description="Water years to leave out, e.g. when the peak is known to be missing. "
                                                 "Years flagged in the station metadata are excluded automatically.")


class ResampleArgs(BaseModel):
    dataset: str
    frequency: Literal["monthly", "annual"] = "monthly"
    how: Literal["sum", "mean", "max"] = Field("sum", description="sum for rainfall totals, mean for average flow.")
    convert_m3s_to_mcm: bool = Field(False, description="If true and how='mean', converts mean flow in m3/s to volume in MCM per period.")


class FloodFreqArgs(BaseModel):
    dataset: Optional[str] = Field(None, description="Dataset name. Annual maxima are used directly; for a daily dataset "
                                                     "the annual maxima are extracted automatically (June water year).")
    values: Optional[list[float]] = Field(None, description="Annual maxima given directly in the question.")
    distribution: Literal["all", "gumbel", "log_pearson3", "gev"] = "all"
    confidence_level: float = Field(0.90, gt=0.5, lt=1,
                                    description="Bootstrap confidence interval level (0.90 = 90% interval).")
    return_periods: list[float] = Field(default_factory=lambda: [2, 5, 10, 25, 50, 100],
                                        description="Return periods in years (>1).")


class CompareArgs(BaseModel):
    datasets: list[str] = Field(min_length=2, max_length=6, description="Station/dataset names to compare.")
    return_period: float = Field(100, gt=1, description="Return period in years to compare, e.g. 100.")
    confidence_level: float = Field(0.90, gt=0.5, lt=1)


class ScsArgs(BaseModel):
    rainfall_mm: list[float] = Field(description="Storm rainfall depth(s) in mm, one per storm.")
    curve_number: float = Field(gt=0, le=100, description="Curve number for AMC II (normal) condition.")
    amc: Literal["I", "II", "III"] = "II"
    ia_ratio: float = Field(0.2, ge=0, le=0.3, description="Initial abstraction ratio Ia/S (0.2 standard; 0.3 is used in some Indian practice).")
    area_km2: Optional[float] = Field(None, gt=0, description="Catchment area, to also report runoff volume.")


class RationalArgs(BaseModel):
    runoff_coefficient: float = Field(gt=0, le=1)
    intensity_mm_per_hr: float = Field(gt=0, description="Design rainfall intensity for duration = time of concentration.")
    area_km2: float = Field(gt=0)
    stream_length_m: Optional[float] = Field(None, gt=0, description="Optional, to report Kirpich time of concentration.")
    slope_m_per_m: Optional[float] = Field(None, gt=0)


class UHArgs(BaseModel):
    uh_ordinates_m3s: list[float] = Field(description="D-hour unit hydrograph ordinates (for 1 cm excess rain) at D-hour spacing.")
    excess_rainfall_cm: list[float] = Field(description="Effective rainfall (cm) in successive D-hour blocks.")
    baseflow_m3s: float = 0.0
    interval_hr: Optional[float] = Field(None, gt=0, description="D, the ordinate spacing in hours.")


class MuskingumArgs(BaseModel):
    inflow_m3s: Optional[list[float]] = Field(None, description="Inflow hydrograph ordinates.")
    dataset: Optional[str] = Field(None, description="Alternatively, a flow dataset to route.")
    K_hr: float = Field(gt=0, description="Storage constant K in hours.")
    X: float = Field(ge=0, le=0.5, description="Weighting factor X.")
    dt_hr: float = Field(gt=0, description="Routing time step in hours (must match the data spacing).")
    initial_outflow_m3s: Optional[float] = None


class ReservoirArgs(BaseModel):
    inflow_mcm: Optional[list[float]] = Field(None, description="Inflow volume per period in MCM.")
    dataset: Optional[str] = Field(None, description="Alternatively, a dataset of inflow volumes in MCM per period.")
    demand_mcm: float = Field(ge=0, description="Demand per period in MCM.")
    live_capacity_mcm: float = Field(gt=0)
    initial_storage_mcm: Optional[float] = Field(None, ge=0, description="Defaults to full.")
    evaporation_mcm: float = Field(0.0, ge=0, description="Evaporation loss per period in MCM.")


# ---------------- Wrappers ----------------
def t_list(_: NoArgs, store: DataStore):
    return {"datasets": store.list()}, []


def t_describe(a: DatasetArg, store: DataStore):
    ds = store.get(a.dataset)
    s = ds.series
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines" if s.size > 60 else "lines+markers"))
    fig.update_layout(title=ds.description, yaxis_title=ds.units)
    return ds.summary(), [fig]


def t_annual_max(a: AnnualMaxArgs, store: DataStore):
    ds = store.get(a.dataset)
    s = ds.series
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("Dataset is not date-indexed; it may already be annual.")
    if any(not 1 <= m <= 12 for m in a.flood_season_months):
        raise ValueError("flood_season_months must be month numbers 1-12.")
    # water year labelled by the calendar year in which it starts
    wy = pd.Series(np.where(s.index.month >= a.water_year_start_month, s.index.year, s.index.year - 1), index=s.index)
    amax_all = s.groupby(wy).max()

    # coverage = share of flood-season calendar days that have a value, per water year
    daily = s.groupby(s.index.normalize()).max()
    season = daily[daily.index.month.isin(a.flood_season_months)]
    season_wy = np.where(season.index.month >= a.water_year_start_month, season.index.year, season.index.year - 1)
    present = season.notna().groupby(season_wy).sum()
    coverage = {}
    for y in amax_all.index:
        days = pd.date_range(f"{y}-{a.water_year_start_month:02d}-01", periods=12, freq="MS")
        n_season_days = sum(d.days_in_month for d in days if d.month in a.flood_season_months)
        coverage[int(y)] = float(present.get(y, 0) / n_season_days) if n_season_days else 0.0
    excluded = {int(y): "requested" for y in a.exclude_years}
    for y, reason in ds.meta.get("unreliable_peak_years", {}).items():
        excluded[int(y)] = reason
    keep = [y for y in amax_all.index if coverage[int(y)] >= a.min_coverage and int(y) not in excluded]
    amax = amax_all.loc[keep].dropna()
    amax.index = amax.index.astype(int)
    # water years whose flood season lies entirely outside the record are not "dropped", just absent
    dropped = {int(y): round(coverage[int(y)], 2) for y in amax_all.index
               if int(y) not in amax.index and int(y) not in excluded and coverage[int(y)] > 0}
    peak_dates = {int(y): str(s[wy == y].idxmax().date()) for y in amax.index}

    new = Dataset(f"{ds.name}_annual_max", amax.rename_axis("year"), units=ds.units,
                  description=f"Annual maxima of {ds.name} (water year from month {a.water_year_start_month})",
                  synthetic=ds.synthetic, meta=dict(ds.meta))
    store.add(new)
    fig = go.Figure(go.Bar(x=amax.index, y=amax.values,
                           customdata=[peak_dates[y] for y in amax.index],
                           hovertemplate="Water year %{x}<br>Peak %{y:.1f} on %{customdata}<extra></extra>"))
    fig.update_layout(title=new.description, xaxis_title="Water year", yaxis_title=ds.units)
    warnings = []
    if amax.size < 20:
        warnings.append(f"Only {amax.size} annual peaks: estimates for long return periods (50-100 years) "
                        "are highly uncertain. About 20-30+ years is normally recommended.")
    result = {"created_dataset": new.name, "years": int(amax.size),
              "annual_peaks": {int(y): round(float(v), 3) for y, v in amax.items()},
              "peak_dates": peak_dates,
              "flood_season_coverage": {y: round(c, 2) for y, c in coverage.items()},
              "min_coverage_of_used_years": round(min(coverage[int(y)] for y in amax.index), 2) if amax.size else None,
              "dropped_years_low_coverage": dropped,
              "excluded_years": {y: r for y, r in excluded.items() if y in set(int(v) for v in amax_all.index)},
              "warnings": warnings}
    # remember how this annual series was built, so later tools (e.g. compare_stations) still know which
    # years were excluded or dropped even when they are given the annual series instead of the daily data
    new.meta["annual_max_info"] = {k: result[k] for k in ("created_dataset", "years", "annual_peaks", "peak_dates",
                                                          "min_coverage_of_used_years", "dropped_years_low_coverage",
                                                          "excluded_years", "warnings")}
    return {**result, "summary": new.summary()}, [fig]


def t_resample(a: ResampleArgs, store: DataStore):
    ds = store.get(a.dataset)
    s = ds.series
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("Dataset is not date-indexed.")
    rule = "MS" if a.frequency == "monthly" else "YS"
    r = getattr(s.resample(rule), a.how)()
    units = ds.units
    if a.convert_m3s_to_mcm:
        if a.how != "mean":
            raise ValueError("Conversion to MCM requires how='mean' on a discharge series.")
        seconds = r.index.to_series().apply(
            lambda d: (d + (pd.offsets.MonthBegin(1) if a.frequency == "monthly" else pd.offsets.YearBegin(1)) - d).total_seconds())
        r = r * seconds.values / 1e6
        units = "MCM per period"
    name = f"{ds.name}_{a.frequency}_{a.how}" + ("_mcm" if a.convert_m3s_to_mcm else "")
    store.add(Dataset(name, r, units=units, description=f"{a.frequency} {a.how} of {ds.name}", synthetic=ds.synthetic))
    fig = go.Figure(go.Bar(x=r.index, y=r.values))
    fig.update_layout(title=f"{a.frequency.title()} {a.how} of {ds.name}", yaxis_title=units)
    return {"created_dataset": name, "periods": int(r.size), "units": units,
            "summary": store.get(name).summary()}, [fig]


def t_flood_freq(a: FloodFreqArgs, store: DataStore):
    auto = None
    if a.dataset and isinstance(store.get(a.dataset).series.index, pd.DatetimeIndex):
        # daily data given: extract annual maxima first (June water year, monsoon coverage check)
        auto, _ = t_annual_max(AnnualMaxArgs(dataset=a.dataset), store)
        a = a.model_copy(update={"dataset": auto["created_dataset"]})
    vals, src = _values(a.dataset, a.values, store)
    res = fq.flood_frequency(vals, a.distribution, a.return_periods)
    res = fq.add_uncertainty(res, vals, a.return_periods, level=a.confidence_level)
    res["data_source"] = src
    res["how_to_report"] = (
        "Quote each estimate together with its confidence interval (ci_lower-ci_upper) and name the distribution. "
        "The KS D values compare distributions at THIS dataset only; they must not be used to compare different "
        "stations or datasets, because D depends on sample size.")
    if auto:
        res["annual_maxima_extracted_automatically"] = {
            k: auto[k] for k in ("created_dataset", "years", "annual_peaks", "peak_dates", "min_coverage_of_used_years",
                                 "dropped_years_low_coverage", "excluded_years", "warnings")}
    elif a.dataset and "annual_max_info" in store.get(a.dataset).meta:
        res["annual_maxima_info"] = store.get(a.dataset).meta["annual_max_info"]
    if a.dataset and store.get(a.dataset).synthetic:
        res["note"] = "Data is synthetic demo data, not real observations."
    pp = fq.weibull_plotting_positions(vals)
    fig = go.Figure(go.Scatter(x=pp["return_period"], y=pp["values_desc"], mode="markers", name="Observed (Weibull)"))
    T_grid = np.unique(np.concatenate([np.geomspace(1.05, max(200, max(a.return_periods)), 40), a.return_periods]))
    curves = fq.flood_frequency(vals, a.distribution, T_grid.tolist())["results"]
    for d, r in curves.items():
        if "estimates" in r:
            fig.add_trace(go.Scatter(x=[e["return_period"] for e in r["estimates"]],
                                     y=[e["estimate"] for e in r["estimates"]], mode="lines", name=d,
                                     legendgroup=d))
    # confidence intervals at the requested return periods (slightly offset so bars don't overlap)
    for k, (d, r) in enumerate(res["results"].items()):
        est = [e for e in r.get("estimates", []) if "ci_lower" in e]
        if est:
            fig.add_trace(go.Scatter(
                x=[e["return_period"] * (1 + 0.04 * (k - 1)) for e in est], y=[e["estimate"] for e in est],
                mode="markers", name=f"{d} {int(a.confidence_level * 100)}% CI", legendgroup=d, showlegend=False,
                error_y=dict(type="data", symmetric=False,
                             array=[e["ci_upper"] - e["estimate"] for e in est],
                             arrayminus=[e["estimate"] - e["ci_lower"] for e in est])))
    fig.update_xaxes(type="log", title="Return period (years)")
    fig.update_layout(title="Flood frequency curves", yaxis_title="Annual maximum")
    return res, [fig]


def t_compare(a: CompareArgs, store: DataStore):
    """Flood frequency at several stations plus reliability indicators computed in code."""
    rows = []
    for name in a.datasets:
        res, _ = t_flood_freq(FloodFreqArgs(dataset=name, return_periods=[a.return_period],
                                            confidence_level=a.confidence_level), store)
        am = res.get("annual_maxima_extracted_automatically") or res.get("annual_maxima_info", {})
        ests = {d: r["estimates"][0] for d, r in res["results"].items() if "estimates" in r}
        lowers = [e["ci_lower"] for e in ests.values() if "ci_lower" in e]
        uppers = [e["ci_upper"] for e in ests.values() if "ci_upper" in e]
        mid = sorted(e["estimate"] for e in ests.values())[len(ests) // 2]
        rows.append({
            "dataset": name,
            "station": store.get(name).meta.get("name", name),
            "river": store.get(name).meta.get("river"),
            "annual_peaks_used": am.get("years", res["results"][next(iter(ests))]["n"]),
            "peak_years": sorted(am.get("annual_peaks", {})),
            "lowest_flood_season_coverage_of_used_years": am.get("min_coverage_of_used_years"),
            "excluded_years": am.get("excluded_years", {}),
            "dropped_years_low_coverage": am.get("dropped_years_low_coverage", {}),
            "estimates": {d: {"estimate": e["estimate"], "ci_lower": e.get("ci_lower"), "ci_upper": e.get("ci_upper")}
                          for d, e in ests.items()},
            "best_fit_at_this_station": res["goodness_of_fit"]["best"],
            "best_fit_result": {"distribution": res["goodness_of_fit"]["best"],
                                **{k: ests[res["goodness_of_fit"]["best"]].get(k)
                                   for k in ("estimate", "ci_lower", "ci_upper")}},
            "method_spread_pct": res["method_spread"][0]["spread_pct_of_lowest"],
            "overall_range": [min(lowers), max(uppers)] if lowers else None,
            "overall_range_width_pct_of_median_estimate": round(100 * (max(uppers) - min(lowers)) / mid, 1) if lowers else None,
            "bootstrap": {d: r.get("confidence_interval_method") for d, r in res["results"].items()},
            "notes": store.get(name).meta.get("notes", ""),
        })
    # Stations whose record is missing a known flood peak are NOT ranked: dropping the biggest flood makes
    # the remaining peaks look uniform and the interval narrow, so it would wrongly look "most reliable".
    eligible = [r for r in rows if not r["excluded_years"]]
    not_ranked = [r for r in rows if r["excluded_years"]]

    # Rank eligible stations on three criteria (each ranked 1 = best), then sum the ranks:
    #   more annual peaks, smaller method spread, narrower interval relative to the estimate.
    def ranks(values, reverse=False):
        order = sorted(values, reverse=reverse)
        return [order.index(v) + 1 for v in values]
    n_rank = ranks([r["annual_peaks_used"] for r in eligible], reverse=True)
    s_rank = ranks([r["method_spread_pct"] for r in eligible])
    w_rank = ranks([r["overall_range_width_pct_of_median_estimate"] or 1e9 for r in eligible])
    for r, a1, a2, a3 in zip(eligible, n_rank, s_rank, w_rank):
        r["criteria_ranks"] = {"annual_peaks": a1, "method_spread": a2, "interval_width": a3}
        r["reliability_score"] = a1 + a2 + a3
    ranked = sorted(eligible, key=lambda r: (r["reliability_score"], -r["annual_peaks_used"]))
    for i, r in enumerate(ranked, 1):
        r["reliability_rank"] = i
    for r in not_ranked:
        r["reliability_rank"] = None
    for r in rows:
        r["cautions"] = []
        if r["excluded_years"]:
            r["cautions"].append("NOT RANKED: a known flood peak is missing in "
                                 f"{', '.join(map(str, r['excluded_years']))}. Its interval looks narrow only because "
                                 "the largest flood is not in the sample, so the estimate is likely too low.")
        if r["annual_peaks_used"] < 20:
            r["cautions"].append(f"Only {r['annual_peaks_used']} annual peaks (20-30+ recommended for a "
                                 f"{a.return_period:g}-year estimate).")
    # plain-language facts generated in code, so the LLM does not have to pair numbers with labels itself
    lvl = int(a.confidence_level * 100)
    key_facts = []
    ranking_line = f"RANKING ({len(ranked)} of {len(rows)} stations ranked): " + "; ".join(
        f"{r['reliability_rank']}. {r['station']} (score {r['reliability_score']} = number-of-peaks rank "
        f"{r['criteria_ranks']['annual_peaks']} + method-spread rank {r['criteria_ranks']['method_spread']} + "
        f"interval-width rank {r['criteria_ranks']['interval_width']}; lower score is better)" for r in ranked)
    if not_ranked:
        ranking_line += ". NOT RANKED: " + "; ".join(
            f"{r['station']} (flood peak missing in {', '.join(map(str, r['excluded_years']))}, so its estimate is "
            "likely too low)" for r in not_ranked)
    key_facts.append(ranking_line + ".")
    key_facts.append("Best-fit distribution at each station = the one with the LOWEST Kolmogorov-Smirnov D statistic "
                     "for that station's data (not likelihood). D values are not compared between stations.")
    for r in ranked + not_ranked:
        b = r["best_fit_result"]
        status = (f"reliability rank {r['reliability_rank']} of {len(ranked)}" if r["reliability_rank"]
                  else "NOT RANKED (flood peak missing in " + ", ".join(map(str, r["excluded_years"])) + ")")
        key_facts.append(
            f"{r['station']}: {status}; best-fit distribution "
            f"{b['distribution']} gives {b['estimate']:.0f} m3/s ({lvl}% interval {b['ci_lower']:.0f}-{b['ci_upper']:.0f}); "
            f"overall range = lowest lower bound to highest upper bound over ALL three methods' intervals: "
            f"{r['overall_range'][0]:.0f}-{r['overall_range'][1]:.0f} m3/s, a width equal to "
            f"{r['overall_range_width_pct_of_median_estimate']}% of the median of the three estimates "
            f"(this % refers to the overall range, not to the best-fit interval); "
            f"method spread {r['method_spread_pct']}%; "
            f"{r['annual_peaks_used']} annual peaks used; years dropped for low coverage: "
            f"{list(r['dropped_years_low_coverage']) or 'none'}; years excluded: {list(r['excluded_years']) or 'none'}.")
    if ranked:
        top = ranked[0]
        key_facts.append(f"MOST RELIABLE: {top['station']} (best combined rank on number of peaks, agreement between "
                         "methods and interval width). A wide interval is not a weakness by itself: it can mean the "
                         "record honestly includes a very large flood.")
    for r in not_ranked:
        key_facts.append(f"IMPORTANT: {r['station']} is NOT ranked because its flood peak is missing in "
                         f"{list(r['excluded_years'])}. Do not call it the most reliable; its estimate is likely too low.")
    spread = sorted(rows, key=lambda r: r["method_spread_pct"])
    key_facts.append("Method spread = (highest - lowest estimate) as % of the lowest estimate. "
                     f"Smallest spread (best agreement between distributions): {spread[0]['station']} "
                     f"{spread[0]['method_spread_pct']}%; largest: {spread[-1]['station']} {spread[-1]['method_spread_pct']}%. "
                     "In order: " + ", ".join(f"{r['station']} {r['method_spread_pct']}%" for r in spread) + ".")
    fig = go.Figure()
    for r in rows:
        for d, e in r["estimates"].items():
            fig.add_trace(go.Scatter(x=[f"{r['station']}"], y=[e["estimate"]], name=d, legendgroup=d,
                                     showlegend=r is rows[0], mode="markers",
                                     marker=dict(size=11, symbol={"gumbel": "circle", "log_pearson3": "square",
                                                                  "gev": "diamond"}.get(d, "circle")),
                                     error_y=dict(type="data", symmetric=False,
                                                  array=[(e["ci_upper"] or e["estimate"]) - e["estimate"]],
                                                  arrayminus=[e["estimate"] - (e["ci_lower"] or e["estimate"])])))
    fig.update_layout(title=f"{a.return_period:g}-year flood with {int(a.confidence_level * 100)}% intervals",
                      yaxis_title="m3/s", scattermode="group")
    return {"return_period": a.return_period, "key_facts": key_facts, "stations": rows,
            "ranking_basis": "Stations with a known missing flood peak are NOT ranked. The others are ranked on the sum "
                             "of three ranks: number of annual peaks (more is better), method spread (agreement between "
                             "Gumbel, Log-Pearson III and GEV; smaller is better) and overall interval width relative to "
                             "the median estimate (narrower is better). KS statistics are NOT comparable between "
                             "stations and are deliberately not used.",
            "how_to_report": "Base the answer on key_facts: they already pair each number with its distribution "
                             "and station. Copy the RANKING line exactly (ranks, scores and component ranks); never "
                             "derive ranks or scores yourself. Say explicitly which stations are NOT RANKED and why. "
                             "Include every IMPORTANT fact and every caution. Do not add claims "
                             "(e.g. homogeneity, coverage thresholds, 'no years dropped') that are not in this result."
            }, [fig]


def t_scs(a: ScsArgs, store: DataStore):
    res = ro.scs_cn_runoff(a.rainfall_mm, a.curve_number, a.amc, a.ia_ratio)
    if a.area_km2:
        res["area_km2"] = a.area_km2
        res["runoff_volume_mcm"] = [round(q / 1000 * a.area_km2, 4) for q in res["runoff_mm"]]
    fig = go.Figure([go.Bar(name="Rainfall (mm)", x=list(range(1, len(a.rainfall_mm) + 1)), y=res["rainfall_mm"]),
                     go.Bar(name="Runoff (mm)", x=list(range(1, len(a.rainfall_mm) + 1)), y=res["runoff_mm"])])
    fig.update_layout(title=f"SCS-CN runoff (CN used {res['cn_used']})", xaxis_title="Storm", barmode="group")
    return res, [fig]


def t_rational(a: RationalArgs, store: DataStore):
    res = ro.rational_peak(a.runoff_coefficient, a.intensity_mm_per_hr, a.area_km2)
    if a.stream_length_m and a.slope_m_per_m:
        res["time_of_concentration_min_kirpich"] = round(ro.kirpich_tc(a.stream_length_m, a.slope_m_per_m), 2)
    return res, []


def t_uh(a: UHArgs, store: DataStore):
    res = hg.uh_convolution(a.uh_ordinates_m3s, a.excess_rainfall_cm, a.baseflow_m3s, a.interval_hr)
    dt = a.interval_hr or 1
    x = [i * dt for i in range(len(res["total_flow_m3s"]))]
    fig = go.Figure([go.Scatter(x=x, y=res["total_flow_m3s"], name="Total flow"),
                     go.Scatter(x=x[:len(a.uh_ordinates_m3s)], y=a.uh_ordinates_m3s, name="Unit hydrograph", line=dict(dash="dot"))])
    fig.update_layout(title="Flood hydrograph from unit hydrograph", xaxis_title="Time (h)" if a.interval_hr else "Step",
                      yaxis_title="m3/s")
    return res, [fig]


def t_muskingum(a: MuskingumArgs, store: DataStore):
    inflow, _ = _values(a.dataset, a.inflow_m3s, store)
    res = hg.muskingum_route(inflow, a.K_hr, a.X, a.dt_hr, a.initial_outflow_m3s)
    x = [i * a.dt_hr for i in range(len(inflow))]
    fig = go.Figure([go.Scatter(x=x, y=inflow, name="Inflow"), go.Scatter(x=x, y=res["outflow_m3s"], name="Outflow")])
    fig.update_layout(title="Muskingum routing", xaxis_title="Time (h)", yaxis_title="m3/s")
    return res, [fig]


def t_reservoir(a: ReservoirArgs, store: DataStore):
    inflow, src = _values(a.dataset, a.inflow_mcm, store)
    res = rs.reservoir_simulation(inflow, a.demand_mcm, a.live_capacity_mcm, a.initial_storage_mcm, a.evaporation_mcm)
    res["data_source"] = src
    x = store.get(a.dataset).series.index if a.dataset else list(range(1, len(inflow) + 1))
    fig = go.Figure([go.Scatter(x=x, y=res["storage_mcm"], name="Storage"),
                     go.Bar(x=x, y=res["spill_mcm"], name="Spill"),
                     go.Bar(x=x, y=res["deficit_mcm"], name="Deficit")])
    fig.add_hline(y=a.live_capacity_mcm, line_dash="dot", annotation_text="Live capacity")
    fig.update_layout(title="Reservoir simulation", yaxis_title="MCM")
    return res, [fig]


TOOLS: list[Tool] = [
    Tool("list_datasets", "List the datasets currently loaded (uploaded or sample).", NoArgs, t_list),
    Tool("describe_dataset", "Summary statistics, period and frequency of one dataset.", DatasetArg, t_describe),
    Tool("annual_maxima", "Extract annual maximum series (by water year) from a daily dataset; saves it as a new dataset.", AnnualMaxArgs, t_annual_max),
    Tool("resample_dataset", "Aggregate a daily dataset to monthly/annual sum, mean or max; can convert mean flow to MCM volumes. Saves a new dataset.", ResampleArgs, t_resample),
    Tool("flood_frequency", "Flood frequency analysis (Gumbel, Log-Pearson III, GEV) with KS goodness of fit, on annual maxima.", FloodFreqArgs, t_flood_freq),
    Tool("compare_stations", "Compare the flood for one return period at 2-6 stations: estimates with confidence "
         "intervals for every method, record length, data coverage and a reliability ranking computed in code. "
         "Use this (not separate flood_frequency calls) whenever several stations are compared.", CompareArgs, t_compare),
    Tool("scs_cn_runoff", "Direct runoff depth from storm rainfall with the SCS Curve Number method.", ScsArgs, t_scs),
    Tool("rational_peak", "Peak discharge with the Rational method (small catchments), optional Kirpich time of concentration.", RationalArgs, t_rational),
    Tool("unit_hydrograph", "Flood hydrograph by convolving a D-hour unit hydrograph with excess rainfall blocks.", UHArgs, t_uh),
    Tool("muskingum_route", "Route an inflow hydrograph through a river reach with the Muskingum method.", MuskingumArgs, t_muskingum),
    Tool("reservoir_simulation", "Reservoir mass-balance simulation (standard operating policy): storage, spill, deficits, reliability.", ReservoirArgs, t_reservoir),
]
TOOL_MAP = {t.name: t for t in TOOLS}
