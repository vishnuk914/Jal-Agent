"""Agent loop and registry tests with a scripted fake LLM (no network needed)."""
import json
from types import SimpleNamespace as NS

from hydroagent.agent import HydroAgent, run_tool
from hydroagent.data.store import read_csv_series, sample_store
from hydroagent.registry import TOOLS


def _call(i, name, args):
    return NS(id=f"call_{i}", function=NS(name=name, arguments=json.dumps(args)))


class FakeClient:
    """Replays a fixed list of assistant messages and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        content, calls = self.script.pop(0)
        return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


def test_all_tool_schemas_are_valid_json_schema_objects():
    for t in TOOLS:
        s = t.schema()
        assert s["function"]["parameters"]["type"] == "object"
        json.dumps(s)


def test_daily_to_flood_frequency_chain():
    store = sample_store()
    client = FakeClient([
        (None, [_call(1, "annual_maxima", {"dataset": "sample_daily_flow"})]),
        (None, [_call(2, "flood_frequency", {"dataset": "sample_daily_flow_annual_max",
                                              "distribution": "gumbel", "return_periods": [100]})]),
        ("The 100-year flood is X (demo data).", None),
    ])
    out = HydroAgent(client, "fake-model", store).run([{"role": "user", "content": "100-yr flood?"}])
    assert [r.name for r in out.tool_calls] == ["annual_maxima", "flood_frequency"]
    assert all(r.error is None for r in out.tool_calls)
    assert out.tool_calls[1].result["note"].startswith("Data is synthetic")
    # tool results were fed back to the model
    last_msgs = client.sent[-1]["messages"]
    assert sum(m["role"] == "tool" for m in last_msgs) == 2
    assert out.text.startswith("The 100-year flood")


def test_tool_errors_are_returned_not_raised():
    store = sample_store()
    rec = run_tool("scs_cn_runoff", {"rainfall_mm": [50], "curve_number": 150}, store)
    assert rec.error and "error" in rec.result
    rec = run_tool("flood_frequency", {"dataset": "does_not_exist"}, store)
    assert rec.error
    rec = run_tool("no_such_tool", {}, store)
    assert rec.error


def test_resample_to_mcm_and_reservoir():
    store = sample_store()
    r = run_tool("resample_dataset", {"dataset": "sample_daily_flow", "frequency": "monthly",
                                      "how": "mean", "convert_m3s_to_mcm": True}, store)
    assert r.error is None
    name = r.result["created_dataset"]
    # 1 m3/s for a 31-day month = 2.6784 MCM; check one month by hand
    s = store.get("sample_daily_flow").series["2011-01"]
    assert abs(store.get(name).series.iloc[0] - s.mean() * 31 * 86400 / 1e6) < 1e-6
    res = run_tool("reservoir_simulation", {"dataset": name, "demand_mcm": 30, "live_capacity_mcm": 200}, store)
    assert res.error is None and 0 <= res.result["time_reliability_pct"] <= 100


def test_water_year_labelling():
    store = sample_store()
    rec = run_tool("annual_maxima", {"dataset": "sample_daily_flow", "water_year_start_month": 6}, store)
    years = store.get("sample_daily_flow_annual_max").series.index.tolist()
    # data spans Jan 2011 - Dec 2020: water year 2010 has no monsoon data and is dropped;
    # water year 2020 (Jun 2020 - May 2021) has its whole monsoon, so its peak is kept
    assert years == list(range(2011, 2021))
    # water year 2010 has no flood-season data at all, so it is simply absent (not reported as dropped)
    assert 2010 not in rec.result["annual_peaks"] and 2010 not in rec.result["dropped_years_low_coverage"]


def test_dry_season_gaps_do_not_drop_flood_year():
    # a year with the dry season missing but the monsoon recorded must keep its peak
    import numpy as np
    import pandas as pd
    from hydroagent.data.store import Dataset
    dates = pd.date_range("2017-06-01", "2019-05-31", freq="D")
    q = pd.Series(np.full(dates.size, 10.0), index=dates)
    q["2018-08-15"] = 1889.0
    q = q[~((q.index >= "2018-12-01") & (q.index <= "2019-05-31"))]  # dry season of WY2018 missing
    q = q[~((q.index >= "2017-06-01") & (q.index <= "2017-10-31"))]  # most of WY2017's monsoon missing
    store = sample_store()
    store.add(Dataset("gappy", q, units="m3/s"))
    rec = run_tool("annual_maxima", {"dataset": "gappy"}, store)
    assert rec.result["annual_peaks"] == {2018: 1889.0}
    assert rec.result["peak_dates"][2018] == "2018-08-15"
    assert 2017 in rec.result["dropped_years_low_coverage"]
    assert rec.result["warnings"]  # fewer than 20 peaks


def test_real_stations_load():
    from hydroagent.data.store import default_store
    store = default_store()
    st = {s["dataset"]: s for s in store.stations()}
    assert "arangali" in st and st["arangali"]["river"] == "Chalakudy"
    ds = store.get("arangali")
    assert not ds.synthetic and ds.summary()["date_of_max"] == "2018-08-15"
    rec = run_tool("annual_maxima", {"dataset": "arangali"}, store)
    assert 2018 in rec.result["annual_peaks"] and rec.error is None
    # Thumpamon missed the 2018 flood: its metadata excludes that year automatically
    rec = run_tool("annual_maxima", {"dataset": "thumpamon"}, store)
    assert 2018 not in rec.result["annual_peaks"] and 2018 in rec.result["excluded_years"]
    rec = run_tool("annual_maxima", {"dataset": "arangali", "exclude_years": [2018]}, store)
    assert 2018 not in rec.result["annual_peaks"]


def test_csv_parsing_dates_and_years():
    ds = read_csv_series("Date,Discharge\n01-06-2020,10\n02-06-2020,12.5\n03-06-2020,11\n", "q")
    assert ds.series.index[1].day == 2 and ds.series.iloc[1] == 12.5
    # ISO dates with day > 12 (regression: used to be misread as day-first)
    ds = read_csv_series("date,discharge_m3s\n2015-01-12,11.9\n2015-01-13,9.9\n2015-01-14,8.6\n", "iso")
    assert ds.series.index[1].day == 13 and ds.series.size == 3
    # WRIS-style timestamps and comment lines are skipped
    ds = read_csv_series("# info\nstation_code,time,q\nX,2015-01-01 08:00:00,11.98\nX,2015-01-31 08:00:00,9.9\n", "w")
    assert ds.series.iloc[1] == 9.9
    ds = read_csv_series("year,peak\n2001,900\n2002,1500\n", "p")
    assert ds.series.index.tolist() == [2001, 2002]


def test_flood_frequency_on_daily_data_extracts_annual_maxima():
    store = sample_store()
    rec = run_tool("flood_frequency", {"dataset": "sample_daily_flow", "distribution": "gumbel"}, store)
    assert rec.error is None
    auto = rec.result["annual_maxima_extracted_automatically"]
    assert rec.result["results"]["gumbel"]["n"] == auto["years"] == 10  # annual peaks, not ~3650 daily values


def test_step_limit_still_gives_an_answer():
    store = sample_store()
    loop = [(None, [_call(i, "list_datasets", {})]) for i in range(3)]
    client = FakeClient(loop + [("Partial answer from the results so far.", None)])
    out = HydroAgent(client, "fake-model", store, max_steps=3).run([{"role": "user", "content": "hi"}])
    assert out.text == "Partial answer from the results so far."
    assert len(out.tool_calls) == 3
    assert client.sent[-1]["tool_choice"] == "none"


def test_flood_frequency_result_carries_reporting_guidance():
    rec = run_tool("flood_frequency", {"dataset": "sample_annual_peaks", "distribution": "gumbel"}, sample_store())
    assert "must not be used to compare different stations" in rec.result["how_to_report"]


def test_compare_stations_ranks_without_ks():
    from hydroagent.data.store import default_store
    rec = run_tool("compare_stations", {"datasets": ["arangali", "thumpamon", "kondazhy"]}, default_store())
    assert rec.error is None
    rows = {r["dataset"]: r for r in rec.result["stations"]}
    # a station missing a known flood peak must not be ranked (it would look falsely reliable)
    assert rows["thumpamon"]["reliability_rank"] is None
    assert rows["arangali"]["reliability_rank"] == 1 and rows["kondazhy"]["reliability_rank"] == 2
    assert rows["thumpamon"]["excluded_years"].get(2018)
    assert rows["kondazhy"]["annual_peaks_used"] == 6
    assert all(r["lowest_flood_season_coverage_of_used_years"] <= 1 for r in rows.values())
    assert "KS statistics are NOT comparable" in rec.result["ranking_basis"]
    assert "goodness_of_fit" not in rows["arangali"]


def test_number_check_flags_invented_values():
    from hydroagent.agent import find_unverified_numbers
    tools = [{"estimate": 863.037, "ci_lower": 611.82, "ci_upper": 1006.566, "coverage": 0.8,
              "method": "1000 resamples, 90% interval"}]
    ok = "About 863 m3/s (90% interval 612 - 1,007); coverage 80 %; 1 000 resamples; 6 peaks."
    assert find_unverified_numbers(ok, tools, []) == []
    bad = "The 100-year flood is 3 512 m3/s with a 47 % spread."
    assert find_unverified_numbers(bad, tools, ["What is the 100-year flood?"]) == ["3 512", "47 %"]


def test_compare_key_facts_pair_numbers_with_labels():
    from hydroagent.data.store import default_store
    rec = run_tool("compare_stations", {"datasets": ["arangali", "thumpamon", "kondazhy"]}, default_store())
    facts = " ".join(rec.result["key_facts"])
    k = next(r for r in rec.result["stations"] if r["dataset"] == "kondazhy")["best_fit_result"]
    assert f"best-fit distribution {k['distribution']} gives {k['estimate']:.0f}" in facts
    assert "IMPORTANT: Thumpamon is NOT ranked" in facts  # missing 2018 flood must be flagged
    assert "MOST RELIABLE: Arangali" in facts
    assert "RANKING (2 of 3 stations ranked): 1. Arangali (score 3 = number-of-peaks rank 1 + method-spread rank 1 " \
           "+ interval-width rank 1" in facts
    assert "NOT RANKED: Thumpamon (flood peak missing in 2018, so its estimate is likely too low)" in facts
    assert "LOWEST Kolmogorov-Smirnov" in facts
    assert "not to the best-fit interval" in facts
    assert "Thumpamon: reliability rank" not in facts
    assert "Smallest spread (best agreement between distributions): Arangali" in facts
    assert "2014" not in facts  # water years outside the record are not reported as dropped


def test_compare_on_annual_series_keeps_exclusions():
    # regression: comparing the *_annual_max datasets used to forget that Thumpamon's 2018 was excluded
    from hydroagent.data.store import default_store
    store = default_store()
    for n in ("arangali", "thumpamon", "kondazhy"):
        run_tool("annual_maxima", {"dataset": n}, store)
    rec = run_tool("compare_stations", {"datasets": ["arangali_annual_max", "thumpamon_annual_max",
                                                     "kondazhy_annual_max"]}, store)
    facts = " ".join(rec.result["key_facts"])
    assert "RANKING (2 of 3 stations ranked)" in facts and "NOT RANKED: Thumpamon" in facts


def test_number_check_accepts_rounded_values():
    from hydroagent.agent import find_unverified_numbers
    tools = [{"estimate": 3159.266, "ci_lower": 2124.1}]
    assert find_unverified_numbers("About 3 200 m3/s (2 100 - 3 160).", tools, []) == []
    assert find_unverified_numbers("About 3 400 m3/s.", tools, []) == ["3 400"]
