"""Unit tests against hand-checkable values and standard textbook tables."""
import math

import numpy as np
import pytest
from scipy import stats

from hydroagent.tools import frequency as fq
from hydroagent.tools import hydrograph as hg
from hydroagent.tools import reservoir as rs
from hydroagent.tools import runoff as ro


# ---------- Frequency analysis ----------
@pytest.mark.parametrize("n, yn, sn", [(10, 0.4952, 0.9496), (20, 0.5236, 1.0628), (30, 0.5362, 1.1124),
                                       (50, 0.5485, 1.1607), (100, 0.5600, 1.2065)])
def test_gumbel_yn_sn_match_textbook_table(n, yn, sn):
    y, s = fq.gumbel_reduced_variate_stats(n)
    assert y == pytest.approx(yn, abs=1e-3)
    assert s == pytest.approx(sn, abs=1e-3)


def test_gumbel_reduced_variate_100yr():
    assert fq.gumbel_reduced_variate(100) == pytest.approx(4.600, abs=1e-3)


def test_gumbel_estimate_formula():
    x = np.array([2000, 2500, 1800, 3100, 2700, 2200, 1900, 3500, 2600, 2400.0])
    r = fq.gumbel(x, [100])
    yn, sn = fq.gumbel_reduced_variate_stats(10)
    K = (fq.gumbel_reduced_variate(100) - yn) / sn
    assert r["estimates"][0]["estimate"] == pytest.approx(x.mean() + K * x.std(ddof=1), abs=1e-2)


def test_lp3_zero_skew_reduces_to_lognormal():
    # symmetric log values -> skew 0 -> K equals the standard normal quantile
    z = np.array([2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6])
    r = fq.log_pearson3(10 ** z, [100])
    assert r["skew_log"] == pytest.approx(0, abs=1e-9)
    assert r["estimates"][0]["K"] == pytest.approx(stats.norm.ppf(0.99), abs=1e-3)


def test_lp3_rejects_non_positive():
    with pytest.raises(ValueError):
        fq.log_pearson3([1, 2, 3, 0, 5])


def test_frequency_requires_five_values():
    with pytest.raises(ValueError):
        fq.gumbel([1, 2, 3])


def test_flood_frequency_all_and_gof():
    rng = np.random.default_rng(0)
    x = stats.gumbel_r.rvs(loc=1000, scale=300, size=40, random_state=rng)
    r = fq.flood_frequency(x)
    assert set(r["results"]) == {"gumbel", "log_pearson3", "gev"}
    assert r["goodness_of_fit"]["best"] in r["goodness_of_fit"]["D"]
    est = [e["estimate"] for e in r["results"]["gumbel"]["estimates"]]
    assert est == sorted(est)  # monotonic in T


def test_weibull_positions():
    r = fq.weibull_plotting_positions([10, 30, 20, 40, 50])
    assert r["values_desc"][0] == 50 and r["return_period"][0] == pytest.approx(6.0)


# ---------- Runoff ----------
def test_scs_cn_hand_calc():
    r = ro.scs_cn_runoff(100, 80)
    assert r["S_mm"] == pytest.approx(63.5)
    assert r["Ia_mm"] == pytest.approx(12.7)
    assert r["runoff_mm"][0] == pytest.approx(87.3**2 / 150.8, abs=1e-3)


def test_scs_cn_below_ia_gives_zero():
    assert ro.scs_cn_runoff([5.0], 80)["runoff_mm"] == [0.0]


def test_amc_conversion():
    assert ro.cn_for_amc(80, "III") == pytest.approx(80 / (0.427 + 0.00573 * 80))
    assert ro.cn_for_amc(80, "I") == pytest.approx(80 / (2.281 - 0.01281 * 80))
    assert ro.cn_for_amc(80, "I") < 80 < ro.cn_for_amc(80, "III")


def test_rational():
    r = ro.rational_peak(0.5, 36, 10)
    assert r["peak_discharge_m3s"] == pytest.approx(50.0)
    assert r["warnings"] == []
    assert ro.rational_peak(0.5, 36, 100)["warnings"]


def test_kirpich():
    assert ro.kirpich_tc(1000, 0.01) == pytest.approx(0.01947 * 1000**0.77 * 0.01**-0.385)


# ---------- Hydrograph ----------
def test_uh_convolution_hand_calc():
    r = hg.uh_convolution([0, 10, 20, 10, 0], [1, 2], baseflow_m3s=5, interval_hr=3)
    assert r["direct_runoff_m3s"] == [0, 10, 40, 50, 20, 0]
    assert r["peak_flow_m3s"] == 55 and r["time_to_peak_hr"] == 9


def test_uh_single_block_returns_scaled_uh():
    uh = [0, 5, 15, 8, 2, 0]
    assert hg.uh_convolution(uh, [2.5])["direct_runoff_m3s"] == [2.5 * u for u in uh]


def test_muskingum_coefficients_textbook():
    c = hg.muskingum_coefficients(12, 0.2, 6)
    assert c["C0"] == pytest.approx(0.0476, abs=1e-4)
    assert c["C1"] == pytest.approx(0.4286, abs=1e-4)
    assert c["C2"] == pytest.approx(0.5238, abs=1e-4)
    assert sum(c.values()) == pytest.approx(1.0)


def test_muskingum_attenuates_and_lags():
    inflow = [10, 20, 50, 60, 55, 45, 35, 27, 20, 15, 13, 11, 10, 10]
    r = hg.muskingum_route(inflow, 12, 0.2, 6)
    assert r["peak_outflow_m3s"] < r["peak_inflow_m3s"]
    assert r["peak_lag_hr"] > 0
    assert r["warnings"] == []


def test_muskingum_warns_on_bad_dt():
    assert hg.muskingum_route([1, 5, 3, 2], 12, 0.4, 1)["warnings"]


# ---------- Reservoir ----------
def test_reservoir_mass_balance_conserves_water():
    inflow = [50, 10, 0, 0, 80, 5]
    r = rs.reservoir_simulation(inflow, demand_mcm=20, live_capacity_mcm=60, initial_storage_mcm=30)
    lhs = 30 + sum(inflow)
    rhs = r["storage_mcm"][-1] + sum(r["release_mcm"]) + sum(r["spill_mcm"])
    assert lhs == pytest.approx(rhs, abs=1e-6)
    assert all(0 <= s <= 60 + 1e-9 for s in r["storage_mcm"])


def test_reservoir_reliability():
    r = rs.reservoir_simulation([0, 0, 0], demand_mcm=10, live_capacity_mcm=15, initial_storage_mcm=15)
    assert r["release_mcm"] == [10, 5, 0]
    assert r["failure_periods"] == 2
    assert r["time_reliability_pct"] == pytest.approx(100 / 3, abs=0.01)


def test_gev_recovers_known_distribution_at_realistic_scale():
    # regression: unscaled MLE used to diverge for discharges in the thousands
    rng = np.random.default_rng(1)
    c_true, loc, scale = -0.1, 1800, 650
    x = stats.genextreme.rvs(c_true, loc, scale, size=60, random_state=rng)
    r = fq.gev(x, [100])
    true_q100 = stats.genextreme.ppf(0.99, c_true, loc, scale)
    assert abs(r["estimates"][0]["estimate"] - true_q100) / true_q100 < 0.25
    assert fq.goodness_of_fit(x)["D"]["gev"] < 0.15


def test_bootstrap_interval_contains_estimate_and_widens_with_T():
    rng = np.random.default_rng(3)
    x = stats.gumbel_r.rvs(loc=1000, scale=300, size=30, random_state=rng)
    ci = fq.bootstrap_ci(x, "gumbel", [10, 100], n_boot=400)
    est = {e["return_period"]: e["estimate"] for e in fq.gumbel(x, [10, 100])["estimates"]}
    for iv in ci["intervals"]:
        assert iv["lower"] < est[iv["return_period"]] < iv["upper"]
    w10, w100 = [iv["upper"] - iv["lower"] for iv in ci["intervals"]]
    assert w100 > w10


def test_short_records_give_wider_intervals():
    rng = np.random.default_rng(4)
    x = stats.gumbel_r.rvs(loc=1000, scale=300, size=60, random_state=rng)
    width = lambda v: (lambda iv: iv["upper"] - iv["lower"])(fq.bootstrap_ci(v, "gumbel", [100], 400)["intervals"][0])
    assert width(x[:10]) > width(x)


def test_add_uncertainty_reports_method_spread():
    rng = np.random.default_rng(5)
    x = stats.gumbel_r.rvs(loc=1000, scale=300, size=25, random_state=rng)
    r = fq.add_uncertainty(fq.flood_frequency(x, "all", [100]), x, [100], n_boot=100)
    s = r["method_spread"][0]
    assert s["lowest_method_estimate"] <= s["highest_method_estimate"]
    assert "ci_lower" in r["results"]["gumbel"]["estimates"][0]


def test_gev_bootstrap_stays_finite_on_short_record():
    x = [640.97, 469.87, 451.16, 304.86, 496.28, 247.25]  # Kondazhy-like 6-year record
    ci = fq.bootstrap_ci(x, "gev", [100], n_boot=100)["intervals"][0]
    assert ci["upper"] < 10 * max(x)
    assert abs(fq.gev(x, [100])["shape_c_scipy"]) <= fq.GEV_SHAPE_LIMIT + 1e-9
