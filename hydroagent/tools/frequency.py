"""Flood frequency analysis.

Methods follow standard engineering-hydrology practice (Chow's frequency-factor
approach, as taught in e.g. Subramanya, *Engineering Hydrology*):

* Gumbel EV-I using finite-sample reduced-variate mean (yn) and std (Sn)
* Log-Pearson Type III on log10 values with skew-adjusted frequency factor
* GEV fitted by maximum likelihood (scipy)

Every public function returns plain Python types so results can be serialised
straight to JSON for the LLM.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

DEFAULT_RETURN_PERIODS = (2, 5, 10, 25, 50, 100)


def _clean(values: Iterable[float]) -> np.ndarray:
    x = np.asarray([v for v in values if v is not None], dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 5:
        raise ValueError(f"Need at least 5 annual values for frequency analysis, got {x.size}.")
    return x


def weibull_plotting_positions(values: Sequence[float]) -> dict:
    """Empirical return periods T = (N+1)/m for data ranked in descending order."""
    x = np.sort(_clean(values))[::-1]
    n = x.size
    m = np.arange(1, n + 1)
    T = (n + 1) / m
    return {"values_desc": x.round(4).tolist(), "rank": m.tolist(), "return_period": T.round(3).tolist()}


def gumbel_reduced_variate_stats(n: int) -> tuple[float, float]:
    """Gumbel's yn and Sn for sample size n (the values tabulated in textbooks).

    yn, Sn are the mean and population std of y_m = -ln(-ln(1 - m/(n+1))).
    """
    m = np.arange(1, n + 1)
    y = -np.log(-np.log(1 - m / (n + 1)))
    return float(y.mean()), float(y.std(ddof=0))


def gumbel_reduced_variate(T: float) -> float:
    return -math.log(-math.log(1 - 1 / T))


def gumbel(values: Sequence[float], return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS) -> dict:
    """Gumbel EV-I estimates x_T = mean + K * std, with finite-sample K = (y_T - yn)/Sn."""
    x = _clean(values)
    n = x.size
    mean, sd = x.mean(), x.std(ddof=1)
    yn, sn = gumbel_reduced_variate_stats(n)
    out = []
    for T in return_periods:
        yT = gumbel_reduced_variate(T)
        K = (yT - yn) / sn
        out.append({"return_period": T, "K": round(K, 4), "estimate": round(float(mean + K * sd), 3)})
    return {
        "distribution": "Gumbel (EV-I), finite-sample frequency factor",
        "n": n,
        "mean": round(mean, 3),
        "std": round(sd, 3),
        "yn": round(yn, 4),
        "Sn": round(sn, 4),
        "estimates": out,
    }


def sample_skew(x: np.ndarray) -> float:
    """Bias-corrected sample skewness Cs = n*sum((x-mean)^3) / ((n-1)(n-2) s^3)."""
    n = x.size
    s = x.std(ddof=1)
    return float(n * np.sum((x - x.mean()) ** 3) / ((n - 1) * (n - 2) * s**3))


def log_pearson3(values: Sequence[float], return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS) -> dict:
    """Log-Pearson III on z = log10(x); K_T from the Pearson III quantile for skew Cs."""
    x = _clean(values)
    if np.any(x <= 0):
        raise ValueError("Log-Pearson III needs strictly positive values.")
    z = np.log10(x)
    zm, zs = z.mean(), z.std(ddof=1)
    cs = sample_skew(z)
    out = []
    for T in return_periods:
        K = float(stats.pearson3.ppf(1 - 1 / T, cs))
        out.append({"return_period": T, "K": round(K, 4), "estimate": round(float(10 ** (zm + K * zs)), 3)})
    return {
        "distribution": "Log-Pearson Type III (log10, sample skew)",
        "n": x.size,
        "mean_log": round(zm, 5),
        "std_log": round(zs, 5),
        "skew_log": round(cs, 4),
        "estimates": out,
    }


GEV_SHAPE_LIMIT = 0.5  # |shape| bound: physically plausible range for flood series (short samples can diverge)


def _fit_gev(x: np.ndarray) -> tuple[float, float, float]:
    """MLE fit on standardised data (scipy's optimiser diverges on raw values in the 1000s).

    If the unconstrained shape falls outside +/-0.5 (common with very short records), the shape is
    fixed at the bound and location/scale are refitted, which keeps return levels finite and plausible.
    """
    m, s = x.mean(), x.std(ddof=1)
    z = (x - m) / s
    c, loc_z, scale_z = stats.genextreme.fit(z, 0.0, loc=-0.45, scale=0.78)
    if abs(c) > GEV_SHAPE_LIMIT:
        c = float(np.clip(c, -GEV_SHAPE_LIMIT, GEV_SHAPE_LIMIT))
        _, loc_z, scale_z = stats.genextreme.fit(z, f0=c, loc=-0.45, scale=0.78)
    return float(c), float(m + s * loc_z), float(s * scale_z)


def gev(values: Sequence[float], return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS) -> dict:
    """Generalised Extreme Value fitted by maximum likelihood."""
    x = _clean(values)
    c, loc, scale = _fit_gev(x)
    out = [
        {"return_period": T, "estimate": round(float(stats.genextreme.ppf(1 - 1 / T, c, loc, scale)), 3)}
        for T in return_periods
    ]
    return {
        "distribution": "GEV (maximum likelihood)",
        "n": x.size,
        "shape_c_scipy": round(float(c), 4),
        "shape_at_limit": bool(abs(c) >= GEV_SHAPE_LIMIT - 1e-9),
        "loc": round(float(loc), 3),
        "scale": round(float(scale), 3),
        "estimates": out,
    }


def goodness_of_fit(values: Sequence[float]) -> dict:
    """Kolmogorov–Smirnov statistic for each candidate distribution (lower D = better fit)."""
    x = _clean(values)
    res = {}
    # Gumbel (method-of-moments parameters, consistent with the frequency-factor method)
    sd = x.std(ddof=1)
    beta = sd * math.sqrt(6) / math.pi
    mu = x.mean() - 0.5772 * beta
    res["gumbel"] = stats.kstest(x, "gumbel_r", args=(mu, beta)).statistic
    if np.all(x > 0):
        z = np.log10(x)
        cs = sample_skew(z)
        res["log_pearson3"] = stats.kstest(z, "pearson3", args=(cs, z.mean(), z.std(ddof=1))).statistic
    res["gev"] = stats.kstest(x, "genextreme", args=_fit_gev(x)).statistic
    ranked = sorted(res.items(), key=lambda kv: kv[1])
    return {
        "test": "Kolmogorov-Smirnov D statistic (lower is better). Indicative only for small samples.",
        "D": {k: round(float(v), 4) for k, v in res.items()},
        "best": ranked[0][0],
    }


DISTRIBUTIONS = {"gumbel": gumbel, "log_pearson3": log_pearson3, "gev": gev}


def flood_frequency(values: Sequence[float], distribution: str = "all",
                    return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS) -> dict:
    """Run one or all distributions plus goodness of fit."""
    if any(T <= 1 for T in return_periods):
        raise ValueError("Return periods must be greater than 1 year.")
    names = list(DISTRIBUTIONS) if distribution == "all" else [distribution]
    unknown = [d for d in names if d not in DISTRIBUTIONS]
    if unknown:
        raise ValueError(f"Unknown distribution {unknown}; choose from {list(DISTRIBUTIONS)} or 'all'.")
    results = {}
    for d in names:
        try:
            results[d] = DISTRIBUTIONS[d](values, return_periods)
        except ValueError as e:  # e.g. LP3 with non-positive values
            results[d] = {"error": str(e)}
    return {"results": results, "goodness_of_fit": goodness_of_fit(values)}


# ---------------- Uncertainty ----------------
MAX_GEV_BOOTSTRAP = 150  # GEV maximum-likelihood fits are ~100x slower than Gumbel/LP3


def bootstrap_ci(values: Sequence[float], distribution: str,
                 return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS,
                 n_boot: int = 1000, level: float = 0.90, seed: int = 0) -> dict:
    """Non-parametric bootstrap confidence interval for each return-period estimate.

    The annual peaks are resampled with replacement n_boot times, the distribution is refitted
    to each resample, and the (1-level)/2 and (1+level)/2 percentiles of the estimates are reported.
    With short records the interval is wide, which is the honest message.
    """
    x = _clean(values)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1, e.g. 0.9 for a 90% interval.")
    fit = DISTRIBUTIONS[distribution]
    if distribution == "gev":
        n_boot = min(n_boot, MAX_GEV_BOOTSTRAP)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=x.size, replace=True)
        if np.unique(sample).size < 3:  # degenerate resample, cannot fit
            continue
        try:
            est = fit(sample, return_periods)["estimates"]
        except (ValueError, FloatingPointError, RuntimeError):
            continue
        row = [e["estimate"] for e in est]
        if all(np.isfinite(row)):
            draws.append(row)
    if len(draws) < 0.5 * n_boot:
        raise ValueError(f"Bootstrap failed for {distribution}: only {len(draws)} of {n_boot} resamples could be fitted.")
    d = np.asarray(draws)
    lo, hi = np.percentile(d, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return {
        "method": f"non-parametric bootstrap, {len(draws)} resamples, {int(level * 100)}% interval",
        "intervals": [{"return_period": T, "lower": round(float(l), 3), "upper": round(float(h), 3)}
                      for T, l, h in zip(return_periods, lo, hi)],
    }


def add_uncertainty(result: dict, values: Sequence[float], return_periods: Sequence[float],
                    n_boot: int = 1000, level: float = 0.90) -> dict:
    """Attach bootstrap intervals to every fitted distribution and summarise the spread between methods."""
    for name, r in result["results"].items():
        if "estimates" not in r:
            continue
        try:
            ci = bootstrap_ci(values, name, return_periods, n_boot, level)
            r["confidence_interval_method"] = ci["method"]
            for e, iv in zip(r["estimates"], ci["intervals"]):
                e["ci_lower"], e["ci_upper"] = iv["lower"], iv["upper"]
        except ValueError as err:
            r["confidence_interval_error"] = str(err)
    spread = []
    for i, T in enumerate(return_periods):
        ests = [r["estimates"][i]["estimate"] for r in result["results"].values() if "estimates" in r]
        if ests:
            spread.append({"return_period": T, "lowest_method_estimate": min(ests),
                           "highest_method_estimate": max(ests),
                           "spread_pct_of_lowest": round(100 * (max(ests) - min(ests)) / min(ests), 1)})
    result["method_spread"] = spread
    return result
