"""Unit hydrograph convolution and Muskingum channel routing."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def uh_convolution(uh_ordinates_m3s: Sequence[float], excess_rainfall_cm: Sequence[float],
                   baseflow_m3s: float = 0.0, interval_hr: float | None = None) -> dict:
    """Direct runoff hydrograph from a D-hour unit hydrograph (per 1 cm excess rainfall).

    excess_rainfall_cm holds effective rainfall for consecutive D-hour blocks, and the UH
    ordinates must be at the same D-hour spacing. DRH = convolution(UH, Pe).
    """
    uh = np.asarray(uh_ordinates_m3s, dtype=float)
    pe = np.asarray(excess_rainfall_cm, dtype=float)
    if uh.size == 0 or pe.size == 0:
        raise ValueError("UH ordinates and excess rainfall must be non-empty.")
    if np.any(pe < 0):
        raise ValueError("Excess rainfall cannot be negative.")
    drh = np.convolve(uh, pe)
    total = drh + baseflow_m3s
    peak_idx = int(np.argmax(total))
    out = {
        "method": "Unit hydrograph convolution (discrete)",
        "direct_runoff_m3s": drh.round(3).tolist(),
        "total_flow_m3s": total.round(3).tolist(),
        "baseflow_m3s": baseflow_m3s,
        "peak_flow_m3s": round(float(total[peak_idx]), 3),
        "peak_index": peak_idx,
        "total_excess_rainfall_cm": round(float(pe.sum()), 3),
    }
    if interval_hr:
        out["interval_hr"] = interval_hr
        out["time_to_peak_hr"] = peak_idx * interval_hr
    return out


def muskingum_coefficients(K_hr: float, X: float, dt_hr: float) -> dict:
    denom = K_hr - K_hr * X + 0.5 * dt_hr
    c0 = (-K_hr * X + 0.5 * dt_hr) / denom
    c1 = (K_hr * X + 0.5 * dt_hr) / denom
    c2 = (K_hr - K_hr * X - 0.5 * dt_hr) / denom
    return {"C0": c0, "C1": c1, "C2": c2}


def muskingum_route(inflow_m3s: Sequence[float], K_hr: float, X: float, dt_hr: float,
                    initial_outflow_m3s: float | None = None) -> dict:
    """Route an inflow hydrograph through a reach: O2 = C0 I2 + C1 I1 + C2 O1."""
    I = np.asarray(inflow_m3s, dtype=float)
    if I.size < 2:
        raise ValueError("Need at least two inflow ordinates.")
    if not 0 <= X <= 0.5:
        raise ValueError("Muskingum X must be between 0 and 0.5.")
    if K_hr <= 0 or dt_hr <= 0:
        raise ValueError("K and dt must be positive.")
    c = muskingum_coefficients(K_hr, X, dt_hr)
    O = np.empty_like(I)
    O[0] = I[0] if initial_outflow_m3s is None else initial_outflow_m3s
    for t in range(1, I.size):
        O[t] = c["C0"] * I[t] + c["C1"] * I[t - 1] + c["C2"] * O[t - 1]
    warnings = []
    if not (2 * K_hr * X <= dt_hr <= 2 * K_hr * (1 - X)):
        warnings.append(f"dt={dt_hr} h is outside the recommended range 2KX={2*K_hr*X:.2f} h "
                        f"to 2K(1-X)={2*K_hr*(1-X):.2f} h; negative coefficients or oscillation may occur.")
    ip, op = int(np.argmax(I)), int(np.argmax(O))
    return {
        "method": "Muskingum routing",
        "K_hr": K_hr, "X": X, "dt_hr": dt_hr,
        "coefficients": {k: round(v, 4) for k, v in c.items()},
        "outflow_m3s": O.round(3).tolist(),
        "peak_inflow_m3s": round(float(I[ip]), 3),
        "peak_outflow_m3s": round(float(O[op]), 3),
        "peak_attenuation_pct": round(100 * (1 - O[op] / I[ip]), 2) if I[ip] > 0 else 0.0,
        "peak_lag_hr": (op - ip) * dt_hr,
        "warnings": warnings,
    }
