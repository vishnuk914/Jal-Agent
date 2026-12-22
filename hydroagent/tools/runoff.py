"""Rainfall-runoff methods: SCS Curve Number and the Rational method."""
from __future__ import annotations

from typing import Sequence


def cn_for_amc(cn_ii: float, amc: str = "II") -> float:
    """Convert a normal-condition (AMC II) curve number to AMC I (dry) or III (wet).

    CN_I  = CN_II / (2.281 - 0.01281 CN_II)
    CN_III = CN_II / (0.427 + 0.00573 CN_II)
    """
    if not 0 < cn_ii <= 100:
        raise ValueError("Curve number must be in (0, 100].")
    amc = amc.upper()
    if amc == "II":
        return float(cn_ii)
    if amc == "I":
        return cn_ii / (2.281 - 0.01281 * cn_ii)
    if amc == "III":
        return cn_ii / (0.427 + 0.00573 * cn_ii)
    raise ValueError("AMC must be 'I', 'II' or 'III'.")


def scs_cn_runoff(rainfall_mm: float | Sequence[float], cn: float, amc: str = "II",
                  ia_ratio: float = 0.2) -> dict:
    """Direct runoff depth Q (mm) for storm rainfall P (mm).

    S = 25400/CN - 254 (mm), Ia = ia_ratio * S,
    Q = (P - Ia)^2 / (P - Ia + S) for P > Ia, else 0.
    A list of rainfall values is treated as separate storms.
    """
    cn_used = cn_for_amc(cn, amc)
    S = 25400 / cn_used - 254
    Ia = ia_ratio * S
    single = isinstance(rainfall_mm, (int, float))
    P_list = [float(rainfall_mm)] if single else [float(p) for p in rainfall_mm]
    if any(p < 0 for p in P_list):
        raise ValueError("Rainfall cannot be negative.")
    Q = [((p - Ia) ** 2 / (p - Ia + S)) if p > Ia else 0.0 for p in P_list]
    return {
        "method": "SCS Curve Number",
        "cn_input_amc_ii": cn,
        "amc": amc.upper(),
        "cn_used": round(cn_used, 2),
        "S_mm": round(S, 3),
        "Ia_mm": round(Ia, 3),
        "ia_ratio": ia_ratio,
        "rainfall_mm": P_list,
        "runoff_mm": [round(q, 3) for q in Q],
        "runoff_coefficient": [round(q / p, 3) if p > 0 else 0.0 for q, p in zip(Q, P_list)],
    }


def kirpich_tc(length_m: float, slope_m_per_m: float) -> float:
    """Kirpich time of concentration in minutes: tc = 0.01947 L^0.77 S^-0.385 (L in m)."""
    if length_m <= 0 or slope_m_per_m <= 0:
        raise ValueError("Length and slope must be positive.")
    return 0.01947 * length_m**0.77 * slope_m_per_m**-0.385


def rational_peak(runoff_coefficient: float, intensity_mm_per_hr: float, area_km2: float) -> dict:
    """Peak discharge Qp = C i A / 3.6 (m^3/s) with i in mm/h and A in km^2."""
    if not 0 < runoff_coefficient <= 1:
        raise ValueError("Runoff coefficient C must be in (0, 1].")
    if intensity_mm_per_hr <= 0 or area_km2 <= 0:
        raise ValueError("Intensity and area must be positive.")
    qp = runoff_coefficient * intensity_mm_per_hr * area_km2 / 3.6
    warnings = []
    if area_km2 > 50:
        warnings.append("Rational method is normally limited to small catchments (roughly < 50 km^2); "
                        "consider unit hydrograph or SCS methods instead.")
    return {
        "method": "Rational method",
        "C": runoff_coefficient,
        "intensity_mm_per_hr": intensity_mm_per_hr,
        "area_km2": area_km2,
        "peak_discharge_m3s": round(qp, 3),
        "note": "Intensity should correspond to a storm duration equal to the time of concentration.",
        "warnings": warnings,
    }
