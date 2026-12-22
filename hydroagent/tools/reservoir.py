"""Simple reservoir mass-balance (sequent operation) simulation."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def reservoir_simulation(inflow_mcm: Sequence[float], demand_mcm: float | Sequence[float],
                         live_capacity_mcm: float, initial_storage_mcm: float | None = None,
                         evaporation_mcm: float | Sequence[float] = 0.0) -> dict:
    """Standard operating policy: meet demand if water is available, spill above capacity.

    Per period: S' = S + I - E; release = min(D, S'); S = S' - release; spill = max(0, S - Cap).
    All volumes are in million cubic metres (MCM) per period.
    """
    I = np.asarray(inflow_mcm, dtype=float)
    n = I.size
    if n == 0:
        raise ValueError("Inflow series is empty.")
    if live_capacity_mcm <= 0:
        raise ValueError("Live capacity must be positive.")
    D = np.broadcast_to(np.asarray(demand_mcm, dtype=float), (n,))
    E = np.broadcast_to(np.asarray(evaporation_mcm, dtype=float), (n,))
    S = live_capacity_mcm if initial_storage_mcm is None else float(initial_storage_mcm)
    storage, release, spill, deficit = [], [], [], []
    for t in range(n):
        avail = max(S + I[t] - E[t], 0.0)
        r = min(D[t], avail)
        S = avail - r
        sp = max(0.0, S - live_capacity_mcm)
        S -= sp
        storage.append(S); release.append(r); spill.append(sp); deficit.append(D[t] - r)
    deficit = np.asarray(deficit)
    failures = int(np.sum(deficit > 1e-9))
    return {
        "method": "Reservoir mass balance, standard operating policy",
        "periods": n,
        "storage_mcm": np.round(storage, 3).tolist(),
        "release_mcm": np.round(release, 3).tolist(),
        "spill_mcm": np.round(spill, 3).tolist(),
        "deficit_mcm": deficit.round(3).tolist(),
        "time_reliability_pct": round(100 * (1 - failures / n), 2),
        "volumetric_reliability_pct": round(100 * float(np.sum(release) / np.sum(D)), 2) if np.sum(D) > 0 else 100.0,
        "failure_periods": failures,
        "total_spill_mcm": round(float(np.sum(spill)), 3),
        "min_storage_mcm": round(float(np.min(storage)), 3),
    }
