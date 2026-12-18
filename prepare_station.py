"""Turn a downloaded HydroSwift/WRIS file into a clean daily CSV and run quality checks.

Usage (Anaconda Prompt, in the project folder):
    python prepare_station.py 017-SWRDKOCHI
    python prepare_station.py 029-SWRDKOCHI

or in Jupyter:
    !python prepare_station.py 029-SWRDKOCHI

It finds the station's file under data/wris_output, saves data/<station>_daily.csv and prints a
quality report. Read the report before adding a station to the app.
"""
import glob
import os
import sys

import pandas as pd


def main(code: str) -> None:
    files = [f for f in glob.glob("data/wris_output/**/*.csv", recursive=True)
             if code.lower() in os.path.basename(f).lower()]
    if not files:
        sys.exit(f"No downloaded file for {code} under data/wris_output. Run the download cell first.")
    src = files[0]
    meta = {}
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if ":" in line:
                k, v = line[1:].split(":", 1)
                meta[k.strip()] = v.strip()

    raw = pd.read_csv(src, comment="#")  # HydroSwift puts info lines starting with '#' at the top
    df = pd.DataFrame({"date": pd.to_datetime(raw["time"], errors="coerce"),
                       "discharge_m3s": pd.to_numeric(raw["q"], errors="coerce")}).dropna()
    df = df[df["discharge_m3s"] >= 0]
    daily = df.groupby(df["date"].dt.normalize())["discharge_m3s"].mean()

    # A day of exactly 0 between two high-flow days is a missing reading, not a dry river: remove it
    full = daily.asfreq("D")
    fake_zero = (full == 0) & (full.shift(1) > 100) & (full.shift(-1) > 100)
    removed = list(full[fake_zero].index.date)
    daily = daily.drop(full[fake_zero].index)

    name = meta.get("station_name", code).lower().replace(" ", "_")
    out = f"data/{name}_daily.csv"
    daily.rename_axis("date").reset_index().to_csv(out, index=False)

    # ---------------- quality report ----------------
    annual_max = daily.groupby(daily.index.year).max()
    median_peak = annual_max.median()
    extreme_years = annual_max[annual_max > 4 * median_peak]

    print(f"Station : {meta.get('station_name', code)} ({code})")
    print(f"Location: {meta.get('latitude')}, {meta.get('longitude')}")
    print(f"Saved   : {out}  ({daily.size} days, {daily.index.min().date()} to {daily.index.max().date()})")
    print(f"Peak    : {daily.max():.1f} m3/s on {daily.idxmax().date()}")
    print("\nAnnual maximum by calendar year (m3/s):")
    print(annual_max.round(0).astype(int).to_string())
    print("\nQUALITY CHECKS")
    problems = 0
    if removed:
        print(f"  - Removed {len(removed)} days recorded as 0 between high flows (missing readings), "
              f"e.g. {removed[:3]}")
    if not extreme_years.empty:
        problems += 1
        print(f"  ! Years with peaks over 4x the typical annual peak ({median_peak:.0f} m3/s): "
              f"{ {int(y): round(float(v)) for y, v in extreme_years.items()} } - check these against known floods")
    if annual_max.size < 20:
        print(f"  - Only {annual_max.size} years of data: long return periods will be uncertain.")
    print("  OK, no obvious data errors found." if not problems else
          "  -> Do NOT add this station to the app until the flagged values are checked.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
