# Real gauging stations

Daily discharge files (columns `date, discharge_m3s`) loaded automatically by the app.
Source: India-WRIS / Central Water Commission, downloaded with HydroSwift.

To add a station:
1. Run `load_wris_station.ipynb` with the station code; it saves a cleaned CSV.
2. Copy that CSV here, e.g. `stations/kallooppara.csv`.
3. Add an entry to `stations.json` (dataset name, file, name, river, code, latitude, longitude).
