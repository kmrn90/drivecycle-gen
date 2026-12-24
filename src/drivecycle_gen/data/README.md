# Bundled Data

Regenerate these files with [scripts/build_station_lists.py](../../../scripts/build_station_lists.py). Each dataset records its snapshot date. For licenses and required legal notices, see [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md).

## `city_congestion.csv`

Peak Travel Time Index (weekday 6–10 am and 3–7 pm, freeways and arterials combined) for 101 U.S. urban areas in 2024, with approximate city centers.

Source: Table 1, 2025 Urban Mobility Report (Texas A&M Transportation Institute / INRIX).

## North America

- **`fuel_stations.npz`** — Fuel stations in the US, Canada, and Mexico (position and name), extracted from OpenStreetMap via [QLever](https://qlever.dev/osm-planet).
- **`fast_chargers.npz`**, **`level2_chargers.npz`** — Public DC fast and Level 2 chargers in the US and Canada (position, name, network, power, plugs, port count, and lodging flag for Level 2). Missing power defaults to 50 kW for fast chargers and 7.2 kW for Level 2. Source: [Alternative Fuel Stations](https://developer.nlr.gov/docs/transportation/alt-fuel-stations-v1/) (DOE/NLR/ALLIANCE).

## Europe

- **`fuel_stations_eu.npz`**, **`fast_chargers_eu.npz`**, **`level2_chargers_eu.npz`** — Public fuel stations (~181,000), DC fast chargers (~29,700), and Level 2 chargers (~123,500) extracted from OpenStreetMap (2026-12-20) via [QLever](https://qlever.dev/osm-planet), covering mainland Europe to 45°E, Turkey, Iceland, Atlantic islands, and the Mediterranean strip north of 34.5°N.
  - Excludes private sites, non-car chargers (bikes, buses, trucks), and CHAdeMO-only or household-socket sites.
  - Fast charger plugs: CCS2, CHAdeMO, Tesla. Level 2 sites within 75 m of lodging are flagged for overnight charging.
  - When missing, fast-charger power uses the network median (if at least 10 sites report power) or defaults to 50 kW (150 kW for Tesla); Level 2 defaults to 11 kW.
- **`fast_chargers_de.npz`**, **`level2_chargers_de.npz`**, **`fast_chargers_fr.npz`**, **`level2_chargers_fr.npz`** — Official national registers for Germany ([Bundesnetzagentur](https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/E-Mobilitaet/Ladesaeulenkarte/start.html), 2026-12-08) and France ([IRVE](https://www.data.gouv.fr/datasets/beta-bases-nationales-des-points-de-recharge-pour-vehicules-electriques-en-france-irve), 2026-12-20), merged with OpenStreetMap at load time (sites within 150 m fast / 100 m Level 2 are deduplicated). Power is capped at 400 kW (DC) and 22 kW (Level 2).
- **`register_area.npz`** — Simplified (~1 km) country outlines from OpenStreetMap/Nominatim marking where bundled charger coverage is high.

### European Charger Coverage

Snapshot from [scripts/check_charger_coverage.py](../../../scripts/check_charger_coverage.py) (2026-12-21):

| Region | Register sites | OSM overlap | Combined est. |
|---|---|---|---|
| Germany, fast | 15,860 | 39% | 95% |
| France, fast | 12,478 | 31% | 91% |
| Germany, Level 2 | 48,976 | 50% | 92% |
| France, Level 2 | 33,195 | 44% | 91% |

Other European countries rely on OpenStreetMap alone and may have gaps.
