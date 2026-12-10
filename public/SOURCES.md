# Public sources

The files here are processed by `anc/public.py` from the raw downloads below. All sources are US
federal statistics in the public domain. Raw files are not kept in the repository.

| File / column | Source | Series | Frequency |
|---|---|---|---|
| `daily.csv` `tsa_throughput`, `tsa_mult` | TSA checkpoint travel numbers, tsa.gov/travel/passenger-volumes | persons screened | daily |
| `daily.csv` `market_index` | BLS CPI-U, car and truck rental, US city average, not seasonally adjusted | CUUR0000SETA04 | monthly |
| `daily.csv` `gas_price` | EIA US regular all formulations retail gasoline price, via FRED | GASREGW | weekly |
| `weather.csv` | NOAA NCEI GHCN-Daily, daily summaries | PRCP, SNOW at 12 airport stations | daily |

Notes:
- `tsa_mult` is the day's count divided by that year's daily mean.
- `market_index` is the CPI divided by its January 2023 value. BLS published no October 2025 value
  (no data collection that month); it is filled by linear interpolation.
- Weekly gasoline is carried forward to each day.
- `bad_weather` is precipitation of at least 0.5 in or snowfall of at least 1 in.
- Stations: ATL, ORD, DFW, DEN, LAX, JFK, SFO, SEA, MIA, PHX, BOS, MSP, mapped to regions R00 to R11.
