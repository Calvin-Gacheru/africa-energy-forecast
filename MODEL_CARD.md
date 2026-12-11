# Model Card: Africa Energy & CO₂ Forecasting System

| | |
|---|---|
| **Models** | Per-target backtest winner: drift (electricity generation), median ensemble of drift + damped ETS + global LightGBM (CO₂), naive (renewables share) |
| **Tracking** | MLflow experiments `africa-energy-backtest` and `africa-energy-forecast` |
| **Owner** | Calvin Gacheru |
| **Refresh** | Weekly GitHub Actions run: new OWID data → validation → backtest → quality gates → forecasts → dashboard |

## Intended use
- **Primary use:** trend-based outlooks and scenario baselines to 2030 for 54 African countries, for education, journalism and early-stage planning.
- **Out of scope:** investment or grid-planning decisions without engineering inputs (planned plants, demand studies).

## Data
Our World in Data energy and CO₂ datasets (CC BY 4.0), 2000–2025. Validation runs on every refresh: required columns, value ranges, no duplicates, coverage of ≥ 50 countries per target, and series freshness.

## Evaluation
Rolling-origin backtest: 12 origins × 1–5-year horizons × 54 countries × 3 targets = 41,310 scored forecasts, measured with MASE. Selected models: electricity 1.82, CO₂ 1.81, renewables share 6.85 (all methods do poorly on renewables, which move in jumps). Prediction intervals come from empirical backtest error quantiles.

## Limitations
Purely statistical. The largest errors come from step changes caused by single large projects (e.g. Guinea's dams, Botswana's Morupule B). There are only about 25 annual points per series.

## Monitoring
`make monitor` reports coverage, stale series and **historical revisions** between weekly refreshes. Quality gates stop the dashboard from publishing if backtest accuracy degrades.
