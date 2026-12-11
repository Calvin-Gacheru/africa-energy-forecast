# Africa Energy & CO₂ to 2030: Backtested Forecasts for 54 Countries

![CI](https://github.com/Calvin-Gacheru/africa-energy-forecast/actions/workflows/ci.yml/badge.svg)
![Dashboard](https://github.com/Calvin-Gacheru/africa-energy-forecast/actions/workflows/pages.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Data](https://img.shields.io/badge/data-Our%20World%20in%20Data-orange)

**How much electricity will African countries generate in 2030, and how much CO₂ will they emit?** This project forecasts three indicators for **all 54 African countries**. It compares five forecasting methods in a large rolling-origin backtest (≈41,000 scored forecasts) and publishes the results as an interactive dashboard that **rebuilds itself every week**.

> **Full analysis with outputs and interpretation:** [`notebooks/energy_forecast_analysis.ipynb`](notebooks/energy_forecast_analysis.ipynb)
> **Live dashboard:** https://calvin-gacheru.github.io/africa-energy-forecast/ (once GitHub Pages is enabled; see *Reproducing the project*)

![Dashboard preview](docs/dashboard_preview.png)

---

## Table of contents
1. [Problem](#1-problem)
2. [Key results](#2-key-results)
3. [Data science lifecycle](#3-data-science-lifecycle)
4. [Data](#4-data)
5. [Methodology](#5-methodology)
6. [Results and interpretation](#6-results-and-interpretation)
7. [Deployment: self-updating dashboard](#7-deployment-self-updating-dashboard)
8. [MLOps](#8-mlops)
9. [Reproducing the project](#9-reproducing-the-project)
10. [Project structure](#10-project-structure)
11. [Testing and CI](#11-testing-and-ci)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Problem
Energy planners, journalists, investors and students need **credible, comparable baseline outlooks** for African power systems. Most published outlooks cover only a few large countries, use opaque models, or give point forecasts with no honest uncertainty. This project asks:
1. Which forecasting method actually works best on short annual energy series, judged by a fair backtest rather than by assumption?
2. Where are African electricity and emissions heading by 2030 on current trends, and how uncertain is that?

## 2. Key results
| | Result |
|---|---|
| 🧪 | **41,310 forecasts** scored in a rolling-origin backtest (12 origins × 1–5-year horizons × 54 countries × 3 targets) |
| 🏆 | **Simple methods win.** Drift is best for electricity (MASE 1.82) and a median ensemble for CO₂ (1.81). Damped ETS and a global LightGBM model lose on their own. |
| 🎲 | **Renewables share is close to unpredictable** from its own history (it moves in jumps when big projects open), so "no change" is the honest forecast. |
| ⚡ | Africa's electricity generation: **982 TWh → ≈1,095 TWh by 2030** (+11.5%). CO₂: 1,554 → ≈1,648 Mt (+6%). |
| 🚀 | Fastest growth among larger systems: **Guinea, Congo, Mali, Ethiopia, Ghana** (+28–49%). |
| 🔁 | The full pipeline **re-runs every Monday** on fresh data and republishes the dashboard only if the quality gates pass. |

## 3. Data science lifecycle
Every stage of the lifecycle is implemented, tested and documented:

| # | Stage | What was done | Where |
|---|---|---|---|
| 1 | **Problem framing** | 2030 outlook for 54 countries with honest uncertainty | README §1 |
| 2 | **Data acquisition** | OWID energy + CO₂ tables, refreshed weekly | `data.py` |
| 3 | **Validation & cleaning** | Required columns, ranges, duplicates, coverage, freshness; contiguous series only | `validate.py`, `data.py` |
| 4 | **Exploratory analysis** | Concentration, growth paths, renewables mix | notebook §2 |
| 5 | **Feature engineering** | Scale-free lag features for the global model (log or level transform) | `models.py` |
| 6 | **Modelling** | Naive, drift, damped ETS, global LightGBM, median ensemble | `models.py` |
| 7 | **Evaluation** | Rolling-origin backtest, 41k forecasts, MASE by horizon | `backtest.py` |
| 8 | **Interpretation** | Error analysis of step changes; empirical prediction intervals | notebook §5–6 |
| 9 | **Deployment** | Self-contained dashboard published to GitHub Pages | `dashboard.py`, `pages.yml` |
| 10 | **Monitoring** | Weekly refresh, quality gates, revision and freshness report | `monitoring.py` |

## 4. Data
| | |
|---|---|
| **Source** | Our World in Data: [energy](https://github.com/owid/energy-data) and [CO₂](https://github.com/owid/co2-data) datasets (CC BY 4.0), built on Energy Institute, Ember and Global Carbon Project data |
| **Coverage** | 54 African countries × 3 targets, 2000–2025 (≈25 annual points per series) |
| **Targets** | Electricity generation (TWh) · CO₂ emissions (Mt) · renewables share of electricity (%) |
| **Cleaning** | Only each series' latest **gap-free** run of years is kept, so no interpolation is needed |

The picture is **highly concentrated**: Egypt and South Africa generate about half of Africa's electricity, and the top 5 countries produce 68% of generation and 73% of CO₂. Renewables shares range from under 10% (11 countries, mostly North African gas and oil) to 90% or more (10 countries, mostly hydro).

## 5. Methodology
```
OWID (GitHub) ─► data.py ─► validate.py ─► tidy panel (54 countries × 3 targets)
                                   │
backtest.py   12 origins (2012–2023) × horizons 1–5 × 5 models → MASE + error quantiles
                                   │
forecast.py   backtest winner per target → 2030, 80% intervals from real past errors
                                   │
dashboard.py ─► reports/dashboard.html ─► GitHub Pages (weekly cron)
```
| Model | Idea |
|---|---|
| `naive` | Next year = this year |
| `drift` | Continue the average change of the last 10 years |
| `ets` | Damped-trend exponential smoothing per country (log scale for TWh and Mt) |
| `global_gbm` | **One LightGBM model trained across all countries** on scale-free lag features, predicting each horizon directly |
| `ensemble` | Median of drift, ETS and the global model |

**Metric: MASE.** Each error is divided by that series' typical year-on-year change (floored for near-constant series), so Egypt and Comoros can be compared fairly. **Intervals** come from the empirical 10th/90th percentiles of the winning model's backtest errors at each horizon, not from textbook normality assumptions.

## 6. Results and interpretation

### 6.1 Backtest
| Target | naive | drift | ets | global_gbm | ensemble |
|---|---|---|---|---|---|
| Electricity generation | 2.375 | **1.819** | 2.338 | 2.263 | 1.891 |
| CO₂ emissions | 2.252 | 1.830 | 2.114 | 1.951 | **1.805** |
| Renewables share | **6.852** | 7.025 | 7.313 | 7.546 | 6.989 |

![Backtest](reports/backtest_mase.png)

- **Short annual series favour simple methods** (the classic M-competition lesson). African electricity grows close to linearly, so continuing the recent trend is hard to beat.
- **Pooling helps.** The global model beats per-country ETS for CO₂ and electricity, and has the lowest error for 12 countries on CO₂, which is why it earns its place in the ensemble.
- **Errors grow roughly linearly with horizon:** 5-year forecasts are about 2.5× as uncertain as 1-year forecasts.

### 6.2 Where forecasts fail
The biggest errors come from **step changes caused by single large projects**, which no trend model can anticipate: Guinea's dams (Kaléta, Souapiti), Botswana's Morupule B coal plant, or Djibouti's and Liberia's renewables share jumping from 0% to 30–57% when one plant connected. For these countries, knowing the **project pipeline** is worth more than any statistical model.

### 6.3 Forecasts to 2030
| | Latest | 2030 (central) |
|---|---|---|
| Africa electricity generation | 982 TWh | ≈1,095 TWh |
| Africa CO₂ | 1,554 Mt | ≈1,648 Mt |
| Kenya electricity | 14.0 TWh | 16.2 TWh (80% range 12.6–25.3) |

Emissions grow more slowly than electricity, which is consistent with renewables' growing role. The exact numbers update with every weekly run (`reports/forecast_summary.json`).

## 7. Deployment: self-updating dashboard
`dashboard.py` writes one self-contained HTML page (Plotly). You can pick a country and indicator, and see history, the forecast, an 80% band and headline cards. The `pages.yml` workflow re-runs the whole pipeline every Monday, checks the quality gates, writes a data-monitoring report, and publishes to GitHub Pages.

## 8. MLOps
The project runs like a production ML system, not just a notebook.

```
 git push ─► CI: lint ─► unit tests ─► full pipeline on real data ─► quality gates ─┐
                                        (validation → training → evaluation)        │ pass
                                        MLflow logs every run + registers model     ▼
                                                                 Pages: rebuild dashboard ─► publish to GitHub Pages (weekly cron)
```

| Capability | Implementation | Try it |
|---|---|---|
| **Experiment tracking & model registry** | MLflow logs parameters, metrics, plots and the model on every run, and registers the backtest and forecast runs (two experiments) with a new version each time | `make all && make mlflow-ui` |
| **Reproducible pipeline** | DVC pipeline (`dvc.yaml`) with data, models and metrics as tracked outputs. Only changed stages re-run | `dvc repro` · `dvc metrics diff` |
| **Data validation** | pandera schemas run on every load: required OWID columns, non-negative values, shares ≤ 100%, no duplicate country-year rows, ≥ 50 countries per target, series freshness | runs automatically in `make data` |
| **Quality gates** | Versioned thresholds in `mlops/quality_gates.yaml`. CI fails, and nothing is published, if any metric regresses | `make gate` |
| **CI/CD** | `ci.yml` (lint, tests, real-data pipeline, gates) · `pages.yml` re-runs the pipeline **every Monday** on fresh OWID data and publishes the dashboard only if the gates pass | GitHub Actions tab |
| **Data monitoring** | `make monitor`: coverage, stale series and **historical revisions** since the last refresh | `make monitor` |
| **Model card** | Intended use, data, metrics, limitations and risks | [`MODEL_CARD.md`](MODEL_CARD.md) |

**Why data monitoring here:** OWID revises past values as its sources update. The revision report shows whether a change in the 2030 forecast comes from new data or from the model.

## 9. Reproducing the project
```bash
git clone https://github.com/Calvin-Gacheru/africa-energy-forecast.git
cd africa-energy-forecast
python -m venv .venv && source .venv/bin/activate
make install                 # package + dev + MLOps tools
make all                     # data → backtest → forecast → dashboard (≈40 s)
make gate                    # quality gates
xdg-open reports/dashboard.html   # macOS: open reports/dashboard.html
jupyter lab notebooks/energy_forecast_analysis.ipynb
```
**Enable the live dashboard:** in the GitHub repo, go to **Settings → Pages → Source: GitHub Actions**.
**Docker:** `docker build -t energy . && docker run --rm -v $PWD/reports:/app/reports energy`

## 10. Project structure
```
├── src/energy/
│   ├── data.py          download OWID, filter 54 countries, contiguous series
│   ├── validate.py      schema + coverage + freshness checks
│   ├── models.py        naive, drift, damped ETS, global LightGBM, ensemble
│   ├── backtest.py      rolling-origin evaluation, MASE, error quantiles
│   ├── forecast.py      fit the winner per target, forecast to 2030 with intervals
│   ├── dashboard.py     self-contained Plotly dashboard
│   ├── monitoring.py    freshness, coverage and data-revision report
│   ├── tracking.py      MLflow experiment tracking
│   └── quality_gate.py  CI quality gates
├── notebooks/           executed analysis notebook
├── reports/             backtest.json, forecasts, dashboard.html, figures
├── mlops/               quality-gate thresholds
├── dvc.yaml             reproducible pipeline definition
├── tests/               models, panel building, backtest, validation, monitoring
├── .github/workflows/   ci.yml (tests + pipeline + gates) · pages.yml (weekly publish)
├── MODEL_CARD.md · Dockerfile · Makefile · pyproject.toml
```

## 11. Testing and CI
`pytest` checks every forecasting method on known series, that the global model learns shared growth, contiguous-series filtering, that the backtest beats naive on trending data, validation failures (negative values, shares above 100%, missing coverage, missing columns) and the revision report. Tests that need country tables use small constructed tables in the OWID layout, so they run offline in seconds. All reported results come from the real OWID data.

## 12. Limitations and future work
- **Purely statistical.** There are no GDP, population, policy or planned-plant inputs. Adding known project pipelines (dams and solar parks under construction) would beat any trend model.
- About 25 annual points per series. Intervals beyond 5 years are extrapolated from 5-year errors.
- OWID revises history, so results shift slightly between weekly runs (tracked by `make monitor`).
- **Next:** hierarchical reconciliation (countries → regions → continent), scenario inputs, and per-capita and access indicators.

## 13. References
- Ritchie, H., Rosado, P., & Roser, M. *Energy* and *CO₂ and Greenhouse Gas Emissions*. Our World in Data.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting* (MASE).
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition. *International Journal of Forecasting*.

---
**Author:** Calvin Gacheru · Licence: MIT (code). Data: Our World in Data, CC BY 4.0.
