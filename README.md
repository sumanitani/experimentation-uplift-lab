# Experimentation & Uplift Lab

Measure an email campaign’s incremental conversion lift, then decide whether targeting adds value at a given budget.

[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776AB)](pyproject.toml)
[![MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![CI workflow](https://img.shields.io/badge/CI-GitHub_Actions-2088FF)](.github/workflows/ci.yml)

Product and analytics data science · experimental design, causal ML and business cases

## Decision and results

A retailer with an email experiment needs to decide whether to email everyone or target a subset. Policy value uses the randomized holdout to estimate incremental profit under a shared conversion margin and contact cost. The complete three-arm experiment informs test analysis, while targeting focuses on the men's-email versus no-email comparison.

- **$216 per 1,000 eligible customers** for email-all, versus $110 for the response model and $100 for the selected uplift forest. Both rankers contact at most 40% in this comparison.
- Men’s email raised holdout conversion by **0.88 percentage points** (95% CI 0.58 to 1.19).
- In a zero-effect simulation, checking five times with unadjusted thresholds produced **15.4%** false positives versus **3.5%** under prespecified alpha allocation. CUPED intervals covered the truth **94.8%** of the time.

![Policy comparison or retrieval ablation](reports/figures/comparison.png)

| Policy or configuration | Estimate | 95% interval |
| --- | ---: | ---: |
| Email everyone | $216.31 | $91.34 to $323.31 |
| Response | $109.96 | $17.97 to $190.90 |
| Transformed-outcome forest | $99.77 | $28.30 to $170.72 |

Shown intervals are row-bootstrap intervals. Estimated policy dollars use a $38 margin per conversion and a $0.12 cost per contact. [Results JSON](reports/results.json) · [Comparison CSV](reports/comparison.csv)

## Run the demo

Use Python 3.11 and run the commands from the repository root.

```bash
make setup PYTHON=python3.11
make all
make app
```

The dashboard opens a scenario with the fitted artifact and study charts. Run `make api` for interactive OpenAPI docs at
`http://127.0.0.1:8000/docs`. Example for `POST /target` follows.

`{"history":320,"recency":3,"mens":1,"womens":0,"newbie":0}`

## Data

The results use the **64,000-customer Hillstrom randomized email challenge**. Targeting uses a 14,915-customer holdout in the men’s-email and no-email arms. The CI and Docker pathways use a synthetic randomized experiment. [MineThatData email challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Data guide](data/README.md)

Run `DATA_SOURCE=fixture make all` for an offline sample. After `make setup EXTRAS=dev,benchmark`, run `PYTHONPATH=src .venv/bin/python scripts/criteo.py` for the optional Criteo sample.

## Approach

```mermaid
flowchart LR
    A["Randomized email trial"] --> B["Balance and treatment contrasts"]
    B --> C["Uplift rankers"]
    C --> D["Fixed-budget policy"]
    D --> E["Holdout profit"]
```

- **Experiment design.** The three arms are assigned by the original study. Test contrasts use Welch intervals and Holm or Benjamini–Hochberg adjustment across nine comparisons. Conversion has a Beta-Binomial posterior with a uniform prior. Spend per visitor uses a delta-method standard error. CUPED estimates its coefficient on training observations and applies it to holdout spend.
- **Sequential analysis.** Five looks are prespecified. Each is assigned alpha of 0.01 using a Bonferroni allocation. The simulation uses a t cutoff based on the smallest look to control fixed-look familywise error conservatively. CUPED validation uses a known coefficient in the synthetic data-generating process.
- **Uplift ranking.** Compare S-, T- and X-learners, class transformation and a transformed-outcome forest against a response ranker. Inverse weighting uses the original trial's approximately equal conditional assignment probability in the two retained arms. Estimate AUUC, Qini and uplift at the proposed contact fraction by row bootstrap.
- **Value and scale.** A fixed conversion margin and email cost turn incremental conversions into dollars. The holdout estimate assumes valid randomization, stable observed outcomes, transport to a similar audience, and limited interference. Criteo provides a separate sample-scale ranking experiment.

## Decision recommendation

Use email-all if operating conditions and margins match the study and no budget cap binds. Under a 40% contact cap, compare response and uplift on a new randomized holdout. The current estimates are uncertain and the response ranker has the higher point estimate under that cap.

## Review the work

| Folder | Contents |
| --- | --- |
| `src/` | Data preparation, training, evaluation and decision rules |
| `app/` | Streamlit dashboard and FastAPI endpoint |
| `notebooks/` | [Data](notebooks/01_eda.ipynb) · [Modeling](notebooks/02_modeling.ipynb) · [Decision](notebooks/03_business_analysis.ipynb) |
| `reports/` | Study metrics, evidence tables and comparison figure |
| `tests/` | Data, methods and API checks |
| `docs/` | [Design decisions](docs/DECISIONS.md) and [study report](docs/EXPERIMENT_REPORT.md) |

## Limitations

The trial reflects a specific cohort and campaign. Profit uses an assumed conversion margin and email fee. The campaign analysis covers a Bayesian conversion model, while spend is analyzed with frequentist contrasts and CUPED. The optional Criteo sample was outside the verified run.

## Author

Suman Itani · Physics PhD candidate at the University of New Hampshire · [Email](mailto:suman.itani@unh.edu)
