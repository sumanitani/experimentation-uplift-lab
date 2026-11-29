# Experiment report · Experimentation & Uplift Lab

## Intended decision

Decide whether to contact all customers and quantify cost-adjusted alternatives at fixed capacity.

## Evaluation population

The results use the **64,000-customer Hillstrom randomized email challenge**. Targeting uses a 14,915-customer holdout in the men’s-email and no-email arms. The CI and Docker pathways use a synthetic randomized experiment.

## Findings

- **$216 per 1,000 eligible customers** for email-all, versus $110 for the response model and $100 for the selected uplift forest. Both rankers contact at most 40% in this comparison.
- Men’s email raised holdout conversion by **0.88 percentage points** (95% CI 0.58 to 1.19).
- In a zero-effect simulation, checking five times with unadjusted thresholds produced **15.4%** false positives versus **3.5%** under prespecified alpha allocation. CUPED intervals covered the truth **94.8%** of the time.

Shown intervals are row-bootstrap intervals. Estimated policy dollars use a $38 margin per conversion and a $0.12 cost per contact.

## Decision

Use email-all if operating conditions and margins match the study and no budget cap binds. Under a 40% contact cap, compare response and uplift on a new randomized holdout. The current estimates are uncertain and the response ranker has the higher point estimate under that cap.

## Limitations

The trial reflects a specific cohort and campaign. Profit uses an assumed conversion margin and email fee. The campaign analysis covers a Bayesian conversion model, while spend is analyzed with frequentist contrasts and CUPED. The optional Criteo sample was outside the verified run.

[Evaluation evidence](../reports/results.json) · [Design decisions](DECISIONS.md)
