# Design decisions

Decide whether to contact all customers and quantify cost-adjusted alternatives at fixed capacity.

## Experiment design

The three arms are assigned by the original study. Test contrasts use Welch intervals and Holm or Benjamini–Hochberg adjustment across nine comparisons. Conversion has a Beta-Binomial posterior with a uniform prior. Spend per visitor uses a delta-method standard error. CUPED estimates its coefficient on training observations and applies it to holdout spend.

## Sequential analysis

Five looks are prespecified. Each is assigned alpha of 0.01 using a Bonferroni allocation. The simulation uses a t cutoff based on the smallest look to control fixed-look familywise error conservatively. CUPED validation uses a known coefficient in the synthetic data-generating process.

## Uplift ranking

Compare S-, T- and X-learners, class transformation and a transformed-outcome forest against a response ranker. Inverse weighting uses the original trial's approximately equal conditional assignment probability in the two retained arms. Estimate AUUC, Qini and uplift at the proposed contact fraction by row bootstrap.

## Value and scale

A fixed conversion margin and email cost turn incremental conversions into dollars. The holdout estimate assumes valid randomization, stable observed outcomes, transport to a similar audience, and limited interference. Criteo provides a separate sample-scale ranking experiment.

## Evidence scope

The main pipeline uses Hillstrom. The optional Criteo runner is independent and passes a size cap through YAML, with fixed access and preprocessing assumptions.

The trial reflects a specific cohort and campaign. Profit uses an assumed conversion margin and email fee. The campaign analysis covers a Bayesian conversion model, while spend is analyzed with frequentist contrasts and CUPED. The optional Criteo sample was outside the verified run.

## Reproducibility

The YAML config records the seed, dataset and decision assumptions. `make all`
runs the data preparation, evaluation, executed notebooks and tests. MLflow
records the configuration and metrics in a local experiment store. See the
[checked-in evidence](../reports/results.json) for the dataset used in the README.
