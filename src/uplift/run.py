"""Run the configured study, persist its decision model and record its evidence."""
import json
import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from . import model


def config() -> dict:
    cfg = yaml.safe_load(Path(os.getenv("CONFIG", "configs/default.yaml")).read_text())
    cfg["source"] = os.getenv("DATA_SOURCE") or cfg["source"]
    return cfg


def interval(values, seed=42, draws=500):
    """Percentile interval of a mean, with one independent unit per element."""
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(a, size=len(a)).mean() for _ in range(draws)]
    return np.quantile(means, [0.025, 0.975]).tolist()


def run() -> dict:
    cfg = config()
    for directory in ("reports/figures", "artifacts", "data/processed"):
        Path(directory).mkdir(parents=True, exist_ok=True)
    result, bundle = model.fit(cfg)
    result["source"] = cfg["source"]
    joblib.dump((cfg, bundle), "artifacts/decision.joblib")
    table = pd.DataFrame(result["comparison"])
    table.to_csv("reports/comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, max(3.3, 0.62 * len(table) + 1.5)))
    ax.barh(table.label, table.value, color=["#526775"] + ["#007d75"] * (len(table) - 1))
    if {"low", "high"}.issubset(table.columns):
        ax.hlines(table.label, table.low, table.high, color="#172c38", lw=2)
    ax.axvline(0, lw=0.6, color="#555")
    ax.set_xlabel(result["unit"])
    ax.set_title(result["chart_title"], loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig("reports/figures/comparison.png", dpi=155)
    plt.close(fig)

    def native(x):
        return x.item() if isinstance(x, np.generic) else x.tolist()

    Path("reports/results.json").write_text(
        json.dumps(result, indent=2, default=native, allow_nan=False) + "\n"
    )
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("experimentation-uplift-lab")
    with mlflow.start_run():
        mlflow.log_params({k: v for k, v in cfg.items() if isinstance(v, (int, float, str))})
        mlflow.log_metrics(result["metrics"])
        mlflow.log_artifact("reports/results.json")
        mlflow.log_artifact("reports/figures/comparison.png")
    return result


if __name__ == "__main__":
    print(json.dumps(run()["metrics"], indent=2))
