"""Optional Criteo sample benchmark for T-learner vs response ranking."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklift.datasets import fetch_criteo
from sklearn.model_selection import train_test_split
from uplift.model import classifier
from uplift.run import config

if __name__ == "__main__":
    c = config()
    bunch = fetch_criteo(target_col="conversion", percent10=True)
    X, t, y = bunch.data, np.asarray(bunch.treatment), np.asarray(bunch.target)
    ix = np.random.default_rng(c["seed"]).choice(
        len(y), min(c["criteo_sample"], len(y)), replace=False
    )
    a, b = train_test_split(ix, test_size=0.3, random_state=c["seed"])
    prob = t[a].mean()
    predictions = [
        classifier().fit(X.iloc[a[t[a] == arm]], y[a[t[a] == arm]]).predict_proba(X.iloc[b])[:, 1]
        for arm in (0, 1)
    ]
    z = y[b] * (t[b] / prob - (1 - t[b]) / (1 - prob))
    rows = []
    for label, rank in {
        "response": predictions[1],
        "uplift": predictions[1] - predictions[0],
    }.items():
        rows.append(
            dict(
                model=label,
                targeted_uplift=z[np.argsort(-rank)[: round(0.4 * len(b))]].mean(),
                evaluated=len(b),
            )
        )
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("reports/criteo.csv", index=False)
