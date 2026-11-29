"""Estimate incremental campaign value on an untouched randomized holdout."""
from pathlib import Path
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .statistics import adjust, effect, ratio_variance, sample_per_arm, simulation

URL = "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
RAW = Path("data/raw")
FIELDS = ["history", "recency", "mens", "womens", "newbie"]
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]


def prepare(c):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / (c["source"] + ".csv")
    if c["source"] == "hillstrom":
        if not path.exists():
            pd.read_csv(URL).to_csv(path, index=False)
    elif c["source"] == "fixture":
        rng = np.random.default_rng(c["seed"])
        n = 10000
        arm = rng.choice(ARMS, n)
        history = rng.gamma(2, 120, n)
        visit = rng.random(n) < (0.12 + 0.07 * (arm != ARMS[0]))
        conversion = visit & (rng.random(n) < (0.12 + 0.15 * ((arm == ARMS[1]) & (history > 250))))
        pd.DataFrame(
            dict(
                segment=arm,
                history=history,
                recency=rng.integers(1, 13, n),
                mens=rng.integers(2, size=n),
                womens=rng.integers(2, size=n),
                newbie=rng.integers(2, size=n),
                visit=visit.astype(int),
                conversion=conversion.astype(int),
                spend=conversion * rng.gamma(2, 30, n),
            )
        ).to_csv(path, index=False)
    else:
        raise ValueError(
            "Choose hillstrom or fixture. Use scripts/criteo.py for the scale experiment."
        )


def contrasts(data, seed):
    rows = []
    rng = np.random.default_rng(seed)
    for i, a in enumerate(ARMS):
        for b in ARMS[:i]:
            t = data.loc[data.segment == a]
            u = data.loc[data.segment == b]
            for metric in ["visit", "conversion", "spend"]:
                row = dict(treatment=a, control=b, metric=metric, **effect(t[metric], u[metric]))
                if metric == "conversion":

                    def posterior(d):
                        y = d.conversion
                        return rng.beta(1 + y.sum(), 1 + len(y) - y.sum(), 20000)

                    delta = posterior(t) - posterior(u)
                    row.update(
                        bayes_probability=float((delta > 0).mean()),
                        expected_loss=float(np.maximum(-delta, 0).mean()),
                        credible_low=float(np.quantile(delta, 0.025)),
                        credible_high=float(np.quantile(delta, 0.975)),
                    )
                rows.append(row)
    out = pd.DataFrame(rows)
    out["holm"] = adjust(out.p, "holm")
    out["bh"] = adjust(out.p, "bh")
    return out


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))


def attach(X, t):
    return np.column_stack(
        [X, np.broadcast_to(t, len(X)), np.asarray(X) * np.broadcast_to(t, len(X))[:, None]]
    )


def estimate(X, t, y, seed):
    one = classifier().fit(X[t == 1], y[t == 1])
    zero = classifier().fit(X[t == 0], y[t == 0])
    s = classifier().fit(attach(X, t), y)
    tau = []
    for arm, target in [
        (1, y[t == 1] - zero.predict_proba(X[t == 1])[:, 1]),
        (0, one.predict_proba(X[t == 0])[:, 1] - y[t == 0]),
    ]:
        tau.append(
            HistGradientBoostingRegressor(
                max_iter=45, max_leaf_nodes=7, min_samples_leaf=80, random_state=seed
            ).fit(X[t == arm], target)
        )
    trans = classifier().fit(X, (t == y).astype(int))
    forest = RandomForestRegressor(
        n_estimators=80, min_samples_leaf=150, max_features=0.8, random_state=seed, n_jobs=1
    ).fit(X, 2 * y * (2 * t - 1))
    return dict(one=one, zero=zero, s=s, tau=tau, trans=trans, forest=forest)


def rankings(b, X):
    p = b["one"].predict_proba(X)[:, 1]
    return {
        "Response": p,
        "T-learner": p - b["zero"].predict_proba(X)[:, 1],
        "S-learner": b["s"].predict_proba(attach(X, 1))[:, 1]
        - b["s"].predict_proba(attach(X, 0))[:, 1],
        "X-learner": sum(m.predict(X) for m in b["tau"]) / 2,
        "Class transformation": 2 * b["trans"].predict_proba(X)[:, 1] - 1,
        "Transformed-outcome forest": b["forest"].predict(X),
    }


def values(rank, t, y, fraction, c):
    order = np.argsort(-np.asarray(rank), kind="stable")
    choose = np.zeros(len(t))
    choose[order[: round(fraction * len(t))]] = 1
    lift = 2 * y * (2 * t - 1)
    return choose * (lift * c["conversion_margin"] - c["contact_cost"]), lift[order]


class Request(BaseModel):
    history: float = Field(ge=0)
    recency: int = Field(ge=1, le=12)
    mens: int = Field(ge=0, le=1)
    womens: int = Field(ge=0, le=1)
    newbie: int = Field(ge=0, le=1)


def decide(req, b, c):
    X = pd.DataFrame([req.model_dump()], columns=FIELDS)
    tau = float(rankings(b, X)[b["selected"]][0])
    return dict(
        estimated_conversion_lift=tau,
        expected_incremental_usd=tau * c["conversion_margin"] - c["contact_cost"],
        target=bool(tau >= b["cutoff"]),
        model=b["selected"],
    )


def fit(c):
    from .run import interval

    d = pd.read_csv(RAW / (c["source"] + ".csv"))
    counts = d.segment.value_counts().reindex(ARMS)
    if counts.isna().any() or not set(d.conversion.unique()) <= {0, 1}:
        raise ValueError("Expected three randomization arms and binary conversions")
    contrasts(d, c["seed"]).to_csv("reports/contrasts.csv", index=False)
    binary = d.loc[d.segment.isin(ARMS[:2])].copy()
    train, test = train_test_split(
        binary, test_size=c["test_fraction"], stratify=binary.segment, random_state=c["seed"]
    )
    train, val = train_test_split(train, test_size=0.22, stratify=train.segment, random_state=9)

    def arrays(d):
        return d[FIELDS], (d.segment == ARMS[1]).astype(int).to_numpy(), d.conversion.to_numpy()

    X, t, y = arrays(train)
    b = estimate(X, t, y, c["seed"])
    X, t, y = arrays(val)
    vr = rankings(b, X)
    b["selected"] = max(
        (n for n in vr if n != "Response"),
        key=lambda n: values(vr[n], t, y, c["fraction"], c)[0].mean(),
    )
    b["cutoff"] = float(np.quantile(vr[b["selected"]], 1 - c["fraction"]))
    X, t, y = arrays(test)
    ranks = rankings(b, X)
    comps = []
    curves = []
    evaluations = []
    rng = np.random.default_rng(47)
    for name, rank in {"Email everyone": np.ones(len(t)), **ranks}.items():
        fraction = 1 if name == "Email everyone" else c["fraction"]
        profit, ordered = values(rank, t, y, fraction, c)
        lo, hi = interval(profit * 1000)
        comps.append(dict(label=name, value=profit.mean() * 1000, low=lo, high=hi))

        def measures(z):
            gain = np.cumsum(z) / len(z)
            area = float(np.trapz(np.r_[0, gain], dx=1 / len(z)))
            return [area, area - z.mean() / 2, z[: max(1, round(len(z) * fraction))].mean()]

        m = measures(ordered)
        # Row bootstrap preserves score/outcome pairing; restore original score order.
        boots = np.array(
            [measures(ordered[np.sort(rng.integers(len(t), size=len(t)))]) for _ in range(100)]
        )
        for j, k in enumerate(["auuc", "qini", "uplift_at_k"]):
            evaluations.append(
                dict(
                    model=name,
                    metric=k,
                    value=m[j],
                    low=np.quantile(boots[:, j], 0.025),
                    high=np.quantile(boots[:, j], 0.975),
                )
            )
        for f in np.linspace(0, 1, 21):
            k = round(f * len(t))
            lift = ordered[:k].sum() / len(t)
            curves.append(
                dict(
                    model=name,
                    fraction=f,
                    gain=lift,
                    profit_per_1000=1000 * (lift * c["conversion_margin"] - f * c["contact_cost"]),
                )
            )
    pd.DataFrame(curves).to_csv("reports/targeting_curves.csv", index=False)
    pd.DataFrame(evaluations).to_csv("reports/uplift_metrics.csv", index=False)
    theta = np.cov(train.history, train.spend)[0, 1] / train.history.var()
    adj = test.spend - theta * (test.history - train.history.mean())
    cuped = effect(adj[t == 1], adj[t == 0])
    a, u = test[t == 1], test[t == 0]
    rt, vt = ratio_variance(a.spend, a.visit)
    rc, vc = ratio_variance(u.spend, u.visit)
    balance = [
        dict(
            feature=f,
            standardized_difference=(a[f].mean() - u[f].mean())
            / np.sqrt((a[f].var() + u[f].var()) / 2),
        )
        for f in FIELDS
    ]
    pd.DataFrame(balance).to_csv("reports/balance.csv", index=False)
    sim = simulation(c["simulations"], c["seed"])
    contrast = effect(y[t == 1], y[t == 0])
    rows = [r for r in comps if r["label"] in ["Email everyone", "Response", b["selected"]]]
    return (
        dict(
            comparison=rows,
            unit="Estimated incremental USD per 1,000 eligible customers",
            chart_title="Email policy value • randomized holdout",
            metrics=dict(
                customers=len(d),
                holdout=len(test),
                srm_p=float(stats.chisquare(counts).pvalue),
                conversion_lift=contrast["effect"],
                policy_value=rows[-1]["value"],
                coverage=sim["coverage"],
            ),
            details=dict(
                selected=b["selected"],
                conversion=contrast,
                simulation=sim,
                cuped=cuped,
                cuped_variance_reduction=1 - adj.var() / test.spend.var(),
                spend_per_visit_difference=rt - rc,
                spend_per_visit_se=np.sqrt(vt + vc),
                sample_size_per_arm=sample_per_arm(0.01, 0.002),
            ),
        ),
        b,
    )
