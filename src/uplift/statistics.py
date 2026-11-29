"""Randomized-experiment contrasts, multiplicity and repeated-look validation."""
import numpy as np
from scipy import stats


def effect(treatment, control):
    a, b = np.asarray(treatment), np.asarray(control)
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return dict(effect=float(diff), low=float(diff), high=float(diff), p=float(diff == 0))
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    radius = stats.t.ppf(0.975, df) * se
    return dict(
        effect=float(diff),
        low=float(diff - radius),
        high=float(diff + radius),
        p=float(2 * stats.t.sf(abs(diff / se), df)),
    )


def adjust(p, method):
    p = np.asarray(p)
    order = np.argsort(p)
    k = len(p)
    if method == "holm":
        v = np.maximum.accumulate(p[order] * (k - np.arange(k)))
    elif method == "bh":
        v = np.minimum.accumulate((p[order] * k / np.arange(1, k + 1))[::-1])[::-1]
    else:
        raise ValueError(method)
    out = np.empty_like(v)
    out[order] = np.minimum(1, v)
    return out


def ratio_variance(spend, visit):
    a, b = np.asarray(spend), np.asarray(visit)
    if b.mean() == 0:
        raise ValueError("Spend per visitor requires observed visits")
    ratio = a.mean() / b.mean()
    return ratio, np.var(a - ratio * b, ddof=1) / (len(a) * b.mean() ** 2)


def sample_per_arm(baseline, mde, power=0.8):
    return int(
        np.ceil(
            2
            * baseline
            * (1 - baseline)
            * ((stats.norm.ppf(0.975) + stats.norm.ppf(power)) / mde) ** 2
        )
    )


def simulation(nsim, seed):
    """Independent known-effect experiments and five prespecified interim looks."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(nsim, 2, 200))
    noise = rng.normal(size=x.shape)
    y = x + noise
    zscores = []
    for n in [40, 80, 120, 160, 200]:
        d = y[:, 1, :n].mean(1) - y[:, 0, :n].mean(1)
        se = np.sqrt(y[:, :, :n].var(2, ddof=1).sum(1) / n)
        zscores.append(abs(d / se))
    z = np.array(zscores)
    # Covariate coefficient 1 is known in this validation DGP.
    adjusted = y - x
    diff = adjusted[:, 1].mean(1) - adjusted[:, 0].mean(1)
    se = np.sqrt(adjusted.var(2, ddof=1).sum(1) / 200)
    return dict(
        fixed_false_positive=float((z[-1] > 1.96).mean()),
        naive_peeking=float((z.max(0) > 1.96).mean()),
        alpha_spending=float((z.max(0) > stats.t.ppf(1 - 0.05 / 10, 78)).mean()),
        coverage=float((abs(diff) < 1.96 * se).mean()),
        cuped_bias=float(diff.mean()),
    )
