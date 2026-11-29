"""Analyze a randomized campaign and compare targeting at a fixed budget."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chisquare

from app.api import artifact
from uplift.model import ARMS, contrasts
from uplift.statistics import sample_per_arm

st.set_page_config(page_title="Experimentation & Uplift Lab", layout="wide")
st.title("Experimentation & Uplift Lab")
st.caption("Measure campaign impact and compare targeting policies on a randomized holdout.")

try:
    config, _ = artifact()
except FileNotFoundError:
    st.info("Run `make train` to generate the study.")
    st.stop()

analyzer, targeting = st.tabs(["A/B Test Analyzer", "Campaign Targeting"])
with analyzer:
    upload = st.file_uploader("Optional experiment CSV", type="csv")
    with st.expander("CSV format"):
        st.write(
            "Use segment, visit, conversion, and spend columns. Segment must be No E-Mail, "
            "Mens E-Mail, or Womens E-Mail. Visit and conversion use 0 or 1. Each arm needs "
            "at least two observations and the sample ratio check assumes equal allocation."
        )
    try:
        source = upload if upload is not None else Path("data/raw") / f"{config['source']}.csv"
        data = pd.read_csv(source)
        columns = ["visit", "conversion", "spend"]
        if not {"segment", *columns}.issubset(data.columns):
            raise ValueError("The CSV is missing required columns.")
        counts = data.segment.value_counts().reindex(ARMS, fill_value=0)
        valid_outcomes = (
            np.isfinite(data[columns].apply(pd.to_numeric, errors="coerce")).all().all()
        )
        if (
            counts.min() < 2
            or counts.sum() != len(data)
            or not valid_outcomes
            or not data[["visit", "conversion"]].isin([0, 1]).all().all()
        ):
            raise ValueError(
                "Provide valid outcomes and at least two observations per recognized arm."
            )
        tests = contrasts(data, config["seed"])
        lift = tests[
            (tests.metric == "conversion")
            & (tests.treatment == ARMS[1])
            & (tests.control == ARMS[0])
        ].iloc[0]
        srm = chisquare(counts).pvalue
        first, second, third = st.columns(3)
        first.metric("Records", f"{len(data):,}")
        second.metric("Sample-ratio p-value", f"{srm:.3g}")
        third.metric("Men’s email conversion lift", f"{lift.effect * 100:.2f} pp")
        if srm < 0.05:
            st.warning("Investigate the allocation imbalance before using the treatment estimates.")
        elif lift.holm < 0.05:
            direction = "increased" if lift.effect > 0 else "decreased"
            st.write(f"Men’s email {direction} conversion versus no email after Holm correction.")
        else:
            st.write("The conversion comparison remains inconclusive after Holm correction.")
        st.dataframe(tests, hide_index=True)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(str(exc))
    st.subheader("Power planning")
    baseline = st.slider("Baseline conversion", 0.001, 0.50, 0.01, 0.001, format="%.3f")
    mdes = np.array([0.001, 0.0015, 0.002, 0.003, 0.004, 0.005])
    power, axis = plt.subplots(figsize=(8, 2.8))
    axis.plot(mdes * 100, [sample_per_arm(baseline, mde) for mde in mdes], marker="o")
    axis.set(
        xlabel="Minimum detectable conversion lift (percentage points)", ylabel="Sample per arm"
    )
    power.tight_layout()
    st.pyplot(power)
    plt.close(power)

with targeting:
    curves = pd.read_csv("reports/targeting_curves.csv")
    options = sorted(round(option * 100) for option in curves.fraction.unique())
    percent = st.slider(
        "Share of eligible customers contacted (%)",
        min_value=min(options),
        max_value=max(options),
        step=options[1] - options[0],
        value=min(options, key=lambda option: abs(option - config["fraction"] * 100)),
    )
    fraction = percent / 100
    st.dataframe(
        curves[np.isclose(curves.fraction, fraction)].sort_values(
            "profit_per_1000", ascending=False
        ),
        hide_index=True,
    )
    chart, axis = plt.subplots(figsize=(8, 3.5))
    for name, points in curves.groupby("model", sort=False):
        axis.plot(points.fraction * 100, points.profit_per_1000, label=name)
    axis.axvline(fraction * 100, linestyle=":", color="#334155")
    axis.set(xlabel="Eligible customers contacted (%)", ylabel="Estimated USD per 1,000")
    axis.legend(loc="best", ncol=2, fontsize=8)
    chart.tight_layout()
    st.pyplot(chart)
    plt.close(chart)
    st.caption("Profit is estimated under the configured contact cost and conversion margin.")
