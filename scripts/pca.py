"""Reproduce the Stage 3 PCA results, robustness checks, and report figure."""

import hashlib
import json
import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import load_data  # noqa: E402

DATA = ROOT / "data/processed/phishing_audited.csv"
RESULTS = ROOT / "results/pca"
FIGURE = ROOT / "report/images/pca/dimension_estimates.png"
CONDITION_NUMBER = 10
BOOTSTRAP_DRAWS = 300
BOOTSTRAP_SEED = 20261213
RULES = ("Kaiser", "Broken stick", "Condition number (10)")
COLORS = ("#28787f", "#965a09", "#864266")


def measure_spectrum(covariance):
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    shares = eigenvalues / eigenvalues.sum()
    components = np.arange(1, len(shares) + 1)
    broken_stick = np.cumsum((1 / components)[::-1])[::-1] / len(shares)

    # The lecture retains a leading prefix, even if a later PC clears its stick.
    below_stick = np.flatnonzero(shares < broken_stick)
    stick_dimension = int(below_stick[0]) if below_stick.size else len(shares)
    dimensions = (
        int(np.count_nonzero(shares > 1 / len(shares))),
        stick_dimension,
        int(np.count_nonzero(shares >= shares[0] / CONDITION_NUMBER)),
    )

    spectrum = pd.DataFrame({
        "component": components,
        "eigenvalue": eigenvalues,
        "variance_share": shares,
        "cumulative_share": np.cumsum(shares),
        "broken_stick_share": broken_stick,
        "kaiser_threshold": 1 / len(shares),
        "condition_number_threshold": shares[0] / CONDITION_NUMBER,
    })
    return spectrum, dimensions


def plot_dimensions(spectrum, dimensions):
    fig = Figure(figsize=(10.5, 3.65), layout="constrained")
    scree, cumulative = fig.subplots(1, 2)
    component = spectrum["component"]
    scree.plot(component, spectrum["variance_share"], "o-", color="#172b4d",
               markersize=3, linewidth=1.6, label="Observed")
    scree.plot(component, spectrum["kaiser_threshold"], "--", color=COLORS[0],
               label=RULES[0])
    scree.plot(component, spectrum["broken_stick_share"], "-.", color=COLORS[1],
               label=RULES[1])
    scree.plot(component, spectrum["condition_number_threshold"], ":", color=COLORS[2],
               linewidth=2, label=RULES[2])
    first_crossing = dimensions[1] + 1
    if first_crossing <= len(component):
        scree.annotate(
            f"First crossing at PC {first_crossing}",
            (first_crossing, spectrum["variance_share"].iloc[first_crossing - 1]),
            xytext=(20, 32), textcoords="offset points", color=COLORS[1], fontsize=9,
            arrowprops={"arrowstyle": "->", "color": COLORS[1]},
        )
    scree.set(
        title="Variance per component", ylabel="Share of total variance",
        xlim=(0.5, len(component) + 0.5), xticks=[1, 5, 10, 15, 20, 25, 30],
        ylim=(0, 0.195),
    )
    scree.legend(frameon=False, loc="upper right", fontsize=9)

    cumulative.plot(np.r_[0, component], np.r_[0, spectrum["cumulative_share"]],
                    color="#172b4d", linewidth=1.8)
    for count, color in zip(dimensions, COLORS):
        share = spectrum["variance_share"].iloc[:count].sum()
        cumulative.scatter(count, share, color=color, zorder=3)
        cumulative.annotate(f"{count} PCs · {share:.1%}", (count, share),
                            xytext=(6, -13), textcoords="offset points", color=color)
    cumulative.set(
        title="Variance retained", ylabel="Cumulative share",
        xlim=(0, len(component) + 0.5), xticks=np.arange(0, len(component) + 1, 5),
        ylim=(0, 1.05),
    )

    for ax in (scree, cumulative):
        ax.set_xlabel("Principal component")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=190)


def bootstrap_dimensions(vectors, group_sizes):
    """Resample groups with replacement, retaining all records in selected groups."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    group_count = len(vectors)
    tallies = {rule: Counter() for rule in RULES}
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = rng.integers(group_count, size=group_count)
        multiplicities = np.bincount(sampled, minlength=group_count)
        covariance = np.cov(
            vectors, rowvar=False, ddof=0, aweights=multiplicities * group_sizes
        )
        standard_deviations = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(standard_deviations, standard_deviations)
        _, dimensions = measure_spectrum(correlation)
        for rule, count in zip(RULES, dimensions):
            tallies[rule][count] += 1

    return pd.DataFrame([
        {
            "rule": rule,
            "retained_components": count,
            "resamples": frequency,
            "resample_share": frequency / BOOTSTRAP_DRAWS,
        }
        for rule, tally in tallies.items()
        for count, frequency in sorted(tally.items())
    ])


def main():
    predictors, _, groups, _ = load_data(DATA)
    values = predictors.to_numpy(dtype=float)
    first_in_group = ~groups.duplicated().to_numpy()
    unique_vectors = values[first_in_group]
    group_sizes = groups.map(groups.value_counts()).to_numpy()[first_in_group]
    representations = {
        "standardized": np.corrcoef(values, rowvar=False),
        "centered_only": np.cov(values, rowvar=False, ddof=0),
        "unique_vectors_standardized": np.corrcoef(unique_vectors, rowvar=False),
        "unique_vectors_centered_only": np.cov(unique_vectors, rowvar=False, ddof=0),
    }
    spectra = []
    summaries = []
    for name, covariance in representations.items():
        spectrum, dimensions = measure_spectrum(covariance)
        spectrum.insert(0, "representation", name)
        spectra.append(spectrum)
        for rule, count in zip(RULES, dimensions):
            summaries.append({
                "representation": name,
                "rule": rule,
                "retained_components": count,
                "retained_variance_share": spectrum["variance_share"].iloc[:count].sum(),
            })
        if name == "standardized":
            plot_dimensions(spectrum, dimensions)

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(spectra, ignore_index=True).to_csv(
        RESULTS / "spectrum.csv", index=False, float_format="%.10f"
    )
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "dimensions.csv", index=False, float_format="%.10f")
    bootstrap = bootstrap_dimensions(unique_vectors, group_sizes)
    bootstrap.to_csv(RESULTS / "bootstrap_dimensions.csv", index=False, float_format="%.10f")
    provenance = {
        "command": "python scripts/pca.py",
        "data": DATA.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "rows": len(predictors),
        "distinct_vectors": len(unique_vectors),
        "group_bootstrap": {
            "resamples": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "unit": "feature_group",
            "groups_drawn_per_resample": len(unique_vectors),
            "representation": "standardized",
        },
        "predictors": predictors.columns.tolist(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit-learn": version("scikit-learn"),
        },
    }
    (RESULTS / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("\nGroup bootstrap")
    print(bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
