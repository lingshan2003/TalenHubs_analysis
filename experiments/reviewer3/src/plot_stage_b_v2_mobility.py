"""Draw the two trajectory diagnostics from the Stage B v2 event table."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import pandas as pd


SOURCE = "science_researchers_primary_reconstructed_trajectory_20261118_v2.csv"
STATISTICS = "primary_trajectory_statistics_20261118_v2.csv"
ANNUAL_FIGURE = "trajectory_volume_and_international_mobility_over_time.png"
TYPE_FIGURE = "trajectory_volume_and_mobility_rates_by_affiliation_transition.png"
TRANSITIONS = {
    "education_to_education": "Education → Education",
    "education_to_employment": "Education → Employment",
    "employment_to_education": "Employment → Education",
    "employment_to_employment": "Employment → Employment",
}
COUNT_COLUMNS = [
    "trajectory_count", "country_comparable_count", "country_changed_count",
    "city_comparable_count", "city_changed_count",
]
BLUE = "#1D6EA6"
RED = "#C52D43"
PURPLE = "#933975"


def aggregate(source, end_year):
    columns = ["trajectory_year", "transition_type", "country_changed", "city_changed"]
    groups = []
    for chunk in pd.read_csv(source / SOURCE, usecols=columns, chunksize=250_000):
        groups.append(chunk.groupby(["trajectory_year", "transition_type"]).agg(
            trajectory_count=("transition_type", "size"),
            country_comparable_count=("country_changed", "count"),
            country_changed_count=("country_changed", "sum"),
            city_comparable_count=("city_changed", "count"),
            city_changed_count=("city_changed", "sum"),
        ))
    totals = pd.concat(groups).groupby(level=[0, 1]).sum().astype("int64")
    expected = pd.read_csv(source / STATISTICS, dtype={"group": str})
    for level, kind in (("year", 0), ("transition_type", 1)):
        observed = totals.groupby(level=kind).sum()
        observed.index = observed.index.astype(str)
        reference = expected.loc[expected["statistics_level"].eq(level)].set_index("group")
        pd.testing.assert_frame_equal(
            observed.sort_index(), reference[COUNT_COLUMNS].sort_index(),
            check_names=False, check_dtype=False,
        )
    included = totals.loc[totals.index.get_level_values(0) <= end_year]
    annual = included.groupby(level=0).sum()
    by_type = included.groupby(level=1).sum().reindex(list(TRANSITIONS))
    assert by_type.notna().all().all() and annual["trajectory_count"].sum() == by_type["trajectory_count"].sum()
    for table in (annual, by_type):
        for unit in ("country", "city"):
            table[f"{unit}_rate"] = table[f"{unit}_changed_count"] / table[f"{unit}_comparable_count"]
    return annual, by_type, int(totals["trajectory_count"].sum())


def axes(size):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    rate = ax.twinx()
    ax.spines[["top", "right"]].set_visible(False)
    rate.spines[["top", "left"]].set_visible(False)
    ax.grid(axis="y", color="#DFE4EA", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    rate.set_ylim(0, 1)
    rate.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig, ax, rate


def annual_plot(annual, output):
    fig, ax, rate = axes((10.8, 5.0))
    yearly = annual.reindex(range(int(annual.index.min()), int(annual.index.max()) + 1))
    ax.plot(yearly.index, yearly["trajectory_count"].fillna(0), color=BLUE, linewidth=2.3)
    ax.set_ylim(0, float(annual["trajectory_count"].max()) * 1.08)
    rate.plot(yearly.index, yearly["country_rate"], color=RED, linestyle="--", linewidth=2.0)
    country_rate = yearly["country_rate"]
    isolated = country_rate.notna() & country_rate.shift().isna() & country_rate.shift(-1).isna()
    rate.scatter(yearly.index[isolated], country_rate[isolated], s=9, color=RED)
    # Leave room for the line and markers at exactly 0% and 100%.
    rate.set_ylim(-0.025, 1.035)
    rate.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("Trajectory volume and international mobility over time", pad=14)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of trajectories", color=BLUE)
    rate.set_ylabel("International mobility rate", color=RED)
    ax.tick_params(axis="y", colors=BLUE)
    rate.tick_params(axis="y", colors=RED)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    fig.savefig(output / ANNUAL_FIGURE, dpi=260, facecolor="white")
    plt.close(fig)


def transition_plot(by_type, output):
    fig, ax, rate = axes((10.8, 5.5))
    ticks = range(len(by_type))
    bars = ax.bar(ticks, by_type["trajectory_count"] / 1e6, width=0.64,
                  color="#BACDE5", edgecolor="#718CAE", label="Trajectory volume")
    country, = rate.plot(ticks, by_type["country_rate"], color=BLUE, marker="o",
                         linewidth=2.1, label="Country change rate")
    city, = rate.plot(ticks, by_type["city_rate"], color=PURPLE, marker="s",
                      linewidth=2.1, label="City change rate")
    ax.set_title("Trajectory volume and mobility rates by affiliation transition", pad=39)
    ax.legend(handles=[bars, country, city], loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncols=3, frameon=False, borderaxespad=0)
    ax.set_xticks(ticks, [label.replace(" → ", " →\n") for label in TRANSITIONS.values()])
    ax.set_ylabel("Number of trajectories (millions)")
    rate.set_ylabel("Mobility rate")
    ax.set_ylim(0, max(by_type["trajectory_count"]) / 1e6 * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    fig.savefig(output / TYPE_FIGURE, dpi=260, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="Directory containing the original Stage B v2 exports.")
    inputs.add_argument("--plot-data", type=Path, help="Directory containing the archived figure CSVs.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--end-year", default=2025, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.source is not None:
        annual, by_type, source_count = aggregate(args.source, args.end_year)
    else:
        annual = pd.read_csv(args.plot_data / ANNUAL_FIGURE.replace(".png", ".csv"), index_col=0)
        by_type = pd.read_csv(args.plot_data / TYPE_FIGURE.replace(".png", ".csv"), index_col=0)
        if annual.index.max() != args.end_year:
            parser.error("--end-year must match the archived CSVs")
        if annual["trajectory_count"].sum() != by_type["trajectory_count"].sum():
            raise ValueError("Archived annual and transition-type totals differ")
        source_count = None
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 16})
    annual_plot(annual, args.output)
    transition_plot(by_type, args.output)
    annual.to_csv(args.output / "annual_plot_data.csv")
    by_type.to_csv(args.output / "transition_plot_data.csv")
    print(json.dumps({
        "source_count": source_count,
        "figure_count": int(annual["trajectory_count"].sum()),
        "first_year": int(annual.index.min()),
        "last_year": int(annual.index.max()),
        "peak_year": int(annual["trajectory_count"].idxmax()),
        "peak_count": int(annual["trajectory_count"].max()),
        "last_year_count": int(annual.iloc[-1]["trajectory_count"]),
        "last_year_country_rate": float(annual.iloc[-1]["country_rate"]),
        "transitions": by_type.to_dict(orient="index"),
    }), flush=True)


if __name__ == "__main__":
    main()
