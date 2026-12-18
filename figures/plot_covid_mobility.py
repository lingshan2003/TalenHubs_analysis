"""Reproduce the 2019–2020 mobility change figure from manuscript counts."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "covid_mobility_counts.csv").open(newline="") as handle:
        groups = list(csv.DictReader(handle))

    classes = {
        "declining": ("Declining (< −15%)", "#B65E17"),
        "unchanged": ("Broadly unchanged (±15%)", "#17688C"),
        "increasing": ("Increasing (> 15%)", "#14866B"),
    }
    totals = [int(row["total"]) for row in groups]
    for row, total in zip(groups, totals):
        if total <= 0 or sum(int(row[key]) for key in classes) != total:
            raise ValueError(f"Incorrect total for {row['entity']}")

    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.15, top=0.77)
    fig.set_facecolor("white")
    fig.suptitle("Mobility changes from 2019 to 2020", x=0.08, y=0.96, ha="left",
                 fontsize=19, color="#252525", fontweight="semibold")
    positions = range(len(groups))
    width = 0.23
    for index, (column, (label, color)) in enumerate(classes.items()):
        shares = [100 * int(row[column]) / total for row, total in zip(groups, totals)]
        bars = ax.bar([x + (index - 1) * width for x in positions], shares, width * 0.95,
                      color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in shares],
                     padding=4, fontsize=11, color="#252525")
    ax.set_xticks(positions,
                  [f"{row['entity']}\n$N$ = {total:,}" for row, total in zip(groups, totals)],
                  fontsize=11.5, linespacing=1.35)
    ax.set_ylabel("Share of entities (%)", fontsize=12)
    ax.set_ylim(0, 65)
    ax.set_xlim(-0.47, 3.47)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.tick_params(axis="x", length=0, pad=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#505050")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.8, color="#DEDEDE")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncols=3, frameon=False,
              fontsize=10.7, borderaxespad=0, handlelength=1.65, columnspacing=1.5)
    fig.savefig(directory / "fig02c_covid_structural_type_summary_backbone_filtered.png",
                dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
