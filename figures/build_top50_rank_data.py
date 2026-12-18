"""Rebuild the heatmap ranks from the project's original country flow data."""

from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def ranks(edges):
    flows = edges.groupby(["from_country", "to_country"], as_index=False)["traj_count"].sum()
    flows = flows.loc[flows["from_country"].ne(flows["to_country"])]
    graph = nx.from_pandas_edgelist(flows, "from_country", "to_country", "traj_count",
                                    create_using=nx.DiGraph)
    scores = nx.pagerank(graph, weight="traj_count", alpha=0.85)
    return pd.Series(scores, dtype=float).rank(ascending=False, method="min")


def main():
    flows = pd.read_csv(ROOT / "data/country_inflow_1year.csv", keep_default_na=False)
    countries = pd.read_csv(ROOT / "data/country_mapping.csv", keep_default_na=False,
                            encoding="utf-8-sig").set_index("country_code")
    initial = ranks(flows.loc[flows["year"].eq(1980)]).sort_index().nsmallest(50)
    rank_panel = {"1980": initial}
    for start in range(1981, 2026, 3):
        end = start + 2
        rank_panel[f"{start}-{end}"] = ranks(flows.loc[flows["year"].between(start, end)])
    matrix = pd.DataFrame(rank_panel, index=initial.index).astype("Int64").rename_axis("country_iso2")
    matrix.insert(0, "continent", countries["continent"].reindex(matrix.index).fillna("Other"))
    matrix.to_csv(ROOT / "figures/top50_country_rank_heatmap.csv")


if __name__ == "__main__":
    main()
