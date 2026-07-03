"""
Merge records with the same from_city → to_city pair within each time window (aggregate weight),
and remove self-loops where from_city == to_city.

Input: data_output/city_inflow_5year_cleaned.csv
Output: data_output/city_inflow_5year_merged.csv
"""

import pandas as pd
import os

# ===== Config =====
INPUT_PATH = "./city_data_clean/data_output/city_inflow_5year_cleaned.csv"
OUTPUT_PATH = "./city_data_clean/data_output/city_inflow_5year_merged.csv"

# ===== Read =====
print(f"  Reading: {INPUT_PATH}")
df = pd.read_csv(INPUT_PATH)
print(f"   Original rows: {len(df):,}")

# ===== Remove self-loops (from_city == to_city) =====
n_self_loop = (df["from_city"] == df["to_city"]).sum()
print(f"\n  Removing self-loops (from_city == to_city): {n_self_loop:,} rows")
df = df[df["from_city"] != df["to_city"]].copy()
print(f"   Remaining rows: {len(df):,}")

# ===== Aggregate by (time_window, from_city, to_city) =====
group_cols = ["time_window", "from_city", "to_city", "from_country", "to_country"]
print(f"\n🔗 Aggregating weight by {group_cols}…")
df_agg = df.groupby(group_cols, as_index=False)["weight"].sum()

# Sort by time_window ascending + to_city alphabetically
df_agg.sort_values(["time_window", "to_city"], ascending=[True, True], inplace=True)
df_agg.reset_index(drop=True, inplace=True)

print(f"   Aggregated rows: {len(df_agg):,}")
print(f"   Reduced by: {len(df) - len(df_agg):,} ({(1 - len(df_agg)/len(df))*100:.1f}%)")
print(f"   Weight sum: {df_agg['weight'].sum():,}")

# ===== Sample preview =====
print("\n Sample preview (top 10 by time_window + to_city):")
print(df_agg.head(10).to_string(index=False))

# ===== Save =====
print(f"\n Saving: {OUTPUT_PATH}")
df_agg.to_csv(OUTPUT_PATH, index=False)
print(" Done!")
