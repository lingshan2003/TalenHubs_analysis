"""
Analyze why the cleaned city dataset still has too many unique values — validation script

Core problem: After cleaning, city_inflow_5year_cleaned.csv has 75,292 unique values
across from_city / to_city, far exceeding the global real city count (~13,861).

This script validates the conclusion from three angles:
  1. Frequency distribution — low-frequency entries dominate (long tail)
  2. Non-city pattern classification — categorize 75K cities into 6 non-city types
  3. Reasonable city count estimation — filter to approximate real city count

Output:
  - Console report
  - data_output/city_overcount_analysis.csv — full classification results
"""

import re
import os
import sys
from collections import Counter, defaultdict

import pandas as pd

OUTPUT_DIR = os.path.join("./city_data_clean/data_output")
INFLOW_CLEANED = os.path.join(OUTPUT_DIR, "city_inflow_5year_merged.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# 1. Frequency Distribution
# ══════════════════════════════════════════════════════════════════════════

def analyze_frequency(series):
    """Analyze frequency distribution"""
    total_records = len(series)
    city_counts = Counter(series)
    unique_cities = len(city_counts)

    print(f"\n{'='*70}")
    print(f"1. Frequency Distribution (Total records: {total_records:,})")
    print(f"{'='*70}")

    buckets = [
        (1, 1, "1 time"),
        (2, 2, "2 times"),
        (3, 5, "3-5 times"),
        (6, 10, "6-10 times"),
        (11, 50, "11-50 times"),
        (51, 100, "51-100 times"),
        (101, float("inf"), "100+ times"),
    ]

    table = []
    for lo, hi, label in buckets:
        count = sum(1 for c, n in city_counts.items() if lo <= n <= hi)
        pct = count / unique_cities * 100
        table.append((label, count, pct))
        print(f"  {label:12s}  {count:>8,} cities ({pct:5.1f}%)")

    # Extra: cumulative ≤5 times
    low_freq = sum(1 for c, n in city_counts.items() if n <= 5)
    print(f"\n  {'≤5 total':12s}  {low_freq:>8,} cities ({low_freq/unique_cities*100:.1f}%)")
    print(f"  {'>5 total':12s}  {unique_cities-low_freq:>8,} cities ({(unique_cities-low_freq)/unique_cities*100:.1f}%)")

    # Show top-20 high-frequency cities (should all be real)
    print(f"\n  Top-20 by frequency (should all be real cities):")
    for city, cnt in city_counts.most_common(20):
        print(f"    {cnt:>8,}x  {city}")

    # Show some low-frequency examples
    print(f"\n  Frequency=1 examples (first 20, mostly non-city noise):")
    once = [c for c, n in city_counts.items() if n == 1]
    for c in once[:20]:
        print(f"    {c}")

    return city_counts


# ══════════════════════════════════════════════════════════════════════════
# 2. Non-City Pattern Classification (6 Categories)
# ══════════════════════════════════════════════════════════════════════════

def classify_city_6categories(name):
    """
    Classify a city name into 6 major categories (with subcategories):

    Category 1: Address/Postal/Coordinates
      - Full street addresses: "2 Penn Plaza, Suite 701", "91, Ibrahim Taiwo Road"
      - Postal boxes: "P.O. Box 30568"
      - Postal code / numeric suffix: "44780 bochum", "chennai-600041"
      - GPS coordinates: "-12.1445, -76.9926"

    Category 2: Institution/Organization
      - Universities/Colleges: "university of nairobi", "college station"
      - Hospitals/Clinics: "leicester royal infirmary"
      - Research institutes: "research triangle park", "amherst center"
      - Government agencies: "ministry of higher education"
      - Military bases: "fort collins", "point mugu naval air station"
      - Companies: "wellcome trust labs"

    Category 3: Administrative Region
      - Districts/Counties/Provinces: "haidian district", "tokat province"
      - States/Departments: "iasi county"
      - Direction + area: "north chicago", "west lafayette"
      - city of xxx: "city of muenster"

    Category 4: Geographic/Transport
      - Geographic features: "salt lake", "oak ridge", "gold coast"
      - Transport hubs: "port harcourt", "college station"
      - Parks/Reserves: "menlo park", "winter park"
      - Public places: "falls church"

    Category 5: Multi-city/Placeholder/Noise
      - Multi-city concatenation: "bochum; toulouse; paris", "london&alderley park"
      - Placeholders: "online", "remote", "n/a", "select", "virtual"
      - Pure numbers/gibberish: "09", "455917", "@slac"
      - Bracket residue: "(various cities)", "(affiliated)"

    Category 6: Likely-City but Suspicious
      - Very low-frequency real small towns/villages: "crace", "aiyura"
      - Spelling variants: "camridge", "desmoines"
      - Short codes/abbreviations: "lic", "mp"
    """
    if not name or pd.isna(name) or str(name).strip() == "":
        return ("Category 0: Empty", "")

    c = str(name).lower().strip()

    # ── Category 5: Multi-city/Placeholder/Noise (highest priority) ──

    # Placeholder patterns
    placeholders = {
        "online", "remote", "remotely", "virtual", "anywhere",
        "n/a", "na", "none", "all", "select", "other", "choose",
        "online course", "remote work", "home-based", "home based",
        "www", "web", "various cities", "various",
    }
    if c in placeholders:
        return ("Category 5: Placeholder/Noise", "Placeholder")

    # Pure numbers or symbols
    if re.match(r'^[\d\s\-–—\.]+$', c) and len(c) <= 20:
        return ("Category 5: Placeholder/Noise", "Pure numbers/symbols")

    # URLs
    if c.startswith("www.") or c.startswith("http"):
        return ("Category 5: Placeholder/Noise", "URL")

    # Contains @ symbol
    if "@" in c:
        return ("Category 5: Placeholder/Noise", "Contains @")

    # GPS coordinates
    if re.match(r'^-?\d+\.?\d*\s*[,;:\s]\s*-?\d+\.?\d*$', c):
        return ("Category 5: Placeholder/Noise", "GPS coordinates")

    # Multi-city concatenation (semicolons or "and"/"&" connecting two cities)
    if ";" in c:
        return ("Category 5: Placeholder/Noise", "Multi-city (semicolon)")
    if re.search(r'\band\b', c) and len(c) > 8:
        return ("Category 5: Placeholder/Noise", "Multi-city (and)")
    if "&" in c and len(c) > 6:
        return ("Category 5: Placeholder/Noise", "Multi-city (&)")

    # Bracket residue
    if c.startswith("(") or c.endswith(")") or c.startswith("[") or c.endswith("]"):
        return ("Category 5: Placeholder/Noise", "Bracket residue")
    if ")" in c or "(" in c:
        return ("Category 5: Placeholder/Noise", "Unclosed brackets")

    # Starts with special characters
    if re.match(r'^[,\-–—./\'"#@&]', c):
        return ("Category 5: Placeholder/Noise", "Starts with special char")

    # ── Category 1: Address/Postal/Coordinates ──
    addr_keywords = [
        "road", "street", "avenue", "drive", "lane", "boulevard", "highway",
        "plaza", "parkway", "crescent", "court", "place", "square",
        "terrace", "close", "gardens", "grove", "gate", "view",
        "tower", "floor", "suite", "room", "block", "sector", "phase",
        "apartment", "flat", "office", "building",
        "rue", "avenida", "calle", "via", "rua",
    ]
    if re.search(r'\b(' + '|'.join(addr_keywords) + r')\b', c):
        return ("Category 1: Address/Postal/Coords", "Road/address word")

    # P.O. Box
    if re.search(r'\b(p\.?\s*o\.?\s*box|post\s*office|pobox|bp\s+\d+)\b', c):
        return ("Category 1: Address/Postal/Coords", "P.O. Box")

    # Postal code pattern (city-12345 or city 12345)
    if re.search(r'\b\d{4,}$', c) or re.search(r'-\d{3,}$', c):
        return ("Category 1: Address/Postal/Coords", "Postal code suffix")

    # Address starting with a number
    if re.match(r'^\d+[-–]\d+', c) or re.match(r'^\d+\s', c):
        return ("Category 1: Address/Postal/Coords", "Number-start (address)")

    # ── Category 2: Institution/Organization ──
    inst_keywords = [
        "university", "college", "institute", "school", "faculty", "academy",
        "campus", "polytechnic", "facultad", "universidad", "universite",
        "universitat", "hochschule", "college of", "school of",
        "hospital", "clinic", "dispensary", "infirmary", "medical center",
        "laboratory", "research", "foundation", "observatory",
        "ministry", "department of", "government", "embassy", "consulate",
        "authority", "agency", "commission", "bureau",
        "air force", "naval", "army", "military", "defence", "defense",
        "barracks", "garrison",
        "inc", "ltd", "llc", "corp", "corporation", "company", "gmbh",
        "sarl", "s.a.", "s.r.l.",
    ]
    if re.search(r'\b(' + '|'.join(inst_keywords) + r')\b', c):
        return ("Category 2: Institution/Organization", "Institution keyword")

    # fort + name (military base/fort city)
    if re.match(r'^fort\s+', c):
        return ("Category 2: Institution/Organization", "Fort (military/fort)")

    # ── Category 3: Administrative Region ──
    admin_keywords = [
        "district", "province", "county", "region", "municipality",
        "prefecture", "township", "borough", "ward", "sub-district",
        "state of", "province of",
    ]
    if re.search(r'\b(' + '|'.join(admin_keywords) + r')\b', c):
        return ("Category 3: Administrative Region", "Admin region keyword")

    # Direction + area name
    if re.match(r'^(north|south|east|west|central|upper|lower|greater)\s+', c):
        return ("Category 3: Administrative Region", "Direction + area")

    # city of / town of / village of
    if re.match(r'^(city|town|village|district|county|province)\s+of\b', c):
        return ("Category 3: Administrative Region", "city/town of pattern")

    # Suffixes: -city, -town, -ville, -burg, -berg, -dorf
    if re.search(r'\b(city|town|ville|burg|berg|dorf)\s*$', c):
        return ("Category 3: Administrative Region", "City name suffix")

    # ── Category 4: Geographic/Transport ──
    geo_keywords = [
        "lake", "river", "mountain", "bay", "beach", "island", "isle",
        "peninsula", "cape", "point", "valley", "ridge", "springs",
        "bluff", "cliff", "cove", "creek", "gulf", "shore", "coast",
        "plain", "plateau", "desert", "forest", "wood", "meadow",
        "field", "hill", "rock", "stone", "brook", "stream", "pond",
        "pool", "well", "bridge", "ferry", "forge", "mills",
        "park", "garden", "zoo", "botanic", "stadium", "arena",
        "museum", "library", "theatre", "theater",
        "airport", "airfield", "airbase", "port ", "harbour", "harbor",
        "seaport", "terminal", "station",
        "church", "cathedral", "mosque", "temple", "monastery",
        "abbey", "shrine", "parish", "diocese",
        "hotel", "resort", "inn", "hostel", "lodge",
    ]
    if re.search(r'\b(' + '|'.join(geo_keywords) + r')\b', c):
        return ("Category 4: Geographic/Transport", "Geo/place keyword")

    # Contains period (possible abbreviation or address fragment)
    if "." in c and not c.endswith(".") and len(c) > 5:
        return ("Category 4: Geographic/Transport", "Contains period (abbr)")

    # Contains non-ASCII characters (possibly mixed addresses)
    if any(ord(ch) > 127 for ch in c):
        return ("Category 4: Geographic/Transport", "Non-ASCII characters")

    # ── Category 6: Likely-City but Suspicious (low freq / short / spelling variants) ──
    if len(c) <= 2:
        return ("Category 6: Likely-City but Suspicious", "Very short name (≤2 chars)")

    # Ends with period (abbreviation)
    if c.endswith(".") and len(c) <= 5:
        return ("Category 6: Likely-City but Suspicious", "Abbreviation")

    # Contains ' (apostrophe) — possible spelling variant
    if "'" in c:
        return ("Category 6: Likely-City but Suspicious", "Contains apostrophe")

    # Contains hyphen — possible compound name
    if "-" in c:
        return ("Category 6: Likely-City but Suspicious", "Contains hyphen")

    # Contains digits (e.g. "city123")
    if re.search(r'\d', c):
        return ("Category 6: Likely-City but Suspicious", "Contains digits")

    # Uppercase abbreviations (2-5 uppercase letters)
    if re.match(r'^[A-Z]{2,5}$', name):
        return ("Category 6: Likely-City but Suspicious", "Uppercase abbreviation")

    return ("Category 7: Possibly Real City", "")


# ══════════════════════════════════════════════════════════════════════════
# 3. Main Pipeline
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  Post-Cleaning City Over-Count Analysis")
    print("=" * 70)

    # ── Load data ──
    print(f"\nLoading: {INFLOW_CLEANED}")
    df = pd.read_csv(INFLOW_CLEANED, dtype=str)
    all_cities = pd.concat([df["from_city"], df["to_city"]]).dropna()
    all_cities = all_cities[all_cities != ""]
    print(f"  Total records (non-empty from_city + to_city): {len(all_cities):,}")
    print(f"  Unique cities: {all_cities.nunique():,}")

    # ── 1. Frequency distribution ──
    city_counts = analyze_frequency(all_cities)

    # ── 2. Six-category classification ──
    print(f"\n{'='*70}")
    print(f"2. Six-Category Classification Results")
    print(f"{'='*70}")

    unique_cities = list(city_counts.keys())
    classifications = {}
    for city in unique_cities:
        classifications[city] = classify_city_6categories(city)

    # Aggregate by main category + subcategory
    cat_main = Counter()
    cat_sub = Counter()
    cat_examples = defaultdict(list)

    for city, (main_cat, sub_cat) in classifications.items():
        cat_main[main_cat] += 1
        cat_sub[(main_cat, sub_cat)] += 1
        if len(cat_examples[(main_cat, sub_cat)]) < 8:
            cat_examples[(main_cat, sub_cat)].append(city)

    for main_cat, count in cat_main.most_common():
        print(f"\n  {main_cat}: {count:,} ({count/len(unique_cities)*100:.1f}%)")
        # Subcategory details
        for (mc, sc), sc_count in cat_sub.most_common():
            if mc != main_cat:
                continue
            examples = cat_examples.get((mc, sc), [])
            ex_str = ", ".join(examples[:5])
            print(f"    ├─ {sc}: {sc_count:,}")
            print(f"    │  Samples: {ex_str}")
            if len(examples) > 5:
                print(f"    │  ... and {sc_count - 5} more")

    # ── 3. Reasonable city count estimation ──
    print(f"\n{'='*70}")
    print(f"3. Reasonable City Count Estimation")
    print(f"{'='*70}")

    # Method: take "Category 7: Possibly Real City" with frequency > 5
    likely_real = [c for c in unique_cities
                   if classifications[c][0] == "Category 7: Possibly Real City"
                   and city_counts[c] > 5]

    # Plus Category 6 entries with frequency > 5 (they might be real small towns)
    cat6_real = [c for c in unique_cities
                 if classifications[c][0] == "Category 6: Likely-City but Suspicious"
                 and city_counts[c] > 5]

    total_estimate = len(likely_real) + len(cat6_real)

    print(f"\n  'Category 7' (possibly real) with freq>5: {len(likely_real):,}")
    print(f"  'Category 6' (suspicious) with freq>5: {len(cat6_real):,}")
    print(f"  Estimated real cities: ~{total_estimate:,}")
    print(f"  Global known cities (reference): ~13,861")
    print(f"  Gap: {total_estimate - 13861:,} (still undercounted or real small towns)")

    # ── 4. Save detailed classification results ──
    result_rows = []
    for city in unique_cities:
        main_cat, sub_cat = classifications[city]
        result_rows.append({
            "city": city,
            "frequency": city_counts[city],
            "main_category": main_cat,
            "sub_category": sub_cat,
        })

    result_df = pd.DataFrame(result_rows)
    result_df = result_df.sort_values("frequency", ascending=False)
    out_path = os.path.join(OUTPUT_DIR, "city_overcount_analysis.csv")
    result_df.to_csv(out_path, index=False)
    print(f"\n  Detailed classification saved: {out_path}")
    print(f"  Total: {len(result_df):,} records")

    # ── 5. Final summary ──
    print(f"\n{'='*70}")
    print(f"4. Conclusions")
    print(f"{'='*70}")
    print(f"""
  1. Frequency distribution: {sum(1 for c,n in city_counts.items() if n<=5):,} cities
     ({sum(1 for c,n in city_counts.items() if n<=5)/len(city_counts)*100:.1f}%)
     have frequency ≤5 — the vast majority of these are not real cities.

  2. Six categories of non-city data dominate:
     Cat 1 (Address/Postal/Coords):  {cat_main.get('Category 1: Address/Postal/Coords', 0):,}
     Cat 2 (Institution/Org):         {cat_main.get('Category 2: Institution/Organization', 0):,}
     Cat 3 (Admin Region):            {cat_main.get('Category 3: Administrative Region', 0):,}
     Cat 4 (Geographic/Transport):    {cat_main.get('Category 4: Geographic/Transport', 0):,}
     Cat 5 (Placeholder/Noise):       {cat_main.get('Category 5: Placeholder/Noise', 0):,}
     Cat 6 (Suspicious):              {cat_main.get('Category 6: Likely-City but Suspicious', 0):,}
     Cat 7 (Possibly Real):           {cat_main.get('Category 7: Possibly Real City', 0):,}

  3. Estimated distinct real cities: ~{total_estimate:,}

  4. Root cause: ORCID's city field is free text with no dropdown/validation,
     so users enter addresses, institutions, coordinates, placeholders, etc.
""")


if __name__ == "__main__":
    main()
