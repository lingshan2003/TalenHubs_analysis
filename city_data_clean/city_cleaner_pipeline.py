"""
City Name Cleaning Pipeline

Cleans messy city names from all_cities.csv into standardized lowercase English form,
and applies the mapping to from_city / to_city columns in city_inflow_5year.csv.

Pipeline Steps:
  Step 1: Basic Strip — remove leading/trailing whitespace, quotes, common noise symbols
  Step 2: Noise Removal — remove addresses, coordinates, pure numbers, non-city placeholders
  Step 3: Multi-city Split — handle "and / &" multi-city entries, take the first city
  Step 4: Normalize — unidecode (strip accents) + lowercase + strip bracket content
  Step 5: Fuzzy Dedup — fuzzy-match merge similar city names (e.g. "bei jing" → "beijing")

Output:
  ./city_data_clean/data/city_inflow_5year_cleaned.csv     — cleaned main dataset
  ./city_data_clean/data_output/city_cleaning_report.csv   — per-step row impact statistics
  ./city_data_clean/data_output/city_canonical_mapping.csv — full mapping (raw → canonical)
"""

import re
import os
import csv
import sys
from collections import defaultdict, Counter

import pandas as pd
import numpy as np
from unidecode import unidecode
from rapidfuzz import fuzz


# ── Path Configuration ─────────────────────────────────────────────────────
ALL_CITIES_PATH = os.path.join("./city_data_clean/data/all_cities.csv")
INFLOW_PATH = os.path.join("./city_data_clean/data/city_inflow_5year.csv")
OUTPUT_DIR = os.path.join("./city_data_clean/data_output")
OUTPUT_DATA_PATH = os.path.join(OUTPUT_DIR, "city_inflow_5year_cleaned.csv")
REPORT_PATH = os.path.join(OUTPUT_DIR, "city_cleaning_report.csv")
MAPPING_PATH = os.path.join(OUTPUT_DIR, "city_canonical_mapping.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# Cleaning Pipeline
# ══════════════════════════════════════════════════════════════════════════

def step1_basic_strip(series, report):
    """Step 1: Basic cleaning — strip whitespace, quotes, common noise characters"""
    original = series.copy()
    
    # Strip leading/trailing whitespace
    cleaned = series.str.strip()
    
    # Strip surrounding quotes (single and double)
    cleaned = cleaned.str.strip('"').str.strip("'")
    
    # Strip common noise punctuation: .,;:!? etc.
    cleaned = cleaned.str.strip('.,;:!?()[]{}<>-_\t\n\r\xa0')
    
    # Strip leading/trailing `/`, `-`, `|`
    cleaned = cleaned.str.strip('/-|\\#* ')
    
    changed = (cleaned != original).sum()
    report.append(("Step 1: Basic Strip", changed, len(series)))
    return cleaned


def step2_noise_removal(series, report):
    """Step 2: Remove meaningless entries (addresses, coordinates, placeholders, etc.), set to empty string"""
    original = series.copy()
    cleaned = series.copy()
    
    # ── 2a: Pure coordinates (lat/lon) ──
    coord_pattern = re.compile(
        r'^[\s\-]*\d+[\.\d]*\s*[,;:\s]\s*[-–]\s*\d+[\.\d]*|'
        r'^-?\d+\.?\d*\s*,\s*-?\d+\.?\d*$|'
        r'^-?\d+\.?\d*\s+,\s+-?\d+\.?\d*$|'
        r'^["\']?-?\d+[\.\d]*\s*[,;:\s]\s*["\']?-?\d+[\.\d]*$'
    )
    coord_mask = cleaned.str.match(coord_pattern, na=False)
    
    # ── 2b: Placeholders / non-city entries ──
    placeholder_patterns = [
        r'^(online|remote|virtual|anywhere|n/?a|none|all|select|other)$',
        r'^[\s\-–—]*$',           # Only hyphens/whitespace
        r'^[\s\-–—_]*select[\s\-–—_]*',   # -Select-
        r'^[\s\-–—]*(please\s*)?select[\s\-–—]*',
        r'^[\s\-–—]*choose[\s\-–—]*',
        r'^[\s\-–—]*tous[\s\-–—]*',
        r'^[-–—]+$',
        r'^\.+$',
        r'^\*+$',
        r'^[\s\-–—_]*$',
        r'^\d+$',                  # Pure number
        r'^0\d*$',                 # Starts with 0 (pure number)
        r'^[\s\-–—]*WW[\s\-–—]*$',
        r'^[\s\-–—]*PILIH',
        r'^[\s\-–—]*Selec',
        r'^\+\d+',                 # Phone number
        r'^[\s\-–—]*\(\s*\d+\s*\)',  # (0) etc.
        r'^1\)',                   # 1) etc.
        r'^BSc\b',
        r'^BP\s+\d+',
        r'^[\s\-–—]*B[P]\s*\d+',
        r'^Av\.',                  # Avenue
        r'^Rua\b',                  # Portuguese "street"
        r'^\d+\s*(st|nd|rd|th)\s',
        r'^P\.?\s*O\.?\s*Box',
        r'^PO\s*Box',
        r'^P\.\s*O\.\s*',
        r'^C\.?\s*P\.?\s*\d+',    # Brazilian postal code pattern
        r'^no\.?\s*\d+',
        r'^#?\d+\s',               # Address starting with number
        r'^\d+\s*(?i:rue|street|avenue|drive|road|boulevard|highway|high\s*way|plaza|parkway|crescent|lane|way|court|place)',
        r'^[\s\-–—]*(Faculty|Facultad|First\s*Degree)',
        r'^[\s\-–—]*(\(?Affiliat|\(?National|\(?Ministry|\(?University|\(?College|\(?Institut)',
        r'\(?\s*(Online|Remote|Home.?based|Various)\s*\)?',
        r'^[\s\-–—]*\((Govt|Joint\s*program|i)\b',
        r'^[\d\s\-–—]*[kK][mM]\s',
        r'^[\s\-–—]*\(?Not\s*(applicable|available|selected|chosen|specified)\)?',
        r'^[\s\-–—]*Not\s+(Applicable|Available|Selected)',
        r'^[\s\-–—]*N/?A$',
        r'^\d+\s*[-–]\s*\d+\s*\w*\s*(?:[-–]\s*\d+)?\s*(?:cho|shi|gun|ken|ken|d[oō]ri?|chome|ban|gou)',  # Japanese address
        r'^\d+[-–]\d+[-–]\d+\s*(.*,\s*)*(.*(?:cho|shi|ku|gun))',  # Japanese address like 1-1-1
        r'^\(\s*(online|remote|home-based)\s*\)',
        r'^\(?\s*online\s+post-graduate\b',
        r'^\+?\d{7,}$',  # Phone numbers
        r'^[\s\-–—]*\(?\s*(Chaudhary|AÖF|BAU|ISCAP|LGS|NIOF|NITK|Ontec|RCPI|STCG)',  # Institution codes
        r'^[\s\-–—]*(Tal Rifaat|Promoción|\'Hazara|\'Arkavathi)',  # Specific non-city entries
        r'^\(?[Oo]nline\)?.*$',
        r'^\(?[Rr]emote[ly]?\)?.*$',
        r'^[Ww]orked\s+remotely',
        r'^[Rr]emote\s+[-\w\s]+$',
        r'^[Oo]nline\s+[-\w\s]+$',
        r'^[Gg]lobal\s+[Oo]nline',
        r'^[Cc]urso\s+[Oo]nline',
        r'^[Ee]n\s+mi\s+domicilio',
        r'^[Ii]n\s+person\s+and\s+[Oo]nline',
        r'^[Ee]vento\s+[Oo]nline',
        r'^[Hh]arvardX?\s*[-–]\s*[Oo]nline',
        r'^[Hh][Mm][Xx]\s+fundamentals',
        r'^\s*\[?[Rr]emot(?:e|ely)\]?\s*$',
        r'^[Bb]ased\s+in\s+',
        r'^\(?[Rr]emote\s+[Ww]ork\)?$',
        r'^\(?[Rr]emote\s+[-\w\s]*\b(?:Brazil|Sydney|Montreal|Douala|Dublin|London|Tehran|Pretoria|Abuja|Bhiwadi)\b\)?$',
    ]
    
    noise_mask = pd.Series(False, index=series.index)
    for pat in placeholder_patterns:
        noise_mask |= cleaned.str.match(pat, na=False, case=False)
    
    # Combine all noise conditions
    all_noise = coord_mask | noise_mask
    
    # Special: entries with address features (number + road type words) — but exclude city names that legitimately contain these
    address_words = [
        'Road', 'Street', 'Avenue', 'Drive', 'Lane', 'Boulevard', 'Highway',
        'Plaza', 'Parkway', 'Crescent', 'Court', 'Place', 'Square',
        'Tower', 'Floor', 'Suite', 'Room', 'Block', 'Sector', 'Phase',
        'Apartment', 'Flat', 'Office', 'Building'
    ]
    addr_pattern = re.compile(
        r'\b(?:' + '|'.join(address_words) + r')\b',
        re.IGNORECASE
    )
    addr_mask = cleaned.str.contains(addr_pattern, na=False, regex=True)
    
    # Special: Japanese address format (number-number-number or Japanese-style address)
    jp_addr_pattern = re.compile(r'^\d+-\d+(-?\d+)?\s')
    jp_addr_mask = cleaned.str.match(jp_addr_pattern, na=False)
    
    # Special: Long address fragments (Japanese/Korean addresses with digits and hyphens)
    long_addr_pattern = re.compile(
        r'^\d+\s*(?:Beichen|Chome|Chungdae|Takaya|Yanagido|Sakuragaoka|'
        r'Tennodai|Umezono|Yayoi|Higashi|Kasuga|Machikaneyama|Minamiosawa|'
        r'Mitsusawa|Namiki|Sensuicho|Yamadaoka|Inohana|Ookayama|Hirosawa|'
        r'Katahira|Nihonbashi|Kannondai|Honjo|Hikaridai|Marunouchi|'
        r'Minatojima|Nakacho|Kurokami|Aomi|Bunkyo|akebono|Mejirodai|'
        r'Shintomi|Daegudae|Shosha|Areumseo|Szpitalna|Banpo|Anglin|'
        r'Dominica|Grand|Orange|Seonggyungwan|Sugitani|Jeonjucheonseo|'
        r'Uijeongbu|Daehak|Morinosato|Ofuka|Maidashi|Hiyoshi|Kuramoto|'
        r'Nukui|Shirokanedai|Ruskin|Yokomichi|Curie|Nakatsuhamaura|'
        r'Nagatsuta|Jibong)',
        re.IGNORECASE
    )
    jp_addr2_mask = cleaned.str.match(long_addr_pattern, na=False)
    
    # Special: pure Korean/Chinese characters > 10 length — likely not a city name
    # But preserve known Korean city names, only clean obviously non-city entries
    
    # Special: entries starting with "BP"
    bp_pattern = re.compile(r'^BP\s+\d+', re.IGNORECASE)
    bp_mask = cleaned.str.match(bp_pattern, na=False)
    
    # Special: entries that are almost all '0's
    zero_pattern = re.compile(r'^0+$')
    zero_mask = cleaned.str.match(zero_pattern, na=False)
    
    final_noise = all_noise | addr_mask | jp_addr_mask | jp_addr2_mask | bp_mask | zero_mask
    
    cleaned[final_noise] = ""
    
    changed = (cleaned != original).sum()
    report.append(("Step 2: Noise Removal", changed, len(series)))
    return cleaned


def step3_multi_city_split(series, report):
    """Step 3: Split multi-city entries, take the first city"""
    original = series.copy()
    cleaned = series.copy()
    
    # Patterns: "City1 and City2" and multilingual equivalents
    # Note: some connector words can be part of a city name, so match carefully
    and_pattern = re.compile(
        r'^(.*?)\s+(?:and|&|und|et|og|och|en\s+)(.+)$',
        re.IGNORECASE
    )
    
    # Spanish/Portuguese: "City1 y City2" / "City1 e City2"
    # Note: "y" and "e" can mean "and" in Spanish/Portuguese
    # But "y" can also appear in city names (e.g. "Cienfuegos y..." is not a standard city)
    # Only apply when both parts are reasonably short
    sp_connector = re.compile(
        r'^(.*?)\s+(?:y|e)\s+(.+)$',
        re.IGNORECASE
    )
    
    split_slash = re.compile(r'^([^/]+)\s*/\s*([^/]+)$')
    split_dash = re.compile(r'^([^-]+)\s*-\s*([^-]+)$')
    
    def _extract_first(val):
        if not val or pd.isna(val):
            return val
        val_str = str(val).strip()
        if not val_str:
            return val_str
        
        # Try and/& pattern first
        m = and_pattern.match(val_str)
        if m:
            first = m.group(1).strip()
            if first and len(first) > 2:
                return first
        
        # Spanish/Portuguese "y"/"e" separator
        m = sp_connector.match(val_str)
        if m:
            first = m.group(1).strip()
            second = m.group(2).strip()
            # Only use when both parts look like city names (no digits, not too long)
            if (first and len(first) > 2 and len(first) < 30 
                and second and len(second) > 2 and len(second) < 30
                and not re.search(r'\d', first)):
                return first
        
        # Try slash separator
        m = split_slash.match(val_str)
        if m:
            first = m.group(1).strip()
            second = m.group(2).strip()
            if len(first) > 2 and len(second) > 2 and not re.search(r'\d', first) and not re.search(r'\d', second):
                return first
        
        return val_str
    
    cleaned = cleaned.apply(_extract_first)
    
    # Handle semicolons: "City1; City2" or "City1, City2" — but only when clearly multi-city
    semi_pattern = re.compile(r'^([^;,]+)[;,]\s*([^;,]+)$')
    
    # Exclude patterns like "CORUÑA, A" (city name + article)
    article_pattern = re.compile(r'^([^,]+),\s*(a|an|the|o|os|as|el|la|los|las|le|les|il|lo|gli)\s*$', re.IGNORECASE)
    
    def _extract_semi_first(val):
        if not val or pd.isna(val):
            return val
        val_str = str(val).strip()
        # Skip "City, Article" pattern (e.g. "Coruña, A")
        if article_pattern.match(val_str):
            return val_str
        m = semi_pattern.match(val_str)
        if m:
            first = m.group(1).strip()
            second = m.group(2).strip()
            # If neither part looks like a country/state and both seem like cities
            if (len(first) > 2 and len(second) > 2 
                and not re.search(r'\d', first) and not re.search(r'\d', second)
                and len(first) < 50 and len(second) < 50):
                return first
        return val_str
    
    cleaned = cleaned.apply(_extract_semi_first)
    
    changed = (cleaned != original).sum()
    report.append(("Step 3: Multi-city Split", changed, len(series)))
    return cleaned


def _normalize_single(val):
    """Apply normalization to a single city name"""
    if not val or pd.isna(val):
        return val
    v = str(val).strip()
    if not v:
        return v
    
    # Remove common prefix/suffix noise first
    # Remove parentheses content: (xxx) and incomplete (xxx (no closing paren)
    v = re.sub(r'\([^)]*\)', '', v)
    v = re.sub(r'\([^)]*$', '', v)  # Handle cases where closing paren was stripped earlier
    # Remove square bracket content: [xxx] and incomplete
    v = re.sub(r'\[[^\]]*\]', '', v)
    v = re.sub(r'\[[^\]]*$', '', v)  # Handle cases where closing bracket was stripped
    # Remove curly brace content
    v = re.sub(r'\{[^}]*\}', '', v)
    v = re.sub(r'\{[^}]*$', '', v)
    
    # Remove country/state suffix patterns (country or state abbreviation after comma)
    # But be careful: some city names legitimately contain commas
    
    # Remove "City" suffix
    v = re.sub(r'\s+[Cc]ity\s*$', '', v)
    
    # Remove trailing country/state abbreviation (2 uppercase letters)
    v = re.sub(r',\s*[A-Z]{2}(?:\s*\([^)]*\))?\s*$', '', v)
    v = re.sub(r',\s*[A-Z][a-z]+(?:\s+(State|Province|Region|District|County))?\s*$', '', v)
    
    # Remove trailing full country names
    country_names = [
        'india', 'china', 'usa', 'uk', 'brazil', 'japan', 'germany', 'france',
        'italy', 'spain', 'canada', 'australia', 'russia', 'mexico', 'indonesia',
        'turkey', 'south korea', 'argentina', 'nigeria', 'egypt', 'ethiopia',
        'vietnam', 'philippines', 'thailand', 'poland', 'netherlands', 'belgium',
        'sweden', 'switzerland', 'portugal', 'austria', 'denmark', 'norway',
        'finland', 'ireland', 'new zealand', 'malaysia', 'singapore', 'bangladesh',
        'pakistan', 'sri lanka', 'nepal', 'iran', 'iraq', 'saudi arabia', 'chile',
        'colombia', 'peru', 'venezuela', 'cuba', 'romania', 'hungary', 'czech',
        'greece', 'bulgaria', 'morocco', 'algeria', 'tunisia', 'kenya', 'ghana',
        'angola', 'mozambique', 'uganda', 'tanzania', 'zambia', 'zimbabwe',
        'myanmar', 'cambodia', 'laos', 'mongolia', 'taiwan'
    ]
    v = re.sub(r',\s*(?:' + '|'.join(country_names) + r')\s*$', '', v, flags=re.IGNORECASE)
    
    # Transliterate to ASCII
    v = unidecode(v)
    
    # Lowercase
    v = v.lower()
    
    # Remove extra whitespace
    v = re.sub(r'\s+', ' ', v).strip()
    
    # Strip leading/trailing punctuation
    v = v.strip('.,;:!?()[]{}\'"-–— \t\n\r')
    
    # Remove common stop words (only at start or end)
    v = re.sub(r'^the\s+', '', v)
    v = re.sub(r'\s+of$', '', v)
    
    # Normalize "saint" and "st"
    v = re.sub(r'\bst\.?\s+', 'saint ', v)
    v = re.sub(r'\bsaint\s+', 'saint ', v)
    
    # Normalize "fort" and "ft"
    v = re.sub(r'\bft\.?\s+', 'fort ', v)
    v = re.sub(r'\bfort\s+', 'fort ', v)
    
    # Normalize "mount" and "mt"
    v = re.sub(r'\bmt\.?\s+', 'mount ', v)
    v = re.sub(r'\bmount\s+', 'mount ', v)
    
    # Normalize "new york"
    v = re.sub(r'^new\s+york\s+city$', 'new york', v)
    
    # Normalize DC
    v = re.sub(r'\s*,?\s*d\.?\s*c\.?\s*$', '', v)
    
    # Remove trailing "area"
    v = re.sub(r'\s+area\s*$', '', v)
    
    # Remove trailing postal code / numeric suffix (e.g. "100083", "730070")
    v = re.sub(r'\s+\d{4,}$', '', v)
    
    # Remove trailing "online"/"remote" residue
    v = re.sub(r'\s*-?\s*(online|remote)\s*$', '', v)
    
    # Handle comma reversal: "CORUÑA, A" → "a coruna"
    # Check "city_name, article" pattern
    comma_rev = re.match(r'^([^,]+),\s*(a|an|the|o|os|as|el|la|los|las|le|les|il|lo|gli)\s*$', v)
    if comma_rev:
        v = comma_rev.group(2) + ' ' + comma_rev.group(1)
    
    # Strip trailing placeholders
    v = v.strip('.,;:!?()[]{}\'"-–— \t\n\r')
    
    # If only common placeholder words remain, return empty
    pure_noise = {'online', 'remote', 'remotely', 'virtual', 'anywhere',
                  'n/a', 'na', 'none', 'all', 'select', 'other', 'choose',
                  'online course', 'online courses', 'online program',
                  'online platform', 'online class', 'online school',
                  'online education', 'remote work', 'remote job',
                  'home-based', 'home based', 'ww', 'www', 'web',
                  'online campus', 'online mode', 'online mooc',
                  'online global', 'online homebase', 'online plateform',
                  'online-certificate', 'curso online', 'working remotely',
                  'online lecturer', 'remote internship', 'remote position',
                  'online degrees', 'online graduate programs',
                  'remote working', 'worked remotely',
                  'in person and online', 'en mi domicilio. online',
                  'evento online', 'harvardx- online', 'global online',
                  '- select one -', '--select--', '--please select--',
                  '-- pilih --', '-- seleccione --',
                  '- ww -', '--other--', 'seleccione zona',
                  'seleccione un país', 'seleccione...'}
    if v.lower() in pure_noise:
        return ''
    
    # If result is empty, return the original value
    if not v:
        return str(val).lower().strip()
    
    return v


def step4_normalize(series, report):
    """Step 4: Core normalization — transliterate + lowercase + strip bracket content + remove noise words"""
    original = series.copy()
    cleaned = series.copy()
    
    # Apply to non-null values only
    non_null = cleaned.notna() & (cleaned != "")
    cleaned[non_null] = cleaned[non_null].apply(_normalize_single)
    
    changed = (cleaned != original).sum()
    report.append(("Step 4: Normalize (unidecode+lowercase)", changed, len(series)))
    return cleaned


def step5_fuzzy_dedup(series, report):
    """Step 5: Fuzzy matching — merge similar but distinct normalized names into the most common variant.
    Uses canonical key approach: remove stop words + sort tokens as grouping key,
    then apply fuzzy ratio within each group for further merging.
    """
    original = series.copy()
    cleaned = series.copy()
    
    # Only process non-empty values
    non_null_mask = cleaned.notna() & (cleaned != "")
    all_values = cleaned[non_null_mask].unique()
    print(f"  Fuzzy dedup: {len(all_values)} unique non-empty values to process")
    
    # ── Build canonical key ──
    # Remove stop words, sort tokens to get the key
    stop_words = {'a', 'an', 'the', 'de', 'da', 'do', 'di', 'du', 'del', 'della',
                  'la', 'las', 'le', 'les', 'los', 'el', 'en', 'et', 'des', 'aux',
                  'of', 'in', 'and', 'at', 'to', 'for', 'on', 'by', 'with', 'from',
                  'san', 'santo', 'santa', 'saint', 'st', 'ste', 'ss',
                  'do', 'da', 'das', 'dos', 'das', 'dei'}
    
    def make_key(name):
        """Generate canonical key: remove stop words → sort remaining tokens → join"""
        if not name or pd.isna(name):
            return ""
        tokens = name.split()
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
        tokens.sort()
        return ' '.join(tokens)
    
    # Build key → [values] mapping
    key_to_values = defaultdict(list)
    for val in all_values:
        if val and not pd.isna(val):
            k = make_key(val)
            key_to_values[k].append(val)
    
    # Find groups that need further processing (keys with multiple values)
    merged_count = 0
    canonical_map = {}  # canonical → most common
    
    for key, vals in key_to_values.items():
        if len(vals) == 1:
            canonical_map[vals[0]] = vals[0]
        else:
            # Within the same key group, use fuzzy ratio for further merging
            # Sort by length (shorter first helps prefix checking)
            sorted_vals = sorted(set(vals), key=lambda x: (len(x), x))
            
            # Count each value's frequency in the original data
            counter = Counter(cleaned[non_null_mask])
            
            # Greedy merging
            groups = []  # Each element: (representative, [members])
            for val in sorted_vals:
                # Check if it matches an existing group
                matched = False
                for rep, members in groups:
                    # Calculate fuzzy ratio
                    ratio = fuzz.ratio(val, rep)
                    # Compare without spaces
                    val_no_space = val.replace(' ', '')
                    rep_no_space = rep.replace(' ', '')
                    ratio_no_space = fuzz.ratio(val_no_space, rep_no_space)
                    
                    # Check for prefix relationship
                    prefix_check = (val.startswith(rep) or rep.startswith(val)) and len(val) > 2 and len(rep) > 2
                    len_diff = abs(len(val) - len(rep))
                    
                    # Merge conditions: high similarity, or prefix relationship with small length difference
                    if ratio > 88 or ratio_no_space > 92 or (prefix_check and len_diff <= 3):
                        members.append(val)
                        matched = True
                        break
                
                if not matched:
                    groups.append((val, [val]))
            
            # Choose the most common form as the canonical representative for each group
            for rep, members in groups:
                # Pick the highest-frequency form as the representative
                best = max(members, key=lambda x: counter.get(x, 0))
                for m in members:
                    canonical_map[m] = best
                    if m != best:
                        merged_count += 1
    
    # Direct mapping
    cleaned_mapped = cleaned[non_null_mask].map(canonical_map)
    cleaned[non_null_mask] = cleaned_mapped
    
    # Ensure NaN values are unaffected
    changed = (cleaned != original).sum()
    report.append(("Step 5: Fuzzy Dedup", changed, len(series)))
    print(f"  Merged {merged_count} values via fuzzy matching")
    return cleaned


# ══════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════════════

def main():
    report = []
    
    # ── 0. Load data ──
    print("=" * 60)
    print("City Name Cleaning Pipeline")
    print("=" * 60)
    
    print("\n[0] Loading data...")
    all_cities = pd.read_csv(ALL_CITIES_PATH, dtype=str)
    print(f"  all_cities.csv: {len(all_cities)} rows, {all_cities['city'].nunique()} unique values")
    
    inflow = pd.read_csv(INFLOW_PATH, dtype=str)
    print(f"  city_inflow_5year.csv: {len(inflow)} rows")
    
    # ── 1. Extract all unique city values ──
    all_from = inflow['from_city'].dropna().unique()
    all_to = inflow['to_city'].dropna().unique()
    all_unique = sorted(set(all_from) | set(all_to))
    
    # Union with city column from all_cities.csv
    all_city_names = set(all_cities['city'].dropna().unique())
    combined = all_cities['city'].dropna().tolist()
    
    print(f"  Unique cities in city_inflow: {len(all_unique)}")
    print(f"  Unique cities in all_cities: {len(all_city_names)}")
    print(f"  Combined unique cities: {len(combined)}")
    
    series = pd.Series(all_unique, name='city_raw')
    report.append(("Initial: Raw unique cities", 0, len(series)))
    
    # ── 2. Run pipeline steps sequentially ──
    print("\n[1] Step 1: Basic Strip...")
    series_s1 = step1_basic_strip(series, report)
    
    print("\n[2] Step 2: Noise Removal...")
    series_s2 = step2_noise_removal(series_s1, report)
    
    print("\n[3] Step 3: Multi-city Split...")
    series_s3 = step3_multi_city_split(series_s2, report)
    
    print("\n[4] Step 4: Normalize...")
    series_s4 = step4_normalize(series_s3, report)
    
    print("\n[5] Step 5: Fuzzy Dedup...")
    series_s5 = step5_fuzzy_dedup(series_s4, report)
    
    # ── 3. Build mapping dictionary (raw → cleaned) ──
    print("\n[6] Building mapping dictionary...")
    mapping = pd.DataFrame({
        'raw_city': series,
        'cleaned_city': series_s5
    })
    
    # Handle empty values: if cleaned is empty but raw looks like a city name, return raw lowercase;
    # if raw is also not a valid city name, return empty.
    def is_noise(val):
        """Determine if the value is an obvious non-city entry"""
        if not val or pd.isna(val):
            return True
        v = str(val).strip().lower().strip('"\'[]()')
        # Common placeholders
        if v in {'online', 'remote', 'remotely', 'virtual', 'anywhere',
                 'n/a', 'na', 'none', 'all', 'select', 'other', 'choose',
                 'online course', 'online courses', 'online program',
                 'online platform', 'online class', 'online school',
                 'online education', 'remote work', 'remote job',
                 'home-based', 'home based', 'www', 'web',
                 'online campus', 'online mode', 'online mooc',
                 'online global', 'online homebase', 'online plateform',
                 'online-certificate', 'curso online', 'working remotely',
                 'online lecturer', 'remote internship', 'remote position',
                 'online degrees', 'online graduate programs',
                 'remote working', 'worked remotely',
                 'in person and online', 'en mi domicilio. online',
                 'evento online', 'harvardx- online', 'global online',
                 '0', '09', '09100', '099', '1', '10', '10000',
                 '1050', '11131', '1180', '1230', '1263',
                 '13', '14000', '17530', '1896', '1986', '1991',
                 '1992-1996', '1994', '2', '20', '2003', '2005',
                 '2008', '2015', '2016', '2017', '2019', '2023',
                 '2131', '22354', '22363', '232', '28770', '3',
                 '30.000.000', '31', '3200', '35020', '39005',
                 '4', '4000', '40100', '4058', '41200', '43',
                 '5', '5000', '50005', '60000', '6020', '68001',
                 '6880', '7', '7000', '70124', '75000', '777',
                 '8000', '8032', '8093', '8800', '9180', '97074',
                 'pilih kota', 'seleccione', 'selecione',
                 '- select one -', '--select--', '--please select--',
                 '-- pilih --', '-- seleccione --',
                 '- ww -', '--other--', 'seleccione zona',
                 'seleccione un país', 'seleccione...'}:
            return True
        # Pure numbers or number combinations
        if re.match(r'^[\d\s\-–—]+$', v) and len(v) <= 15:
            return True
        # GPS coordinates
        if re.match(r'^-?\d+\.?\d*\s*[,;:\s]\s*-?\d+\.?\d*$', v):
            return True
        # Address starting with number
        if re.match(r'^\d+[-–]\d+', v):
            return True
        # Starts with online/remote
        if re.match(r'^\(?online|^\(?remote', v):
            return True
        # Contains address keywords
        addr_words = ['road', 'street', 'avenue', 'drive', 'lane', 'boulevard',
                      'highway', 'plaza', 'parkway', 'suite', 'floor', 'room',
                      'block', 'sector', 'phase', 'apartment', 'box', 'rue',
                      'faculty', 'facultad', 'first degree', 'ministry',
                      'online post-graduate', 'hmx fundamentals']
        if any(w in v for w in addr_words):
            return True
        return False
    
    def fallback(row):
        if pd.isna(row['cleaned_city']) or str(row['cleaned_city']).strip() == '':
            raw = str(row['raw_city']).strip() if pd.notna(row['raw_city']) else ''
            raw_lower = raw.lower().strip()
            # If raw value is also noise, return empty
            if is_noise(raw.strip(' "\'')):
                return ''
            # Otherwise preserve the lowercase form of the original value
            return raw_lower if raw_lower else raw
        return row['cleaned_city']
    
    mapping['cleaned_city'] = mapping.apply(fallback, axis=1)
    
    # Save mapping
    mapping.to_csv(MAPPING_PATH, index=False)
    print(f"  Mapping saved: {MAPPING_PATH}")
    
    # Statistics
    non_empty_before = mapping['raw_city'].notna().sum() - (mapping['raw_city'] == '').sum()
    non_empty_after = mapping['cleaned_city'].notna().sum() - (mapping['cleaned_city'] == '').sum()
    unique_before = mapping['raw_city'].nunique()
    unique_after = mapping['cleaned_city'].nunique()
    
    print(f"\n  Unique cities before: {unique_before}")
    print(f"  Unique cities after: {unique_after}")
    print(f"  Reduction: {unique_before - unique_after} ({100*(unique_before-unique_after)/unique_before:.1f}%)" if unique_before > 0 else "")
    
    # ── 4. Apply mapping to inflow data ──
    print("\n[7] Applying to city_inflow_5year.csv...")
    
    # Build fast lookup dictionary
    raw_to_clean = dict(zip(mapping['raw_city'], mapping['cleaned_city']))
    
    # Also build case-insensitive lookup (since cleaning may have changed case)
    raw_to_clean_lower = {}
    for k, v in raw_to_clean.items():
        if k and not pd.isna(k):
            raw_to_clean_lower[k.lower().strip()] = v
    
    def apply_clean(val):
        if pd.isna(val) or val == '':
            return val
        val_str = str(val).strip()
        # Try exact match first
        if val_str in raw_to_clean:
            return raw_to_clean[val_str]
        # Then try lowercase match
        if val_str.lower() in raw_to_clean_lower:
            return raw_to_clean_lower[val_str.lower()]
        # Fall back to lowercase version
        return val_str.lower()
    
    inflow['from_city_original'] = inflow['from_city']
    inflow['to_city_original'] = inflow['to_city']
    
    inflow['from_city'] = inflow['from_city'].apply(apply_clean)
    inflow['to_city'] = inflow['to_city'].apply(apply_clean)
    
    # Check if any values became empty
    from_empty = (inflow['from_city'].isna() | (inflow['from_city'] == '')).sum()
    to_empty = (inflow['to_city'].isna() | (inflow['to_city'] == '')).sum()
    
    if from_empty > 0 or to_empty > 0:
        print(f"  Warning: {from_empty} from_city and {to_empty} to_city became empty, restoring original values")
        inflow.loc[inflow['from_city'].isna() | (inflow['from_city'] == ''), 'from_city'] = \
            inflow.loc[inflow['from_city'].isna() | (inflow['from_city'] == ''), 'from_city_original']
        inflow.loc[inflow['to_city'].isna() | (inflow['to_city'] == ''), 'to_city'] = \
            inflow.loc[inflow['to_city'].isna() | (inflow['to_city'] == ''), 'to_city_original']
    
    # Drop original columns
    inflow = inflow.drop(columns=['from_city_original', 'to_city_original'])
    
    # Save
    inflow.to_csv(OUTPUT_DATA_PATH, index=False)
    print(f"  Cleaned data saved: {OUTPUT_DATA_PATH}")
    
    # ── 5. Final statistics ──
    print("\n" + "=" * 60)
    print("Cleaning Report")
    print("=" * 60)
    
    unique_from_before = inflow['from_city'].nunique()  # These are cleaned values
    unique_to_before = inflow['to_city'].nunique()
    
    # Statistics from raw to cleaned
    print(f"\n  city_inflow_5year.csv before cleaning:")
    print(f"    from_city unique: {unique_before}")
    print(f"  city_inflow_5year.csv after cleaning:")
    print(f"    from_city unique: {inflow['from_city'].nunique()}")
    print(f"    to_city unique: {inflow['to_city'].nunique()}")
    print(f"    from_city ∪ to_city unique: {len(set(inflow['from_city'].unique()) | set(inflow['to_city'].unique()))}")
    
    # Save report
    report_df = pd.DataFrame(report, columns=['step', 'changed', 'total'])
    report_df.to_csv(REPORT_PATH, index=False)
    print(f"\n  Report saved: {REPORT_PATH}")
    print("\n" + report_df.to_string(index=False))
    
    return mapping, inflow


if __name__ == "__main__":
    main()
