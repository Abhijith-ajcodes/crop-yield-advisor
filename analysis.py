"""All data handling lives here and uses pandas only.
Counts, averages, percentages and flags are NEVER computed by the LLM."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["farm_id", "district", "crop", "season",
                    "rainfall_mm", "fertilizer_kg", "yield_qtl"]
TEXT_COLS = ["farm_id", "district", "crop", "season"]
NUM_COLS = ["rainfall_mm", "fertilizer_kg", "yield_qtl"]
DEFAULT_THRESHOLD = 0.80
MIN_PEERS = 2  # a farm needs at least one other farm to be compared with

BASIS_DISTRICT_CROP = "District + crop (like-for-like)"
BASIS_DISTRICT = "District only (all crops)"


class DataError(Exception):
    """Raised with a user-friendly message when the uploaded file cannot be used."""


def load_and_validate(source) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV (path or file-like) and return (clean_df, warnings)."""
    try:
        df = pd.read_csv(source, dtype=str, skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty. Upload a CSV with a header row and farm data.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise DataError("This file could not be read as a CSV. Please upload a valid .csv file.")

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}. "
                        f"Expected columns: {', '.join(REQUIRED_COLUMNS)}.")
    if df.empty:
        raise DataError("The file has a header row but no data rows.")

    df = df[REQUIRED_COLUMNS].copy()
    warnings: list[str] = []

    # --- text columns ---
    for c in TEXT_COLS:
        df[c] = df[c].str.strip().replace("", pd.NA)
    blank = df[TEXT_COLS].isna().any(axis=1)
    if blank.any():
        warnings.append(f"Dropped {int(blank.sum())} row(s) with a blank farm_id, district, crop or season.")
        df = df[~blank].copy()
    for c in ["district", "crop", "season"]:
        df[c] = df[c].str.title()

    # --- numeric columns ---
    for c in NUM_COLS:
        original = df[c]
        df[c] = pd.to_numeric(original.str.strip(), errors="coerce")
        bad_text = original.notna() & (original.str.strip() != "") & df[c].isna()
        if bad_text.any():
            warnings.append(f"{int(bad_text.sum())} non-numeric value(s) in '{c}' were treated as missing.")

    for c in ["rainfall_mm", "fertilizer_kg"]:
        neg = df[c] < 0
        if neg.any():
            warnings.append(f"{int(neg.sum())} negative value(s) in '{c}' were treated as missing.")
            df.loc[neg, c] = pd.NA
            df[c] = df[c].astype(float)

    bad_yield = df["yield_qtl"].isna() | (df["yield_qtl"] < 0)
    if bad_yield.any():
        warnings.append(f"Dropped {int(bad_yield.sum())} row(s) with a missing or negative yield_qtl.")
        df = df[~bad_yield].copy()

    dup = df["farm_id"].duplicated()
    if dup.any():
        warnings.append(f"Dropped {int(dup.sum())} duplicate farm_id row(s) (kept the first).")
        df = df[~dup].copy()

    odd_season = ~df["season"].isin(["Kharif", "Rabi"])
    if odd_season.any():
        warnings.append(f"{int(odd_season.sum())} row(s) have a season other than Kharif/Rabi (kept as is).")

    if df.empty:
        raise DataError("No usable rows are left after cleaning. Please check the file contents.")

    n_no_rain = int(df["rainfall_mm"].isna().sum())
    if n_no_rain:
        warnings.append(f"{n_no_rain} farm(s) have no rainfall value; they are still compared on yield.")

    return df.reset_index(drop=True), warnings


def add_benchmarks(df: pd.DataFrame, basis: str = BASIS_DISTRICT_CROP,
                   threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Add peer averages, % of average, and the low-yield flag (all pandas)."""
    keys = ["district", "crop"] if basis == BASIS_DISTRICT_CROP else ["district"]
    out = df.copy()
    g = out.groupby(keys)
    out["peer_count"] = g["farm_id"].transform("count")
    out["peer_avg_yield"] = g["yield_qtl"].transform("mean")
    out["peer_avg_rainfall"] = g["rainfall_mm"].transform("mean")
    out["peer_avg_fertilizer"] = g["fertilizer_kg"].transform("mean")
    out["comparable"] = out["peer_count"] >= MIN_PEERS
    out["pct_of_avg"] = (out["yield_qtl"] / out["peer_avg_yield"] * 100).where(out["comparable"])
    out["low_yield"] = out["comparable"] & (out["yield_qtl"] < threshold * out["peer_avg_yield"])
    return out


def average_yield_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average yield per district and crop, with farm counts."""
    t = (df.groupby(["district", "crop"])
           .agg(farms=("farm_id", "count"), avg_yield_qtl=("yield_qtl", "mean"))
           .reset_index())
    t["avg_yield_qtl"] = t["avg_yield_qtl"].round(1)
    return t.sort_values(["crop", "district"]).reset_index(drop=True)


def district_chart_data(df: pd.DataFrame, crop: str, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    sub = df[df["crop"] == crop]
    avg = sub.groupby("district")["yield_qtl"].mean().round(1)
    return pd.DataFrame({"Average yield (qtl/acre)": avg,
                         f"Low-yield line ({int(threshold*100)}% of average)": (avg * threshold).round(1)})


def low_yield_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["farm_id", "district", "crop", "season", "yield_qtl", "peer_avg_yield",
            "pct_of_avg", "rainfall_mm", "fertilizer_kg", "peer_count"]
    t = df.loc[df["low_yield"], cols].copy()
    t["peer_avg_yield"] = t["peer_avg_yield"].round(1)
    t["pct_of_avg"] = t["pct_of_avg"].round(1)
    return t.sort_values("pct_of_avg").reset_index(drop=True)


def _r(x, nd=1):
    return None if pd.isna(x) else round(float(x), nd)


def farm_facts(row: pd.Series, basis: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """The ONLY data sent to the LLM: one farm's pre-computed facts (no CSV rows dumped)."""
    rain, fert = _r(row["rainfall_mm"], 0), _r(row["fertilizer_kg"], 0)
    peer_rain, peer_fert = _r(row["peer_avg_rainfall"], 0), _r(row["peer_avg_fertilizer"], 0)

    def diff_pct(v, peer):
        return None if v is None or peer in (None, 0) else round((v - peer) / peer * 100, 1)

    return {
        "farm_id": str(row["farm_id"]),
        "district": row["district"],
        "crop": row["crop"],
        "season": row["season"],
        "comparison_group": "same crop in same district" if basis == BASIS_DISTRICT_CROP
                            else "all crops in same district",
        "number_of_farms_in_group": int(row["peer_count"]),
        "low_yield_threshold_percent": int(threshold * 100),
        "farm_yield_qtl_per_acre": _r(row["yield_qtl"]),
        "group_average_yield_qtl_per_acre": _r(row["peer_avg_yield"]),
        "farm_yield_as_percent_of_group_average": _r(row["pct_of_avg"]),
        "farm_rainfall_mm": rain if rain is not None else "not recorded",
        "group_average_rainfall_mm": peer_rain if peer_rain is not None else "not available",
        "rainfall_difference_percent_vs_group": diff_pct(rain, peer_rain),
        "farm_fertilizer_kg_per_acre": fert if fert is not None else "not recorded",
        "group_average_fertilizer_kg_per_acre": peer_fert if peer_fert is not None else "not available",
        "fertilizer_difference_percent_vs_group": diff_pct(fert, peer_fert),
    }
