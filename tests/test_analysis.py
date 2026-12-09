import io
import pandas as pd
import pytest
import analysis as an

SAMPLE = "data/crop_yield.csv"


def csv(text):
    return io.StringIO(text)


HEADER = "farm_id,district,crop,season,rainfall_mm,fertilizer_kg,yield_qtl\n"


def test_t01_sample_loads_and_has_100_plus_rows():
    df, _ = an.load_and_validate(SAMPLE)
    assert len(df) >= 100


def test_t02_empty_file_gives_clear_error():
    with pytest.raises(an.DataError, match="empty"):
        an.load_and_validate(csv(""))


def test_t03_wrong_columns_gives_clear_error():
    with pytest.raises(an.DataError, match="Missing required column"):
        an.load_and_validate(csv("a,b,c\n1,2,3\n"))


def test_t04_header_only_file_gives_clear_error():
    with pytest.raises(an.DataError, match="no data rows"):
        an.load_and_validate(csv(HEADER))


def test_t05_averages_match_manual_calculation():
    df, _ = an.load_and_validate(csv(HEADER +
        "A1,X,Paddy,Kharif,500,80,20\nA2,X,Paddy,Kharif,500,80,30\nA3,X,Paddy,Kharif,500,80,10\n"))
    d = an.add_benchmarks(df)
    assert d["peer_avg_yield"].iloc[0] == pytest.approx(20.0)


def test_t06_flag_uses_80_percent_and_boundary_is_not_flagged():
    # avg of 20,20,20,20,20 ... build: yields 16,24,20,20 -> avg 20; 80% = 16 -> 16 is NOT below 16
    df, _ = an.load_and_validate(csv(HEADER +
        "A1,X,Paddy,Kharif,500,80,16\nA2,X,Paddy,Kharif,500,80,24\nA3,X,Paddy,Kharif,500,80,20\nA4,X,Paddy,Kharif,500,80,20\n"))
    d = an.add_benchmarks(df)
    assert not d["low_yield"].any()
    df2, _ = an.load_and_validate(csv(HEADER +
        "A1,X,Paddy,Kharif,500,80,15\nA2,X,Paddy,Kharif,500,80,25\nA3,X,Paddy,Kharif,500,80,20\nA4,X,Paddy,Kharif,500,80,20\n"))
    d2 = an.add_benchmarks(df2)
    assert d2.loc[d2["farm_id"] == "A1", "low_yield"].iloc[0]


def test_t07_district_with_one_farm_is_not_flagged_and_not_comparable():
    df, _ = an.load_and_validate(csv(HEADER + "A1,Lonely,Paddy,Kharif,500,80,1\nA2,X,Paddy,Kharif,500,80,20\nA3,X,Paddy,Kharif,500,80,20\n"))
    d = an.add_benchmarks(df, an.BASIS_DISTRICT)
    r = d[d["farm_id"] == "A1"].iloc[0]
    assert not r["comparable"] and not r["low_yield"] and pd.isna(r["pct_of_avg"])


def test_t08_missing_rainfall_farm_is_kept_and_compared_on_yield():
    df, w = an.load_and_validate(csv(HEADER +
        "A1,X,Paddy,Kharif,,80,10\nA2,X,Paddy,Kharif,500,80,25\nA3,X,Paddy,Kharif,500,80,25\n"))
    d = an.add_benchmarks(df)
    r = d[d["farm_id"] == "A1"].iloc[0]
    assert r["low_yield"]
    facts = an.farm_facts(r, an.BASIS_DISTRICT_CROP)
    assert facts["farm_rainfall_mm"] == "not recorded"
    assert facts["rainfall_difference_percent_vs_group"] is None
    assert any("no rainfall" in x for x in w)


def test_t09_non_numeric_and_negative_values_handled():
    df, w = an.load_and_validate(csv(HEADER +
        "A1,X,Paddy,Kharif,abc,80,20\nA2,X,Paddy,Kharif,-5,80,22\nA3,X,Paddy,Kharif,500,80,-3\nA4,X,Paddy,Kharif,500,80,21\n"))
    assert set(df["farm_id"]) == {"A1", "A2", "A4"}   # negative yield row dropped
    assert df["rainfall_mm"].isna().sum() == 2        # text + negative -> missing
    assert len(w) >= 2


def test_t10_duplicate_ids_and_messy_text_cleaned():
    df, w = an.load_and_validate(csv(HEADER +
        "A1, thanjavur ,PADDY,kharif,500,80,20\nA1,X,Paddy,Kharif,500,80,22\n"))
    assert len(df) == 1 and df["district"].iloc[0] == "Thanjavur" and df["crop"].iloc[0] == "Paddy"


def test_t11_sample_data_contains_required_edge_cases():
    df, _ = an.load_and_validate(SAMPLE)
    d = an.add_benchmarks(df, an.BASIS_DISTRICT)
    assert (d["peer_count"] == 1).sum() >= 2          # districts with one farm
    assert df["rainfall_mm"].isna().sum() >= 1        # missing rainfall
    assert d["low_yield"].sum() > 0


def test_t12_facts_contain_only_one_farm_and_no_raw_rows():
    df, _ = an.load_and_validate(SAMPLE)
    d = an.add_benchmarks(df)
    facts = an.farm_facts(d.iloc[0], an.BASIS_DISTRICT_CROP)
    assert len(facts) < 25 and facts["farm_id"] == d.iloc[0]["farm_id"]
