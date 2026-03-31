import pandas as pd
import numpy as np
from config import SIGNED_COLS


def clean_series(series: pd.Series, max_trailing_zeros: int = 6) -> pd.Series:
    s = series.clip(lower=0).copy()

    vals = s.values
    i = len(vals) - 1
    while i >= 0 and vals[i] == 0:
        i -= 1
    n_trail = len(vals) - 1 - i
    if n_trail > max_trailing_zeros:
        s = s.iloc[: i + 1]

    s = s.replace(0, np.nan).interpolate(method="linear").bfill().ffill()
    s = s.rolling(window=7, min_periods=1).mean()
    return s


def fill_nulls(series: pd.Series) -> pd.Series:
    s = series.copy()
    first_valid = s.first_valid_index()
    if first_valid is None:
        return s.fillna(0)
    s.loc[:first_valid] = s.loc[:first_valid].fillna(0)
    s = s.interpolate(method="linear").bfill().ffill()
    return s


def should_log_transform(col_name: str, series: pd.Series) -> bool:
    if col_name in SIGNED_COLS:
        return False
    if series.min() < 0:
        return False
    if series.max() <= 100:
        return False
    return True


def choose_country(df):
    all_countries = sorted(df["Country/Region"].dropna().unique())

    while True:
        country = input("\n  Enter country name (e.g. China, India, US): ").strip()
        if country in all_countries:
            return country
        matches = [c for c in all_countries if country.lower() in c.lower()]
        hint = matches[:6] if matches else all_countries[:6]
        print(f"  Not found. Try one of: {hint}")


def choose_province(df_country, country):
    real_provinces = sorted([
        p for p in df_country["Province/State"].dropna().unique()
        if str(p).strip().lower() != "unknown"
    ])

    has_provinces = len(real_provinces) > 1
    selected_province = None
    label = country

    if has_provinces:
        print(f"\n  '{country}' has {len(real_provinces)} provinces/states:\n")
        for i, p in enumerate(real_provinces, 1):
            print(f"    [{i:>2}]  {p}")
        print(f"\n    [ 0]  All provinces combined (national total)")

        while True:
            raw = input("\n  Enter province name / number / 0 for national total: ").strip()

            if raw == "0":
                label = f"{country} (national total)"
                print(f"\n  → National total for {country}.")
                break

            if raw.isdigit():
                idx = int(raw)
                if 1 <= idx <= len(real_provinces):
                    selected_province = real_provinces[idx - 1]
                    label = f"{country} — {selected_province}"
                    print(f"\n  → Province: {selected_province}")
                    break
                print(f"  Enter 0–{len(real_provinces)}.")
                continue

            if raw in real_provinces:
                selected_province = raw
                label = f"{country} — {raw}"
                print(f"\n  → Province: {raw}")
                break

            partial = [p for p in real_provinces if raw.lower() in p.lower()]
            if len(partial) == 1:
                selected_province = partial[0]
                label = f"{country} — {partial[0]}"
                print(f"\n  → Matched: {partial[0]}")
                break
            elif len(partial) > 1:
                print(f"  Multiple matches: {partial}. Be more specific.")
            else:
                print("  Not found.")
    else:
        print(f"\n  '{country}' has no province breakdown — using national data.")

    return selected_province, label
