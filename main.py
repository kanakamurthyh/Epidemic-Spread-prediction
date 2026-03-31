# =============================================================================
# EPIDEMIC SPREAD PREDICTION — XGBoost (same logic, 4-file version)
# Run only this file.
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

from utils import choose_country, choose_province
from model_pipeline import (
    load_data,
    build_time_series,
    clean_and_prepare_features,
    build_model_features,
    train_and_evaluate,
    forecast_next_7_days,
)


def main():
    print("\n" + "═" * 60)
    print("  EPIDEMIC FORECAST — XGBoost  (All Features, Province-Aware)")
    print("═" * 60)

    df = load_data("data/cleaned_data.csv")

    country = choose_country(df)
    df_country = df[df["Country/Region"] == country].copy()

    selected_province, label = choose_province(df_country, country)

    df_series, context_cols = build_time_series(df_country, selected_province)
    df_series, available_features, is_sparse = clean_and_prepare_features(
        df_series, context_cols, country, label
    )

    df_series, df_model, X, y, feature_col_names = build_model_features(
        df_series, available_features
    )

    print(f"\n  Total features: {len(feature_col_names)}")
    print(f"  Training rows : {len(df_model)}")

    model = train_and_evaluate(X, y, is_sparse, label, feature_col_names)
    future_cases, last_date = forecast_next_7_days(
        model, df_series, df_model, feature_col_names
    )

    print(f"\n  📅 7-Day Forecast → {label}")
    print(f"  {'Date':<14}  {'Predicted Cases':>16}")
    print("  " + "─" * 33)
    for i, cases in enumerate(future_cases, 1):
        fdate = last_date + __import__("pandas").Timedelta(days=i)
        print(f"  {str(fdate.date()):<14}  {cases:>16,.0f}")


if __name__ == "__main__":
    main()
