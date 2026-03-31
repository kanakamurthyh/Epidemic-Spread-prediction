import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

from config import (
    ALL_FEATURE_COLS,
    CUMULATIVE_COLS,
    CASE_LAGS,
    EXTRA_LAGS,
    SPARSE_THRESHOLD,
)
from utils import clean_series, fill_nulls, should_log_transform


def load_data(file_path="data/cleaned_data.csv"):
    df = pd.read_csv(file_path)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    for col in ALL_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["Country/Region", "Province/State", "Date"])
    return df


def build_time_series(df_country, selected_province):
    if selected_province is not None:
        cases_series = (
            df_country[df_country["Province/State"] == selected_province]
            [["Date", "Daily_Cases"]]
            .copy()
            .sort_values("Date")
            .reset_index(drop=True)
        )
    else:
        cases_series = (
            df_country
            .groupby("Date", as_index=False)["Daily_Cases"]
            .sum()
            .sort_values("Date")
            .reset_index(drop=True)
        )

    context_cols = [c for c in ALL_FEATURE_COLS[1:] if c in df_country.columns]

    context_series = (
        df_country
        .groupby("Date", as_index=False)[context_cols]
        .mean()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    df_series = pd.merge(cases_series, context_series, on="Date", how="left")
    df_series = df_series.sort_values("Date").reset_index(drop=True)
    return df_series, context_cols


def clean_and_prepare_features(df_series, context_cols, country, label):
    df_series["Daily_Cases"] = clean_series(df_series["Daily_Cases"])

    if len(df_series) < 30:
        raise ValueError(f"Only {len(df_series)} rows after cleaning. Exiting.")

    non_zero_days = (df_series["Daily_Cases"] > 0.5).sum()
    is_sparse = non_zero_days < SPARSE_THRESHOLD

    if is_sparse:
        print(f"\n  ⚠️  WARNING: '{label}' has only {non_zero_days} days with real case data (threshold: {SPARSE_THRESHOLD}).")
        print("     This province has sparse/low-activity data.")
        print("     The model will still run but MAE may be high.")
        print("     → Consider using national total (enter 0) for a better model.")

    available_features = ["Daily_Cases"]

    for col in context_cols:
        if df_series[col].isna().all():
            print(f"  [INFO] '{col}' is 100% null for {country} → skipped.")
            continue

        if col in CUMULATIVE_COLS:
            df_series[col] = df_series[col].diff().clip(lower=0)

        df_series[col] = fill_nulls(df_series[col])
        df_series[col] = df_series[col].rolling(window=7, min_periods=1).mean()
        available_features.append(col)

    print(f"\n  Features available for '{label}': {len(available_features)}")
    for f in available_features:
        print(f"    • {f}")

    return df_series, available_features, is_sparse


def build_model_features(df_series, available_features):
    feature_col_names = []

    df_series["dow"] = df_series["Date"].dt.dayofweek
    feature_col_names.append("dow")

    for col in available_features:
        use_log = should_log_transform(col, df_series[col])
        base = np.log1p(df_series[col]) if use_log else df_series[col]

        lags = range(1, CASE_LAGS + 1) if col == "Daily_Cases" else EXTRA_LAGS

        for lag in lags:
            feat_name = f"{col}_lag{lag}"
            df_series[feat_name] = base.shift(lag)
            feature_col_names.append(feat_name)

        if col == "Daily_Cases":
            df_series["cases_roll_mean_7"] = base.shift(1).rolling(7).mean()
            df_series["cases_roll_std_7"] = base.shift(1).rolling(7).std()
            df_series["cases_roll_mean_14"] = base.shift(1).rolling(14).mean()
            feature_col_names += ["cases_roll_mean_7", "cases_roll_std_7", "cases_roll_mean_14"]

    df_series["log_cases"] = np.log1p(df_series["Daily_Cases"])
    df_model = df_series.dropna(subset=feature_col_names + ["log_cases"]).copy()

    if len(df_model) < 30:
        raise ValueError(f"Only {len(df_model)} rows after feature creation. Exiting.")

    X = df_model[feature_col_names].values
    y = df_model["log_cases"].values
    return df_series, df_model, X, y, feature_col_names


def train_and_evaluate(X, y, is_sparse, label, feature_col_names):
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(X_test) == 0:
        raise ValueError("Not enough rows for a test set. Exiting.")

    if is_sparse:
        model = XGBRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            objective="reg:squarederror",
            random_state=42
        )
    else:
        model = XGBRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            objective="reg:squarederror",
            random_state=42
        )

    model.fit(X_train, y_train)

    y_pred_log = np.maximum(0, model.predict(X_test))
    y_pred_actual = np.expm1(y_pred_log)
    y_test_actual = np.expm1(y_test)

    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    mape = np.mean(np.abs((y_test_actual - y_pred_actual) /
                          np.where(y_test_actual == 0, 1, y_test_actual))) * 100

    print(f"\n  ✅ MAE  for [{label}]: {mae:,.1f} cases/day")
    print(f"  ✅ MAPE for [{label}]: {mape:.1f}%")
    print("     (MAPE = average % error — better for comparing across provinces)")

    feat_imp = pd.Series(model.feature_importances_, index=feature_col_names)
    feat_imp = feat_imp.sort_values(ascending=False)

    print("\n  Top 10 most important features:")
    for feat, imp in feat_imp.head(10).items():
        bar = "█" * int(imp * 200)
        print(f"    {feat:<52}  {imp:.4f}  {bar}")

    return model


def forecast_next_7_days(model, df_series, df_model, feature_col_names):
    log_history = df_series["log_cases"].dropna().values.tolist()
    dow_history = df_series["dow"].dropna().values.tolist()
    last_date = df_series["Date"].iloc[-1]

    last_row_vals = {feat: df_model[feat].iloc[-1] for feat in feature_col_names}
    future_cases = []

    for day_ahead in range(1, 8):
        last_14 = log_history[-CASE_LAGS:][::-1]
        rm7 = np.mean(log_history[-7:])
        rs7 = np.std(log_history[-7:])
        rm14 = np.mean(log_history[-CASE_LAGS:])
        next_dow = (int(dow_history[-1]) + 1) % 7

        row = []
        for feat in feature_col_names:
            if feat == "dow":
                row.append(next_dow)
            elif feat.startswith("Daily_Cases_lag"):
                lag_n = int(feat.split("lag")[1])
                row.append(last_14[lag_n - 1] if lag_n <= len(last_14) else 0.0)
            elif feat == "cases_roll_mean_7":
                row.append(rm7)
            elif feat == "cases_roll_std_7":
                row.append(rs7)
            elif feat == "cases_roll_mean_14":
                row.append(rm14)
            else:
                row.append(last_row_vals[feat])

        next_log = float(max(0.0, model.predict(np.array([row]))[0]))
        next_cases = float(np.expm1(next_log))

        future_cases.append(next_cases)
        log_history.append(next_log)
        dow_history.append(next_dow)

    return future_cases, last_date
