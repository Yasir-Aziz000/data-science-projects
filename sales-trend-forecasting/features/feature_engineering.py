"""
features/feature_engineering.py
================================
Author: Yasir Aziz
Creates rich feature set for sales forecasting:
  - Lag features (1, 7, 14, 30 days)
  - Rolling statistics (mean, std, min, max)
  - Calendar features
  - Fourier terms for seasonality
"""

import numpy as np
import pandas as pd


def add_lag_features(df: pd.DataFrame, target: str,
                     lags: list[int] = [1, 7, 14, 21, 30]) -> pd.DataFrame:
    """Adds lagged values of the target column."""
    for lag in lags:
        df[f"lag_{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str,
                         windows: list[int] = [7, 14, 30]) -> pd.DataFrame:
    """Adds rolling mean, std, min, max for given windows."""
    for w in windows:
        df[f"roll_mean_{w}"] = df[target].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"]  = df[target].shift(1).rolling(w).std()
        df[f"roll_min_{w}"]  = df[target].shift(1).rolling(w).min()
        df[f"roll_max_{w}"]  = df[target].shift(1).rolling(w).max()
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Adds calendar-based features from a date column."""
    d = pd.to_datetime(df[date_col])
    df["day_of_week"]  = d.dt.dayofweek
    df["day_of_month"] = d.dt.day
    df["day_of_year"]  = d.dt.dayofyear
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["month"]        = d.dt.month
    df["quarter"]      = d.dt.quarter
    df["year"]         = d.dt.year
    df["is_weekend"]   = (d.dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"]   = d.dt.is_month_end.astype(int)
    df["is_quarter_end"] = d.dt.is_quarter_end.astype(int)
    # Simple holiday flag (Dec 24-31, Jan 1)
    df["is_holiday"] = ((d.dt.month == 12) & (d.dt.day >= 24)).astype(int) | \
                       ((d.dt.month == 1)  & (d.dt.day == 1)).astype(int)
    return df


def add_fourier_features(df: pd.DataFrame, period: int = 365,
                          n_terms: int = 3, t_col: str = "t") -> pd.DataFrame:
    """Adds Fourier sin/cos terms to capture seasonality."""
    t = df[t_col].values if t_col in df.columns else np.arange(len(df))
    for k in range(1, n_terms + 1):
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return df


def build_features(df: pd.DataFrame, target: str = "Total") -> pd.DataFrame:
    """Full feature engineering pipeline."""
    df = df.copy()
    df["t"] = np.arange(len(df))                    # time index

    df = add_lag_features(df, target)
    df = add_rolling_features(df, target)
    df = add_calendar_features(df)
    df = add_fourier_features(df)

    # Drop rows with NaN from lags
    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLS = [
    "t",
    "lag_1", "lag_7", "lag_14", "lag_21", "lag_30",
    "roll_mean_7", "roll_std_7", "roll_min_7", "roll_max_7",
    "roll_mean_14", "roll_std_14",
    "roll_mean_30", "roll_std_30",
    "day_of_week", "day_of_month", "day_of_year", "week_of_year",
    "month", "quarter", "year",
    "is_weekend", "is_month_start", "is_month_end",
    "is_quarter_end", "is_holiday",
    "sin_1", "cos_1", "sin_2", "cos_2", "sin_3", "cos_3",
]
