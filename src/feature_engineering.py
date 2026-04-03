"""
M5 Chaos Forecasting — Feature Engineering
============================================

Mathematical Formulation
------------------------

For item i at time t, we construct the feature vector x_{i,t} as:

1. Lag features:
   x_{i,t}^{(lag_k)} = y_{i,t-k}   for k ∈ {7, 14, 21, 28}
   
   These capture weekly and monthly seasonality patterns.

2. Rolling mean:
   x_{i,t}^{(rmean_w)} = (1/w) Σ_{j=1}^{w} y_{i,t-j}   for w ∈ {7, 14, 28}
   
   Smoothed demand signal at different time scales.

3. Rolling standard deviation:
   x_{i,t}^{(rstd_w)} = sqrt((1/(w-1)) Σ_{j=1}^{w} (y_{i,t-j} - ȳ_w)²)
   
   Captures demand volatility.

4. Calendar features:
   weekday (wday), month, year, event_type flags, SNAP flag

5. Price features:
   sell_price, price momentum (rolling price change)

6. Encoded categoricals:
   item_id, dept_id, cat_id, store_id, state_id (label-encoded)

Assumptions
-----------
- Temporal dependency is captured through lag features (not full autoregressive)
- Rolling statistics use a causal window (no future information leakage)
- NaN values from lag/rolling computations at series boundaries are filled with 0
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import gc

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import LAG_DAYS, ROLLING_WINDOWS, DATA_PROCESSED_DIR


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create lag features for each item-store series.
    
    lag_k = y_{i,t-k} for k in LAG_DAYS
    
    IMPORTANT: Lags are computed per 'id' group to prevent cross-series leakage.
    """
    print("[FeatureEng] Creating lag features...")
    for lag in tqdm(LAG_DAYS, desc="Lags"):
        df[f'lag_{lag}'] = df.groupby('id')['sales'].shift(lag)
    
    return df


def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create rolling mean and standard deviation features.
    
    rmean_w = (1/w) Σ y_{t-j}  for j ∈ [1, w]
    rstd_w  = std of {y_{t-1}, ..., y_{t-w}}
    
    We shift by 1 first to prevent target leakage (the rolling window
    must not include the current time step).
    """
    print("[FeatureEng] Creating rolling features...")
    for window in tqdm(ROLLING_WINDOWS, desc="Rolling"):
        shifted = df.groupby('id')['sales'].shift(1)
        rolling = shifted.groupby(df['id']).rolling(window, min_periods=1)
        
        df[f'rmean_{window}'] = rolling.mean().reset_index(level=0, drop=True)
        df[f'rstd_{window}'] = rolling.std().reset_index(level=0, drop=True)
    
    return df


def create_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create price-related features.
    
    - sell_price (already merged)
    - price_change: ratio of current price to rolling mean price
    - price_norm: price normalized by item's historical mean price
    """
    print("[FeatureEng] Creating price features...")
    
    # Price momentum: current price / rolling mean price (7-week window)
    df['price_rolling_mean'] = df.groupby('id')['sell_price'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df['price_momentum'] = df['sell_price'] / df['price_rolling_mean'].replace(0, np.nan)
    df['price_momentum'] = df['price_momentum'].fillna(1.0)
    
    # Price normalized by item's overall mean
    df['price_norm'] = df.groupby('item_id')['sell_price'].transform(
        lambda x: x / x.mean() if x.mean() > 0 else 1.0
    )
    
    df.drop(columns=['price_rolling_mean'], inplace=True)
    return df


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode calendar features as numeric.
    
    - wday: already numeric (1-7)
    - month, year: already numeric
    - event_type_1, event_type_2: label-encoded
    - snap: binary flag (already processed)
    """
    # Already handled in data_loader encoding; just ensure types
    for col in ['wday', 'month', 'year', 'snap']:
        if col in df.columns:
            df[col] = df[col].astype(np.int16)
    
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Return list of feature column names for model input.
    
    Excludes identifiers, target, and non-numeric columns.
    """
    exclude = {'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                'sales', 'd', 'day_num', 'wm_yr_wk',
                'event_type_1', 'event_type_2'}
    
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in [
        np.float64, np.float32, np.int64, np.int32, np.int16, np.int8
    ]]
    
    return sorted(feature_cols)


def engineer_features(df: pd.DataFrame, cache: bool = True) -> tuple:
    """
    Full feature engineering pipeline.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long-format sales data with calendar and price columns merged.
    cache : bool
        If True, save/load from cache.
    
    Returns
    -------
    (df, feature_cols) : tuple
        df with new feature columns added, and list of feature column names.
    """
    cache_path = DATA_PROCESSED_DIR / "m5_features.parquet"
    
    if cache and cache_path.exists():
        print(f"[FeatureEng] Loading cached features from {cache_path}")
        df = pd.read_parquet(cache_path)
        feature_cols = get_feature_columns(df)
        print(f"[FeatureEng] {len(feature_cols)} features loaded.")
        return df, feature_cols
    
    # Build features
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_price_features(df)
    df = create_calendar_features(df)
    
    # Fill NaN from lag/rolling with 0 (boundary effect)
    lag_roll_cols = [c for c in df.columns if c.startswith(('lag_', 'rmean_', 'rstd_'))]
    df[lag_roll_cols] = df[lag_roll_cols].fillna(0)
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    
    print(f"[FeatureEng] {len(feature_cols)} features created: {feature_cols}")
    
    # Cache
    if cache:
        print(f"[FeatureEng] Saving features to {cache_path}")
        df.to_parquet(cache_path, index=False)
    
    gc.collect()
    return df, feature_cols
