"""
M5 Chaos Forecasting — Data Loader
====================================

Loads and preprocesses the M5 Forecasting dataset (Walmart sales data).

Data files:
  - sales_train_validation.csv : 30,490 item-store series × 1,913 days
  - calendar.csv               : date metadata, events, SNAP flags
  - sell_prices.csv             : weekly sell prices per item-store

The loader melts the wide-format sales data into long format:
    (id, item_id, dept_id, cat_id, store_id, state_id, d, sales)

and merges calendar + price information.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    SALES_TRAIN_VAL_PATH, CALENDAR_PATH, SELL_PRICES_PATH,
    DATA_PROCESSED_DIR, SAMPLE_N_ITEMS, END_TRAIN_DAY, HORIZON, TOTAL_DAYS,
    MIN_NONZERO_DAYS
)


def load_calendar() -> pd.DataFrame:
    """
    Load calendar.csv with date features.
    
    Returns DataFrame with columns:
        d, date, wm_yr_wk, weekday, wday, month, year,
        event_name_1, event_type_1, event_name_2, event_type_2,
        snap_CA, snap_TX, snap_WI
    """
    cal = pd.read_csv(CALENDAR_PATH)
    cal['date'] = pd.to_datetime(cal['date'])
    cal['day_num'] = cal['d'].str.replace('d_', '').astype(int)
    
    # Fill NaN events with 'NoEvent'
    for col in ['event_name_1', 'event_type_1', 'event_name_2', 'event_type_2']:
        cal[col] = cal[col].fillna('NoEvent')
    
    return cal


def load_sell_prices() -> pd.DataFrame:
    """
    Load sell_prices.csv.
    
    Returns DataFrame with columns:
        store_id, item_id, wm_yr_wk, sell_price
    """
    prices = pd.read_csv(SELL_PRICES_PATH)
    return prices


def load_sales(sample_n: int = None) -> pd.DataFrame:
    """
    Load sales_train_validation.csv and melt to long format.
    
    Parameters
    ----------
    sample_n : int, optional
        If provided, select top-N items by total sales volume.
    
    Returns
    -------
    pd.DataFrame with columns:
        id, item_id, dept_id, cat_id, store_id, state_id, d (int), sales
    """
    print("[DataLoader] Loading sales_train_validation.csv...")
    sales = pd.read_csv(SALES_TRAIN_VAL_PATH)
    
    # Identify columns
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    d_cols = [c for c in sales.columns if c.startswith('d_')]
    
    # Optional sampling: select top-N items by total sales
    if sample_n is not None:
        print(f"[DataLoader] Sampling top {sample_n} items by total sales...")
        sales['total_sales'] = sales[d_cols].sum(axis=1)
        top_ids = sales.nlargest(sample_n, 'total_sales')['id'].values
        sales = sales[sales['id'].isin(top_ids)].drop(columns=['total_sales'])
        print(f"[DataLoader] Selected {len(sales)} series.")
    
    # Filter series with too few non-zero days
    nonzero_counts = (sales[d_cols] > 0).sum(axis=1)
    sales = sales[nonzero_counts >= MIN_NONZERO_DAYS].reset_index(drop=True)
    
    # Melt wide → long
    print(f"[DataLoader] Melting {len(sales)} series × {len(d_cols)} days to long format...")
    sales_long = sales.melt(
        id_vars=id_cols,
        value_vars=d_cols,
        var_name='d',
        value_name='sales'
    )
    sales_long['day_num'] = sales_long['d'].str.replace('d_', '').astype(int)
    sales_long.drop(columns=['d'], inplace=True)
    
    # Sort for proper time ordering
    sales_long.sort_values(['id', 'day_num'], inplace=True)
    sales_long.reset_index(drop=True, inplace=True)
    
    print(f"[DataLoader] Long format shape: {sales_long.shape}")
    gc.collect()
    return sales_long


def merge_calendar_and_prices(
    sales_long: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge calendar features and sell prices into the long-format sales data.
    
    Calendar merge: on day_num
    Price merge: on (store_id, item_id, wm_yr_wk)
    """
    print("[DataLoader] Merging calendar features...")
    # Merge calendar
    cal_cols = ['day_num', 'wm_yr_wk', 'wday', 'month', 'year',
                'event_type_1', 'event_type_2',
                'snap_CA', 'snap_TX', 'snap_WI']
    df = sales_long.merge(calendar[cal_cols], on='day_num', how='left')
    
    # Create SNAP flag per state
    state_snap_map = {'CA': 'snap_CA', 'TX': 'snap_TX', 'WI': 'snap_WI'}
    df['snap'] = 0
    for state, col in state_snap_map.items():
        mask = df['state_id'] == state
        df.loc[mask, 'snap'] = df.loc[mask, col]
    df.drop(columns=['snap_CA', 'snap_TX', 'snap_WI'], inplace=True)
    
    # Merge prices
    print("[DataLoader] Merging sell prices...")
    df = df.merge(prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')
    df['sell_price'] = df['sell_price'].fillna(0)
    
    gc.collect()
    print(f"[DataLoader] Final merged shape: {df.shape}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode categorical columns for model input.
    
    Encodes: item_id, dept_id, cat_id, store_id, state_id, event_type_1, event_type_2
    """
    cat_cols = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                'event_type_1', 'event_type_2']
    
    encodings = {}
    for col in cat_cols:
        df[col + '_enc'] = df[col].astype('category').cat.codes.astype(np.int16)
        encodings[col] = dict(enumerate(df[col].astype('category').cat.categories))
    
    return df, encodings


def load_and_preprocess(sample_n: int = None, save_processed: bool = True) -> dict:
    """
    Full data loading and preprocessing pipeline.
    
    Returns
    -------
    dict with keys:
        'df'         : pd.DataFrame — full merged dataset (long format)
        'calendar'   : pd.DataFrame — calendar data
        'prices'     : pd.DataFrame — sell prices
        'encodings'  : dict — categorical label encodings
        'id_cols'    : list — identifier columns
    """
    # Check for cached processed data
    cache_path = DATA_PROCESSED_DIR / "m5_processed.parquet"
    if cache_path.exists():
        print(f"[DataLoader] Loading cached processed data from {cache_path}")
        df = pd.read_parquet(cache_path)
        calendar = load_calendar()
        prices = load_sell_prices()
        # Re-derive encodings
        df, encodings = encode_categoricals(df)
        return {
            'df': df,
            'calendar': calendar,
            'prices': prices,
            'encodings': encodings,
            'id_cols': ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'],
        }
    
    # Load raw data
    calendar = load_calendar()
    prices = load_sell_prices()
    sales_long = load_sales(sample_n=sample_n)
    
    # Merge
    df = merge_calendar_and_prices(sales_long, calendar, prices)
    del sales_long
    gc.collect()
    
    # Encode categoricals
    df, encodings = encode_categoricals(df)
    
    # Save processed
    if save_processed:
        print(f"[DataLoader] Saving processed data to {cache_path}")
        # Save without encoded columns (will re-derive on load)
        save_cols = [c for c in df.columns if not c.endswith('_enc')]
        df[save_cols].to_parquet(cache_path, index=False)
    
    return {
        'df': df,
        'calendar': calendar,
        'prices': prices,
        'encodings': encodings,
        'id_cols': ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'],
    }


def get_train_test_split(df: pd.DataFrame) -> tuple:
    """
    Split data into train and test sets based on END_TRAIN_DAY.
    
    Train: day_num <= END_TRAIN_DAY
    Test:  END_TRAIN_DAY < day_num <= END_TRAIN_DAY + HORIZON
    
    Returns
    -------
    (df_train, df_test) : tuple of DataFrames
    """
    train_mask = df['day_num'] <= END_TRAIN_DAY
    test_mask = (df['day_num'] > END_TRAIN_DAY) & (df['day_num'] <= END_TRAIN_DAY + HORIZON)
    
    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()
    
    print(f"[DataLoader] Train: {df_train.shape[0]:,} rows "
          f"(days 1–{END_TRAIN_DAY})")
    print(f"[DataLoader] Test:  {df_test.shape[0]:,} rows "
          f"(days {END_TRAIN_DAY+1}–{END_TRAIN_DAY + HORIZON})")
    
    return df_train, df_test
