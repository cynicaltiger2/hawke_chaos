"""
M5 Chaos Forecasting — WRMSSE and Evaluation Metrics
======================================================

Mathematical Formulation
------------------------

1. RMSSE (Root Mean Squared Scaled Error) for a single series i:

   RMSSE_i = sqrt( (1/h) Σ_{t=n+1}^{n+h} (y_t - ŷ_t)² 
                   / 
                   (1/(n-1)) Σ_{t=2}^{n} (y_t - y_{t-1})² )

   where:
     - y_t, ŷ_t : actual and predicted values at time t
     - n : number of training observations
     - h : forecast horizon (28 days in M5)
   
   The denominator is the mean squared error of the naive (random walk) 
   forecast on the training set, making RMSSE scale-independent.

2. Weights w_i: based on dollar sales in the last 28 training days:

   w_i = Σ_{t=n-27}^{n} (y_{i,t} · p_{i,t}) / Σ_j Σ_{t=n-27}^{n} (y_{j,t} · p_{j,t})

   where p_{i,t} is the sell price. Within each aggregation level,
   weights are normalized to sum to 1.

3. 12 Aggregation Levels:

   Level  | Aggregation              | # Series
   -------|--------------------------|----------
   1      | Total                    | 1
   2      | State                    | 3
   3      | Store                    | 10
   4      | Category                 | 3
   5      | Department               | 7
   6      | State × Category         | 9
   7      | State × Department       | 21
   8      | Store × Category         | 30
   9      | Store × Department       | 70
   10     | Item                     | 3,049
   11     | State × Item             | 9,147
   12     | Item × Store (bottom)    | 30,490

4. Final WRMSSE:

   WRMSSE = (1/12) Σ_{l=1}^{12} Σ_{i ∈ level_l} w_{i,l} · RMSSE_{i,l}

   Each aggregation level contributes equally (weight 1/12).

5. Other metrics:
   
   RMSE = sqrt( (1/n) Σ (y - ŷ)² )
   MAE  = (1/n) Σ |y - ŷ|
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import END_TRAIN_DAY, HORIZON


# ═══════════════════════════════════════════════════════════════════════════════
# Simple Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error: √((1/n) Σ(y - ŷ)²)"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error: (1/n) Σ|y - ŷ|"""
    return np.mean(np.abs(y_true - y_pred))


# ═══════════════════════════════════════════════════════════════════════════════
# WRMSSE Implementation
# ═══════════════════════════════════════════════════════════════════════════════

class WRMSSEEvaluator:
    """
    Correct implementation of the Weighted Root Mean Squared Scaled Error
    as used in the M5 Forecasting Competition.
    
    This evaluator:
    1. Computes the naive scaling factor from training data
    2. Computes dollar-based weights from the last 28 training days
    3. Aggregates predictions across 12 hierarchical levels
    4. Returns the weighted average RMSSE
    
    Parameters
    ----------
    sales_train : pd.DataFrame
        Wide-format training sales data (from sales_train_validation.csv),
        with columns: id, item_id, dept_id, cat_id, store_id, state_id, d_1..d_N
    calendar : pd.DataFrame
        Calendar data with wm_yr_wk mapping.
    prices : pd.DataFrame
        Sell prices with columns: store_id, item_id, wm_yr_wk, sell_price
    """
    
    def __init__(
        self,
        sales_train_wide: pd.DataFrame,
        calendar: pd.DataFrame,
        prices: pd.DataFrame,
        end_train_day: int = END_TRAIN_DAY,
    ):
        self.end_train_day = end_train_day
        self.h = HORIZON
        
        # Store metadata
        id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
        self.ids = sales_train_wide[id_cols].copy()
        
        # Extract sales matrix (items × days)
        d_cols = [f'd_{i}' for i in range(1, end_train_day + 1)]
        available_d_cols = [c for c in d_cols if c in sales_train_wide.columns]
        self.sales_matrix = sales_train_wide[available_d_cols].values.astype(np.float64)
        
        # Compute scaling factors (denominator of RMSSE) for bottom-level series
        self.scale = self._compute_scale(self.sales_matrix)
        
        # Compute weights from sell prices
        self.weights_by_level = self._compute_weights(
            sales_train_wide, calendar, prices, end_train_day
        )
        
        # Define aggregation levels
        self.agg_levels = self._define_aggregation_levels()
    
    def _compute_scale(self, sales: np.ndarray) -> np.ndarray:
        """
        Compute the naive forecast scaling factor for each bottom-level series.
        
        scale_i = (1/(n-1)) Σ_{t=2}^{n} (y_t - y_{t-1})²
        
        Returns array of shape (n_series,)
        """
        # Differences: y_t - y_{t-1}
        diffs = np.diff(sales, axis=1)
        
        # Mean squared difference (denominator of RMSSE)
        n = sales.shape[1]
        scale = np.mean(diffs ** 2, axis=1)
        
        # Ensure no zero scale (for zero-sales series)
        scale[scale < 1e-10] = 1.0
        
        return scale
    
    def _compute_weights(
        self,
        sales_wide: pd.DataFrame,
        calendar: pd.DataFrame,
        prices: pd.DataFrame,
        end_train_day: int,
    ) -> Dict[str, np.ndarray]:
        """
        Compute dollar-based weights for the last 28 training days.
        
        w_i = Σ_{t=n-27}^{n} (sales_{i,t} · price_{i,t})
              / Σ_j Σ_{t=n-27}^{n} (sales_{j,t} · price_{j,t})
        
        Returns dict mapping level_name → weights array
        """
        # Get the last 28 training days
        last_28_days = [f'd_{i}' for i in range(end_train_day - 27, end_train_day + 1)]
        available_days = [c for c in last_28_days if c in sales_wide.columns]
        
        sales_last28 = sales_wide[available_days].values.astype(np.float64)
        
        # Map days to wm_yr_wk for price lookup
        day_to_wk = dict(zip(
            calendar['d'].values if 'd' in calendar.columns else 
            [f'd_{d}' for d in calendar['day_num'].values],
            calendar['wm_yr_wk'].values
        ))
        
        # For each item-store, compute dollar sales in last 28 days
        # Use the average sell price for the item-store across those weeks
        dollar_sales = np.zeros(len(sales_wide))
        
        for idx in range(len(sales_wide)):
            item_id = sales_wide.iloc[idx]['item_id']
            store_id = sales_wide.iloc[idx]['store_id']
            
            # Get relevant weeks
            weeks = set()
            for d in available_days:
                day_num = int(d.replace('d_', ''))
                d_str = f'd_{day_num}'
                if d_str in day_to_wk:
                    weeks.add(day_to_wk[d_str])
            
            # Get prices for this item-store in those weeks
            price_mask = (
                (prices['item_id'] == item_id) & 
                (prices['store_id'] == store_id) &
                (prices['wm_yr_wk'].isin(weeks))
            )
            avg_price = prices.loc[price_mask, 'sell_price'].mean()
            
            if np.isnan(avg_price):
                avg_price = 0.0
            
            dollar_sales[idx] = np.sum(sales_last28[idx]) * avg_price
        
        # Store dollar sales for computing aggregated weights
        self._dollar_sales = dollar_sales
        
        return {}  # Weights computed on-the-fly per level
    
    def _define_aggregation_levels(self) -> list:
        """
        Define the 12 aggregation levels for M5 WRMSSE.
        
        Returns list of (level_name, group_columns) tuples.
        """
        return [
            ('Level_1_Total', []),                                    # Total
            ('Level_2_State', ['state_id']),                          # State
            ('Level_3_Store', ['store_id']),                          # Store
            ('Level_4_Category', ['cat_id']),                         # Category
            ('Level_5_Department', ['dept_id']),                      # Department
            ('Level_6_State_Cat', ['state_id', 'cat_id']),           # State × Category
            ('Level_7_State_Dept', ['state_id', 'dept_id']),         # State × Department
            ('Level_8_Store_Cat', ['store_id', 'cat_id']),           # Store × Category
            ('Level_9_Store_Dept', ['store_id', 'dept_id']),         # Store × Department
            ('Level_10_Item', ['item_id']),                           # Item
            ('Level_11_State_Item', ['state_id', 'item_id']),        # State × Item
            ('Level_12_Item_Store', ['store_id', 'item_id']),        # Item × Store (bottom)
        ]
    
    def _aggregate_series(
        self,
        y_true_wide: np.ndarray,
        y_pred_wide: np.ndarray,
        group_cols: list,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Aggregate actual and predicted series at a given hierarchical level.
        
        Parameters
        ----------
        y_true_wide, y_pred_wide : arrays of shape (n_series, h)
        group_cols : columns to group by
        
        Returns
        -------
        (agg_true, agg_pred, agg_scale, agg_weights) at this level
        """
        if len(group_cols) == 0:
            # Total: sum all series
            agg_true = y_true_wide.sum(axis=0, keepdims=True)
            agg_pred = y_pred_wide.sum(axis=0, keepdims=True)
            
            # Scale: from aggregated training data
            agg_train = self.sales_matrix.sum(axis=0, keepdims=True)
            agg_scale = self._compute_scale(agg_train)
            
            # Weight: single series at this level = 1.0
            agg_weights = np.array([1.0])
            
            return agg_true, agg_pred, agg_scale, agg_weights
        
        # Group series by the specified columns
        groups = self.ids.groupby(group_cols).groups
        
        n_groups = len(groups)
        agg_true = np.zeros((n_groups, y_true_wide.shape[1]))
        agg_pred = np.zeros((n_groups, y_pred_wide.shape[1]))
        agg_scale = np.zeros(n_groups)
        agg_dollar = np.zeros(n_groups)
        
        for g_idx, (group_key, indices) in enumerate(groups.items()):
            idx_arr = indices.values
            
            # Sum actuals and predictions within group
            agg_true[g_idx] = y_true_wide[idx_arr].sum(axis=0)
            agg_pred[g_idx] = y_pred_wide[idx_arr].sum(axis=0)
            
            # Scale from aggregated training data
            agg_train = self.sales_matrix[idx_arr].sum(axis=0, keepdims=True)
            agg_scale[g_idx] = self._compute_scale(agg_train)[0]
            
            # Dollar weight: sum of dollar sales in group
            agg_dollar[g_idx] = self._dollar_sales[idx_arr].sum()
        
        # Normalize weights within this level
        total_dollar = agg_dollar.sum()
        if total_dollar > 0:
            agg_weights = agg_dollar / total_dollar
        else:
            agg_weights = np.ones(n_groups) / n_groups
        
        return agg_true, agg_pred, agg_scale, agg_weights
    
    def compute_rmsse(
        self, y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray
    ) -> np.ndarray:
        """
        Compute RMSSE for each series.
        
        RMSSE_i = sqrt( (1/h) Σ (y_t - ŷ_t)² / scale_i )
        """
        h = y_true.shape[1] if y_true.ndim > 1 else len(y_true)
        
        if y_true.ndim == 1:
            mse = np.mean((y_true - y_pred) ** 2)
        else:
            mse = np.mean((y_true - y_pred) ** 2, axis=1)
        
        rmsse = np.sqrt(mse / scale)
        return rmsse
    
    def evaluate(
        self,
        y_true_wide: np.ndarray,
        y_pred_wide: np.ndarray,
        return_per_level: bool = False,
    ) -> dict:
        """
        Compute the full WRMSSE metric.
        
        Parameters
        ----------
        y_true_wide : array of shape (n_series, h)
            Actual values for each bottom-level series across forecast horizon.
        y_pred_wide : array of shape (n_series, h)
            Predicted values.
        return_per_level : bool
            If True, return per-level WRMSSE breakdown.
        
        Returns
        -------
        dict with keys:
            'wrmsse'     : float — the final WRMSSE score
            'per_level'  : dict — WRMSSE contribution per level (if requested)
        """
        assert y_true_wide.shape == y_pred_wide.shape, \
            f"Shape mismatch: {y_true_wide.shape} vs {y_pred_wide.shape}"
        
        level_scores = {}
        total_wrmsse = 0.0
        
        for level_name, group_cols in self.agg_levels:
            agg_true, agg_pred, agg_scale, agg_weights = self._aggregate_series(
                y_true_wide, y_pred_wide, group_cols
            )
            
            # RMSSE for each aggregated series
            rmsse_vals = self.compute_rmsse(agg_true, agg_pred, agg_scale)
            
            # Weighted sum at this level
            level_wrmsse = np.sum(agg_weights * rmsse_vals)
            level_scores[level_name] = level_wrmsse
            total_wrmsse += level_wrmsse
        
        # Average across 12 levels
        final_wrmsse = total_wrmsse / 12.0
        
        result = {'wrmsse': final_wrmsse}
        if return_per_level:
            result['per_level'] = level_scores
        
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# Simplified WRMSSE (bottom-level only, faster computation)
# ═══════════════════════════════════════════════════════════════════════════════

class SimplifiedWRMSSE:
    """
    Simplified WRMSSE using only the bottom-level (Level 12: item × store) series.
    
    This is computationally cheaper and still provides a meaningful metric.
    Used for chaos engineering experiments where full 12-level aggregation
    would be prohibitively expensive across many experiment configurations.
    
    WRMSSE_simplified = Σ_i w_i · RMSSE_i  (at bottom level only)
    """
    
    def __init__(self, train_sales: np.ndarray, dollar_sales: np.ndarray = None):
        """
        Parameters
        ----------
        train_sales : array of shape (n_series, n_train_days)
            Training sales data for each series.
        dollar_sales : array of shape (n_series,), optional
            Dollar sales in last 28 days for weighting.
            If None, uses equal weights.
        """
        self.scale = self._compute_scale(train_sales)
        
        if dollar_sales is not None and dollar_sales.sum() > 0:
            self.weights = dollar_sales / dollar_sales.sum()
        else:
            self.weights = np.ones(len(train_sales)) / len(train_sales)
    
    def _compute_scale(self, sales: np.ndarray) -> np.ndarray:
        """Compute naive forecast scaling factor."""
        diffs = np.diff(sales, axis=1)
        scale = np.mean(diffs ** 2, axis=1)
        scale[scale < 1e-10] = 1.0
        return scale
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute simplified WRMSSE.
        
        Parameters
        ----------
        y_true, y_pred : arrays of shape (n_series, h)
        
        Returns
        -------
        float : simplified WRMSSE score
        """
        mse = np.mean((y_true - y_pred) ** 2, axis=1)
        rmsse = np.sqrt(mse / self.scale)
        return float(np.sum(self.weights * rmsse))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute all simple metrics at once.
    
    Returns dict with 'rmse', 'mae'.
    """
    return {
        'rmse': rmse(y_true.ravel(), y_pred.ravel()),
        'mae': mae(y_true.ravel(), y_pred.ravel()),
    }
