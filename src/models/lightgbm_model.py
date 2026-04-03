"""
M5 Chaos Forecasting — LightGBM Model
=======================================

Mathematical Formulation
------------------------

LightGBM learns an additive ensemble of gradient-boosted decision trees:

    ŷ_{i,t+h} = Σ_{m=1}^{M} η · f_m(x_{i,t})

where:
    f_m   : CART decision tree at boosting round m
    η     : learning rate (shrinkage parameter)
    x_{i,t} : feature vector for item i at time t

The objective function minimizes:

    L = Σ_{i,t} ℓ(y_{i,t}, ŷ_{i,t}) + Σ_m Ω(f_m)

where:
    ℓ(y, ŷ) = (y - ŷ)²                                 (squared loss / MSE)
    Ω(f) = γT + (1/2)λ‖w‖²                             (regularization)
    T = number of leaves in tree f
    w = vector of leaf weights
    γ, λ = regularization coefficients

LightGBM uses histogram-based gradient boosting with:
    - Gradient-based One-Side Sampling (GOSS)
    - Exclusive Feature Bundling (EFB)
for efficient training on large datasets.

Loss Function
-------------
Primary: MSE = (1/n) Σ (y - ŷ)²
Reported: RMSE = √MSE
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import LGBM_PARAMS, LGBM_NUM_ROUNDS, LGBM_EARLY_STOPPING, MODELS_DIR


class LightGBMForecaster:
    """
    LightGBM-based point forecaster for M5 time series.
    
    Attributes
    ----------
    model : lgb.Booster
        Trained LightGBM model.
    feature_cols : list
        Feature column names used for training.
    best_iteration : int
        Best iteration from early stopping.
    """
    
    def __init__(self, params: dict = None):
        self.params = params or LGBM_PARAMS.copy()
        self.model = None
        self.feature_cols = None
        self.best_iteration = None
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame = None,
        y_val: np.ndarray = None,
        feature_cols: list = None,
        num_rounds: int = LGBM_NUM_ROUNDS,
        early_stopping: int = LGBM_EARLY_STOPPING,
        verbose_eval: int = 100
    ):
        """
        Train the LightGBM model.
        
        Parameters
        ----------
        X_train, y_train : training features and targets
        X_val, y_val     : validation features and targets (for early stopping)
        feature_cols     : list of feature column names
        num_rounds       : maximum number of boosting rounds
        early_stopping   : patience for early stopping
        verbose_eval     : print interval
        """
        self.feature_cols = feature_cols or list(X_train.columns)
        
        train_data = lgb.Dataset(
            X_train[self.feature_cols], label=y_train,
            free_raw_data=False
        )
        
        valid_sets = [train_data]
        valid_names = ['train']
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(
                X_val[self.feature_cols], label=y_val,
                reference=train_data, free_raw_data=False
            )
            valid_sets.append(val_data)
            valid_names.append('valid')
        
        callbacks = [lgb.log_evaluation(verbose_eval)]
        if early_stopping and X_val is not None:
            callbacks.append(lgb.early_stopping(early_stopping))
        
        print(f"[LightGBM] Training with {len(self.feature_cols)} features, "
              f"max {num_rounds} rounds...")
        
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=num_rounds,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
        
        self.best_iteration = self.model.best_iteration
        print(f"[LightGBM] Best iteration: {self.best_iteration}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions.
        
        Returns
        -------
        np.ndarray of shape (n_samples,) — predicted sales
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        
        preds = self.model.predict(
            X[self.feature_cols],
            num_iteration=self.best_iteration
        )
        
        # Clip to non-negative (sales cannot be negative)
        preds = np.maximum(preds, 0)
        return preds
    
    def feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        Get feature importance.
        
        Parameters
        ----------
        importance_type : 'gain' or 'split'
        
        Returns
        -------
        pd.DataFrame with columns ['feature', 'importance'] sorted descending.
        """
        importance = self.model.feature_importance(importance_type=importance_type)
        fi = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        return fi
    
    def save(self, name: str = 'lgbm_baseline'):
        """Save model to disk."""
        path = MODELS_DIR / f"{name}.pkl"
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_cols': self.feature_cols,
                'best_iteration': self.best_iteration,
                'params': self.params,
            }, f)
        print(f"[LightGBM] Model saved to {path}")
    
    def load(self, name: str = 'lgbm_baseline'):
        """Load model from disk."""
        path = MODELS_DIR / f"{name}.pkl"
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.feature_cols = data['feature_cols']
        self.best_iteration = data['best_iteration']
        self.params = data['params']
        print(f"[LightGBM] Model loaded from {path}")
