"""
M5 Chaos Forecasting — Central Configuration
=============================================

All paths, hyperparameters, experiment settings, and random seeds are defined here
to ensure reproducibility and easy modification.
"""

import os
from pathlib import Path

# ─── Project Paths ────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_RAW_DIR = Path(r"C:\Users\cynic\Downloads\m5-forecasting-accuracy")
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
PLOTS_DIR = PROJECT_ROOT / "analysis" / "plots"
MODELS_DIR = PROJECT_ROOT / "models_saved"

# Create directories
for d in [DATA_PROCESSED_DIR, RESULTS_DIR, PLOTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Data File Paths ──────────────────────────────────────────────────────────

SALES_TRAIN_VAL_PATH = DATA_RAW_DIR / "sales_train_validation.csv"
SALES_TRAIN_EVAL_PATH = DATA_RAW_DIR / "sales_train_evaluation.csv"
CALENDAR_PATH = DATA_RAW_DIR / "calendar.csv"
SELL_PRICES_PATH = DATA_RAW_DIR / "sell_prices.csv"

# ─── Dataset Configuration ───────────────────────────────────────────────────

# Prediction horizon (days)
HORIZON = 28

# Training period: d_1 to d_(END_TRAIN_DAY)
# Validation period: d_(END_TRAIN_DAY+1) to d_(END_TRAIN_DAY + HORIZON)
END_TRAIN_DAY = 1885  # last 28 days (d_1886..d_1913) used for validation
TOTAL_DAYS = 1913     # total days in sales_train_validation.csv

# Sample size: set to None for full dataset, or an integer for top-N items
SAMPLE_N_ITEMS = None  # e.g., 100 for development

# ─── Feature Engineering ──────────────────────────────────────────────────────

LAG_DAYS = [7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]

# Minimum number of non-zero sales days for a series to be included
MIN_NONZERO_DAYS = 30

# ─── Model Hyperparameters ────────────────────────────────────────────────────

# LightGBM
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "min_child_samples": 20,
    "verbose": -1,
    "n_jobs": -1,
    "seed": 42,
}
LGBM_NUM_ROUNDS = 1000
LGBM_EARLY_STOPPING = 50

# MLP (PyTorch)
MLP_HIDDEN_DIMS = [256, 128, 64]
MLP_DROPOUT = 0.2
MLP_LR = 0.001
MLP_EPOCHS = 50
MLP_BATCH_SIZE = 4096
MLP_PATIENCE = 7  # early stopping patience

# ─── Chaos Engineering Parameters ────────────────────────────────────────────

# Chaos Monkey — Random failures
MISSING_DATA_PROBS = [0.1, 0.3, 0.5]          # Bernoulli mask probability
NOISE_SIGMAS = [0.5, 1.0, 2.0]                 # Gaussian noise std (relative to feature std)
FEATURE_DROPOUT_PROBS = [0.1, 0.3, 0.5]        # Random feature dropout
BATCH_CORRUPTION_FRACS = [0.1, 0.2, 0.3]       # Fraction of batches corrupted

# Chaos Kong — Large-scale failures
STORE_REMOVAL_COUNTS = [1, 3, 5]                # Number of stores to remove
TEMPORAL_OUTAGE_DAYS = [7, 14, 28]              # Duration of outage
DEMAND_SPIKE_ALPHAS = [2.0, 5.0, 10.0]          # Demand multiplier
DEMAND_SPIKE_FRAC = 0.1                         # Fraction of items affected

# ─── Hawkes Process Parameters ────────────────────────────────────────────────

# Hawkes intensity: λ(t) = μ + Σ α·exp(-β·(t - t_k))
HAWKES_MU_VALUES = [0.05, 0.1, 0.2]       # Baseline failure rate
HAWKES_ALPHA_VALUES = [0.3, 0.6, 1.0]     # Excitation strength
HAWKES_BETA_VALUES = [0.5, 1.0, 2.0]      # Decay rate

# Default Hawkes configuration (used when full sweep is disabled)
HAWKES_DEFAULT = {'mu': 0.1, 'alpha': 0.6, 'beta': 1.0}

# Enable Hawkes process globally (False → revert to original Bernoulli)
USE_HAWKES = True

# Directory for intensity trace storage
INTENSITY_TRACES_DIR = RESULTS_DIR / "intensity_traces"
INTENSITY_TRACES_DIR.mkdir(parents=True, exist_ok=True)

# ─── Experiment Settings ─────────────────────────────────────────────────────

RANDOM_SEEDS = [42, 123, 456]

# All failure types to test
FAILURE_TYPES = [
    # Chaos Monkey
    "missing_data",
    "noise_injection",
    "feature_dropout",
    "batch_corruption",
    # Chaos Kong
    "store_removal",
    "temporal_outage",
    "demand_spike",
]

# Mapping failure types to their intensity parameters
FAILURE_INTENSITIES = {
    "missing_data": MISSING_DATA_PROBS,
    "noise_injection": NOISE_SIGMAS,
    "feature_dropout": FEATURE_DROPOUT_PROBS,
    "batch_corruption": BATCH_CORRUPTION_FRACS,
    "store_removal": STORE_REMOVAL_COUNTS,
    "temporal_outage": TEMPORAL_OUTAGE_DAYS,
    "demand_spike": DEMAND_SPIKE_ALPHAS,
}

# ─── Reproducibility ─────────────────────────────────────────────────────────

DEFAULT_SEED = 42

def set_global_seed(seed: int = DEFAULT_SEED):
    """Set random seeds for reproducibility across all libraries."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
