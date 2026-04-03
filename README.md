# M5 Chaos Forecasting — Hawkes Process Extended

Chaos engineering framework for evaluating time series forecasting model robustness
on the M5 Walmart sales dataset, with **Hawkes Process self-exciting failure simulation**.

## Mathematical Framework

### Forecasting Problem
```
y_{i,t} = sales of item i at time t
ŷ_{i,t+h} = f(x_{i,t}, x_{i,t-1}, ..., x_{i,t-L})
```

### Hawkes Process Intensity
```
λ(t) = μ + Σ_{t_k < t} α · exp(-β · (t - t_k))

p(t) = 1 - exp(-λ(t) · Δt)    [failure probability via Poisson link]
```

When α = 0, this reduces to constant-rate Bernoulli (backward compatible).

### Robustness Metric
```
R(μ, α, β) = Metric_baseline / Metric_chaos(Hawkes(μ, α, β))
```

## Project Structure

```
m5_chaos_forecasting_code/
├── main.py                          # Entry point (CLI)
├── config.py                        # Central configuration + Hawkes grid
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # M5 data loading & preprocessing
│   ├── feature_engineering.py       # Lag features, rolling stats, price
│   │
│   ├── models/
│   │   ├── lightgbm_model.py        # LightGBM forecaster
│   │   └── mlp_model.py             # MLP (PyTorch) forecaster
│   │
│   ├── metrics/
│   │   └── wrmsse.py                # WRMSSE, RMSE, MAE
│   │
│   ├── chaos/
│   │   ├── hawkes_process.py        # [NEW] Core Hawkes engine + MLE fitting
│   │   ├── chaos_monkey.py          # Random failures (Hawkes-driven)
│   │   ├── chaos_kong.py            # Large-scale failures (cascading)
│   │   └── fault_injection.py       # Experiment enumeration & injection
│   │
│   └── pipeline/
│       ├── experiment_runner.py      # Orchestration + shared event history
│       └── results_store.py          # Extended schema with intensity traces
│
├── analysis/
│   ├── analyze_results.py           # 11 plot types + Hawkes insights
│   └── plots/                       # Generated figures
│
├── experiments/
│   └── results/
│       ├── experiment_results.csv   # Main results
│       └── intensity_traces/        # λ(t) trace .npz files
│
├── data/
│   └── processed/                   # Cached parquet files
│
└── models_saved/                    # Trained model checkpoints
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Full pipeline with Hawkes (recommended)
python main.py --mode all --sample 100

# Full pipeline without Hawkes (Bernoulli baseline)
python main.py --mode all --sample 100 --no-hawkes

# Analyze existing results
python main.py --mode analyze

# Custom Hawkes parameters
python main.py --mode all --sample 100 \
    --hawkes-mu 0.1 0.2 \
    --hawkes-alpha 0.5 1.0 \
    --hawkes-beta 0.5 1.0
```

## Experiment Signature

Each experiment is formally defined as:
```
E_k = (model, failure_type, intensity, seed, μ, α, β)
```

### Failure Types

| Category    | Type              | Description                          |
|-------------|-------------------|--------------------------------------|
| Chaos Monkey| missing_data      | Bernoulli/Hawkes mask on features    |
| Chaos Monkey| noise_injection   | Intensity-scaled Gaussian noise      |
| Chaos Monkey| feature_dropout   | Hawkes-driven feature zeroing        |
| Chaos Monkey| batch_corruption  | Cascading row corruption             |
| Chaos Kong  | store_removal     | Cascading store shutdowns            |
| Chaos Kong  | temporal_outage   | Clustered temporal outages           |
| Chaos Kong  | demand_spike      | Contagion-driven demand spikes       |

### Hawkes Parameter Grid (default)

| Parameter | Values          | Meaning                    |
|-----------|-----------------|----------------------------|
| μ         | 0.05, 0.1, 0.2  | Baseline failure rate       |
| α         | 0.3, 0.6, 1.0   | Excitation strength         |
| β         | 0.5, 1.0, 2.0   | Decay rate                  |

Branching ratio α/β < 1 ensures stationarity.

## Generated Analysis

### Original Plots
1. Performance vs. Failure Intensity (line + error bands)
2. Heatmap (failure type × intensity)
3. Robustness Radar Chart
4. Error Variance Box Plots
5. Sensitivity Ranking Bars
6. Model Comparison (multi-model)
7. Robustness R(p) Curves

### Hawkes-Specific Plots
8. Intensity λ(t) vs Robustness R scatter
9. Hawkes Intensity Traces with event markers
10. Parameter Heatmap R(α, β) — adversarial regime identification
11. Adversarial Regime Analysis (R vs α, R vs β, R vs branching ratio)

## Key Features

- **Self-exciting failures**: Each failure increases the probability of subsequent failures
- **Cascading behaviour**: Store removals trigger more removals, demand spikes spread
- **MLE fitting**: Hawkes parameters fitted from generated failure data
- **Adversarial scheduling**: Sweep (α, β) to find the failure regime where models degrade fastest
- **Full backward compatibility**: `--no-hawkes` recovers the original Bernoulli pipeline
- **Intensity trace logging**: Full λ(t) traces saved as .npz for deep analysis

## Requirements

- Python 3.8+
- lightgbm
- torch
- pandas, numpy, scipy
- matplotlib, seaborn
- tqdm

## Data

Download the M5 dataset from [Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy/data)
and place files in the path specified by `DATA_RAW_DIR` in `config.py`.
