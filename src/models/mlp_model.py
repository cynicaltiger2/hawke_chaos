"""
M5 Chaos Forecasting — MLP Model (PyTorch)
============================================

Mathematical Formulation
------------------------

Multi-layer perceptron with ReLU activations and dropout regularization:

    h_1 = ReLU(W_1 · x + b_1)                  ← Input → 256
    h_1' = Dropout(h_1, p=0.2)
    h_2 = ReLU(W_2 · h_1' + b_2)               ← 256 → 128
    h_2' = Dropout(h_2, p=0.2)
    h_3 = ReLU(W_3 · h_2' + b_3)               ← 128 → 64
    h_3' = Dropout(h_3, p=0.2)
    ŷ = W_4 · h_3' + b_4                       ← 64 → 1

Loss Function
-------------
    L = (1/n) Σ_{i=1}^{n} (y_i - ŷ_i)²         (Mean Squared Error)

Optimizer
---------
    Adam with learning rate η = 0.001
    Weight decay: 1e-5

Training
--------
    - Mini-batch gradient descent (batch_size = 4096)
    - Early stopping on validation MSE (patience = 7 epochs)
    - Feature standardization via BatchNorm (implicit)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    MLP_HIDDEN_DIMS, MLP_DROPOUT, MLP_LR, MLP_EPOCHS,
    MLP_BATCH_SIZE, MLP_PATIENCE, MODELS_DIR
)


class MLPNetwork(nn.Module):
    """
    Feed-forward neural network for point forecasting.
    
    Architecture: Input → [256 → ReLU → Dropout] → [128 → ReLU → Dropout]
                       → [64 → ReLU → Dropout] → 1
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = None, dropout: float = MLP_DROPOUT):
        super().__init__()
        hidden_dims = hidden_dims or MLP_HIDDEN_DIMS
        
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class MLPForecaster:
    """
    MLP-based point forecaster for M5 time series.
    
    Handles feature standardization, training with early stopping,
    and prediction with non-negativity clipping.
    """
    
    def __init__(self, hidden_dims: list = None, dropout: float = MLP_DROPOUT):
        self.hidden_dims = hidden_dims or MLP_HIDDEN_DIMS
        self.dropout = dropout
        self.model = None
        self.feature_cols = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Feature standardization parameters
        self.feat_mean = None
        self.feat_std = None
    
    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Standardize features to zero mean and unit variance."""
        if fit:
            self.feat_mean = np.nanmean(X, axis=0)
            self.feat_std = np.nanstd(X, axis=0)
            self.feat_std[self.feat_std < 1e-8] = 1.0  # prevent division by zero
        
        return (X - self.feat_mean) / self.feat_std
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame = None,
        y_val: np.ndarray = None,
        feature_cols: list = None,
        epochs: int = MLP_EPOCHS,
        batch_size: int = MLP_BATCH_SIZE,
        lr: float = MLP_LR,
        patience: int = MLP_PATIENCE,
    ):
        """
        Train the MLP model.
        """
        self.feature_cols = feature_cols or list(X_train.columns)
        
        # Prepare data
        X_tr = self._standardize(X_train[self.feature_cols].values.astype(np.float32), fit=True)
        y_tr = y_train.astype(np.float32)
        
        train_ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.float32)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            X_v = self._standardize(X_val[self.feature_cols].values.astype(np.float32))
            y_v = y_val.astype(np.float32)
            val_ds = TensorDataset(
                torch.tensor(X_v, dtype=torch.float32),
                torch.tensor(y_v, dtype=torch.float32)
            )
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Initialize model
        input_dim = X_tr.shape[1]
        self.model = MLPNetwork(input_dim, self.hidden_dims, self.dropout).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()
        
        print(f"[MLP] Training on {self.device} with {input_dim} features, "
              f"{sum(p.numel() for p in self.model.parameters())} parameters")
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        for epoch in range(1, epochs + 1):
            # Training
            self.model.train()
            train_loss = 0.0
            n_batches = 0
            
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                n_batches += 1
            
            train_loss /= n_batches
            
            # Validation
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                n_val = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch = X_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        pred = self.model(X_batch)
                        val_loss += criterion(pred, y_batch).item()
                        n_val += 1
                val_loss /= n_val
                
                if epoch % 5 == 0 or epoch == 1:
                    print(f"  Epoch {epoch:3d} | Train MSE: {train_loss:.4f} | "
                          f"Val MSE: {val_loss:.4f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at epoch {epoch}. "
                              f"Best val MSE: {best_val_loss:.4f}")
                        break
            else:
                if epoch % 5 == 0 or epoch == 1:
                    print(f"  Epoch {epoch:3d} | Train MSE: {train_loss:.4f}")
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        self.model.eval()
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        
        X_arr = self._standardize(X[self.feature_cols].values.astype(np.float32))
        X_tensor = torch.tensor(X_arr, dtype=torch.float32).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            # Process in batches to manage memory
            preds = []
            batch_size = MLP_BATCH_SIZE
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i+batch_size]
                pred = self.model(batch).cpu().numpy()
                preds.append(pred)
        
        preds = np.concatenate(preds)
        return np.maximum(preds, 0)  # Clip to non-negative
    
    def save(self, name: str = 'mlp_baseline'):
        """Save model + standardization params to disk."""
        path = MODELS_DIR / f"{name}.pkl"
        data = {
            'state_dict': {k: v.cpu() for k, v in self.model.state_dict().items()},
            'feature_cols': self.feature_cols,
            'hidden_dims': self.hidden_dims,
            'dropout': self.dropout,
            'feat_mean': self.feat_mean,
            'feat_std': self.feat_std,
            'input_dim': len(self.feature_cols),
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"[MLP] Model saved to {path}")
    
    def load(self, name: str = 'mlp_baseline'):
        """Load model from disk."""
        path = MODELS_DIR / f"{name}.pkl"
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.feature_cols = data['feature_cols']
        self.hidden_dims = data['hidden_dims']
        self.dropout = data['dropout']
        self.feat_mean = data['feat_mean']
        self.feat_std = data['feat_std']
        
        self.model = MLPNetwork(data['input_dim'], self.hidden_dims, self.dropout).to(self.device)
        self.model.load_state_dict(data['state_dict'])
        self.model.eval()
        print(f"[MLP] Model loaded from {path}")
