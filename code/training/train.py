"""
Training Module for PETS Ensemble World Model.

Trains 5 ProbabilisticMLP models with:
- Independent bootstrap sampling of training transitions.
- Gaussian Negative Log-Likelihood (NLL) optimization with AdamW.
- Validation monitoring (NLL & RMSE) per model.
- Model checkpointing and patience-based early stopping.
"""

import os
import copy
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from config import Config, STATE_FEATURES, ACTION_FEATURES
from models.world_model import PETSEnsemble, ProbabilisticMLP
from data.data_pipeline import TransitionStandardizer


class EnsembleTrainer:
    def __init__(self, config: Config = Config()):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() and config.device == "cuda" else "cpu")

    def _prepare_tensors(
        self,
        df: pd.DataFrame,
        standardizer: TransitionStandardizer
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        state_cols = [f"s_{c}" for c in STATE_FEATURES]
        action_cols = [f"a_{c}" for c in ACTION_FEATURES]
        delta_cols = [f"delta_{c}" for c in STATE_FEATURES]

        s = df[state_cols].values
        a = df[action_cols].values
        delta = df[delta_cols].values

        x_norm = standardizer.transform_input(s, a)
        y_norm = standardizer.transform_target(delta)

        return (
            torch.tensor(x_norm, dtype=torch.float32),
            torch.tensor(y_norm, dtype=torch.float32)
        )

    def train_ensemble(
        self,
        ensemble: PETSEnsemble,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        standardizer: TransitionStandardizer,
        save_dir: str = "checkpoints"
    ) -> Dict[str, List[float]]:
        """
        Trains all models in the PETS ensemble.
        """
        os.makedirs(save_dir, exist_ok=True)
        x_train, y_train = self._prepare_tensors(train_df, standardizer)
        x_val, y_val = self._prepare_tensors(val_df, standardizer)

        x_val = x_val.to(self.device)
        y_val = y_val.to(self.device)

        n_samples = len(x_train)
        training_history = {f"model_{i}": [] for i in range(len(ensemble.models))}

        print(f"\n[Trainer] Starting training of {len(ensemble.models)} ensemble models on {self.device}...")
        print(f"[Trainer] Train samples: {n_samples:,} | Val samples: {len(x_val):,}")

        for m_idx, model in enumerate(ensemble.models):
            print(f"\n--- Training Member {m_idx + 1}/{len(ensemble.models)} ---")
            
            # Bootstrap sampling with replacement for model diversity
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            x_m = x_train[indices]
            y_m = y_train[indices]

            dataset = TensorDataset(x_m, y_m)
            loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5
            )

            best_val_loss = float("inf")
            best_weights = None
            patience_counter = 0

            for epoch in range(1, self.config.epochs + 1):
                model.train()
                train_losses = []

                for batch_x, batch_y in loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer.zero_grad()
                    loss = model.loss(batch_x, batch_y)
                    loss.backward()
                    # Gradient clipping for stable dynamics fitting
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

                    train_losses.append(loss.item())

                # Validation phase
                model.eval()
                with torch.no_grad():
                    val_loss = model.loss(x_val, y_val).item()
                    # Also compute normalized MSE
                    mu_val, _ = model(x_val)
                    val_mse = torch.mean(torch.square(y_val - mu_val)).item()

                scheduler.step(val_loss)
                training_history[f"model_{m_idx}"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if epoch % 10 == 0 or epoch == self.config.epochs or patience_counter >= self.config.early_stopping_patience:
                    avg_train_loss = np.mean(train_losses)
                    print(
                        f"Epoch {epoch:03d} | Train NLL: {avg_train_loss:.4f} | "
                        f"Val NLL: {val_loss:.4f} | Val MSE: {val_mse:.4f} | "
                        f"Best Val: {best_val_loss:.4f}"
                    )

                if patience_counter >= self.config.early_stopping_patience:
                    print(f"Early stopping triggered at epoch {epoch} (Patience: {self.config.early_stopping_patience}).")
                    break

            # Restore best weights
            if best_weights is not None:
                model.load_state_dict(best_weights)
            
            # Save model checkpoint
            ckpt_path = os.path.join(save_dir, f"pets_model_{m_idx}.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"Model {m_idx + 1} saved to {ckpt_path} (Best Val NLL: {best_val_loss:.4f})")

        print("\n[Trainer] All ensemble models successfully trained.")
        return training_history
