"""
World Model Module (PETS - Probabilistic Ensemble with Trajectory Sampling).

Implements:
1. ProbabilisticMLP: Neural network predicting mean and bounded log-variance with Gaussian NLL.
2. PETSEnsemble: 5 independent probabilistic networks with ensemble inference and
   rigorous decomposition of Aleatoric and Epistemic uncertainty.
"""

from typing import Tuple, List, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class ProbabilisticMLP(nn.Module):
    """
    Single Probabilistic Neural Network dynamics model:
    f_theta(s_t, a_t) -> N(mu(s_t, a_t), Sigma(s_t, a_t))
    
    Predicts state differences Δs_{t+1} = s_{t+1} - s_t.
    Diagonal covariance matrix: outputs vector of means and vector of log variances.
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [256, 256, 256],
        min_logvar: float = -10.0,
        max_logvar: float = 0.5
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Learned or fixed bounds for logvar stability (Chua et al., PETS 2018)
        self.max_logvar = nn.Parameter(torch.full((output_dim,), max_logvar, dtype=torch.float32))
        self.min_logvar = nn.Parameter(torch.full((output_dim,), min_logvar, dtype=torch.float32))

        # Shared feature extractor layers
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.SiLU())  # Smooth activation
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)

        # Output heads
        self.mean_head = nn.Linear(prev_dim, output_dim)
        self.logvar_head = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        mu = self.mean_head(features)
        raw_logvar = self.logvar_head(features)

        # Smooth soft-clamping of log-variance within [min_logvar, max_logvar]
        # Prevents numerical instability (exploding loss or variance collapse)
        logvar = self.max_logvar - F.softplus(self.max_logvar - raw_logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)

        return mu, logvar

    def loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Gaussian Negative Log-Likelihood (NLL) Loss:
        NLL = 0.5 * sum( (target - mu)^2 / exp(logvar) + logvar )
        Includes small penalty to keep max_logvar > min_logvar.
        """
        mu, logvar = self.forward(x)
        inv_var = torch.exp(-logvar)
        mse_weighted = torch.square(target - mu) * inv_var
        nll = 0.5 * torch.mean(torch.sum(mse_weighted + logvar, dim=-1))

        # Regularizer to maintain reasonable bounds
        bound_penalty = 0.01 * (torch.sum(self.max_logvar) - torch.sum(self.min_logvar))
        return nll + bound_penalty


class PETSEnsemble:
    """
    Probabilistic Ensemble of Dynamics Models (PETS).
    Manages B = 5 independent ProbabilisticMLP models.
    
    Provides:
    - Independent training on bootstrapped samples.
    - Combined ensemble prediction.
    - Uncertainty decomposition into:
      1. Aleatoric Uncertainty: Average observation/process noise predicted by models.
      2. Epistemic Uncertainty: Variance across the ensemble members' mean predictions.
    """
    def __init__(self, config: Config = Config()):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() and config.device == "cuda" else "cpu")
        
        input_dim = config.state_dim + config.action_dim
        output_dim = config.state_dim

        self.models: List[ProbabilisticMLP] = [
            ProbabilisticMLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dims=config.hidden_dims,
                min_logvar=config.min_logvar,
                max_logvar=config.max_logvar
            ).to(self.device)
            for _ in range(config.num_ensemble_models)
        ]

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_dir: str = "checkpoints",
        config: Optional[Config] = None,
        device: Optional[str] = None
    ) -> "PETSEnsemble":
        """
        Loads all 5 trained PETS ensemble member models from checkpoint files.
        """
        import os
        if config is None:
            config = Config()
        if device is not None:
            config.device = device

        ensemble = cls(config=config)
        for i, model in enumerate(ensemble.models):
            ckpt_path = os.path.join(checkpoint_dir, f"pets_model_{i}.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint file '{ckpt_path}' not found.")
            model.load_state_dict(torch.load(ckpt_path, map_location=ensemble.device, weights_only=True))
            model.eval()
        return ensemble

    def predict(
        self,
        s: np.ndarray,
        a: np.ndarray,
        return_numpy: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Batched prediction across all ensemble members.
        
        Args:
            s: State batch (N, state_dim)
            a: Action batch (N, action_dim)
            
        Returns dict containing:
            - 'mean': Ensemble mean prediction Δs (N, state_dim)
            - 'aleatoric_var': Irreducible data noise variance (N, state_dim)
            - 'epistemic_var': Model disagreement variance (N, state_dim)
            - 'total_var': Total predictive variance (N, state_dim)
            - 'total_std': Total predictive standard deviation (N, state_dim)
        """
        for model in self.models:
            model.eval()

        if isinstance(s, np.ndarray):
            x = np.concatenate([s, a], axis=-1).astype(np.float32)
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x_tensor = torch.cat([s, a], dim=-1).to(self.device)

        mus = []
        vars_ = []

        with torch.no_grad():
            for model in self.models:
                mu_i, logvar_i = model(x_tensor)
                var_i = torch.exp(logvar_i)
                mus.append(mu_i)
                vars_.append(var_i)

        # Stack models: shape (B, N, state_dim)
        mus_stack = torch.stack(mus, dim=0)
        vars_stack = torch.stack(vars_, dim=0)

        # 1. Ensemble Mean: (1/B) sum(mu_i)
        ensemble_mean = torch.mean(mus_stack, dim=0)

        # 2. Aleatoric Uncertainty (Expected internal model variance):
        # Var_aleatoric = (1/B) sum(var_i)
        aleatoric_var = torch.mean(vars_stack, dim=0)

        # 3. Epistemic Uncertainty (Variance of the model means):
        # Var_epistemic = (1/B) sum((mu_i - ensemble_mean)^2)
        epistemic_var = torch.var(mus_stack, dim=0, unbiased=False)

        # 4. Total Predictive Variance & Std
        total_var = aleatoric_var + epistemic_var
        total_std = torch.sqrt(total_var)

        result = {
            "mean": ensemble_mean,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
            "total_std": total_std
        }

        if return_numpy:
            return {k: v.cpu().numpy() for k, v in result.items()}
        return result

    def step(
        self,
        s_current: np.ndarray,
        a_current: np.ndarray,
        standardizer=None,
        sample_from_distribution: bool = False
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Single transition step: s_{t+1} = s_t + Δs_{t+1}.
        If standardizer is provided, handles normalization and un-normalization.
        
        Args:
            s_current: (N, state_dim) in original physical units
            a_current: (N, action_dim) in original physical units
            standardizer: TransitionStandardizer instance
            sample_from_distribution: If True, draws trajectory sample (Trajectory Sampling in PETS)
                                       If False, uses ensemble mean
        """
        if standardizer is not None:
            x_norm = standardizer.transform_input(s_current, a_current)
            s_norm = x_norm[:, :self.config.state_dim]
            a_norm = x_norm[:, self.config.state_dim:]
            pred = self.predict(s_norm, a_norm, return_numpy=True)
            
            # Un-normalize predictions back to physical units
            delta_s_mean = standardizer.inverse_transform_target(pred["mean"])
            total_var = standardizer.inverse_transform_target_variance(pred["total_var"])
            aleatoric_var = standardizer.inverse_transform_target_variance(pred["aleatoric_var"])
            epistemic_var = standardizer.inverse_transform_target_variance(pred["epistemic_var"])
        else:
            pred = self.predict(s_current, a_current, return_numpy=True)
            delta_s_mean = pred["mean"]
            total_var = pred["total_var"]
            aleatoric_var = pred["aleatoric_var"]
            epistemic_var = pred["epistemic_var"]

        if sample_from_distribution:
            std = np.sqrt(np.maximum(total_var, 1e-8))
            delta_s = delta_s_mean + np.random.randn(*delta_s_mean.shape) * std
        else:
            delta_s = delta_s_mean

        s_next = s_current + delta_s

        uncertainty_info = {
            "delta_mean": delta_s_mean,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
            "total_std": np.sqrt(np.maximum(total_var, 1e-8))
        }
        return s_next, uncertainty_info
