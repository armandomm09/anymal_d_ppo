"""
Conditional Flow Matching policy for ANYmal D imitation learning.

Theory
------
Learn a velocity field  v_θ(obs, x_t, t)  where:
  x_0  ~ N(0, I)          (noise)
  x_1  = normalized action chunk  (target)
  x_t  = (1-t)*x_0 + t*x_1        (linear interpolation / conditional path)
  loss = ||v_θ(obs, x_t, t) - (x_1 - x_0)||²

Inference: Euler ODE from t=0 to t=1 with n_steps steps.

Classes
-------
FlowMatchingPolicy  — the neural velocity field.
ILPolicy            — thin wrapper exposing compute_action(obs_np) matching
                      the PPO agent interface.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Sinusoidal time embedding
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """Map a scalar t ∈ [0,1] to R^{dim} via sinusoidal features."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "time_embed_dim must be even"
        self.dim = dim
        half = dim // 2
        # log-spaced frequencies
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / (half - 1))
        )
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) or scalar
        t = t.view(-1, 1)                             # (B, 1)
        args = t * self.freqs.unsqueeze(0)            # (B, half)
        return torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)


# ---------------------------------------------------------------------------
# Flow Matching Policy
# ---------------------------------------------------------------------------

class FlowMatchingPolicy(nn.Module):
    """Velocity field v_θ(obs, x_t, t) for conditional flow matching.

    Parameters
    ----------
    obs_dim : int
        Dimensionality of the (normalized) observation.
    act_dim : int
        Dimensionality of a single action step (12 for ANYmal D).
    horizon : int
        Number of consecutive actions in one chunk.
    hidden_dim : int
        Width of every hidden layer.
    time_embed_dim : int
        Dimensionality of the sinusoidal time embedding (must be even).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        horizon: int,
        hidden_dim: int = 256,
        time_embed_dim: int = 64,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim

        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)

        in_dim = obs_dim + horizon * act_dim + time_embed_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, horizon * act_dim),
        )

    def forward(
        self,
        obs: torch.Tensor,        # (B, obs_dim)
        noisy_action: torch.Tensor,  # (B, horizon, act_dim)
        t: torch.Tensor,          # (B,)
    ) -> torch.Tensor:
        B = obs.shape[0]
        t_emb = self.time_embed(t)                              # (B, time_embed_dim)
        x_flat = noisy_action.reshape(B, self.horizon * self.act_dim)
        inp = torch.cat([obs, x_flat, t_emb], dim=-1)          # (B, in_dim)
        vel_flat = self.net(inp)                                # (B, horizon*act_dim)
        return vel_flat.reshape(B, self.horizon, self.act_dim)  # (B, horizon, act_dim)

    @torch.no_grad()
    def sample(
        self,
        obs: torch.Tensor,   # (B, obs_dim)  or  (obs_dim,)
        n_steps: int = 10,
    ) -> torch.Tensor:
        """Euler ODE integration from t=0 to t=1.

        Returns
        -------
        action_chunk : torch.Tensor
            Shape ``(B, horizon, act_dim)`` or ``(horizon, act_dim)`` if input
            was unbatched.
        """
        unbatched = obs.dim() == 1
        if unbatched:
            obs = obs.unsqueeze(0)

        B = obs.shape[0]
        device = obs.device
        dt = 1.0 / n_steps

        x = torch.randn(B, self.horizon, self.act_dim, device=device)

        for i in range(n_steps):
            t_val = i * dt
            t = torch.full((B,), t_val, dtype=torch.float32, device=device)
            vel = self.forward(obs, x, t)
            x = x + dt * vel

        if unbatched:
            return x.squeeze(0)
        return x


# ---------------------------------------------------------------------------
# IL Policy wrapper
# ---------------------------------------------------------------------------

class ILPolicy:
    """Thin wrapper around FlowMatchingPolicy that mirrors the PPO Agent API.

    Exposes ``compute_action(obs_np) -> (action_np, 0.0, 0.0)`` so that the
    same evaluation loop used for PPO can drive the IL policy unchanged.
    """

    def __init__(
        self,
        model: FlowMatchingPolicy,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        act_mean: np.ndarray,
        act_std: np.ndarray,
        n_flow_steps: int = 10,
        device: torch.device = None,
    ):
        self.model = model
        self.model.eval()
        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = obs_std.astype(np.float32)
        self.act_mean = act_mean.astype(np.float32)
        self.act_std = act_std.astype(np.float32)
        self.n_flow_steps = n_flow_steps
        self.device = device or torch.device("cpu")
        self.model.to(self.device)

    def compute_action(self, obs_np: np.ndarray):
        """Normalize obs, sample action chunk, return first action denormalized.

        Returns
        -------
        action_np : np.ndarray  shape (act_dim,)
        logp      : float  always 0.0
        value     : float  always 0.0
        """
        obs_norm = (obs_np.astype(np.float32) - self.obs_mean) / self.obs_std
        obs_t = torch.from_numpy(obs_norm).to(self.device)

        chunk = self.model.sample(obs_t, n_steps=self.n_flow_steps)
        # chunk: (horizon, act_dim)
        first_action_norm = chunk[0].cpu().numpy()
        action = first_action_norm * self.act_std + self.act_mean
        return action.astype(np.float32), 0.0, 0.0

    @classmethod
    def load(cls, ckpt_path: str, device=None):
        """Load an ILPolicy from a checkpoint saved by train_il.py.

        Parameters
        ----------
        ckpt_path : str
            Path to the ``.pt`` checkpoint file.
        device : torch.device or str, optional
            Target device.  Defaults to CUDA if available, else CPU.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        hp = ckpt["hparams"]

        model = FlowMatchingPolicy(
            obs_dim=hp["obs_dim"],
            act_dim=hp["act_dim"],
            horizon=hp["horizon"],
            hidden_dim=hp["hidden_dim"],
            time_embed_dim=hp["time_embed_dim"],
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        return cls(
            model=model,
            obs_mean=ckpt["obs_mean"],
            obs_std=ckpt["obs_std"],
            act_mean=ckpt["act_mean"],
            act_std=ckpt["act_std"],
            n_flow_steps=hp.get("n_flow_steps", 10),
            device=device,
        )
