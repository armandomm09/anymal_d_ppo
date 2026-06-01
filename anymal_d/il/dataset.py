"""
PyTorch Dataset for imitation learning trajectories.

Each sample is a sliding window of shape (horizon, act_dim) paired with the
observation at the start of the window.  Windows are not allowed to cross
episode boundaries.

Usage:
    ds = TrajectoryDataset("demos.npz", horizon=8)
    (obs_mean, obs_std), (act_mean, act_std) = ds.get_stats()
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    """Sliding-window trajectory dataset for flow-matching imitation learning.

    Parameters
    ----------
    npz_path : str
        Path to the .npz file produced by collect_demos.py.
    horizon : int
        Number of consecutive actions in each target chunk.
    obs_stats : tuple or None
        ``(obs_mean, obs_std)`` arrays.  If *None* they are computed from data.
    act_stats : tuple or None
        ``(act_mean, act_std)`` arrays.  If *None* they are computed from data.
    """

    def __init__(self, npz_path, horizon=8, obs_stats=None, act_stats=None):
        data = np.load(npz_path)
        observations = data["observations"].astype(np.float32)   # (N, 35)
        actions = data["actions"].astype(np.float32)             # (N, 12)
        episode_ends = data["episode_ends"].astype(np.int32)     # (E,)

        # --- Normalization statistics ----------------------------------------
        if obs_stats is None:
            obs_mean = observations.mean(axis=0)
            obs_std = observations.std(axis=0) + 1e-8
        else:
            obs_mean, obs_std = obs_stats

        if act_stats is None:
            act_mean = actions.mean(axis=0)
            act_std = actions.std(axis=0) + 1e-8
        else:
            act_mean, act_std = act_stats

        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = obs_std.astype(np.float32)
        self.act_mean = act_mean.astype(np.float32)
        self.act_std = act_std.astype(np.float32)

        # Normalize
        norm_obs = (observations - self.obs_mean) / self.obs_std
        norm_act = (actions - self.act_mean) / self.act_std

        # --- Build valid window indices (must not cross episode boundary) ------
        # episode_ends contains exclusive end indices for each episode.
        # Episode i spans [start_i, end_i).  A valid window starting at step s
        # requires s + horizon <= end_i for the episode containing s.
        self.indices = []   # list of (obs_idx, act_start_idx)

        ep_start = 0
        for ep_end in episode_ends:
            # Steps available in this episode: [ep_start, ep_end)
            ep_len = ep_end - ep_start
            if ep_len >= horizon:
                for s in range(ep_start, ep_end - horizon + 1):
                    self.indices.append(s)
            ep_start = ep_end

        self.norm_obs = norm_obs
        self.norm_act = norm_act
        self.horizon = horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        s = self.indices[idx]
        obs = torch.from_numpy(self.norm_obs[s])
        action_chunk = torch.from_numpy(self.norm_act[s : s + self.horizon])
        return {"obs": obs, "action": action_chunk}

    def get_stats(self):
        """Return ``((obs_mean, obs_std), (act_mean, act_std))`` as numpy arrays."""
        return (self.obs_mean, self.obs_std), (self.act_mean, self.act_std)
