"""
Train a Conditional Flow Matching imitation learning policy on ANYmal D
expert demonstrations collected by collect_demos.py.

Usage:
    python anymal_d/il/train_il.py --demos PATH/demos.npz --out-dir PATH
    python anymal_d/il/train_il.py --demos PATH/demos.npz --config default.yaml --epochs 500
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

import yaml

from dataset import TrajectoryDataset
from flow_policy import FlowMatchingPolicy

from RL_PPO_ANYMAL_D_SWEEP_OR_TRAIN_RENDERING import SAVE_DIR, N_OBS, N_ACT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_HPARAMS = {
    "horizon": 8,
    "hidden_dim": 256,
    "time_embed_dim": 64,
    "epochs": 300,
    "batch_size": 256,
    "lr": 3e-4,
    "weight_decay": 1e-5,
    "val_split": 0.1,
    "log_interval": 10,
    "checkpoint_interval": 50,
    "n_flow_steps": 10,
    "obs_dim": N_OBS,
    "act_dim": N_ACT,
}


def load_hparams(config_path=None, cli_overrides=None):
    hp = DEFAULT_HPARAMS.copy()
    if config_path is not None:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        if cfg:
            hp.update(cfg)
        logger.info("[config] Loaded config from %s", config_path)
    if cli_overrides:
        hp.update({k: v for k, v in cli_overrides.items() if v is not None})
    hp["obs_dim"] = N_OBS
    hp["act_dim"] = N_ACT
    return hp


def build_dataloaders(demos_path, hp):
    full_dataset = TrajectoryDataset(demos_path, horizon=hp["horizon"])
    (obs_mean, obs_std), (act_mean, act_std) = full_dataset.get_stats()

    n_total = len(full_dataset)
    n_val = max(1, int(n_total * hp["val_split"]))
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=hp["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=hp["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    logger.info(
        "[train] Dataset: %d total samples | %d train | %d val",
        n_total,
        n_train,
        n_val,
    )
    return train_loader, val_loader, obs_mean, obs_std, act_mean, act_std


def flow_matching_loss(model, obs, action_chunk):
    """Compute the conditional flow matching MSE loss for a batch.

    x_0 ~ N(0, I),  x_1 = action_chunk (normalized)
    t   ~ U[0, 1]
    x_t = (1-t)*x_0 + t*x_1
    loss = ||v_θ(obs, x_t, t) - (x_1 - x_0)||²
    """
    B = obs.shape[0]
    x1 = action_chunk.to(device)  # (B, horizon, act_dim)
    x0 = torch.randn_like(x1)

    t = torch.rand(B, device=device)
    t_expand = t.view(B, 1, 1)

    x_t = (1.0 - t_expand) * x0 + t_expand * x1
    target = x1 - x0

    vel = model(obs, x_t, t)
    loss = nn.functional.mse_loss(vel, target)
    return loss


def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            obs = batch["obs"].to(device)
            action_chunk = batch["action"].to(device)
            loss = flow_matching_loss(model, obs, action_chunk)
            total_loss += loss.item()
            n_batches += 1
    model.train()
    return total_loss / max(n_batches, 1)


def save_checkpoint(path, model, optimizer, epoch, hp, obs_mean, obs_std, act_mean, act_std, val_loss):
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "hparams": hp,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "val_loss": val_loss,
    }
    torch.save(ckpt, path)


def train(demos_path, hp, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    train_loader, val_loader, obs_mean, obs_std, act_mean, act_std = build_dataloaders(
        demos_path, hp
    )

    # Save normalization statistics
    norm_stats_path = os.path.join(out_dir, "norm_stats.npz")
    np.savez(
        norm_stats_path,
        obs_mean=obs_mean,
        obs_std=obs_std,
        act_mean=act_mean,
        act_std=act_std,
    )
    logger.info("[train] Saved norm stats to %s", norm_stats_path)

    model = FlowMatchingPolicy(
        obs_dim=hp["obs_dim"],
        act_dim=hp["act_dim"],
        horizon=hp["horizon"],
        hidden_dim=hp["hidden_dim"],
        time_embed_dim=hp["time_embed_dim"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("[train] Model parameters: %d", n_params)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hp["lr"],
        weight_decay=hp["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["epochs"], eta_min=1e-6
    )

    best_val_loss = math.inf
    best_ckpt_path = os.path.join(out_dir, "best_il_policy.pt")

    train_losses = []
    val_losses = []

    logger.info(
        "[train] Starting training: %d epochs | device=%s | lr=%.2e",
        hp["epochs"],
        device,
        hp["lr"],
    )

    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            obs = batch["obs"].to(device)
            action_chunk = batch["action"].to(device)

            loss = flow_matching_loss(model, obs, action_chunk)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg_train_loss = epoch_loss / max(n_batches, 1)
        avg_val_loss = evaluate(model, val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        if epoch % hp["log_interval"] == 0 or epoch == 1:
            logger.info(
                "[train] Epoch %4d/%d | train_loss=%.6f | val_loss=%.6f | lr=%.2e",
                epoch,
                hp["epochs"],
                avg_train_loss,
                avg_val_loss,
                scheduler.get_last_lr()[0],
            )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(
                best_ckpt_path,
                model,
                optimizer,
                epoch,
                hp,
                obs_mean,
                obs_std,
                act_mean,
                act_std,
                best_val_loss,
            )
            logger.info(
                "[checkpoint] New best val_loss=%.6f at epoch %d -> %s",
                best_val_loss,
                epoch,
                best_ckpt_path,
            )

        if epoch % hp["checkpoint_interval"] == 0:
            periodic_path = os.path.join(out_dir, f"il_policy_epoch{epoch:04d}.pt")
            save_checkpoint(
                periodic_path,
                model,
                optimizer,
                epoch,
                hp,
                obs_mean,
                obs_std,
                act_mean,
                act_std,
                avg_val_loss,
            )
            logger.info("[checkpoint] Periodic checkpoint -> %s", periodic_path)

    # Save loss arrays
    losses_path = os.path.join(out_dir, "losses.npz")
    np.savez(
        losses_path,
        train=np.array(train_losses, dtype=np.float32),
        val=np.array(val_losses, dtype=np.float32),
    )
    logger.info("[train] Saved loss curves to %s", losses_path)

    # Save hparams
    hparams_path = os.path.join(out_dir, "hparams.yaml")
    with open(hparams_path, "w") as f:
        yaml.dump(hp, f, default_flow_style=False)
    logger.info("[config] Saved hparams to %s", hparams_path)

    logger.info(
        "[train] Training complete | best val_loss=%.6f | checkpoint=%s",
        best_val_loss,
        best_ckpt_path,
    )


def main():
    default_out = os.path.join(SAVE_DIR, "il")

    parser = argparse.ArgumentParser(
        description="Train a Conditional Flow Matching IL policy for ANYmal D."
    )
    parser.add_argument(
        "--demos",
        type=str,
        required=True,
        help="Path to demos .npz file from collect_demos.py.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.  Defaults from DEFAULT_HPARAMS.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=default_out,
        help="Directory to save checkpoints, stats, and logs.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override action chunk horizon.",
    )
    args = parser.parse_args()

    cli_overrides = {
        "epochs": args.epochs,
        "horizon": args.horizon,
    }
    hp = load_hparams(args.config, cli_overrides)

    logger.info("[config] Effective hparams: %s", hp)
    train(args.demos, hp, args.out_dir)


if __name__ == "__main__":
    main()
