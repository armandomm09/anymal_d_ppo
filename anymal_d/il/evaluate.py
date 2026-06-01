"""
Evaluate and compare a PPO policy vs. a trained IL (flow matching) policy on
the ANYmal D MuJoCo environment.

Metrics per episode:
  episode_return      — cumulative reward
  fall_rate           — 1 if robot fell (height < fall_threshold), else 0
  distance_travelled  — |x_final - x_initial|
  smoothness          — mean |a_t - a_{t-1}|₁  (lower = smoother)
  energy_proxy        — mean ||a_t||²  (lower = more efficient)

Outputs (all in out_dir):
  eval_results.csv      — per-episode rows
  eval_summary.txt      — formatted mean±std table
  eval_metrics.png      — 2×3 box-plot figure
  training_loss.png     — (optional) train/val loss curves
  videos/               — rendered mp4s for --num-videos episodes per policy

Usage:
    python anymal_d/il/evaluate.py \\
        --ppo-policy PATH \\
        --il-checkpoint PATH \\
        --num-episodes 30 \\
        --num-videos 3 \\
        --out-dir PATH
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import logging

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flow_policy import ILPolicy
from RL_PPO_ANYMAL_D_SWEEP_OR_TRAIN_RENDERING import Env, SAVE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

METRIC_NAMES = [
    "episode_return",
    "fall_rate",
    "distance_travelled",
    "smoothness",
    "energy_proxy",
]


# ---------------------------------------------------------------------------
# Policy loaders
# ---------------------------------------------------------------------------

def _compute_action_ppo(policy, obs):
    try:
        action, logp, value = policy.compute_action(obs)
    except TypeError:
        action, logp, value = policy.compute_action(obs, 0.5)
    return action


def load_ppo_policy(ppo_path):
    logger.info("[eval] Loading PPO policy from %s", ppo_path)
    policy = torch.load(ppo_path, map_location="cpu", weights_only=False)
    policy.eval()
    return policy


def load_il_policy(ckpt_path):
    logger.info("[eval] Loading IL policy from %s", ckpt_path)
    return ILPolicy.load(ckpt_path)


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode(env, compute_action_fn, fall_threshold, render=False):
    """Roll out one episode, returning a metrics dict."""
    obs = env.reset()
    x_initial = float(env.data.qpos[0])

    done = False
    total_reward = 0.0
    fell = False
    actions = []

    while not done:
        action = compute_action_fn(obs)
        actions.append(action.copy())
        obs, reward, done = env.step(action, render=render)
        total_reward += reward

        height = float(env.data.qpos[2])
        if height < fall_threshold:
            fell = True

    x_final = float(env.data.qpos[0])
    distance = abs(x_final - x_initial)

    actions = np.array(actions, dtype=np.float32)
    if len(actions) > 1:
        diffs = np.abs(actions[1:] - actions[:-1])
        smoothness = float(diffs.mean())
    else:
        smoothness = 0.0

    energy_proxy = float((actions ** 2).sum(axis=-1).mean()) if len(actions) > 0 else 0.0

    return {
        "episode_return": total_reward,
        "fall_rate": 1.0 if fell else 0.0,
        "distance_travelled": distance,
        "smoothness": smoothness,
        "energy_proxy": energy_proxy,
    }


# ---------------------------------------------------------------------------
# Video rendering
# ---------------------------------------------------------------------------

def render_video(env, compute_action_fn, episode_idx, out_dir, policy_name):
    import mediapy as media

    video_dir = os.path.join(out_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)

    obs = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = compute_action_fn(obs)
        obs, reward, done = env.step(action, render=True)
        total_reward += reward

    safe_name = policy_name.replace(" ", "_").replace("/", "_")
    video_path = os.path.join(
        video_dir, f"{safe_name}_ep{episode_idx:03d}_reward{total_reward:.1f}.mp4"
    )
    media.write_video(video_path, env.frames, fps=env.FRAMERATE)
    logger.info("[video] Wrote %s", video_path)
    return video_path


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate_policy(
    env,
    compute_action_fn,
    policy_name,
    num_episodes,
    num_videos,
    out_dir,
    fall_threshold,
):
    results = []
    for ep in range(num_episodes):
        render = ep < num_videos
        if render:
            metrics = run_episode(env, compute_action_fn, fall_threshold, render=False)
            render_video(env, compute_action_fn, ep, out_dir, policy_name)
        else:
            metrics = run_episode(env, compute_action_fn, fall_threshold, render=False)

        metrics["policy"] = policy_name
        metrics["episode"] = ep
        results.append(metrics)

        logger.info(
            "[eval] %s | ep=%d | return=%.2f | fell=%d | dist=%.2f | smooth=%.4f | energy=%.4f",
            policy_name,
            ep,
            metrics["episode_return"],
            int(metrics["fall_rate"]),
            metrics["distance_travelled"],
            metrics["smoothness"],
            metrics["energy_proxy"],
        )

    return results


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_csv(all_results, out_dir):
    csv_path = os.path.join(out_dir, "eval_results.csv")
    fieldnames = ["policy", "episode"] + METRIC_NAMES
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_results:
            writer.writerow({k: row[k] for k in fieldnames})
    logger.info("[eval] Saved CSV -> %s", csv_path)
    return csv_path


def write_summary(all_results, policy_names, out_dir):
    summary_path = os.path.join(out_dir, "eval_summary.txt")

    col_width = 22
    metric_width = 28

    lines = []
    header = f"{'Policy':<{col_width}}" + "".join(
        f"{m:>{metric_width}}" for m in METRIC_NAMES
    )
    lines.append(header)
    lines.append("-" * len(header))

    for pname in policy_names:
        rows = [r for r in all_results if r["policy"] == pname]
        row_line = f"{pname:<{col_width}}"
        for m in METRIC_NAMES:
            vals = np.array([r[m] for r in rows], dtype=np.float32)
            cell = f"{vals.mean():.4f}±{vals.std():.4f}"
            row_line += f"{cell:>{metric_width}}"
        lines.append(row_line)

    text = "\n".join(lines) + "\n"
    with open(summary_path, "w") as f:
        f.write(text)
    logger.info("[eval] Saved summary -> %s", summary_path)
    logger.info("\n%s", text)
    return summary_path


def write_metrics_plot(all_results, policy_names, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    colors = ["#4878d0", "#ee854a"]

    for ax_idx, metric in enumerate(METRIC_NAMES):
        ax = axes[ax_idx]
        data_per_policy = [
            [r[metric] for r in all_results if r["policy"] == pname]
            for pname in policy_names
        ]
        bp = ax.boxplot(
            data_per_policy,
            patch_artist=True,
            labels=policy_names,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(metric.replace("_", " ").title(), fontsize=11)
        ax.set_ylabel(metric)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Last subplot: episode returns side-by-side for both policies
    ax = axes[5]
    for i, pname in enumerate(policy_names):
        returns = [r["episode_return"] for r in all_results if r["policy"] == pname]
        episodes = list(range(len(returns)))
        ax.plot(episodes, returns, label=pname, color=colors[i], linewidth=1.5)
    ax.set_title("Episode Return — Both Policies", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("episode_return")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.5)

    fig.suptitle("ANYmal D Policy Evaluation", fontsize=13, fontweight="bold")
    fig.tight_layout()

    plot_path = os.path.join(out_dir, "eval_metrics.png")
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    logger.info("[eval] Saved metrics plot -> %s", plot_path)
    return plot_path


def write_loss_plot(losses_npz_path, out_dir):
    data = np.load(losses_npz_path)
    train_losses = data["train"]
    val_losses = data["val"]

    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss", linewidth=1.5)
    ax.plot(epochs, val_losses, label="Val Loss", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Flow Matching Training Loss")
    ax.legend()
    ax.grid(linestyle="--", alpha=0.5)
    fig.tight_layout()

    plot_path = os.path.join(out_dir, "training_loss.png")
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    logger.info("[eval] Saved training loss plot -> %s", plot_path)
    return plot_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    default_out = os.path.join(SAVE_DIR, "eval")

    parser = argparse.ArgumentParser(
        description="Evaluate PPO vs IL (flow matching) policies on ANYmal D."
    )
    parser.add_argument(
        "--ppo-policy",
        type=str,
        required=True,
        help="Path to PPO *_policy.pt checkpoint.",
    )
    parser.add_argument(
        "--il-checkpoint",
        type=str,
        required=True,
        help="Path to IL best_il_policy.pt checkpoint.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=30,
        help="Number of evaluation episodes per policy.",
    )
    parser.add_argument(
        "--num-videos",
        type=int,
        default=3,
        help="Number of episodes to render as video per policy.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=default_out,
        help="Directory to save evaluation outputs.",
    )
    parser.add_argument(
        "--losses-npz",
        type=str,
        default=None,
        help="(Optional) Path to losses.npz from train_il.py for training curve plot.",
    )
    parser.add_argument(
        "--fall-threshold",
        type=float,
        default=0.35,
        help="Height below which the robot is considered fallen.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    env = Env(fall_threshold=args.fall_threshold)

    ppo_policy = load_ppo_policy(args.ppo_policy)
    il_policy = load_il_policy(args.il_checkpoint)

    policy_configs = [
        ("PPO", lambda obs: _compute_action_ppo(ppo_policy, obs)),
        ("IL-FlowMatching", lambda obs: il_policy.compute_action(obs)[0]),
    ]

    all_results = []
    for policy_name, compute_fn in policy_configs:
        logger.info(
            "[eval] Evaluating %s for %d episodes (%d videos)...",
            policy_name,
            args.num_episodes,
            args.num_videos,
        )
        results = evaluate_policy(
            env,
            compute_fn,
            policy_name,
            args.num_episodes,
            args.num_videos,
            args.out_dir,
            args.fall_threshold,
        )
        all_results.extend(results)

    policy_names = [name for name, _ in policy_configs]

    write_csv(all_results, args.out_dir)
    write_summary(all_results, policy_names, args.out_dir)
    write_metrics_plot(all_results, policy_names, args.out_dir)

    if args.losses_npz is not None:
        write_loss_plot(args.losses_npz, args.out_dir)

    logger.info("[eval] All outputs written to %s", args.out_dir)


if __name__ == "__main__":
    main()
