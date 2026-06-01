"""
Collect expert demonstrations by rolling out the best PPO checkpoint (rendering
version). Saves a .npz containing observations, raw pre-tanh actions, per-episode
end indices, and robot x positions.

Usage:
    python anymal_d/il/collect_demos.py --policy PATH --num-episodes 200 --out PATH
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging

import numpy as np
import torch

from RL_PPO_ANYMAL_D_SWEEP_OR_TRAIN_RENDERING import (
    Env,
    N_OBS,
    N_ACT,
    SAVE_DIR,
    pick_latest_checkpoint,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _compute_action(policy, obs: np.ndarray):
    """Try compute_action(obs); fall back to compute_action(obs, 0.5) for older agents."""
    try:
        action, logp, value = policy.compute_action(obs)
    except TypeError:
        action, logp, value = policy.compute_action(obs, 0.5)
    return action, logp, value


def collect(policy_path: str, num_episodes: int, out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    logger.info("[collect] Loading policy from %s", policy_path)
    policy = torch.load(policy_path, map_location="cpu", weights_only=False)
    policy.eval()

    env = Env(fall_threshold=0.35)

    all_obs = []
    all_actions = []
    all_x_positions = []
    episode_ends = []

    step_counter = 0

    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        ep_steps = 0

        while not done:
            action, _, _ = _compute_action(policy, obs)
            x_pos = float(env.data.qpos[0])

            all_obs.append(obs.astype(np.float32))
            all_actions.append(action.astype(np.float32))
            all_x_positions.append(x_pos)

            obs, reward, done = env.step(action)
            ep_steps += 1
            step_counter += 1

        episode_ends.append(step_counter)
        logger.info(
            "[collect] Episode %d/%d finished | steps=%d | total_steps=%d",
            ep + 1,
            num_episodes,
            ep_steps,
            step_counter,
        )

    observations = np.stack(all_obs, axis=0)
    actions = np.stack(all_actions, axis=0)
    x_positions = np.array(all_x_positions, dtype=np.float32)
    episode_ends_arr = np.array(episode_ends, dtype=np.int32)

    np.savez(
        out_path,
        observations=observations,
        actions=actions,
        episode_ends=episode_ends_arr,
        x_positions=x_positions,
    )

    logger.info(
        "[collect] Saved %d steps across %d episodes to %s",
        step_counter,
        num_episodes,
        out_path,
    )
    logger.info(
        "[collect] observations shape=%s  actions shape=%s",
        observations.shape,
        actions.shape,
    )


def main():
    demo_dir = os.path.join(SAVE_DIR, "demos")
    default_out = os.path.join(demo_dir, "demos.npz")

    parser = argparse.ArgumentParser(
        description="Collect expert demonstrations from a PPO policy checkpoint."
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Path to *_policy.pt. Defaults to highest-reward checkpoint in SAVE_DIR.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=200,
        help="Number of episodes to collect.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=default_out,
        help="Output .npz path.",
    )
    args = parser.parse_args()

    policy_path = args.policy if args.policy is not None else pick_latest_checkpoint()
    logger.info("[collect] Using policy: %s", policy_path)
    logger.info("[collect] Collecting %d episodes -> %s", args.num_episodes, args.out)

    collect(policy_path, args.num_episodes, args.out)


if __name__ == "__main__":
    main()
