"""
policy_state_heatmap.py

Generate "inside the policy" heatmaps by:
1) Rolling out a trained policy to collect observations
2) Projecting observations to 2D with PCA
3) Plotting a binned heatmap over that 2D space where the colour is:
   - value: V(s)
   - action_mean: mean action (choose which action dim)
   - action_std: policy std (choose which action dim)

Usage:
python policy_state_heatmap.py --model_path ./logs/models/ppo_reacher_eps_0.2.zip --env_id Reacher-v4 --metric value --out_dir ./plots
python policy_state_heatmap.py --model_path ./logs/models/ppo_reacher_eps_0.2.zip --env_id Reacher-v4 --metric action_std --action_dim 0 --out_dir ./plots
python policy_state_heatmap.py --model_path ./logs/models/ppo_reacher_eps_0.2.zip --env_id Reacher-v4 --metric action_mean --action_dim 0 --out_dir ./plots
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

import gymnasium as gym
import torch as th
from stable_baselines3 import PPO


def collect_obs(model: PPO, env: gym.Env, n_steps: int = 20000, deterministic: bool = True) -> np.ndarray:
    obs, _ = env.reset()
    obs_list = []
    for _ in range(n_steps):
        obs_list.append(np.array(obs, dtype=np.float32))
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _r, done, trunc, _info = env.step(action)
        if done or trunc:
            obs, _ = env.reset()
    return np.stack(obs_list, axis=0)


def pca_2d(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X projected to 2D, plus mean and components for reference."""
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD-based PCA
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:2]  # (2, D)
    X2 = Xc @ comps.T  # (N, 2)
    return X2, X.mean(axis=0), comps


def get_value(model: PPO, obs_batch: np.ndarray) -> np.ndarray:
    obs_t = th.as_tensor(obs_batch, dtype=th.float32, device=model.device)
    with th.no_grad():
        v = model.policy.predict_values(obs_t).cpu().numpy().squeeze()
    return v


def get_action_stats(model: PPO, obs_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns mean action and std for Gaussian policies.
    SB3 policy.get_distribution(obs) gives distribution; use .mean and .distribution.stddev
    """
    obs_t = th.as_tensor(obs_batch, dtype=th.float32, device=model.device)
    with th.no_grad():
        dist = model.policy.get_distribution(obs_t)
        mean = dist.distribution.mean.cpu().numpy()
        std = dist.distribution.stddev.cpu().numpy()
    return mean, std


def binned_heatmap(xy: np.ndarray, z: np.ndarray, bins: int = 60) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bin points in xy (N,2) and average z in each bin -> heatmap.
    Returns: H (bins,bins) with NaNs where empty, and xedges,yedges.
    """
    x = xy[:, 0]
    y = xy[:, 1]
    xedges = np.linspace(x.min(), x.max(), bins + 1)
    yedges = np.linspace(y.min(), y.max(), bins + 1)

    H = np.full((bins, bins), np.nan, dtype=float)
    counts = np.zeros((bins, bins), dtype=int)

    # bin indices
    xi = np.searchsorted(xedges, x, side="right") - 1
    yi = np.searchsorted(yedges, y, side="right") - 1
    mask = (xi >= 0) & (xi < bins) & (yi >= 0) & (yi < bins)

    xi = xi[mask]
    yi = yi[mask]
    z = z[mask]

    # accumulate sums / counts
    sums = np.zeros((bins, bins), dtype=float)
    for a, b, val in zip(xi, yi, z):
        sums[b, a] += val       # row=y, col=x
        counts[b, a] += 1

    nonzero = counts > 0
    H[nonzero] = sums[nonzero] / counts[nonzero]
    return H, xedges, yedges


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--env_id", default="Reacher-v4")
    p.add_argument("--metric", choices=["value", "action_mean", "action_std"], required=True)
    p.add_argument("--action_dim", type=int, default=0, help="Which action dimension to visualise for action_* metrics")
    p.add_argument("--steps", type=int, default=20000, help="How many env steps to sample states from")
    p.add_argument("--bins", type=int, default=60, help="Heatmap resolution")
    p.add_argument("--deterministic", action="store_true", help="Deterministic rollout for state sampling")
    p.add_argument("--out_dir", default="./plots")
    p.add_argument("--label", default="eps0p2")
    args = p.parse_args()

    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(model_path), device="cpu")
    env = gym.make(args.env_id)

    # 1) sample states
    obs = collect_obs(model, env, n_steps=args.steps, deterministic=args.deterministic)
    env.close()

    # 2) project state space to 2D
    xy, _mean, _comps = pca_2d(obs)

    # 3) choose z to colour by
    if args.metric == "value":
        z = get_value(model, obs)
        title = "Value landscape V(s) in PCA state-space"
        zlab = "V(s)"
    else:
        mean, std = get_action_stats(model, obs)
        if args.action_dim < 0 or args.action_dim >= mean.shape[1]:
            raise ValueError(f"action_dim out of range. This policy has action dims: 0..{mean.shape[1]-1}")
        if args.metric == "action_mean":
            z = mean[:, args.action_dim]
            title = f"Policy mean action (dim {args.action_dim}) in PCA state-space"
            zlab = f"mean(a)[{args.action_dim}]"
        else:
            z = std[:, args.action_dim]
            title = f"Policy action std (dim {args.action_dim}) in PCA state-space"
            zlab = f"std(a)[{args.action_dim}]"

    H, xedges, yedges = binned_heatmap(xy, z, bins=args.bins)

    # 4) plot heatmap
    plt.figure(figsize=(7.5, 6))
    masked = np.ma.masked_invalid(H)
    im = plt.imshow(
        masked,
        origin="lower",
        aspect="auto",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
    )
    plt.colorbar(im, label=zlab)
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.title(f"{title} ({args.label})")
    plt.tight_layout()

    out_path = out_dir / f"state_heatmap_{args.metric}_{args.label}.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

