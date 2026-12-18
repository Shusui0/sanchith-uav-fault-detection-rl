"""Simulated 3D grid world for drone safe-landing RL (Q-learning vs SARSA).

NOTE: This 3D grid environment is a discrete simulation (altitude z, x, y)
used to compare on-policy (SARSA) and off-policy (Q-learning) tabular control
under stochastic wind and 3D obstacles, not a real flight controller.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Actions in 3D grid: (dz, dx, dy)
ACTIONS = [
    (0, -1, 0),   # North (-x)
    (0, 1, 0),    # South (+x)
    (0, 0, -1),   # West (-y)
    (0, 0, 1),    # East (+y)
    (-1, 0, 0),   # Descend (-z)
    (0, 0, 0),    # Hover
]
ACTION_NAMES = ["N", "S", "W", "E", "Down", "Hover"]


class DroneLanding3DGrid:
    """5x6x6 simulated 3D airspace (altitude z=0..4, x=0..5, y=0..5) with 3D obstacles & wind."""

    def __init__(self, wind_prob: float = 0.2) -> None:
        self.alt_levels = 5  # z=4 (top) down to z=0 (ground)
        self.rows = 6        # x
        self.cols = 6        # y
        self.start = (4, 0, 0)
        self.goal = (0, 5, 4)
        self.wind_prob = wind_prob

        # 3D obstacles: (x, y) -> max occupied altitude height (0..height inclusive blocked)
        self.buildings = {
            (1, 2): 3,  # tall tower blocks z=0..3
            (2, 2): 2,
            (2, 4): 3,
            (3, 4): 2,
            (4, 1): 2,
            (4, 2): 1,
        }
        self.obstacles: set[tuple[int, int, int]] = set()
        for (bx, by), top_z in self.buildings.items():
            for bz in range(top_z + 1):
                self.obstacles.add((bz, bx, by))

        self.state = self.start

    def reset(self) -> tuple[int, int, int]:
        self.state = self.start
        return self.state

    def step(self, action: int, rng: np.random.Generator) -> tuple[tuple[int, int, int], float, bool]:
        dz, dx, dy = ACTIONS[action]
        z, x, y = self.state
        nz, nx, ny = z + dz, x + dx, y + dy

        # Simulated eastward (+y) wind gust at altitude z >= 1
        if z >= 1 and rng.random() < self.wind_prob:
            ny += 1

        # Out-of-bounds crash / wall bump
        if not (0 <= nz < self.alt_levels and 0 <= nx < self.rows and 0 <= ny < self.cols):
            return self.state, -15.0, False

        self.state = (nz, nx, ny)
        if self.state in self.obstacles:
            return self.state, -100.0, True
        if self.state == self.goal:
            return self.state, 120.0, True
        # Ground crash if landing away from pad at z=0
        if nz == 0 and self.state != self.goal:
            return self.state, -80.0, True
        return self.state, -1.0, False


def _epsilon_greedy(q: np.ndarray, s: tuple[int, int, int], eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(0, len(ACTIONS)))
    vals = q[s[0], s[1], s[2]]
    best = np.flatnonzero(vals == vals.max())
    return int(rng.choice(best))


def train_tabular(
    algo: str,
    seed: int,
    episodes: int = 2000,
    alpha: float = 0.15,
    gamma: float = 0.96,
    max_steps: int = 100,
) -> tuple[np.ndarray, list[float], list[bool]]:
    """Train Q-learning or SARSA in the simulated 3D landing grid."""
    rng = np.random.default_rng(seed)
    env = DroneLanding3DGrid()
    q = np.zeros((env.alt_levels, env.rows, env.cols, len(ACTIONS)), dtype=np.float64)
    rewards: list[float] = []
    landed: list[bool] = []

    for ep in range(episodes):
        eps = max(0.02, 1.0 - 0.98 * (ep / max(1, int(episodes * 0.8))))
        s = env.reset()
        a = _epsilon_greedy(q, s, eps, rng) if algo != "q_learning" else 0
        ep_reward = 0.0
        reached_goal = False

        for _ in range(max_steps):
            if algo == "q_learning":
                a = _epsilon_greedy(q, s, eps, rng)
            ns, r, done = env.step(a, rng)
            ep_reward += r

            if algo == "q_learning":
                target = r if done else r + gamma * float(np.max(q[ns[0], ns[1], ns[2]]))
                q[s[0], s[1], s[2], a] += alpha * (target - q[s[0], s[1], s[2], a])
                s = ns
            else:
                na = _epsilon_greedy(q, ns, eps, rng) if not done else 0
                target = r if done else r + gamma * float(q[ns[0], ns[1], ns[2], na])
                q[s[0], s[1], s[2], a] += alpha * (target - q[s[0], s[1], s[2], a])
                s, a = ns, na

            if done:
                reached_goal = s == env.goal
                break

        rewards.append(ep_reward)
        landed.append(reached_goal)

    return q, rewards, landed


def _rollout_no_wind(env: DroneLanding3DGrid, q: np.ndarray, max_steps: int = 40) -> tuple[list[tuple[int, int, int]], bool]:
    """Trace greedy 3D trajectory (zero-wind visualization rollout)."""
    s = env.reset()
    path = [s]
    visited = {s}
    for _ in range(max_steps):
        a = int(np.argmax(q[s[0], s[1], s[2]]))
        dz, dx, dy = ACTIONS[a]
        ns = (s[0] + dz, s[1] + dx, s[2] + dy)
        if not (0 <= ns[0] < env.alt_levels and 0 <= ns[1] < env.rows and 0 <= ns[2] < env.cols):
            return path, False
        if ns in env.obstacles:
            path.append(ns)
            return path, False
        if ns == env.goal:
            path.append(ns)
            return path, True
        if ns[0] == 0 or ns in visited:
            path.append(ns)
            return path, False
        path.append(ns)
        visited.add(ns)
        s = ns
    return path, False


def _moving_avg(arr: np.ndarray, window: int = 30) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.array([np.convolve(row, kernel, mode="valid") for row in arr])


def run_rl_experiment(results_dir: Path, seeds: tuple[int, ...] = (42, 101, 202, 303, 404)) -> dict:
    """Compare Q-learning and SARSA over 5 random seeds in 3D grid and save plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    episodes = 2000
    summary: dict[str, dict] = {
        "note": "Simulated 3D (5x6x6) drone landing grid world with stochastic wind and 3D obstacles.",
        "seeds": list(seeds),
        "episodes": episodes,
    }

    curves: dict[str, np.ndarray] = {}
    last_q: dict[str, np.ndarray] = {}

    for algo in ("q_learning", "sarsa"):
        all_rewards, all_landed = [], []
        for s in seeds:
            q, rew, land = train_tabular(algo, seed=s, episodes=episodes)
            all_rewards.append(rew)
            all_landed.append(land)
            last_q[algo] = q
        mat = np.asarray(all_rewards, dtype=np.float64)
        land_mat = np.asarray(all_landed, dtype=np.float64)
        curves[algo] = mat
        summary[algo] = {
            "mean_reward_last_100": round(float(mat[:, -100:].mean()), 3),
            "std_reward_last_100": round(float(mat[:, -100:].mean(axis=1).std()), 3),
            "landing_success_rate_last_100": round(float(land_mat[:, -100:].mean()), 4),
        }

    # Plot 1: Reward per episode
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo, label, color in [("q_learning", "Q-learning", "#1f77b4"), ("sarsa", "SARSA", "#d62728")]:
        sm = _moving_avg(curves[algo], window=30)
        x = np.arange(sm.shape[1]) + 30
        mean, std = sm.mean(axis=0), sm.std(axis=0)
        ax.plot(x, mean, label=label, color=color, linewidth=2)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)
    ax.set_title("Simulated 3D Drone Landing Grid: Q-learning vs SARSA (5 Seeds)")
    ax.set_xlabel("Episode (30-episode moving average)")
    ax.set_ylabel("Reward per Episode")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_reward_per_episode.png", dpi=150)
    plt.close(fig)

    # Plot 2: 3D visualization of obstacles, landing pad, and greedy paths
    env = DroneLanding3DGrid()
    fig = plt.figure(figsize=(11, 5))
    for idx, (algo, title) in enumerate([("q_learning", "Q-learning 3D Path"), ("sarsa", "SARSA 3D Path")], start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        # Draw 3D obstacle columns
        for (bx, by), top_z in env.buildings.items():
            ax.bar3d(bx - 0.35, by - 0.35, 0, 0.7, 0.7, top_z + 0.8, color="gray", alpha=0.55)
        # Draw landing pad & start
        ax.scatter([env.goal[1]], [env.goal[2]], [env.goal[0]], color="green", s=120, marker="*", label="Landing Pad")
        ax.scatter([env.start[1]], [env.start[2]], [env.start[0]], color="blue", s=70, label="Start")
        path, ok = _rollout_no_wind(env, last_q[algo])
        zs = [p[0] for p in path]
        xs = [p[1] for p in path]
        ys = [p[2] for p in path]
        ax.plot(xs, ys, zs, color="#d62728" if algo == "sarsa" else "#1f77b4", marker="o", markersize=4, linewidth=2.5, label=f"Path ({'Landed' if ok else 'Stopped'})")
        ax.set_xlim(-0.5, env.rows - 0.5)
        ax.set_ylim(-0.5, env.cols - 0.5)
        ax.set_zlim(0, env.alt_levels - 0.5)
        ax.set_xlabel("X")
        ax.set_ylabel("Y (Wind -> +Y)")
        ax.set_zlabel("Altitude Z")
        ax.set_title(f"{title} (Simulation)")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_landing_3d_paths.png", dpi=150)
    plt.close(fig)

    # Remove old 2D plot if present so results stays clean
    old_2d = results_dir / "rl_landing_policies.png"
    if old_2d.exists():
        old_2d.unlink()

    (results_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rl_experiment(Path(__file__).resolve().parent.parent / "results"), indent=2))
