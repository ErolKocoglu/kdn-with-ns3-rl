#!/usr/bin/env python3
"""
train.py

Trains the KDN knowledge plane (decentralized multi-agent tabular
Q-learning) against the real ns-3 ICCN data plane, then evaluates the
learned policy against three fixed baselines over the SAME sequence of
traffic realizations:

  - "all-cellular": every CF-AP always in cellular mode (never idle,
    never boosted) -- a static, non-adaptive deployment.
  - "all-cell-free": every CF-AP always in cell-free mode -- the paper's
    own "maximum service" baseline (see Fig. 5 in the paper).
  - "random": uniformly random mode per AP per interval -- a sanity
    floor the learned policy should clearly beat.
  - "learned": the trained Q-learning policy (greedy, epsilon=0).

Outputs (written to the working directory):
  - training_log.csv       reward/qos/energy per training step
  - qtables.npz            the trained Q-tables
  - policy_comparison.csv  per-policy evaluation summary
  - training_curve.png     reward vs. training step (moving average)
  - policy_comparison.png  bar chart: reward / QoS / energy per policy
"""
import csv
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iccn_env import IccnKdnEnv, EnvConfig, IDLE, CELLULAR, CELLFREE
from q_learning import MultiAgentQLearning


def evaluate_policy(env, policy_fn, num_steps, eval_masks):
    """policy_fn(state) -> actions. eval_masks: list of arrays, length
    num_steps+1, pre-drawn so every policy faces the identical traffic
    sequence."""
    state = env.force_active_mask(eval_masks[0])
    rewards, qos, energy = [], [], []
    for t in range(num_steps):
        actions = policy_fn(state)
        next_state, reward, info = env.step(actions)
        rewards.append(reward)
        qos.append(info["qos_ratio"])
        energy.append(info["energy_watts"])
        state = env.force_active_mask(eval_masks[t + 1])
    return {
        "reward_mean": float(np.mean(rewards)),
        "qos_mean": float(np.mean(qos)),
        "energy_mean": float(np.mean(energy)),
    }


def main():
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval", "both"], default="both",
                         help="train: run more training steps and checkpoint. "
                              "eval: reload checkpoint and compare vs baselines. "
                              "both: do a short train+eval in one go (small step counts only).")
    parser.add_argument("--steps", type=int, default=100,
                         help="training steps to run THIS call (chunked -- call again with "
                              "--mode train to keep going)")
    parser.add_argument("--total-planned-steps", type=int, default=220,
                         help="total steps the epsilon decay schedule is planned over, "
                              "across all chunked calls -- keep this the same across calls")
    parser.add_argument("--eval-steps", type=int, default=40)
    parser.add_argument("--resume", action="store_true", default=True,
                         help="load qtables.npz + progress if present (default true)")
    parser.add_argument("--fresh", action="store_true",
                         help="ignore any existing checkpoint and start over")
    args = parser.parse_args()

    num_cf_aps = 8
    num_ues = 24
    max_bucket = 3
    num_states = max_bucket + 1
    eps_start, eps_end = 1.0, 0.05
    progress_path = "train_progress.json"
    qtables_path = "qtables.npz"

    cfg = EnvConfig(num_cf_aps=num_cf_aps, num_ues=num_ues,
                     max_local_demand_bucket=max_bucket, energy_weight=0.5)
    env = IccnKdnEnv(cfg)  # fully deterministic given cfg -- safe to reconstruct every call
    agent = MultiAgentQLearning(num_agents=num_cf_aps, num_states=num_states,
                                 num_actions=3, alpha=0.25, gamma=0.0, seed=1)

    done_steps = 0
    if not args.fresh and args.resume and os.path.exists(progress_path):
        with open(progress_path) as f:
            done_steps = json.load(f)["done_steps"]
        agent.q = list(np.load(qtables_path).values())
        print(f"Resumed from checkpoint: {done_steps}/{args.total_planned_steps} steps done.")
    elif args.fresh:
        for p in (progress_path, qtables_path, "training_log.csv"):
            if os.path.exists(p):
                os.remove(p)

    if args.mode in ("train", "both"):
        print(f"UE min-rate requirements (kbps): "
              f"min={env.ue_min_rate_kbps.min():.0f} max={env.ue_min_rate_kbps.max():.0f} "
              f"mean={env.ue_min_rate_kbps.mean():.0f}")
        this_chunk = min(args.steps, max(0, args.total_planned_steps - done_steps))
        if this_chunk <= 0:
            print(f"Already done {done_steps}/{args.total_planned_steps} planned steps -- "
                  f"nothing more to train (raise --total-planned-steps to add more).")
        else:
            print(f"Training steps {done_steps}..{done_steps + this_chunk} of "
                  f"{args.total_planned_steps} planned...")
            rows = train_chunk(env, agent, this_chunk, done_steps, args.total_planned_steps,
                                eps_start, eps_end, log_path="training_log.csv",
                                append=(done_steps > 0))
            done_steps += this_chunk
            agent.save(qtables_path)
            with open(progress_path, "w") as f:
                json.dump({"done_steps": done_steps}, f)
            print(f"Checkpointed at {done_steps}/{args.total_planned_steps} steps.")

    if args.mode in ("eval", "both"):
        if not os.path.exists(qtables_path):
            print("No trained Q-tables found -- run with --mode train first.")
            return
        agent.q = list(np.load(qtables_path).values())
        run_evaluation(env, agent, num_cf_aps, num_ues, args.eval_steps)

    if os.path.exists("training_log.csv"):
        import csv as _csv
        with open("training_log.csv") as f:
            all_rows = list(_csv.DictReader(f))
        if all_rows:
            plot_training_curve(all_rows, "training_curve.png")
            print("Wrote training_curve.png")


def train_chunk(env, agent, n_steps, start_step, total_planned, eps_start, eps_end,
                 log_path, append):
    state = env.reset()
    rows = []
    t0 = time.time()
    for i in range(n_steps):
        step = start_step + i
        frac = min(1.0, step / max(1, total_planned - 1))
        epsilon = eps_start + (eps_end - eps_start) * frac
        actions = agent.select_actions(state, epsilon)
        next_state, reward, info = env.step(actions)
        agent.update(state, actions, reward, next_state)
        state = next_state

        rows.append({
            "step": step, "epsilon": epsilon, "reward": reward,
            "qos_ratio": info["qos_ratio"], "energy_watts": info["energy_watts"],
            "num_active_ues": info["num_active_ues"], "num_associated": info["num_associated"],
            "modes": " ".join(str(m) for m in info["modes"]),
        })
        if (i + 1) % 20 == 0 or i == 0:
            elapsed = time.time() - t0
            print(f"[train] step {step+1}/{total_planned}  eps={epsilon:.2f}  "
                  f"reward={reward:+.3f}  qos={info['qos_ratio']:.2f}  "
                  f"energy={info['energy_watts']:.0f}W  ({elapsed:.0f}s elapsed)")

    mode = "a" if append else "w"
    write_header = not append
    with open(log_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    return rows


def run_evaluation(env, agent, num_cf_aps, num_ues, num_eval_steps):
    eval_rng = np.random.RandomState(999)
    eval_masks = [(eval_rng.rand(num_ues) < env.cfg.ue_active_prob).astype(int)
                  for _ in range(num_eval_steps + 1)]

    policies = {
        "all-cellular": lambda s: [CELLULAR] * num_cf_aps,
        "all-cell-free": lambda s: [CELLFREE] * num_cf_aps,
        "random": lambda s: list(np.random.randint(0, 3, size=num_cf_aps)),
        "learned (Q-learning)": lambda s: agent.greedy_actions(s),
    }

    print("\nEvaluating policies on an identical held-out traffic sequence...")
    results = {}
    for name, fn in policies.items():
        res = evaluate_policy(env, fn, num_eval_steps, eval_masks)
        results[name] = res
        print(f"  {name:22s}  reward={res['reward_mean']:+.3f}  "
              f"qos={res['qos_mean']:.2f}  energy={res['energy_mean']:.0f}W")

    with open("policy_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "reward_mean", "qos_mean", "energy_mean_watts"])
        for name, res in results.items():
            writer.writerow([name, res["reward_mean"], res["qos_mean"], res["energy_mean"]])

    plot_policy_comparison(results, "policy_comparison.png")
    print("Wrote policy_comparison.csv, policy_comparison.png")


def plot_training_curve(rows, out_path, window=15):
    rewards = np.array([float(r["reward"]) for r in rows])
    qos = np.array([float(r["qos_ratio"]) for r in rows])
    energy = np.array([float(r["energy_watts"]) for r in rows])

    def smooth(x, w):
        if len(x) < w:
            return x
        kernel = np.ones(w) / w
        return np.convolve(x, kernel, mode="valid")

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    steps = np.arange(len(rewards))

    axes[0].plot(steps, rewards, color="#999999", alpha=0.35, linewidth=0.8)
    sm = smooth(rewards, window)
    axes[0].plot(steps[: len(sm)] + window // 2, sm, color="#1f77b4", linewidth=2)
    axes[0].set_ylabel("reward")
    axes[0].set_title("KDN training: reward, QoS satisfaction, and energy per control interval")

    axes[1].plot(steps, qos, color="#999999", alpha=0.35, linewidth=0.8)
    sm = smooth(qos, window)
    axes[1].plot(steps[: len(sm)] + window // 2, sm, color="#2ca02c", linewidth=2)
    axes[1].set_ylabel("QoS satisfaction\n(active UEs meeting min rate)")
    axes[1].set_ylim(-0.05, 1.05)

    axes[2].plot(steps, energy, color="#999999", alpha=0.35, linewidth=0.8)
    sm = smooth(energy, window)
    axes[2].plot(steps[: len(sm)] + window // 2, sm, color="#d62728", linewidth=2)
    axes[2].set_ylabel("network power (W)")
    axes[2].set_xlabel("training control interval")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def plot_policy_comparison(results, out_path):
    names = list(results.keys())
    reward = [results[n]["reward_mean"] for n in names]
    qos = [results[n]["qos_mean"] for n in names]
    energy = [results[n]["energy_mean"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    for ax, values, title, ylabel in zip(
        axes,
        [reward, qos, energy],
        ["Mean reward\n(QoS - energy penalty)", "Mean QoS satisfaction\n(active UEs meeting min rate)",
         "Mean network power draw"],
        ["reward", "fraction satisfied", "watts"],
    ):
        bars = ax.bar(names, values, color=colors[: len(names)])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        for b, v in zip(bars, values):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
        ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Learned KDN policy vs. fixed baselines (identical held-out traffic sequence)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


if __name__ == "__main__":
    main()
