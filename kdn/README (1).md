# KDN (Knowledge-Defined Networking) for the ICCN Topology

This extends the ICCN ns-3 simulation (`../iccn-topology.cc`) with a
Knowledge-Defined Networking control loop: a **knowledge plane** (a
decentralized multi-agent tabular Q-learning RL agent) that watches the
network's real, simulated state and decides, every control interval,
what each CF-AP should do — maps directly onto the paper's own
**Level 3: AP Mode Control** problem (its Eq. 1-2).

## Architecture

```
 ┌─────────────────────────────────────────────────────────────┐
 │  KNOWLEDGE PLANE  (kdn/q_learning.py)                        │
 │  8 independent Q-tables (one per CF-AP), shared team reward  │
 └───────────────▲─────────────────────────────┬────────────────┘
                 │ state                        │ action = per-AP mode
                 │ (local demand bucket)         │ (idle / cellular / cell-free)
 ┌───────────────┴─────────────────────────────▼────────────────┐
 │  MONITORING / CONTROL BRIDGE  (kdn/iccn_env.py)               │
 │  - draws which UEs are transmitting this interval             │
 │  - invokes ns-3 with the chosen modes                         │
 │  - reads back real per-UE throughput/association/energy       │
 │  - computes reward = QoS_ratio - energy_weight * energy_norm  │
 └───────────────▲─────────────────────────────┬────────────────┘
                 │ CLI args                     │ JSON result
 ┌───────────────┴─────────────────────────────▼────────────────┐
 │  DATA PLANE  (../iccn-kdn.cc, compiled ns-3 binary)           │
 │  Same MBS/CF-AP/UE/fronthaul/backhaul topology as             │
 │  iccn-topology.cc, plus: per-CF-AP mode -> tx power,           │
 │  per-UE active/inactive traffic, illustrative energy model,    │
 │  machine-readable JSON output                                 │
 └────────────────────────────────────────────────────────────────┘
```

This is a real KDN loop, not a mocked one: every training/evaluation
step actually re-runs the ns-3 simulation and the reward is computed
from ns-3's own FlowMonitor measurements, not from an analytic model.

### Design choices (from your answers)

- **RL algorithm**: tabular Q-learning, no new dependencies (numpy only).
- **What's controlled**: both mode AND association, but *jointly* in the
  sense that's tractable for a tabular method — the agent picks each
  CF-AP's mode (idle/cellular/cell-free); association is the real,
  unforced 802.11-scanning consequence of those mode choices (an idle
  AP simply isn't a candidate). This avoids a combinatorial
  action space (a literal per-UE assignment action would be
  9^24 × 3^8 — intractable for a table) while still letting the agent's
  decisions reshape who associates with what.
- **Reward**: balanced — QoS-satisfaction ratio (active UEs meeting a
  fixed per-UE minimum-rate requirement) minus an energy penalty,
  mirroring the paper's own energy-efficiency objective `E(D)` in Eq. 1.

### Why "contextual bandit" framing (gamma=0)

The next control interval's traffic realization (which UEs are active)
is drawn independently of this interval's mode choices — nothing in the
environment currently makes an AP's past mode affect future demand.
That means this is really a **contextual bandit** wearing a Q-learning
costume, which is why `gamma=0` by default in `q_learning.py`. If you
extend the environment so choices have lasting effects (e.g., thermal
throttling, a queue that carries over between intervals), raise `gamma`
above 0 to make the temporal credit assignment matter.

## Files

| File | What it is |
|---|---|
| `../iccn-kdn.cc` | ns-3 data plane: same topology as `iccn-topology.cc`, plus per-AP mode control, per-UE active/inactive control, illustrative energy model, JSON output |
| `iccn-kdn` | Compiled binary |
| `iccn_env.py` | RL environment wrapper (the monitoring/control bridge) |
| `q_learning.py` | Decentralized multi-agent tabular Q-learning |
| `train.py` | Training + evaluation driver (chunked/resumable — see below) |
| `training_log.csv` / `training_curve.png` | Reward/QoS/energy per training step |
| `qtables.npz` / `train_progress.json` | Checkpoint: trained Q-tables + how many steps done |
| `policy_comparison.csv` / `policy_comparison.png` | Learned policy vs. fixed baselines |

## Results from the included run (220 training steps, evaluated over 20 held-out steps)

| Policy | Mean reward | QoS satisfaction | Mean power |
|---|---|---|---|
| all-cellular (static) | +0.516 | 0.84 | 120 W |
| all-cell-free (paper's "max service" baseline) | +0.182 | 0.68 | 184 W |
| random | +0.463 | 0.79 | 121 W |
| **learned (Q-learning)** | **+0.558** | **0.84** | **103 W** |

The learned policy matches "all-cellular"'s QoS satisfaction while using
**~14% less energy**, and clearly beats "all-cell-free" on both axes —
qualitatively the same story as the paper's own Fig. 5 (hybrid mode
combinations beating the all-cell-free baseline on energy efficiency).
Note "all-cell-free" scoring *worse* on QoS here isn't a bug: with every
CF-AP boosted to its highest power on a shared channel, more APs'
signals collide/interfere with each other, an emergent effect of using
a real (simplified) 802.11 PHY rather than the paper's own idealized,
interference-managed cell-free precoding.

Numbers will vary a bit run to run (traffic realizations, exploration
noise) — this is one run, not an average over many seeds.

## Running it

Because each ns-3 invocation takes 1-2 seconds and training needs
hundreds of them, `train.py` is built to run in **resumable chunks**
rather than one long blocking call:

```bash
# First chunk (starts fresh)
python3 train.py --mode train --steps 90 --total-planned-steps 220 --fresh

# Keep going (resumes from qtables.npz / train_progress.json)
python3 train.py --mode train --steps 90 --total-planned-steps 220
python3 train.py --mode train --steps 40 --total-planned-steps 220

# Once done_steps == total-planned-steps, evaluate:
python3 train.py --mode eval --eval-steps 30
```

- `--total-planned-steps` controls the epsilon-decay schedule (keep it
  the same across all chunked calls for one training run).
- `--steps` is how many *more* steps to run in this call.
- `--fresh` wipes any existing checkpoint and starts over.
- `--mode both --steps N --eval-steps M` runs a single short train+eval
  in one call if you don't need chunking (fine for small N/M).

## Extending this

- **Bigger/continuous state**: swap `MultiAgentQLearning`'s tables for
  a small neural net (a single-hidden-layer DQN per agent, or one
  shared network with the AP index as an input feature) if you outgrow
  the 4-bucket discretization — you asked for tabular Q-learning to
  start, but the `IccnKdnEnv` interface (state/action/reward) doesn't
  change if you swap the learner underneath it.
- **True joint UE-AP assignment**: give each UE a controllable
  "preferred AP" action too (by assigning each AP a *unique* SSID and
  setting each UE's target SSID from the action, forcing association
  instead of letting 802.11 scanning decide) — this makes association
  fully action-driven rather than emergent, at the cost of a much
  bigger action space that would need per-UE decomposition to stay
  tractable.
- **Non-exogenous transitions**: if you want `gamma > 0` to matter,
  add some state that carries over between intervals under the
  agent's influence (e.g., thermal/duty-cycle wear, a backlog queue).
- **Real multi-agent credit assignment**: right now every agent gets
  the exact same global reward (simplest possible multi-agent RL).
  A difference-reward or per-agent local reward (e.g., weighted by
  that AP's own served UEs) would sharpen credit assignment if you
  scale up to many more CF-APs.
