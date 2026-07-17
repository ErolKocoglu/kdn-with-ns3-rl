"""
iccn_env.py

A small Gym-style RL environment wrapping the ns-3 `iccn-kdn` binary.

This is the "knowledge plane <-> data plane" bridge of the KDN
implementation: every `step()` call re-invokes the real ns-3 simulation
for one control interval with a given per-CF-AP mode decision and a
freshly-drawn "which UEs are sending traffic right now" realization
(the paper's own framing for *why* AP-mode control is needed -- traffic
is dynamic), and reads back real per-UE throughput / association /
energy from ns-3's own measurements.

State (per CF-AP agent): a discretized "local demand" bucket in
{0, 1, 2, 3} = how many currently-active UEs are within `local_radius`
meters of that CF-AP. This is deliberately coarse -- it's what lets a
handful of tabular Q-learning updates generalize across the whole
(huge) space of possible UE activity patterns.

Action (per CF-AP agent): 0 = idle, 1 = cellular, 2 = cell-free.

Reward (shared across all CF-AP agents -- "team reward" decentralized
Q-learning): 
    reward = qos_ratio - energy_weight * (total_energy / max_energy)
where qos_ratio is the fraction of *active* UEs whose measured
throughput met their (fixed, per-UE) minimum-rate requirement this
interval, and total_energy is ns-3's illustrative power-draw figure
for the mode vector just simulated.

Association is never forced: it's the real, physically-simulated
outcome of 802.11 scanning among whichever APs are not idle this
interval.
"""
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np


IDLE, CELLULAR, CELLFREE = 0, 1, 2
MODE_NAMES = {IDLE: "idle", CELLULAR: "cellular", CELLFREE: "cell-free"}


@dataclass
class EnvConfig:
    binary: str = "./iccn-kdn"
    num_cf_aps: int = 8
    num_ues: int = 24
    sim_time: float = 2.5
    rng_run: int = 42          # FIXED across the whole training run -> fixed topology
    macro_radius: float = 150.0
    r_ratio: float = 0.45
    ue_active_prob: float = 0.65   # per-UE probability of generating traffic this interval
    min_rate_kbps_range: tuple = (150.0, 500.0)
    local_radius: float = 55.0     # "local demand" catchment radius per CF-AP, meters
    energy_weight: float = 0.5     # balance QoS vs energy in the reward
    max_local_demand_bucket: int = 3  # buckets: 0,1,2,3+ active UEs nearby
    seed: int = 7
    workdir: str = "."
    p_mbs_watts: float = 40.0
    p_idle_watts: float = 2.0
    p_cellular_watts: float = 10.0
    p_cellfree_watts: float = 18.0


class IccnKdnEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.RandomState(cfg.seed)
        self._tmp_json = os.path.join(
            tempfile.gettempdir(), f"iccn-kdn-env-{os.getpid()}.json"
        )

        # Fixed per-UE minimum rate requirement for the lifetime of this
        # env (matches the paper's R_k^min in Eq. 2 -- a per-UE QoS
        # constraint the mode-control policy must try to satisfy).
        lo, hi = cfg.min_rate_kbps_range
        self.ue_min_rate_kbps = self.rng.uniform(lo, hi, size=cfg.num_ues)

        # Discover the (fixed) topology once: positions of CF-APs and UEs.
        self.cf_ap_pos, self.ue_pos = self._discover_topology()

        # Precompute, for each CF-AP, which UE indices count as "local"
        # (within local_radius) -- used to build the discretized state.
        self._local_ue_idx = []
        for ap_xy in self.cf_ap_pos:
            d = np.linalg.norm(self.ue_pos - ap_xy, axis=1)
            self._local_ue_idx.append(np.where(d <= cfg.local_radius)[0])

        self.max_energy = cfg.p_mbs_watts + cfg.num_cf_aps * cfg.p_cellfree_watts
        self._active_mask = None  # set by reset()

    # ------------------------------------------------------------------
    def _discover_topology(self):
        """One throwaway run (all-cellular, all-active) purely to learn
        where ns-3 actually placed the MBS/CF-APs/UEs for this rngRun,
        so Python can compute local-demand states without re-deriving
        ns-3's own random draws."""
        cfg = self.cfg
        result = self._run_ns3(
            ap_modes=[CELLULAR] * cfg.num_cf_aps,
            active_ues=[1] * cfg.num_ues,
        )
        cf_ap_pos = np.array([[a["x"], a["y"]] for a in result["cfAps"]])
        ue_pos = np.array([[u["x"], u["y"]] for u in result["ues"]])
        return cf_ap_pos, ue_pos

    # ------------------------------------------------------------------
    def _run_ns3(self, ap_modes, active_ues):
        cfg = self.cfg
        args = [
            cfg.binary,
            f"--numCfAps={cfg.num_cf_aps}",
            f"--numUes={cfg.num_ues}",
            f"--simTime={cfg.sim_time}",
            f"--rngRun={cfg.rng_run}",
            f"--macroRadius={cfg.macro_radius}",
            f"--rRatio={cfg.r_ratio}",
            f"--apModes={','.join(str(m) for m in ap_modes)}",
            f"--activeUes={','.join(str(a) for a in active_ues)}",
            f"--pMbsWatts={cfg.p_mbs_watts}",
            f"--pIdleWatts={cfg.p_idle_watts}",
            f"--pCellularWatts={cfg.p_cellular_watts}",
            f"--pCellFreeWatts={cfg.p_cellfree_watts}",
            f"--jsonOut={self._tmp_json}",
            "--quiet=true",
        ]
        proc = subprocess.run(args, cwd=cfg.workdir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"iccn-kdn exited with {proc.returncode}\nSTDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )
        with open(os.path.join(cfg.workdir, self._tmp_json)) as f:
            return json.load(f)

    # ------------------------------------------------------------------
    def _draw_active_mask(self):
        return (self.rng.rand(self.cfg.num_ues) < self.cfg.ue_active_prob).astype(int)

    def _local_demand_state(self, active_mask):
        """Per-CF-AP discretized state: how many currently-active UEs
        are within this AP's local_radius, bucketed to [0, max_bucket]."""
        state = []
        for idx in self._local_ue_idx:
            count = int(active_mask[idx].sum()) if len(idx) else 0
            state.append(min(count, self.cfg.max_local_demand_bucket))
        return state

    # ------------------------------------------------------------------
    def reset(self):
        self._active_mask = self._draw_active_mask()
        return self._local_demand_state(self._active_mask)

    def force_active_mask(self, mask):
        """Override the current interval's active-UE mask (bypassing the
        random draw). Used during evaluation so different policies can be
        compared against the exact same sequence of traffic realizations."""
        self._active_mask = np.array(mask, dtype=int)
        return self._local_demand_state(self._active_mask)

    def step(self, actions):
        """actions: list[int] of length num_cf_aps, each in {0,1,2}."""
        assert len(actions) == self.cfg.num_cf_aps
        result = self._run_ns3(ap_modes=actions, active_ues=self._active_mask.tolist())

        active_idx = np.where(self._active_mask == 1)[0]
        thr = np.array([u["throughputKbps"] for u in result["ues"]])
        met = thr >= self.ue_min_rate_kbps
        qos_ratio = float(met[active_idx].mean()) if len(active_idx) else 1.0

        energy = result["totalEnergyWatts"]
        energy_norm = energy / self.max_energy
        reward = qos_ratio - self.cfg.energy_weight * energy_norm

        # Next interval's traffic realization is exogenous (not caused by
        # this action) -- draw it now so next_state reflects it.
        self._active_mask = self._draw_active_mask()
        next_state = self._local_demand_state(self._active_mask)

        info = {
            "qos_ratio": qos_ratio,
            "energy_watts": energy,
            "energy_norm": energy_norm,
            "aggregate_throughput_kbps": result["aggregateThroughputKbps"],
            "num_active_ues": int(len(active_idx)),
            "num_associated": int(sum(1 for u in result["ues"] if u["assoc"] not in
                                       ("NOT ASSOCIATED", "NONE"))),
            "modes": list(actions),
            "raw": result,
        }
        return next_state, reward, info
