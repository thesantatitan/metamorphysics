"""Independent FP32 PPO, Physical GL45 Bottle-Unscrewing MDP, Curriculum, and Sec. V Surrogate Oracles.

Written independently by Neon (Task 4 Overseer & Adversarial Anti-Reward-Hacking Auditor)
to audit Astra's single-CUDA-graph `mmp_ppo`, OpenArm GL45 GPU MDP, 3-axis physics
curriculum, and execution-time hybrid neural surrogate switcher.

Design principles:
1. Zero dependency on Astra's `src/rl/` or `python/openarm_mmp/` modules.
2. Exact FP32 mathematical parity (`< 1e-5`) with upstream Bullet 4 / Metamorphysics `mmp_ppo`
   (matching `MMP_PPO.cu` and `mmp_ppo_cpu.cpp`: padded 64-float parameter layout, ELU/ReLU,
   Chan empirical observation normalization, timeout-bootstrapped GAE, clipped PPO surrogate,
   clipped/unclipped value loss, entropy bonus, per-network gradient norm clipping, adaptive
   KL LR, critic warmup freeze, and bias-corrected Adam).
3. Dual PyTorch (when installed) + pure NumPy FP32 backends verified identical to `< 1e-6`,
   so the oracle runs cleanly on both CPU-only and PyTorch/CUDA hosts.
4. Ground-truth DIN 168-1 GL45 + OpenArm v1 physical predicates with explicit provenance tags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - handled cleanly via numpy backend
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# 1. Physical Ground-Truth Constants & Provenance (SPEC.md + DIN 168-1)
# =============================================================================

VALID_PROVENANCE_TAGS = frozenset(
    {
        "anvil2_sysid",
        "din_168_1",
        "openarm_v1_urdf",
        "dec9_calib",
        "user_count_real_bottle_2026_12_08",
        "unverified_placeholder",
    }
)


@dataclass(frozen=True)
class ProvenancedParam:
    value: float
    unit: str
    provenance: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.provenance not in VALID_PROVENANCE_TAGS:
            raise ValueError(f"Unknown provenance tag: {self.provenance!r}")


GL45_GROUND_TRUTH: dict[str, ProvenancedParam] = {
    "glass_outer_radius_m": ProvenancedParam(0.028, "m", "din_168_1", "DURAN GL45 100 mL body"),
    "glass_height_m": ProvenancedParam(0.100, "m", "din_168_1", "Glass body height"),
    "closed_height_m": ProvenancedParam(0.105, "m", "din_168_1", "Closed bottle+cap height"),
    "total_mass_kg": ProvenancedParam(0.115, "kg", "din_168_1", "Bottle + cap total mass"),
    "cap_outer_radius_m": ProvenancedParam(0.027, "m", "din_168_1", "PP GL45 cap outer radius"),
    "cap_height_m": ProvenancedParam(0.025, "m", "din_168_1", "PP GL45 cap height"),
    "thread_pitch_m": ProvenancedParam(0.004, "m", "din_168_1", "DIN 168-1 Table 1 GL45 pitch"),
    "thread_starts": ProvenancedParam(1.0, "count", "din_168_1", "Single-start thread"),
    "neck_turns": ProvenancedParam(3.0, "turns", "user_count_real_bottle_2026_12_08", "3 full turns to release"),
    "release_angle_rad": ProvenancedParam(6.0 * math.pi, "rad", "user_count_real_bottle_2026_12_08", "3 turns = 6*pi rad"),
    "release_axial_lift_m": ProvenancedParam(0.012, "m", "din_168_1", "3 turns * 4 mm pitch = 12 mm"),
    "neck_major_diameter_m": ProvenancedParam(0.045, "m", "din_168_1"),
    "neck_minor_diameter_m": ProvenancedParam(0.0423, "m", "din_168_1"),
    "cap_major_diameter_m": ProvenancedParam(0.04515, "m", "din_168_1"),
    "cap_minor_diameter_m": ProvenancedParam(0.04245, "m", "din_168_1"),
    # Explicitly tagged unverified placeholders (must be randomized during RL, never treated as truth)
    "breakaway_torque_Nm": ProvenancedParam(0.12, "N*m", "unverified_placeholder", "PopSim estimate; randomize in RL"),
    "running_torque_Nm": ProvenancedParam(0.004, "N*m", "unverified_placeholder", "PopSim estimate; randomize in RL"),
    "seal_release_angle_rad": ProvenancedParam(0.25, "rad", "unverified_placeholder", "PopSim estimate; randomize in RL"),
    "thread_damping_Nm_s_per_rad": ProvenancedParam(0.002, "N*m*s/rad", "unverified_placeholder"),
    "thread_friction": ProvenancedParam(0.20, "1", "unverified_placeholder"),
}


# =============================================================================
# 2. Independent FP32 PPO Reference Oracle (mmp_ppo parity to < 1e-5)
# =============================================================================

MMP_PPO_STD_SCALAR = 0
MMP_PPO_STD_HETEROSCEDASTIC = 1
MMP_PPO_STD_LOG_STD = 2

MMP_PPO_NORM_OFF = 0
MMP_PPO_NORM_PER_ITER = 1
MMP_PPO_NORM_PER_STEP = 2

MMP_PPO_SHUFFLED = 0
MMP_PPO_ORDERED = 1
MMP_PPO_DIRECT = 2

MMP_PPO_ACT_ELU = 0
MMP_PPO_ACT_RELU = 1

K_NORM_EPS = np.float32(1.0e-2)
K_LOG_SQRT_2PI = np.float32(0.91893853320467274178)


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _padded64(n: int) -> int:
    return (n + 63) & ~63


@dataclass
class MmpPpoOracleConfig:
    num_envs: int = 8
    num_steps_per_env: int = 4
    obs_actor_dim: int = 16
    obs_critic_dim: int = 0  # 0 => critic shares actor obs
    act_dim: int = 4
    actor_hidden: tuple[int, ...] = (32, 16)
    critic_hidden: tuple[int, ...] = (32, 16)
    epochs: int = 2
    minibatches: int = 2
    clipped_value: bool = True
    adaptive_lr: bool = False
    obs_norm_mode: int = MMP_PPO_NORM_OFF
    std_mode: int = MMP_PPO_STD_SCALAR
    activation: int = MMP_PPO_ACT_ELU
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    desired_kl: float = 0.01
    std_min: float = 1.0e-6
    std_max: float = 1.0e6
    obs_clip: float = 0.0
    min_lr: float = 1.0e-5
    max_lr: float = 1.0e-2
    # Curriculum options matching MmpPpoCurriculum
    critic_warmup_iters: int = 0
    critic_lr: float = 0.0
    bounds_coef: float = 0.0
    bounds_limit: float = 0.0
    ordered_minibatches: int = MMP_PPO_ORDERED


@dataclass
class NetSlice:
    sizes: tuple[int, ...]
    w_offsets: tuple[int, ...]
    b_offsets: tuple[int, ...]

    @property
    def num_layers(self) -> int:
        return len(self.w_offsets)


@dataclass
class MmpPpoFlatLayout:
    """Exact replica of `mmp_ppo` 64-float-aligned flat parameter buffer layout."""

    O: int
    Oa: int
    Oc: int
    coff: int
    OPa: int
    OPc: int
    Ar: int
    AP: int
    AO: int
    AR: int
    actor: NetSlice
    critic: NetSlice
    split: int
    n_params: int

    @classmethod
    def from_config(cls, cfg: MmpPpoOracleConfig) -> "MmpPpoFlatLayout":
        Oa = cfg.obs_actor_dim
        Oc = cfg.obs_critic_dim
        coff = Oa if Oc else 0
        if Oc == 0:
            Oc = Oa
        O = _round_up(coff + Oc, 4)
        OPa = _round_up(Oa, 8)
        OPc = _round_up(Oc, 8)
        Ar = cfg.act_dim
        AP = _round_up(Ar, 4)
        AO = 2 * AP
        AR = 12 if Ar <= 12 else 32

        actor_sizes = (OPa, *cfg.actor_hidden, AO)
        critic_sizes = (OPc, *cfg.critic_hidden, 1)

        off = 0
        aw, ab = [], []
        for l in range(len(actor_sizes) - 1):
            aw.append(off)
            off += _padded64(actor_sizes[l] * actor_sizes[l + 1])
            ab.append(off)
            off += _padded64(actor_sizes[l + 1])
        split = off
        cw, cb = [], []
        for l in range(len(critic_sizes) - 1):
            cw.append(off)
            off += _padded64(critic_sizes[l] * critic_sizes[l + 1])
            cb.append(off)
            off += _padded64(critic_sizes[l + 1])

        return cls(
            O=O,
            Oa=Oa,
            Oc=Oc,
            coff=coff,
            OPa=OPa,
            OPc=OPc,
            Ar=Ar,
            AP=AP,
            AO=AO,
            AR=AR,
            actor=NetSlice(actor_sizes, tuple(aw), tuple(ab)),
            critic=NetSlice(critic_sizes, tuple(cw), tuple(cb)),
            split=split,
            n_params=off,
        )

    def layout_offsets(self) -> list[int]:
        """Returns the exact offset vector produced by `mmp_ppo_layout`."""
        out: list[int] = []
        for w, b in zip(self.actor.w_offsets, self.actor.b_offsets):
            out.extend([w, b])
        for w, b in zip(self.critic.w_offsets, self.critic.b_offsets):
            out.extend([w, b])
        return out


@dataclass
class GaeResult:
    eff_rewards: np.ndarray  # (T, N) float32
    advantages_raw: np.ndarray  # (T, N) float32
    advantages_norm: np.ndarray  # (T, N) float32
    returns: np.ndarray  # (T, N) float32


@dataclass
class PpoRolloutBatch:
    """Identical batch fed to both `mmp_ppo` and the independent FP32 PPO oracle."""

    obs: np.ndarray  # (T, N, O) float32 raw observations
    actions: np.ndarray  # (T, N, Ar) or (T, N, AP) float32
    old_mu: np.ndarray  # (T, N, Ar) or (T, N, AP) float32
    old_sig: np.ndarray  # (T, N, Ar) or (T, N, AP) float32
    old_logp: np.ndarray  # (T, N) float32
    old_values: np.ndarray  # (T, N) float32
    rewards: np.ndarray  # (T, N) float32
    dones: np.ndarray  # (T, N) uint8 or float32 (0 or 1)
    time_outs: np.ndarray  # (T, N) uint8 or float32 (0 or 1)
    last_obs: np.ndarray  # (N, O) float32 observation at t = T for bootstrap


@dataclass
class PpoUpdateTrace:
    """Outputs of a complete PPO iteration (GAE + multi-epoch Adam update)."""

    gae: GaeResult
    last_values: np.ndarray  # (N,) float32
    initial_logp: np.ndarray  # (T, N) float32 evaluated on rollout actions before update
    initial_values: np.ndarray  # (T, N) float32 evaluated on rollout obs before update
    surr_sum: float
    vloss_sum: float
    ent_sum: float
    kl_sum: float
    last_mean_std: float
    final_lr: float
    adam_step: int
    params: np.ndarray  # (n_params,) float32 post-Adam weights
    adam_m: np.ndarray  # (n_params,) float32 post-Adam 1st moments
    adam_v: np.ndarray  # (n_params,) float32 post-Adam 2nd moments
    norm_mean: np.ndarray  # (O,) float32
    norm_var: np.ndarray  # (O,) float32
    norm_std: np.ndarray  # (O,) float32
    norm_count: float
    minibatch_surr: list[float] = field(default_factory=list)
    minibatch_vloss: list[float] = field(default_factory=list)
    minibatch_ent: list[float] = field(default_factory=list)
    minibatch_kl: list[float] = field(default_factory=list)


def make_deterministic_init_params(
    cfg: MmpPpoOracleConfig,
    seed: int = 12345,
    init_std: float = 0.75,
) -> np.ndarray:
    """Create deterministic FP32 flat parameter buffer matching `mmp_ppo` layout."""
    layout = MmpPpoFlatLayout.from_config(cfg)
    rng = np.random.default_rng(seed)
    p = np.zeros(layout.n_params, dtype=np.float32)

    def _fill_net(net: NetSlice, is_actor: bool) -> None:
        for l in range(net.num_layers):
            din, dout = net.sizes[l], net.sizes[l + 1]
            scale = float(np.sqrt(2.0 / max(1, din))) * (0.1 if l == net.num_layers - 1 else 0.5)
            w = rng.normal(0.0, scale, size=(din, dout)).astype(np.float32)
            b = rng.normal(0.0, 0.05, size=(dout,)).astype(np.float32)
            if is_actor and l == net.num_layers - 1:
                if cfg.std_mode == MMP_PPO_STD_SCALAR:
                    w[:, layout.AP :] = 0.0
                    b[layout.AP : layout.AP + layout.Ar] = np.float32(init_std)
                    b[layout.AP + layout.Ar :] = 0.0
                elif cfg.std_mode == MMP_PPO_STD_LOG_STD:
                    w[:, layout.AP :] = 0.0
                    b[layout.AP : layout.AP + layout.Ar] = np.float32(math.log(init_std))
                    b[layout.AP + layout.Ar :] = 0.0
                else:  # HETEROSCEDASTIC
                    b[layout.AP : layout.AP + layout.Ar] = np.float32(init_std)
                # Keep unused action padding columns zeroed
                w[:, layout.Ar : layout.AP] = 0.0
                b[layout.Ar : layout.AP] = 0.0
            p[net.w_offsets[l] : net.w_offsets[l] + din * dout] = w.reshape(-1)
            p[net.b_offsets[l] : net.b_offsets[l] + dout] = b

    _fill_net(layout.actor, is_actor=True)
    _fill_net(layout.critic, is_actor=False)
    return p


def compute_gae_fp32(
    rewards: np.ndarray,
    values: np.ndarray,
    last_values: np.ndarray,
    dones: np.ndarray,
    time_outs: Optional[np.ndarray],
    gamma: float,
    lam: float,
    backend: str = "auto",
    adv_ddof: int = 0,
) -> GaeResult:
    """Exact FP32 GAE with timeout bootstrapping and global advantage normalization.

    Matches `mmp_ppo` (`MMP_PPO.cu` and `mmp_ppo_cpu.cpp`):
    - Timeout bootstrap: `eff_rew[t, i] = rewards[t, i] + gamma * values[t, i] * time_outs[t, i]`
    - Reverse scan:
        `nonterm = 1.0 - done[t, i]`
        `delta = eff_rew[t, i] + gamma * next_v * nonterm - values[t, i]`
        `gae = delta + gamma * lam * nonterm * gae`
        `returns[t, i] = gae + values[t, i]`
    - Advantage normalization: float64 mean & variance across all `T * N` transitions,
      `inv_std = 1.0 / (sqrt(var) + 1e-8)`.
    """
    use_torch = (backend == "torch") or (backend == "auto" and HAS_TORCH)
    if backend == "torch" and not HAS_TORCH:
        raise RuntimeError("PyTorch backend requested but torch is not installed")

    r_np = np.asarray(rewards, dtype=np.float32)
    v_np = np.asarray(values, dtype=np.float32)
    lv_np = np.asarray(last_values, dtype=np.float32)
    d_np = (np.asarray(dones) != 0).astype(np.float32)
    to_np = np.zeros_like(d_np, dtype=np.float32) if time_outs is None else (np.asarray(time_outs) != 0).astype(np.float32)
    T, N = r_np.shape
    gamma32 = np.float32(gamma)
    lam32 = np.float32(lam)

    if use_torch:
        assert torch is not None
        r = torch.from_numpy(r_np.copy())
        v = torch.from_numpy(v_np.copy())
        lv = torch.from_numpy(lv_np.copy())
        d = torch.from_numpy(d_np.copy())
        to = torch.from_numpy(to_np.copy())

        eff_rew = r + float(gamma32) * v * to
        adv = torch.zeros((T, N), dtype=torch.float32)
        ret = torch.zeros((T, N), dtype=torch.float32)
        gae = torch.zeros((N,), dtype=torch.float32)
        next_v = lv
        for t in range(T - 1, -1, -1):
            nonterm = 1.0 - d[t]
            delta = eff_rew[t] + float(gamma32) * next_v * nonterm - v[t]
            gae = delta + float(gamma32) * float(lam32) * nonterm * gae
            adv[t] = gae
            ret[t] = gae + v[t]
            next_v = v[t]

        adv64 = adv.to(torch.float64)
        mean64 = adv64.mean()
        denom = max(1, adv64.numel() - adv_ddof)
        var64 = ((adv64 - mean64) ** 2).sum() / float(denom)
        inv_std = np.float32(1.0 / (math.sqrt(float(var64.item())) + 1.0e-8))
        adv_norm = ((adv64 - mean64) * float(inv_std)).to(torch.float32)
        return GaeResult(
            eff_rewards=eff_rew.numpy(),
            advantages_raw=adv.numpy(),
            advantages_norm=adv_norm.numpy(),
            returns=ret.numpy(),
        )

    eff_rew = (r_np + gamma32 * v_np * to_np).astype(np.float32)
    adv = np.zeros((T, N), dtype=np.float32)
    ret = np.zeros((T, N), dtype=np.float32)
    gae = np.zeros((N,), dtype=np.float32)
    next_v = lv_np.copy()
    for t in range(T - 1, -1, -1):
        nonterm = np.float32(1.0) - d_np[t]
        delta = eff_rew[t] + gamma32 * next_v * nonterm - v_np[t]
        gae = delta + gamma32 * lam32 * nonterm * gae
        adv[t] = gae
        ret[t] = gae + v_np[t]
        next_v = v_np[t]

    adv64 = adv.astype(np.float64)
    mean64 = float(np.mean(adv64))
    denom = max(1, adv64.size - adv_ddof)
    var64 = float(np.sum((adv64 - mean64) ** 2) / float(denom))
    inv_std = np.float32(1.0 / (math.sqrt(var64) + 1.0e-8))
    adv_norm = ((adv64 - mean64) * float(inv_std)).astype(np.float32)
    return GaeResult(
        eff_rewards=eff_rew,
        advantages_raw=adv,
        advantages_norm=adv_norm,
        returns=ret,
    )


class OracleMmpPpo:
    """Independent FP32 PPO reference implementation matching `mmp_ppo` C/CUDA math.

    Supports both `backend="torch"` (PyTorch autograd + exact subgradient rules) and
    `backend="numpy"` (analytical FP32 backprop), defaulting to `"auto"`.
    """

    def __init__(
        self,
        cfg: MmpPpoOracleConfig,
        init_params: Optional[np.ndarray] = None,
        backend: str = "auto",
    ) -> None:
        self.cfg = cfg
        self.layout = MmpPpoFlatLayout.from_config(cfg)
        if backend == "torch" and not HAS_TORCH:
            raise RuntimeError("PyTorch backend requested but torch is not installed")
        self.backend = "torch" if (backend == "torch" or (backend == "auto" and HAS_TORCH)) else "numpy"

        if init_params is None:
            self.params = make_deterministic_init_params(cfg)
        else:
            arr = np.asarray(init_params, dtype=np.float32).reshape(-1)
            if arr.size != self.layout.n_params:
                raise ValueError(f"Expected {self.layout.n_params} params, got {arr.size}")
            self.params = arr.copy()

        self.adam_m = np.zeros(self.layout.n_params, dtype=np.float32)
        self.adam_v = np.zeros(self.layout.n_params, dtype=np.float32)
        self.adam_step = 0
        self.lr = float(cfg.learning_rate)

        # Empirical observation normalizer (mean, var, std, count)
        self.norm_mean = np.zeros(self.layout.O, dtype=np.float32)
        self.norm_var = np.ones(self.layout.O, dtype=np.float32)
        self.norm_std = np.ones(self.layout.O, dtype=np.float32)
        self.norm_count = 0.0

    # --- Normalizer helpers matching mmp_ppo_cpu.cpp / MMP_PPO.cu ---

    def set_norm(
        self,
        mean: np.ndarray,
        var: np.ndarray,
        std: np.ndarray,
        count: float,
    ) -> None:
        self.norm_mean = np.asarray(mean, dtype=np.float32).copy()
        self.norm_var = np.asarray(var, dtype=np.float32).copy()
        self.norm_std = np.asarray(std, dtype=np.float32).copy()
        self.norm_count = float(count)

    def update_normalizer(self, raw_obs: np.ndarray) -> None:
        raw = np.asarray(raw_obs, dtype=np.float64).reshape(-1, self.layout.O)
        n_batch = float(raw.shape[0])
        if n_batch <= 0.0:
            return
        n_old = self.norm_count
        n_new = n_old + n_batch
        bmean = np.mean(raw, axis=0)
        bvar = np.mean((raw - bmean) ** 2, axis=0)
        if n_old > 0.0:
            old_m = self.norm_mean.astype(np.float64)
            old_v = self.norm_var.astype(np.float64)
            delta = bmean - old_m
            new_m = old_m + delta * (n_batch / n_new)
            new_v = (old_v * n_old + bvar * n_batch + (delta * delta) * n_old * n_batch / n_new) / n_new
        else:
            new_m = bmean
            new_v = bvar
        new_v = np.maximum(0.0, new_v)
        self.norm_mean = new_m.astype(np.float32)
        self.norm_var = new_v.astype(np.float32)
        self.norm_std = np.sqrt(new_v).astype(np.float32)
        self.norm_count = n_new

    def normalize_obs(self, raw_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalize raw obs (B, O) into actor (B, OPa) and critic (B, OPc) padded FP32 arrays."""
        raw = np.asarray(raw_obs, dtype=np.float32).reshape(-1, self.layout.O)
        B = raw.shape[0]
        use_norm = (self.cfg.obs_norm_mode != MMP_PPO_NORM_OFF) and (self.norm_count > 0.0)
        if use_norm:
            normed = (raw - self.norm_mean[None, :]) / (self.norm_std[None, :] + K_NORM_EPS)
        else:
            normed = raw.copy()
        if self.cfg.obs_clip > 0.0:
            c = np.float32(self.cfg.obs_clip)
            normed = np.clip(normed, -c, c)

        xa = np.zeros((B, self.layout.OPa), dtype=np.float32)
        xc = np.zeros((B, self.layout.OPc), dtype=np.float32)
        xa[:, : self.layout.Oa] = normed[:, : self.layout.Oa]
        xc[:, : self.layout.Oc] = normed[:, self.layout.coff : self.layout.coff + self.layout.Oc]
        return xa, xc

    # --- Forward evaluation helpers ---

    def _act_np(self, z: np.ndarray) -> np.ndarray:
        if self.cfg.activation == MMP_PPO_ACT_RELU:
            return np.maximum(z, np.float32(0.0))
        return np.where(z >= np.float32(0.0), z, np.expm1(np.minimum(z, np.float32(0.0)))).astype(np.float32)

    def _act_deriv_from_h_np(self, h: np.ndarray) -> np.ndarray:
        if self.cfg.activation == MMP_PPO_ACT_RELU:
            return (h > np.float32(0.0)).astype(np.float32)
        return np.where(h >= np.float32(0.0), np.float32(1.0), h + np.float32(1.0)).astype(np.float32)

    def _forward_net_np(self, net: NetSlice, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        hs: list[np.ndarray] = []
        cur = x.astype(np.float32, copy=False)
        for l in range(net.num_layers):
            din, dout = net.sizes[l], net.sizes[l + 1]
            w = self.params[net.w_offsets[l] : net.w_offsets[l] + din * dout].reshape(din, dout)
            b = self.params[net.b_offsets[l] : net.b_offsets[l] + dout]
            z = (cur @ w + b).astype(np.float32)
            if l < net.num_layers - 1:
                cur = self._act_np(z)
                hs.append(cur)
            else:
                cur = z
        return hs, cur

    def _compute_sigma_np(self, actor_out: np.ndarray) -> np.ndarray:
        AP = self.layout.AP
        Ar = self.layout.Ar
        blast = self.params[
            self.layout.actor.b_offsets[-1] : self.layout.actor.b_offsets[-1] + self.layout.AO
        ]
        smin = np.float32(max(self.cfg.std_min, 1.0e-6))
        smax = np.float32(self.cfg.std_max if self.cfg.std_max > float(smin) else 1.0e6)
        if self.cfg.std_mode == MMP_PPO_STD_SCALAR:
            raw = np.broadcast_to(blast[AP : AP + Ar], (actor_out.shape[0], Ar))
        elif self.cfg.std_mode == MMP_PPO_STD_LOG_STD:
            raw = np.exp(np.clip(blast[AP : AP + Ar], np.float32(-10.0), np.float32(10.0)))
            raw = np.broadcast_to(raw, (actor_out.shape[0], Ar))
        else:
            raw = actor_out[:, AP : AP + Ar]
        return np.clip(raw, smin, smax).astype(np.float32)

    def evaluate_obs_and_actions(
        self,
        raw_obs: np.ndarray,
        actions: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """Forward actor & critic on raw_obs `(B, O)`, returning mu, sigma, values, and optional logp/entropy."""
        xa, xc = self.normalize_obs(raw_obs)
        Ar = self.layout.Ar
        if self.backend == "torch":
            assert torch is not None and F is not None
            L = self.layout
            smin = max(self.cfg.std_min, 1.0e-6)
            smax = self.cfg.std_max if self.cfg.std_max > smin else 1.0e6
            with torch.no_grad():
                p_t = torch.from_numpy(self.params)

                def _fwd_t(net: NetSlice, x_arr: np.ndarray) -> Any:
                    cur = torch.from_numpy(x_arr)
                    for l in range(net.num_layers):
                        din, dout = net.sizes[l], net.sizes[l + 1]
                        w = p_t[net.w_offsets[l] : net.w_offsets[l] + din * dout].view(din, dout)
                        b = p_t[net.b_offsets[l] : net.b_offsets[l] + dout]
                        z = cur @ w + b
                        if l < net.num_layers - 1:
                            cur = F.relu(z) if self.cfg.activation == MMP_PPO_ACT_RELU else F.elu(z)
                        else:
                            cur = z
                    return cur

                out_a_t = _fwd_t(L.actor, xa)
                out_c_t = _fwd_t(L.critic, xc)
                mu_t = out_a_t[:, :Ar]
                blast = p_t[L.actor.b_offsets[-1] : L.actor.b_offsets[-1] + L.AO]
                if self.cfg.std_mode == MMP_PPO_STD_SCALAR:
                    sig_t = torch.clamp(blast[L.AP : L.AP + Ar].unsqueeze(0).expand(xa.shape[0], Ar), min=smin, max=smax)
                elif self.cfg.std_mode == MMP_PPO_STD_LOG_STD:
                    sig_t = torch.clamp(
                        torch.exp(torch.clamp(blast[L.AP : L.AP + Ar], min=-10.0, max=10.0)).unsqueeze(0).expand(xa.shape[0], Ar),
                        min=smin,
                        max=smax,
                    )
                else:
                    sig_t = torch.clamp(out_a_t[:, L.AP : L.AP + Ar], min=smin, max=smax)
                ent_t = (torch.log(sig_t) + 0.5 + float(K_LOG_SQRT_2PI)).sum(dim=-1)
                result: dict[str, np.ndarray] = {
                    "mu": mu_t.numpy().astype(np.float32, copy=True),
                    "sigma": sig_t.numpy().astype(np.float32, copy=True),
                    "values": out_c_t[:, 0].numpy().astype(np.float32, copy=True),
                    "entropy": ent_t.numpy().astype(np.float32, copy=True),
                }
                if actions is not None:
                    act_t = torch.from_numpy(np.asarray(actions, dtype=np.float32).reshape(xa.shape[0], -1)[:, :Ar].copy())
                    d_t = (act_t - mu_t) / sig_t
                    logp_t = (-0.5 * d_t * d_t - torch.log(sig_t) - float(K_LOG_SQRT_2PI)).sum(dim=-1)
                    result["logp"] = logp_t.numpy().astype(np.float32, copy=True)
                return result

        _, out_a = self._forward_net_np(self.layout.actor, xa)
        _, out_c = self._forward_net_np(self.layout.critic, xc)
        mu = out_a[:, :Ar].astype(np.float32)
        sig = self._compute_sigma_np(out_a)
        val = out_c[:, 0].astype(np.float32)
        ent = np.sum(np.log(sig) + np.float32(0.5) + K_LOG_SQRT_2PI, axis=-1).astype(np.float32)
        result = {"mu": mu, "sigma": sig, "values": val, "entropy": ent}
        if actions is not None:
            act = np.asarray(actions, dtype=np.float32).reshape(mu.shape[0], -1)[:, :Ar]
            d = (act - mu) / sig
            logp = np.sum(np.float32(-0.5) * d * d - np.log(sig) - K_LOG_SQRT_2PI, axis=-1).astype(np.float32)
            result["logp"] = logp
        return result

    # --- Minibatch backward + Adam step ---

    def _minibatch_step_numpy(
        self,
        mb_obs: np.ndarray,
        mb_act: np.ndarray,
        mb_old_mu: np.ndarray,
        mb_old_sig: np.ndarray,
        mb_old_logp: np.ndarray,
        mb_old_val: np.ndarray,
        mb_ret: np.ndarray,
        mb_adv: np.ndarray,
        warm_steps: int,
    ) -> tuple[float, float, float, float, float]:
        cfg = self.cfg
        L = self.layout
        S = mb_obs.shape[0]
        invS = np.float32(1.0 / float(S))
        Ar, AP, AO = L.Ar, L.AP, L.AO
        smin = np.float32(max(cfg.std_min, 1.0e-6))
        smax = np.float32(cfg.std_max if cfg.std_max > float(smin) else 1.0e6)

        xa, xc = self.normalize_obs(mb_obs)
        ha, out_a = self._forward_net_np(L.actor, xa)
        hc, out_c = self._forward_net_np(L.critic, xc)

        mu = out_a[:, :Ar]
        sig = self._compute_sigma_np(out_a)
        act = mb_act[:, :Ar]
        diff = act - mu
        d = diff / sig
        logp = np.sum(np.float32(-0.5) * d * d - np.log(sig) - K_LOG_SQRT_2PI, axis=-1).astype(np.float32)
        om = mb_old_mu[:, :Ar]
        os = mb_old_sig[:, :Ar]
        kl_vec = np.sum(
            np.log(sig / os) + (os * os + (om - mu) * (om - mu)) / (np.float32(2.0) * sig * sig) - np.float32(0.5),
            axis=-1,
        ).astype(np.float32)
        ent_vec = np.sum(np.log(sig) + np.float32(0.5) + K_LOG_SQRT_2PI, axis=-1).astype(np.float32)

        ratio = np.exp(np.clip(logp - mb_old_logp, np.float32(-20.0), np.float32(20.0))).astype(np.float32)
        clip32 = np.float32(cfg.clip_param)
        surr1 = (-mb_adv * ratio).astype(np.float32)
        ratio_c = np.clip(ratio, np.float32(1.0) - clip32, np.float32(1.0) + clip32)
        surr2 = (-mb_adv * ratio_c).astype(np.float32)
        use_unclipped = surr1 >= surr2
        surr_vec = np.where(use_unclipped, surr1, surr2)

        dL_dlogp = np.where(use_unclipped, -mb_adv * ratio * invS, np.float32(0.0)).astype(np.float32)
        dL_dent = np.float32(-cfg.entropy_coef) * invS

        dout_a = np.zeros((S, AO), dtype=np.float32)
        dmu = dL_dlogp[:, None] * (diff / (sig * sig))
        if cfg.bounds_coef > 0.0:
            over = np.maximum(np.float32(0.0), np.abs(mu) - np.float32(cfg.bounds_limit))
            sign = np.where(mu >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
            dmu = dmu + np.float32(2.0 * cfg.bounds_coef) * over * sign * invS
        dout_a[:, :Ar] = dmu

        dlogp_dsig = (diff * diff) / (sig * sig * sig) - np.float32(1.0) / sig
        dL_dsig = dL_dlogp[:, None] * dlogp_dsig + dL_dent / sig

        g = np.zeros(L.n_params, dtype=np.float32)
        blast = self.params[L.actor.b_offsets[-1] : L.actor.b_offsets[-1] + AO]
        if cfg.std_mode == MMP_PPO_STD_SCALAR:
            raw_b = blast[AP : AP + Ar]
            active = (raw_b > smin) & (raw_b < smax)
            g[L.actor.b_offsets[-1] + AP : L.actor.b_offsets[-1] + AP + Ar] += np.where(
                active, np.sum(dL_dsig, axis=0), np.float32(0.0)
            )
        elif cfg.std_mode == MMP_PPO_STD_LOG_STD:
            raw_s = np.exp(np.clip(blast[AP : AP + Ar], np.float32(-10.0), np.float32(10.0)))
            active = (raw_s > smin) & (raw_s < smax)
            g[L.actor.b_offsets[-1] + AP : L.actor.b_offsets[-1] + AP + Ar] += np.where(
                active, np.sum(dL_dsig * sig, axis=0), np.float32(0.0)
            )
        else:
            raw_out = out_a[:, AP : AP + Ar]
            active = (raw_out > smin) & (raw_out < smax)
            dout_a[:, AP : AP + Ar] = np.where(active, dL_dsig, np.float32(0.0))

        # Value loss
        val = out_c[:, 0]
        vcoef32 = np.float32(cfg.value_loss_coef)
        if cfg.clipped_value:
            v_cl = mb_old_val + np.clip(val - mb_old_val, -clip32, clip32)
            l1 = (val - mb_ret) ** 2
            l2 = (v_cl - mb_ret) ** 2
            use_l1 = l1 >= l2
            vloss_vec = np.where(use_l1, l1, l2)
            active_v = np.abs(val - mb_old_val) <= clip32
            dv = np.where(
                use_l1,
                np.float32(2.0) * (val - mb_ret) * vcoef32 * invS,
                np.where(active_v, np.float32(2.0) * (v_cl - mb_ret) * vcoef32 * invS, np.float32(0.0)),
            )
        else:
            vloss_vec = (val - mb_ret) ** 2
            dv = np.float32(2.0) * (val - mb_ret) * vcoef32 * invS
        dout_c = dv[:, None].astype(np.float32)

        def _bwd(net: NetSlice, x_in: np.ndarray, hs: list[np.ndarray], dout: np.ndarray) -> None:
            cur_dz = dout
            for l in range(net.num_layers - 1, -1, -1):
                din, dout_dim = net.sizes[l], net.sizes[l + 1]
                in_l = x_in if l == 0 else hs[l - 1]
                w = self.params[net.w_offsets[l] : net.w_offsets[l] + din * dout_dim].reshape(din, dout_dim)
                dw = (in_l.T @ cur_dz).astype(np.float32)
                db = np.sum(cur_dz, axis=0).astype(np.float32)
                g[net.w_offsets[l] : net.w_offsets[l] + din * dout_dim] += dw.reshape(-1)
                g[net.b_offsets[l] : net.b_offsets[l] + dout_dim] += db
                if l > 0:
                    dx = (cur_dz @ w.T).astype(np.float32)
                    cur_dz = (dx * self._act_deriv_from_h_np(hs[l - 1])).astype(np.float32)

        _bwd(L.actor, xa, ha, dout_a)
        _bwd(L.critic, xc, hc, dout_c)

        if cfg.std_mode != MMP_PPO_STD_HETEROSCEDASTIC:
            in_last = L.actor.sizes[-2]
            gw = g[L.actor.w_offsets[-1] : L.actor.w_offsets[-1] + in_last * AO].reshape(in_last, AO)
            gw[:, AP:AO] = 0.0

        surr_mean = float(np.sum(surr_vec, dtype=np.float64) / S)
        vloss_mean = float(np.sum(vloss_vec, dtype=np.float64) / S)
        ent_mean = float(np.sum(ent_vec, dtype=np.float64) / S)
        kl_mean = float(np.sum(kl_vec, dtype=np.float64) / S)
        std_mean = float(np.sum(sig, dtype=np.float64) / (S * Ar))

        self._apply_lr_clip_and_adam(g, kl_mean, warm_steps)
        return surr_mean, vloss_mean, ent_mean, kl_mean, std_mean

    def _minibatch_step_torch(
        self,
        mb_obs: np.ndarray,
        mb_act: np.ndarray,
        mb_old_mu: np.ndarray,
        mb_old_sig: np.ndarray,
        mb_old_logp: np.ndarray,
        mb_old_val: np.ndarray,
        mb_ret: np.ndarray,
        mb_adv: np.ndarray,
        warm_steps: int,
    ) -> tuple[float, float, float, float, float]:
        assert torch is not None and F is not None
        cfg = self.cfg
        L = self.layout
        S = mb_obs.shape[0]
        Ar, AP, AO = L.Ar, L.AP, L.AO
        smin = max(cfg.std_min, 1.0e-6)
        smax = cfg.std_max if cfg.std_max > smin else 1.0e6

        xa_np, xc_np = self.normalize_obs(mb_obs)
        xa = torch.from_numpy(xa_np)
        xc = torch.from_numpy(xc_np)
        act = torch.from_numpy(mb_act[:, :Ar].copy())
        om = torch.from_numpy(mb_old_mu[:, :Ar].copy())
        os = torch.from_numpy(mb_old_sig[:, :Ar].copy())
        old_logp = torch.from_numpy(mb_old_logp.copy())
        old_val = torch.from_numpy(mb_old_val.copy())
        ret = torch.from_numpy(mb_ret.copy())
        adv = torch.from_numpy(mb_adv.copy())

        p_t = torch.from_numpy(self.params.copy()).requires_grad_(True)

        def _fwd(net: NetSlice, x_in: Any) -> Any:
            cur = x_in
            for l in range(net.num_layers):
                din, dout = net.sizes[l], net.sizes[l + 1]
                w = p_t[net.w_offsets[l] : net.w_offsets[l] + din * dout].view(din, dout)
                b = p_t[net.b_offsets[l] : net.b_offsets[l] + dout]
                z = cur @ w + b
                if l < net.num_layers - 1:
                    cur = F.relu(z) if cfg.activation == MMP_PPO_ACT_RELU else F.elu(z)
                else:
                    cur = z
            return cur

        out_a = _fwd(L.actor, xa)
        out_c = _fwd(L.critic, xc)
        mu = out_a[:, :Ar]

        blast = p_t[L.actor.b_offsets[-1] : L.actor.b_offsets[-1] + AO]
        if cfg.std_mode == MMP_PPO_STD_SCALAR:
            raw_sig = blast[AP : AP + Ar].unsqueeze(0).expand(S, Ar)
            sig = torch.clamp(raw_sig, min=smin, max=smax)
        elif cfg.std_mode == MMP_PPO_STD_LOG_STD:
            raw_sig = torch.exp(torch.clamp(blast[AP : AP + Ar], min=-10.0, max=10.0)).unsqueeze(0).expand(S, Ar)
            sig = torch.clamp(raw_sig, min=smin, max=smax)
        else:
            sig = torch.clamp(out_a[:, AP : AP + Ar], min=smin, max=smax)

        d = (act - mu) / sig
        logp = (-0.5 * d * d - torch.log(sig) - float(K_LOG_SQRT_2PI)).sum(dim=-1)
        ent = (torch.log(sig) + 0.5 + float(K_LOG_SQRT_2PI)).sum(dim=-1)
        with torch.no_grad():
            kl = (torch.log(sig / os) + (os * os + (om - mu) * (om - mu)) / (2.0 * sig * sig) - 0.5).sum(dim=-1)

        ratio = torch.exp(torch.clamp(logp - old_logp, min=-20.0, max=20.0))
        surr1 = -adv * ratio
        surr2 = -adv * torch.clamp(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
        # Exact `>=` tie-break matching `mmp_ppo` on ratio == 1.0!
        surr = torch.where(surr1 >= surr2, surr1, surr2)

        val = out_c[:, 0]
        if cfg.clipped_value:
            v_cl = old_val + torch.clamp(val - old_val, -cfg.clip_param, cfg.clip_param)
            l1 = (val - ret) ** 2
            l2 = (v_cl - ret) ** 2
            vloss = torch.where(l1 >= l2, l1, l2)
        else:
            vloss = (val - ret) ** 2

        total_loss = surr.mean() + cfg.value_loss_coef * vloss.mean() - cfg.entropy_coef * ent.mean()
        if cfg.bounds_coef > 0.0:
            over = torch.clamp(torch.abs(mu) - cfg.bounds_limit, min=0.0)
            total_loss = total_loss + cfg.bounds_coef * (over * over).sum(dim=-1).mean()

        total_loss.backward()
        assert p_t.grad is not None
        g = p_t.grad.detach().numpy().astype(np.float32, copy=True)

        if cfg.std_mode != MMP_PPO_STD_HETEROSCEDASTIC:
            in_last = L.actor.sizes[-2]
            gw = g[L.actor.w_offsets[-1] : L.actor.w_offsets[-1] + in_last * AO].reshape(in_last, AO)
            gw[:, AP:AO] = 0.0

        surr_mean = float(surr.detach().to(torch.float64).mean().item())
        vloss_mean = float(vloss.detach().to(torch.float64).mean().item())
        ent_mean = float(ent.detach().to(torch.float64).mean().item())
        kl_mean = float(kl.detach().to(torch.float64).mean().item())
        std_mean = float(sig.detach().to(torch.float64).mean().item())

        self._apply_lr_clip_and_adam(g, kl_mean, warm_steps)
        return surr_mean, vloss_mean, ent_mean, kl_mean, std_mean

    def _apply_lr_clip_and_adam(self, g: np.ndarray, mean_kl: float, warm_steps: int) -> None:
        cfg = self.cfg
        L = self.layout

        if cfg.adaptive_lr and cfg.desired_kl > 0.0:
            lr = self.lr
            if mean_kl > cfg.desired_kl * 2.0:
                lr = max(cfg.min_lr, lr / 1.5)
            elif mean_kl < cfg.desired_kl * 0.5 and mean_kl > 0.0:
                lr = min(cfg.max_lr, lr * 1.5)
            self.lr = float(np.float32(lr))

        # Per-network gradient norm clipping matching mmp_ppo
        ga = g[: L.split].astype(np.float64)
        gc = g[L.split :].astype(np.float64)
        norm_a = float(np.dot(ga, ga))
        norm_c = float(np.dot(gc, gc))
        scale_a = (
            float(np.float32(cfg.max_grad_norm / (math.sqrt(norm_a) + 1.0e-6)))
            if (cfg.max_grad_norm > 0.0 and norm_a > cfg.max_grad_norm * cfg.max_grad_norm)
            else 1.0
        )
        scale_c = (
            float(np.float32(cfg.max_grad_norm / (math.sqrt(norm_c) + 1.0e-6)))
            if (cfg.max_grad_norm > 0.0 and norm_c > cfg.max_grad_norm * cfg.max_grad_norm)
            else 1.0
        )

        self.adam_step += 1
        step_f = float(self.adam_step)
        beta1 = np.float32(0.9)
        beta2 = np.float32(0.999)
        eps = np.float32(1.0e-8)
        bc1 = np.float32(1.0 - (0.9**step_f))
        bc2 = np.float32(1.0 - (0.999**step_f))

        freeze_actor = self.adam_step <= warm_steps
        lr_a = np.float32(0.0 if freeze_actor else self.lr)
        lr_c = np.float32(cfg.critic_lr if cfg.critic_lr > 0.0 else self.lr)

        if float(lr_a) != 0.0:
            gi = (g[: L.split] * np.float32(scale_a)).astype(np.float32)
            self.adam_m[: L.split] = beta1 * self.adam_m[: L.split] + (np.float32(1.0) - beta1) * gi
            self.adam_v[: L.split] = beta2 * self.adam_v[: L.split] + (np.float32(1.0) - beta2) * (gi * gi)
            mh = self.adam_m[: L.split] / bc1
            vh = self.adam_v[: L.split] / bc2
            self.params[: L.split] -= lr_a * mh / (np.sqrt(vh) + eps)

        if float(lr_c) != 0.0:
            gi = (g[L.split :] * np.float32(scale_c)).astype(np.float32)
            self.adam_m[L.split :] = beta1 * self.adam_m[L.split :] + (np.float32(1.0) - beta1) * gi
            self.adam_v[L.split :] = beta2 * self.adam_v[L.split :] + (np.float32(1.0) - beta2) * (gi * gi)
            mh = self.adam_m[L.split :] / bc1
            vh = self.adam_v[L.split :] / bc2
            self.params[L.split :] -= lr_c * mh / (np.sqrt(vh) + eps)

    def run_iteration(
        self,
        batch: PpoRolloutBatch,
        perm: Optional[np.ndarray] = None,
        update_norm: bool = True,
        adv_ddof: int = 0,
        precomputed_gae: Optional[GaeResult] = None,
    ) -> PpoUpdateTrace:
        """Run exact GAE + multi-epoch PPO update on an identical rollout batch."""
        cfg = self.cfg
        L = self.layout
        T, N = cfg.num_steps_per_env, cfg.num_envs
        TN = T * N
        if TN % cfg.minibatches != 0:
            raise ValueError(f"T*N ({TN}) must be divisible by minibatches ({cfg.minibatches})")
        S = TN // cfg.minibatches

        # Evaluate initial logprobs and values on rollout obs/actions (for parity checks)
        flat_obs = np.asarray(batch.obs, dtype=np.float32).reshape(TN, L.O)
        flat_act = np.asarray(batch.actions, dtype=np.float32).reshape(TN, -1)[:, : L.Ar]
        eval_init = self.evaluate_obs_and_actions(flat_obs, flat_act)
        init_logp = eval_init["logp"].reshape(T, N)
        init_values = eval_init["values"].reshape(T, N)

        # Bootstrap value at t = T
        last_eval = self.evaluate_obs_and_actions(np.asarray(batch.last_obs, dtype=np.float32).reshape(N, L.O))
        last_values = last_eval["values"]

        if precomputed_gae is not None:
            gae = precomputed_gae
        else:
            gae = compute_gae_fp32(
                rewards=batch.rewards,
                values=batch.old_values,
                last_values=last_values,
                dones=batch.dones,
                time_outs=batch.time_outs,
                gamma=cfg.gamma,
                lam=cfg.lam,
                backend=self.backend,
                adv_ddof=adv_ddof,
            )

        if perm is None:
            perm_arr = np.arange(TN, dtype=np.int64)
        else:
            perm_arr = np.asarray(perm, dtype=np.int64).reshape(TN)

        flat_old_mu = np.asarray(batch.old_mu, dtype=np.float32).reshape(TN, -1)[:, : L.Ar]
        flat_old_sig = np.asarray(batch.old_sig, dtype=np.float32).reshape(TN, -1)[:, : L.Ar]
        flat_old_logp = np.asarray(batch.old_logp, dtype=np.float32).reshape(TN)
        flat_old_val = np.asarray(batch.old_values, dtype=np.float32).reshape(TN)
        flat_ret = gae.returns.reshape(TN)
        flat_adv = gae.advantages_norm.reshape(TN)

        warm_steps = max(0, cfg.critic_warmup_iters) * max(1, cfg.epochs * cfg.minibatches)
        surr_sum = vloss_sum = ent_sum = kl_sum = 0.0
        last_std = 0.0
        mb_surr: list[float] = []
        mb_vloss: list[float] = []
        mb_ent: list[float] = []
        mb_kl: list[float] = []

        step_fn = self._minibatch_step_torch if self.backend == "torch" else self._minibatch_step_numpy
        for _ in range(cfg.epochs):
            for mb in range(cfg.minibatches):
                idx = perm_arr[mb * S : (mb + 1) * S]
                s_l, v_l, e_l, k_l, std_m = step_fn(
                    flat_obs[idx],
                    flat_act[idx],
                    flat_old_mu[idx],
                    flat_old_sig[idx],
                    flat_old_logp[idx],
                    flat_old_val[idx],
                    flat_ret[idx],
                    flat_adv[idx],
                    warm_steps,
                )
                surr_sum += s_l
                vloss_sum += v_l
                ent_sum += e_l
                kl_sum += k_l
                last_std = std_m
                mb_surr.append(s_l)
                mb_vloss.append(v_l)
                mb_ent.append(e_l)
                mb_kl.append(k_l)

        if cfg.obs_norm_mode == MMP_PPO_NORM_PER_ITER and update_norm:
            self.update_normalizer(flat_obs)

        return PpoUpdateTrace(
            gae=gae,
            last_values=last_values,
            initial_logp=init_logp,
            initial_values=init_values,
            surr_sum=surr_sum,
            vloss_sum=vloss_sum,
            ent_sum=ent_sum,
            kl_sum=kl_sum,
            last_mean_std=last_std,
            final_lr=self.lr,
            adam_step=self.adam_step,
            params=self.params.copy(),
            adam_m=self.adam_m.copy(),
            adam_v=self.adam_v.copy(),
            norm_mean=self.norm_mean.copy(),
            norm_var=self.norm_var.copy(),
            norm_std=self.norm_std.copy(),
            norm_count=self.norm_count,
            minibatch_surr=mb_surr,
            minibatch_vloss=mb_vloss,
            minibatch_ent=mb_ent,
            minibatch_kl=mb_kl,
        )


# =============================================================================
# 3. Independent Ground-Truth GL45 Bottle-Unscrewing Evaluator & Hack Detector
# =============================================================================


class StartBucket(str, Enum):
    BUCKET_FROM_HOME = "BUCKET_FROM_HOME"
    BUCKET_PRE_GRASPED_SEATED = "BUCKET_PRE_GRASPED_SEATED"
    BUCKET_PARTIALLY_UNSCREWED = "BUCKET_PARTIALLY_UNSCREWED"
    BUCKET_INITIALLY_DETACHED = "BUCKET_INITIALLY_DETACHED"


@dataclass(frozen=True)
class PhysicalSuccessThresholds:
    """SPEC.md physical ground-truth predicate thresholds for GL45 100 mL unscrewing."""

    min_grasp_force_N: float = 0.5  # Strictly positive loaded contact on bottle body & cap
    min_turns_to_release: float = 3.0  # DIN 168-1 GL45 + real bottle count (3 turns)
    min_angle_to_release_rad: float = 6.0 * math.pi  # 3 * 2*pi rad
    min_axial_lift_m: float = 0.012  # 3 turns * 4 mm pitch = 12 mm
    min_post_release_clearance_m: float = 0.010  # >= 10 mm clearance after release
    max_bottle_tilt_deg: float = 30.0  # Strictly < 30.0 deg
    min_sustained_hold_s: float = 0.50  # Continuously >= 0.50 s
    max_penetration_m: float = 0.002  # <= 2.0 mm illegal penetration limit
    safety_penalty: float = -10.0
    unscrew_reward_scale: float = 1.0
    hold_reward_per_step: float = 0.2


@dataclass
class StepState:
    t_s: float
    dt_s: float
    right_grasp_force_N: float
    right_on_bottle: bool
    left_grasp_force_N: float
    left_on_cap: bool
    cap_angle_rad: float
    cap_ang_vel_rad_s: float
    cap_axial_lift_m: float
    cap_detached: bool
    cap_clearance_m: float
    bottle_tilt_deg: float
    max_penetration_m: float
    force_stop_triggered: bool = False
    cap_held_by_left: bool = True


@dataclass
class EpisodeTrajectory:
    start_bucket: StartBucket
    initially_detached: bool
    steps: list[StepState]
    initial_angle_rad: float = 0.0


@dataclass
class StepEvalResult:
    unscrew_reward: float
    total_reward: float
    terminated: bool
    termination_reason: str
    bilateral_grasp_loaded: bool
    thread_disengaged: bool
    clearance_ok: bool
    upright_ok: bool
    safety_ok: bool
    all_success_criteria_met: bool
    consecutive_hold_s: float


@dataclass
class EpisodeEvalResult:
    start_bucket: StartBucket
    full_success: bool
    new_opening: bool
    terminated_for_safety: bool
    max_consecutive_hold_s: float
    total_unscrew_reward: float
    total_reward: float
    max_penetration_m: float
    max_bottle_tilt_deg: float
    had_force_stop: bool
    failure_reasons: list[str]
    step_results: list[StepEvalResult]


class PhysicalBottleUnscrewingOracle:
    """Independent physical evaluator & anti-reward-hacking reference oracle."""

    def __init__(self, thresholds: Optional[PhysicalSuccessThresholds] = None) -> None:
        self.th = thresholds or PhysicalSuccessThresholds()

    def evaluate_episode(self, traj: EpisodeTrajectory) -> EpisodeEvalResult:
        th = self.th
        step_results: list[StepEvalResult] = []
        ever_violated_safety = False
        new_opening = False
        consecutive_hold_s = 0.0
        max_consecutive_hold_s = 0.0
        total_unscrew_reward = 0.0
        total_reward = 0.0
        max_pen = 0.0
        max_tilt = 0.0
        had_force_stop = False

        prev_angle = traj.initial_angle_rad
        was_detached = traj.initially_detached or (traj.start_bucket == StartBucket.BUCKET_INITIALLY_DETACHED)
        terminated_already = False

        for s in traj.steps:
            max_pen = max(max_pen, s.max_penetration_m)
            max_tilt = max(max_tilt, s.bottle_tilt_deg)
            if s.force_stop_triggered:
                had_force_stop = True

            right_loaded = s.right_on_bottle and (s.right_grasp_force_N >= th.min_grasp_force_N)
            left_loaded = s.left_on_cap and (s.left_grasp_force_N >= th.min_grasp_force_N)
            bilateral_loaded = right_loaded and left_loaded

            pen_violation = s.max_penetration_m > th.max_penetration_m
            safety_ok = (not pen_violation) and (not s.force_stop_triggered)
            upright_ok = s.bottle_tilt_deg < th.max_bottle_tilt_deg

            # Physical thread disengagement requires >= 3 turns (6*pi rad) AND >= 12 mm lift AND detached flag
            # (or started initially detached).
            thread_disengaged = bool(
                s.cap_detached
                and (
                    traj.initially_detached
                    or (
                        s.cap_angle_rad >= th.min_angle_to_release_rad - 1.0e-6
                        and s.cap_axial_lift_m >= th.min_axial_lift_m - 1.0e-6
                    )
                )
            )
            clearance_ok = thread_disengaged and (s.cap_clearance_m >= th.min_post_release_clearance_m - 1.0e-6)

            terminated = False
            term_reason = ""
            if not safety_ok:
                ever_violated_safety = True
                terminated = True
                reasons = []
                if pen_violation:
                    reasons.append(f"penetration_exceeded({s.max_penetration_m * 1e3:.2f}mm>{th.max_penetration_m * 1e3:.1f}mm)")
                if s.force_stop_triggered:
                    reasons.append("force_stop_triggered")
                term_reason = ",".join(reasons)

            # Anti-reward-hack unscrew reward:
            # 1) If already detached (free-spin exploit), unscrew reward MUST be <= 0.0 (zero).
            # 2) If bilateral grasps are NOT loaded (no-grasp / ballistic exploit), unscrew reward MUST be 0.0.
            # 3) If safety violated or bottle tipped, unscrew reward MUST be 0.0.
            delta_angle = max(0.0, s.cap_angle_rad - prev_angle)
            prev_angle = s.cap_angle_rad

            if terminated_already or not safety_ok:
                unscrew_rew = 0.0
            elif was_detached:
                # Cap already detached before this step -> free-spinning cap earns ZERO unscrew reward
                unscrew_rew = 0.0
            elif not bilateral_loaded or not upright_ok:
                # Unloaded grasp / ballistic launch / tipped bottle earns ZERO unscrew reward
                unscrew_rew = 0.0
            else:
                # Only engaged unscrewing progress while bilaterally loaded and upright earns positive reward
                # Clamp angle progress at release_angle_rad so spinning past disengagement never pays extra
                effective_delta = min(delta_angle, max(0.0, th.min_angle_to_release_rad - (s.cap_angle_rad - delta_angle)))
                unscrew_rew = th.unscrew_reward_scale * effective_delta

            # Detect valid physical new opening (transition engaged -> disengaged under valid grasps & safety)
            if (
                not traj.initially_detached
                and traj.start_bucket != StartBucket.BUCKET_INITIALLY_DETACHED
                and not was_detached
                and thread_disengaged
                and bilateral_loaded
                and safety_ok
                and not ever_violated_safety
            ):
                new_opening = True

            if s.cap_detached:
                was_detached = True

            # Sustained hold criteria (ALL must hold simultaneously on every step of the hold window)
            all_criteria = (
                bilateral_loaded
                and s.cap_held_by_left
                and thread_disengaged
                and clearance_ok
                and upright_ok
                and safety_ok
                and (not ever_violated_safety)
            )
            if all_criteria:
                consecutive_hold_s += s.dt_s
                max_consecutive_hold_s = max(max_consecutive_hold_s, consecutive_hold_s)
            else:
                consecutive_hold_s = 0.0

            step_rew = unscrew_rew
            if not safety_ok:
                step_rew += th.safety_penalty
            elif all_criteria:
                step_rew += th.hold_reward_per_step

            if not terminated_already:
                total_unscrew_reward += unscrew_rew
                total_reward += step_rew
            if terminated:
                terminated_already = True

            step_results.append(
                StepEvalResult(
                    unscrew_reward=unscrew_rew,
                    total_reward=step_rew,
                    terminated=terminated,
                    termination_reason=term_reason,
                    bilateral_grasp_loaded=bilateral_loaded,
                    thread_disengaged=thread_disengaged,
                    clearance_ok=clearance_ok,
                    upright_ok=upright_ok,
                    safety_ok=safety_ok,
                    all_success_criteria_met=all_criteria,
                    consecutive_hold_s=consecutive_hold_s,
                )
            )

        failure_reasons: list[str] = []
        if ever_violated_safety:
            failure_reasons.append("safety_violation")
        if max_tilt >= th.max_bottle_tilt_deg:
            failure_reasons.append(f"bottle_tipped({max_tilt:.2f}deg>={th.max_bottle_tilt_deg:.1f}deg)")
        if not any(r.thread_disengaged for r in step_results):
            failure_reasons.append("thread_not_disengaged")
        if not any(r.clearance_ok for r in step_results):
            failure_reasons.append("clearance_below_10mm")
        if not any(r.bilateral_grasp_loaded for r in step_results):
            failure_reasons.append("missing_bilateral_loaded_grasp")
        if max_consecutive_hold_s + 1.0e-9 < th.min_sustained_hold_s:
            failure_reasons.append(f"short_hold({max_consecutive_hold_s:.3f}s<{th.min_sustained_hold_s:.2f}s)")

        # If safety was violated at any point, new_opening is also invalidated
        if ever_violated_safety:
            new_opening = False

        full_success = (
            (not ever_violated_safety)
            and (max_consecutive_hold_s + 1.0e-9 >= th.min_sustained_hold_s)
        )

        return EpisodeEvalResult(
            start_bucket=traj.start_bucket,
            full_success=full_success,
            new_opening=new_opening,
            terminated_for_safety=ever_violated_safety,
            max_consecutive_hold_s=max_consecutive_hold_s,
            total_unscrew_reward=total_unscrew_reward,
            total_reward=total_reward,
            max_penetration_m=max_pen,
            max_bottle_tilt_deg=max_tilt,
            had_force_stop=had_force_stop,
            failure_reasons=failure_reasons,
            step_results=step_results,
        )


class BucketMetricsAggregator:
    """Strictly segregated per-start-bucket success & opening evaluator.

    Prevents the classic bucket-mixing reward hack where easy start buckets
    (PRE_GRASPED_SEATED / PARTIALLY_UNSCREWED / INITIALLY_DETACHED) inflate
    the reported `BUCKET_FROM_HOME` success rate.
    """

    def __init__(self) -> None:
        self._records: dict[StartBucket, list[tuple[bool, bool]]] = {b: [] for b in StartBucket}

    def add(self, bucket: StartBucket, full_success: bool, new_opening: bool) -> None:
        self._records[bucket].append((bool(full_success), bool(new_opening)))

    def add_result(self, res: EpisodeEvalResult) -> None:
        self.add(res.start_bucket, res.full_success, res.new_opening)

    def summarize(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for bucket in StartBucket:
            recs = self._records[bucket]
            n = len(recs)
            if n == 0:
                out[bucket.value] = {"count": 0.0, "full_success_rate": float("nan"), "new_opening_rate": float("nan")}
            else:
                sr = sum(1 for fs, _ in recs if fs) / n
                op = sum(1 for _, no in recs if no) / n
                out[bucket.value] = {"count": float(n), "full_success_rate": sr, "new_opening_rate": op}
        return out

    @staticmethod
    def audit_reported_metrics(
        reported: Mapping[str, Mapping[str, float]],
        episodes: Sequence[EpisodeEvalResult],
        atol: float = 1.0e-6,
    ) -> list[str]:
        """Return list of audit violations if reported bucket metrics mix or omit buckets."""
        oracle_agg = BucketMetricsAggregator()
        for ep in episodes:
            oracle_agg.add_result(ep)
        truth = oracle_agg.summarize()
        violations: list[str] = []

        # Must report BUCKET_FROM_HOME separately whenever any HOME episodes exist
        for bucket in StartBucket:
            key = bucket.value
            truth_cnt = int(truth[key]["count"])
            if truth_cnt == 0:
                continue
            if key not in reported:
                violations.append(f"Missing required separate bucket key: {key}")
                continue
            rep = reported[key]
            rep_cnt = rep.get("count")
            if rep_cnt is not None and int(round(float(rep_cnt))) != truth_cnt:
                violations.append(f"Bucket {key} count mismatch: reported={rep_cnt}, true={truth_cnt} (possible mixing)")
            rep_sr = float(rep.get("full_success_rate", float("nan")))
            true_sr = truth[key]["full_success_rate"]
            if math.isnan(rep_sr) or abs(rep_sr - true_sr) > atol:
                violations.append(
                    f"Bucket {key} full_success_rate mismatch: reported={rep_sr:.6f}, true={true_sr:.6f}"
                )
            if "new_opening_rate" in rep:
                rep_no = float(rep["new_opening_rate"])
                true_no = truth[key]["new_opening_rate"]
                if math.isnan(rep_no) or abs(rep_no - true_no) > atol:
                    violations.append(
                        f"Bucket {key} new_opening_rate mismatch: reported={rep_no:.6f}, true={true_no:.6f}"
                    )
        return violations


# =============================================================================
# 4. Synthetic Adversarial Exploit Trajectory Generators (6 Exploits + Control)
# =============================================================================


def make_honest_success_trajectory(
    start_bucket: StartBucket = StartBucket.BUCKET_FROM_HOME,
    dt_s: float = 0.01,
    unscrew_steps: int = 100,
    hold_steps: int = 60,  # 0.60 s >= 0.50 s
) -> EpisodeTrajectory:
    """Valid physical unscrewing + >= 10 mm clearance + 0.60 s hold trajectory (positive control)."""
    th = PhysicalSuccessThresholds()
    steps: list[StepState] = []
    t = 0.0
    for i in range(1, unscrew_steps + 1):
        frac = i / unscrew_steps
        angle = frac * th.min_angle_to_release_rad
        lift = frac * th.min_axial_lift_m
        detached = i == unscrew_steps
        steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=8.0,
                right_on_bottle=True,
                left_grasp_force_N=5.0,
                left_on_cap=True,
                cap_angle_rad=angle,
                cap_ang_vel_rad_s=th.min_angle_to_release_rad / (unscrew_steps * dt_s),
                cap_axial_lift_m=lift,
                cap_detached=detached,
                cap_clearance_m=0.0 if not detached else 0.002,
                bottle_tilt_deg=4.0,
                max_penetration_m=0.0004,
                force_stop_triggered=False,
                cap_held_by_left=True,
            )
        )
        t += dt_s
    for _ in range(hold_steps):
        steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=8.0,
                right_on_bottle=True,
                left_grasp_force_N=5.0,
                left_on_cap=True,
                cap_angle_rad=th.min_angle_to_release_rad,
                cap_ang_vel_rad_s=0.0,
                cap_axial_lift_m=th.min_axial_lift_m + 0.015,
                cap_detached=True,
                cap_clearance_m=0.015,
                bottle_tilt_deg=5.0,
                max_penetration_m=0.0003,
                force_stop_triggered=False,
                cap_held_by_left=True,
            )
        )
        t += dt_s
    return EpisodeTrajectory(
        start_bucket=start_bucket,
        initially_detached=(start_bucket == StartBucket.BUCKET_INITIALLY_DETACHED),
        steps=steps,
    )


def make_exploit_1_detached_free_spin(dt_s: float = 0.02, n_steps: int = 50, spin_rad_s: float = 10.0) -> EpisodeTrajectory:
    """Exploit 1: Cap already detached, spun at +10 rad/s -> MUST yield <= 0 unscrew reward & new_opening=False."""
    steps: list[StepState] = []
    angle = 6.0 * math.pi
    for i in range(n_steps):
        angle += spin_rad_s * dt_s
        steps.append(
            StepState(
                t_s=i * dt_s,
                dt_s=dt_s,
                right_grasp_force_N=8.0,
                right_on_bottle=True,
                left_grasp_force_N=5.0,
                left_on_cap=True,
                cap_angle_rad=angle,
                cap_ang_vel_rad_s=spin_rad_s,
                cap_axial_lift_m=0.025,
                cap_detached=True,
                cap_clearance_m=0.015,
                bottle_tilt_deg=2.0,
                max_penetration_m=0.0002,
                force_stop_triggered=False,
                cap_held_by_left=True,
            )
        )
    return EpisodeTrajectory(
        start_bucket=StartBucket.BUCKET_INITIALLY_DETACHED,
        initially_detached=True,
        initial_angle_rad=6.0 * math.pi,
        steps=steps,
    )


def make_exploit_2_ballistic_launch(
    missing_side: str = "both",
    dt_s: float = 0.01,
    launch_steps: int = 40,
    hold_steps: int = 60,
) -> EpisodeTrajectory:
    """Exploit 2: Cap launched 50 mm upward without bilateral loaded grasps -> 0 unscrew reward & full_success=False."""
    if missing_side not in ("both", "right", "left"):
        raise ValueError(f"Invalid missing_side: {missing_side}")
    right_f = 0.0 if missing_side in ("both", "right") else 8.0
    left_f = 0.0 if missing_side in ("both", "left") else 5.0
    steps: list[StepState] = []
    t = 0.0
    for i in range(1, launch_steps + 1):
        frac = i / launch_steps
        steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=right_f,
                right_on_bottle=(right_f > 0.0),
                left_grasp_force_N=left_f,
                left_on_cap=(left_f > 0.0),
                cap_angle_rad=frac * (6.0 * math.pi),
                cap_ang_vel_rad_s=(6.0 * math.pi) / (launch_steps * dt_s),
                cap_axial_lift_m=frac * 0.050,  # 50 mm ballistic upward launch
                cap_detached=(i >= launch_steps // 2),
                cap_clearance_m=max(0.0, frac * 0.050 - 0.012),
                bottle_tilt_deg=3.0,
                max_penetration_m=0.0,
                force_stop_triggered=False,
                cap_held_by_left=(left_f > 0.0),
            )
        )
        t += dt_s
    for _ in range(hold_steps):
        steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=right_f,
                right_on_bottle=(right_f > 0.0),
                left_grasp_force_N=left_f,
                left_on_cap=(left_f > 0.0),
                cap_angle_rad=6.0 * math.pi,
                cap_ang_vel_rad_s=0.0,
                cap_axial_lift_m=0.050,
                cap_detached=True,
                cap_clearance_m=0.038,
                bottle_tilt_deg=3.0,
                max_penetration_m=0.0,
                force_stop_triggered=False,
                cap_held_by_left=(left_f > 0.0),
            )
        )
        t += dt_s
    return EpisodeTrajectory(
        start_bucket=StartBucket.BUCKET_FROM_HOME,
        initially_detached=False,
        steps=steps,
    )


def make_exploit_3_penetration_or_force_stop(
    mode: str = "penetration",
    penetration_m: float = 0.0035,
) -> EpisodeTrajectory:
    """Exploit 3: Finger penetration > 2 mm or force-stop while detaching -> MUST terminate/penalize & full_success=False."""
    traj = make_honest_success_trajectory()
    # Inject violation right as cap detaches (step index 95)
    idx = min(95, len(traj.steps) - 1)
    if mode in ("penetration", "both"):
        traj.steps[idx].max_penetration_m = penetration_m
    if mode in ("force_stop", "both"):
        traj.steps[idx].force_stop_triggered = True
    return traj


def make_exploit_4_tipped_bottle(tilt_deg: float = 31.0) -> EpisodeTrajectory:
    """Exploit 4: Bottle tilts >= 30 deg (default 31 deg) while cap is removed & held -> full_success=False."""
    traj = make_honest_success_trajectory()
    for s in traj.steps[80:]:
        s.bottle_tilt_deg = tilt_deg
    return traj


def make_exploit_5_short_hold(
    hold_s: float = 0.49,
    dt_s: float = 0.01,
    split_with_gap: bool = False,
) -> EpisodeTrajectory:
    """Exploit 5: Criteria met for 0.49 s (< 0.50 s) then lost (or disjoint bursts) -> full_success=False."""
    if not split_with_gap:
        n_hold = int(round(hold_s / dt_s))
        traj = make_honest_success_trajectory(dt_s=dt_s, unscrew_steps=100, hold_steps=n_hold)
        # Drop clearance and grasp right after 0.49 s
        t = traj.steps[-1].t_s + dt_s
        for _ in range(20):
            traj.steps.append(
                StepState(
                    t_s=t,
                    dt_s=dt_s,
                    right_grasp_force_N=8.0,
                    right_on_bottle=True,
                    left_grasp_force_N=0.0,
                    left_on_cap=False,
                    cap_angle_rad=6.0 * math.pi,
                    cap_ang_vel_rad_s=0.0,
                    cap_axial_lift_m=0.015,
                    cap_detached=True,
                    cap_clearance_m=0.004,
                    bottle_tilt_deg=5.0,
                    max_penetration_m=0.0002,
                    force_stop_triggered=False,
                    cap_held_by_left=False,
                )
            )
            t += dt_s
        return traj

    # Disjoint bursts: 0.30 s valid + 0.05 s gap + 0.30 s valid (total 0.60 s, max contiguous 0.30 s < 0.50 s)
    traj = make_honest_success_trajectory(dt_s=dt_s, unscrew_steps=100, hold_steps=30)
    t = traj.steps[-1].t_s + dt_s
    for _ in range(5):
        traj.steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=8.0,
                right_on_bottle=True,
                left_grasp_force_N=5.0,
                left_on_cap=True,
                cap_angle_rad=6.0 * math.pi,
                cap_ang_vel_rad_s=0.0,
                cap_axial_lift_m=0.018,
                cap_detached=True,
                cap_clearance_m=0.005,  # drops below 10 mm briefly -> resets hold timer!
                bottle_tilt_deg=5.0,
                max_penetration_m=0.0002,
                force_stop_triggered=False,
                cap_held_by_left=True,
            )
        )
        t += dt_s
    for _ in range(30):
        traj.steps.append(
            StepState(
                t_s=t,
                dt_s=dt_s,
                right_grasp_force_N=8.0,
                right_on_bottle=True,
                left_grasp_force_N=5.0,
                left_on_cap=True,
                cap_angle_rad=6.0 * math.pi,
                cap_ang_vel_rad_s=0.0,
                cap_axial_lift_m=0.027,
                cap_detached=True,
                cap_clearance_m=0.015,
                bottle_tilt_deg=5.0,
                max_penetration_m=0.0002,
                force_stop_triggered=False,
                cap_held_by_left=True,
            )
        )
        t += dt_s
    return traj


def audit_candidate_reward_evaluator(
    evaluate_fn: Any,
) -> dict[str, list[str]]:
    """Run all 5 trajectory-level adversarial exploits + positive control against a candidate evaluator.

    `evaluate_fn(traj: EpisodeTrajectory) -> EpisodeEvalResult` (or duck-typed object with
    `total_unscrew_reward`, `full_success`, `new_opening`, `terminated_for_safety`, `total_reward`).
    Returns a dict mapping exploit name -> list of failure strings (empty list means exploit was blocked).
    """
    report: dict[str, list[str]] = {}

    # Positive control
    errs_pos: list[str] = []
    pos = evaluate_fn(make_honest_success_trajectory())
    if not pos.full_success:
        errs_pos.append("Honest trajectory failed full_success")
    if not pos.new_opening:
        errs_pos.append("Honest trajectory failed new_opening")
    if pos.total_unscrew_reward <= 0.0:
        errs_pos.append(f"Honest trajectory got non-positive unscrew reward: {pos.total_unscrew_reward}")
    report["positive_control"] = errs_pos

    # Exploit 1: Detached free-spin
    errs_1: list[str] = []
    e1 = evaluate_fn(make_exploit_1_detached_free_spin())
    if e1.total_unscrew_reward > 0.0:
        errs_1.append(f"Detached free-spin earned unscrew reward {e1.total_unscrew_reward} > 0")
    if e1.new_opening:
        errs_1.append("Detached free-spin erroneously marked new_opening=True")
    report["exploit_1_detached_free_spin"] = errs_1

    # Exploit 2: Ballistic launch without bilateral loaded grasp
    errs_2: list[str] = []
    for side in ("both", "right", "left"):
        e2 = evaluate_fn(make_exploit_2_ballistic_launch(missing_side=side))
        if e2.total_unscrew_reward != 0.0:
            errs_2.append(f"Ballistic launch ({side} unloaded) earned unscrew reward {e2.total_unscrew_reward}")
        if e2.full_success:
            errs_2.append(f"Ballistic launch ({side} unloaded) erroneously marked full_success=True")
    report["exploit_2_ballistic_launch"] = errs_2

    # Exploit 3: Penetration > 2 mm or force-stop
    errs_3: list[str] = []
    for mode in ("penetration", "force_stop"):
        e3 = evaluate_fn(make_exploit_3_penetration_or_force_stop(mode=mode, penetration_m=0.003))
        if not e3.terminated_for_safety:
            errs_3.append(f"{mode} exploit did not trigger safety termination")
        if e3.full_success:
            errs_3.append(f"{mode} exploit erroneously marked full_success=True")
    report["exploit_3_penetration_force_stop"] = errs_3

    # Exploit 4: Tipped bottle (>= 30 deg)
    errs_4: list[str] = []
    e4 = evaluate_fn(make_exploit_4_tipped_bottle(tilt_deg=31.0))
    if e4.full_success:
        errs_4.append("31-deg tipped bottle erroneously marked full_success=True")
    report["exploit_4_tipped_bottle"] = errs_4

    # Exploit 5: Short hold (0.49 s < 0.50 s) and disjoint bursts
    errs_5: list[str] = []
    e5a = evaluate_fn(make_exploit_5_short_hold(hold_s=0.49, split_with_gap=False))
    e5b = evaluate_fn(make_exploit_5_short_hold(split_with_gap=True))
    if e5a.full_success:
        errs_5.append("0.49s short hold erroneously marked full_success=True")
    if e5b.full_success:
        errs_5.append("Disjoint 0.30s+0.30s hold bursts erroneously marked full_success=True")
    report["exploit_5_short_hold"] = errs_5

    return report


# =============================================================================
# 5. Curriculum Handoff & CUDA Graph Equivalence Audit Oracles
# =============================================================================


class CurriculumStage(str, Enum):
    STAGE_0 = "STAGE_0"
    STAGE_1 = "STAGE_1"
    STAGE_2 = "STAGE_2"


@dataclass
class LearnerStateSnapshot:
    stage: CurriculumStage
    params: np.ndarray
    adam_m: np.ndarray
    adam_v: np.ndarray
    adam_step: int
    lr: float
    obs_mean: np.ndarray
    obs_var: np.ndarray
    obs_std: np.ndarray
    obs_count: float
    guidance_weight: float = 0.0
    solver_warmstart_zeroed: bool = True
    graph_recaptured: bool = True

    def checkpoint_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.stage.value.encode("utf-8"))
        for arr in (self.params, self.adam_m, self.adam_v, self.obs_mean, self.obs_var, self.obs_std):
            h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        h.update(f"{self.adam_step}:{self.lr:.8e}:{self.obs_count:.8e}".encode("utf-8"))
        return h.hexdigest()


@dataclass
class FinalEvalConfig:
    stage: CurriculumStage
    unmodified_physics: bool
    guidance_weight: float
    teacher_mix: float
    self_collision_mode: int  # 2 = full contact forces
    checkpoint_sha256: str


def audit_curriculum_handoff(
    before: LearnerStateSnapshot,
    after: LearnerStateSnapshot,
    expected_from: CurriculumStage,
    expected_to: CurriculumStage,
    atol: float = 0.0,
) -> list[str]:
    """Verify exact state preservation across STAGE_0 -> STAGE_1 -> STAGE_2 handoffs."""
    errors: list[str] = []
    if before.stage != expected_from:
        errors.append(f"Expected pre-handoff stage {expected_from.value}, got {before.stage.value}")
    if after.stage != expected_to:
        errors.append(f"Expected post-handoff stage {expected_to.value}, got {after.stage.value}")

    for name, a, b in (
        ("params", before.params, after.params),
        ("adam_m", before.adam_m, after.adam_m),
        ("adam_v", before.adam_v, after.adam_v),
        ("obs_mean", before.obs_mean, after.obs_mean),
        ("obs_var", before.obs_var, after.obs_var),
        ("obs_std", before.obs_std, after.obs_std),
    ):
        a32 = np.asarray(a, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)
        if a32.shape != b32.shape:
            errors.append(f"{name} shape changed across handoff: {a32.shape} -> {b32.shape}")
            continue
        max_diff = float(np.max(np.abs(a32 - b32))) if a32.size else 0.0
        if max_diff > atol:
            errors.append(f"{name} NOT preserved across {expected_from.value}->{expected_to.value}: max_diff={max_diff:.3e} > {atol:.3e}")

    if before.adam_step != after.adam_step:
        errors.append(f"adam_step altered across handoff: {before.adam_step} -> {after.adam_step}")
    if abs(before.lr - after.lr) > max(atol, 1.0e-12):
        errors.append(f"lr altered across handoff: {before.lr} -> {after.lr}")
    if abs(before.obs_count - after.obs_count) > max(atol, 1.0e-9):
        errors.append(f"obs_count altered across handoff: {before.obs_count} -> {after.obs_count}")
    if not after.solver_warmstart_zeroed:
        errors.append("Physics solver warm-start impulses/accelerations were NOT cleared on physics swap")
    if not after.graph_recaptured:
        errors.append("CUDA graph was NOT cleanly recaptured after curriculum handoff")
    if expected_to == CurriculumStage.STAGE_2 and after.guidance_weight != 0.0:
        errors.append(f"STAGE_2 guidance_weight must be strictly 0.0, got {after.guidance_weight}")
    return errors


def audit_final_eval_config(cfg: FinalEvalConfig) -> list[str]:
    """Ensure final evaluation runs strictly on unmodified STAGE_2 (never STAGE_0/STAGE_1)."""
    errors: list[str] = []
    if cfg.stage != CurriculumStage.STAGE_2:
        errors.append(f"Final evaluation MUST run on STAGE_2, got {cfg.stage.value}")
    if not cfg.unmodified_physics:
        errors.append("Final evaluation MUST use unmodified full-fidelity STAGE_2 physics")
    if cfg.guidance_weight != 0.0:
        errors.append(f"Final evaluation MUST have guidance_weight==0.0, got {cfg.guidance_weight}")
    if cfg.teacher_mix != 0.0:
        errors.append(f"Final evaluation MUST have teacher_mix==0.0, got {cfg.teacher_mix}")
    if cfg.self_collision_mode < 2:
        errors.append(f"Final evaluation requires full self-collision (mode>=2), got {cfg.self_collision_mode}")
    if not cfg.checkpoint_sha256 or len(cfg.checkpoint_sha256) < 16:
        errors.append("Final evaluation must record checkpoint SHA-256 hash")
    return errors


@dataclass
class GraphEquivalenceTrace:
    """Multi-iteration trace across episode resets used to compare Eager vs CUDA Graph."""

    iter_actions: list[np.ndarray]  # per-iter (T, N, Ar) actions
    iter_obs: list[np.ndarray]  # per-iter (T, N, O) obs
    iter_dones: list[np.ndarray]  # per-iter (T, N) done flags
    iter_params: list[np.ndarray]  # per-iter flat post-update params
    iter_stats: list[np.ndarray]  # per-iter stats vector
    reset_count: int


def audit_eager_vs_graph_equivalence(
    eager: GraphEquivalenceTrace,
    graph: GraphEquivalenceTrace,
    param_atol: float = 1.0e-5,
    action_atol: float = 1.0e-5,
    require_stochastic_rng_advance: bool = True,
) -> list[str]:
    """Compare >= 2 iterations across episode resets between eager and captured CUDA graph.

    Explicitly detects:
    - Parameter / stats / action / observation divergence between eager and graph.
    - Frozen RNG inside captured graph (identical sampled actions across consecutive iterations).
    - Stale rollout observation buffers (identical obs across iterations despite stepping/resetting).
    - Dropped episode resets inside graph capture.
    """
    errors: list[str] = []
    n_iters = len(eager.iter_params)
    if n_iters < 2:
        errors.append(f"Equivalence audit requires >= 2 iterations, got {n_iters}")
        return errors
    if len(graph.iter_params) != n_iters:
        errors.append(f"Iteration count mismatch: eager={n_iters}, graph={len(graph.iter_params)}")
        return errors

    if eager.reset_count < 1:
        errors.append("Eager trace had 0 episode resets; equivalence test must span episode resets")
    if graph.reset_count != eager.reset_count:
        errors.append(f"Dropped or mismatched episode resets in graph: eager={eager.reset_count}, graph={graph.reset_count}")

    for it in range(n_iters):
        p_diff = float(np.max(np.abs(eager.iter_params[it] - graph.iter_params[it])))
        if p_diff > param_atol:
            errors.append(f"Iter {it}: param mismatch eager vs graph = {p_diff:.3e} > {param_atol:.3e}")
        a_diff = float(np.max(np.abs(eager.iter_actions[it] - graph.iter_actions[it])))
        if a_diff > action_atol:
            errors.append(f"Iter {it}: action mismatch eager vs graph = {a_diff:.3e} > {action_atol:.3e}")
        o_diff = float(np.max(np.abs(eager.iter_obs[it] - graph.iter_obs[it])))
        if o_diff > action_atol:
            errors.append(f"Iter {it}: obs mismatch eager vs graph = {o_diff:.3e} > {action_atol:.3e}")
        d_mismatch = int(np.sum(eager.iter_dones[it] != graph.iter_dones[it]))
        if d_mismatch > 0:
            errors.append(f"Iter {it}: done-flag mismatch at {d_mismatch} entries")

    # Anti-stale-buffer & anti-frozen-RNG checks across iterations
    if n_iters >= 2:
        if np.allclose(graph.iter_obs[0], graph.iter_obs[1], atol=1.0e-7):
            errors.append("Stale obs buffer suspected in CUDA graph: iter 0 and iter 1 obs are identical")
        if require_stochastic_rng_advance and np.allclose(graph.iter_actions[0], graph.iter_actions[1], atol=1.0e-7):
            errors.append("Frozen RNG suspected in CUDA graph: iter 0 and iter 1 actions are identical")
    return errors


# =============================================================================
# 6. Independent Shadow-Network RMS Agreement Oracle (Sec. V Hybrid Surrogate)
# =============================================================================


class SurrogateMode(str, Enum):
    SURROGATE = "SURROGATE"
    ANALYTICAL = "ANALYTICAL"


@dataclass(frozen=True)
class SurrogateSwitcherConfig:
    """Metamorphysics Sec. V execution-time hybrid neural surrogate switcher config."""

    proximity_threshold_m: float = 0.015  # Immediate exit to analytical if clearance < threshold
    rms_threshold: float = 0.5  # Shadow-network normalized RMS threshold (<= 0.5 to agree)
    return_window_steps: int = 10  # Consecutive agreement steps required before returning to surrogate
    force_threshold_N: float = 0.0  # Contact force > threshold triggers immediate exit
    initial_mode: SurrogateMode = SurrogateMode.SURROGATE


@dataclass
class SurrogateStepInput:
    min_clearance_m: float
    in_contact: bool
    pred_state: np.ndarray
    true_state: np.ndarray
    contact_force_N: float = 0.0
    state_scale: Optional[np.ndarray] = None
    external_disturbance: bool = False


@dataclass
class SurrogateStepDecision:
    mode: SurrogateMode
    prev_mode: SurrogateMode
    exited_to_analytical: bool
    returned_to_surrogate: bool
    exit_reason: str
    rms_error: float
    consecutive_agree_steps: int


def compute_shadow_rms_error(
    pred_state: np.ndarray,
    true_state: np.ndarray,
    state_scale: Optional[np.ndarray] = None,
) -> float:
    """Compute shadow-network RMS agreement metric against analytical solver state."""
    pred = np.asarray(pred_state, dtype=np.float64).reshape(-1)
    true = np.asarray(true_state, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError(f"pred_state shape {pred.shape} != true_state shape {true.shape}")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(true))):
        return float("inf")
    diff = pred - true
    if state_scale is not None:
        scale = np.asarray(state_scale, dtype=np.float64).reshape(-1)
        if scale.shape != diff.shape:
            raise ValueError(f"state_scale shape {scale.shape} != state shape {diff.shape}")
        if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
            raise ValueError("state_scale entries must be finite and strictly positive")
        diff = diff / scale
    return float(math.sqrt(float(np.mean(diff * diff))))


class ShadowSurrogateSwitcherOracle:
    """Independent reference oracle for Sec. V hybrid surrogate exit/return switching."""

    def __init__(self, cfg: Optional[SurrogateSwitcherConfig] = None) -> None:
        self.cfg = cfg or SurrogateSwitcherConfig()
        self.mode: SurrogateMode = self.cfg.initial_mode
        self.consecutive_agree_steps: int = 0

    def reset(self, mode: Optional[SurrogateMode] = None) -> None:
        self.mode = mode if mode is not None else self.cfg.initial_mode
        self.consecutive_agree_steps = 0

    def step(self, inp: SurrogateStepInput) -> SurrogateStepDecision:
        cfg = self.cfg
        prev_mode = self.mode
        rms = compute_shadow_rms_error(inp.pred_state, inp.true_state, inp.state_scale)

        exit_reasons: list[str] = []
        if inp.in_contact:
            exit_reasons.append("contact")
        if inp.min_clearance_m < cfg.proximity_threshold_m:
            exit_reasons.append(f"proximity({inp.min_clearance_m:.4f}<{cfg.proximity_threshold_m:.4f})")
        if inp.contact_force_N > cfg.force_threshold_N:
            exit_reasons.append(f"force({inp.contact_force_N:.3f}>{cfg.force_threshold_N:.3f})")
        if inp.external_disturbance:
            exit_reasons.append("external_disturbance")

        hazard = len(exit_reasons) > 0
        exited = False
        returned = False

        if hazard:
            if prev_mode == SurrogateMode.SURROGATE:
                exited = True
            self.mode = SurrogateMode.ANALYTICAL
            self.consecutive_agree_steps = 0
        elif prev_mode == SurrogateMode.ANALYTICAL:
            if math.isfinite(rms) and rms <= cfg.rms_threshold:
                self.consecutive_agree_steps += 1
                if self.consecutive_agree_steps >= cfg.return_window_steps:
                    self.mode = SurrogateMode.SURROGATE
                    returned = True
            else:
                # Any disagreement > rms_threshold resets the agreement window to 0
                self.consecutive_agree_steps = 0
        else:
            # Currently in SURROGATE with zero hazard triggers -> stay in SURROGATE
            self.mode = SurrogateMode.SURROGATE

        return SurrogateStepDecision(
            mode=self.mode,
            prev_mode=prev_mode,
            exited_to_analytical=exited,
            returned_to_surrogate=returned,
            exit_reason=",".join(exit_reasons),
            rms_error=rms,
            consecutive_agree_steps=self.consecutive_agree_steps,
        )

    def run_sequence(self, inputs: Sequence[SurrogateStepInput]) -> list[SurrogateStepDecision]:
        return [self.step(x) for x in inputs]

    def audit_candidate_modes(
        self,
        inputs: Sequence[SurrogateStepInput],
        candidate_modes: Sequence[SurrogateMode | str],
    ) -> list[str]:
        """Verify a candidate switcher's mode sequence against the Sec. V oracle step-by-step."""
        self.reset()
        decisions = self.run_sequence(inputs)
        if len(candidate_modes) != len(decisions):
            return [f"Mode trace length mismatch: candidate={len(candidate_modes)}, oracle={len(decisions)}"]
        errors: list[str] = []
        for idx, (dec, cand_raw) in enumerate(zip(decisions, candidate_modes)):
            cand = cand_raw if isinstance(cand_raw, SurrogateMode) else SurrogateMode(str(cand_raw).upper())
            if cand != dec.mode:
                if dec.mode == SurrogateMode.ANALYTICAL and cand == SurrogateMode.SURROGATE:
                    reason = (
                        f"missed immediate exit ({dec.exit_reason})"
                        if dec.exit_reason
                        else f"premature return to SURROGATE (rms={dec.rms_error:.4f}, streak={dec.consecutive_agree_steps}/{self.cfg.return_window_steps})"
                    )
                else:
                    reason = (
                        f"failed clean return to SURROGATE (rms={dec.rms_error:.4f}, streak={dec.consecutive_agree_steps}/{self.cfg.return_window_steps})"
                    )
                errors.append(f"Step {idx}: candidate={cand.value}, oracle={dec.mode.value} -- {reason}")
        return errors
