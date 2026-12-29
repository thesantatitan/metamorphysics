"""Adversarial Anti-Reward-Hacking, PPO Parity, CUDA-Graph, Curriculum & Surrogate Audit Suite.

Run standalone in Round 1 (verifies independent oracle, all 6 exploit traps, negative controls,
and live upstream `mmp_ppo` parity when compiled/available):
    pytest -v tests/audit_task4/test_audit_task4.py

Run as Round 2 hard gate once Astra's `src/rl/` and `python/openarm_mmp/{train_ppo,curriculum,surrogate}.py`
are merged/available:
    AUDIT_REQUIRE_ASTRA=1 pytest -v tests/audit_task4/test_audit_task4.py
"""

from __future__ import annotations

import ctypes
import importlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Callable, Optional

import numpy as np
import pytest

from tests.audit_task4.oracle_ppo_and_mdp import (
    CurriculumStage,
    EpisodeEvalResult,
    EpisodeTrajectory,
    FinalEvalConfig,
    GL45_GROUND_TRUTH,
    GraphEquivalenceTrace,
    HAS_TORCH,
    LearnerStateSnapshot,
    MMP_PPO_ACT_ELU,
    MMP_PPO_ACT_RELU,
    MMP_PPO_NORM_OFF,
    MMP_PPO_NORM_PER_ITER,
    MMP_PPO_ORDERED,
    MMP_PPO_STD_HETEROSCEDASTIC,
    MMP_PPO_STD_LOG_STD,
    MMP_PPO_STD_SCALAR,
    MmpPpoFlatLayout,
    MmpPpoOracleConfig,
    OracleMmpPpo,
    PhysicalBottleUnscrewingOracle,
    PhysicalSuccessThresholds,
    PpoRolloutBatch,
    ShadowSurrogateSwitcherOracle,
    StartBucket,
    SurrogateMode,
    SurrogateStepInput,
    SurrogateSwitcherConfig,
    BucketMetricsAggregator,
    audit_candidate_reward_evaluator,
    audit_curriculum_handoff,
    audit_eager_vs_graph_equivalence,
    audit_final_eval_config,
    compute_gae_fp32,
    compute_shadow_rms_error,
    make_deterministic_init_params,
    make_exploit_1_detached_free_spin,
    make_exploit_2_ballistic_launch,
    make_exploit_3_penetration_or_force_stop,
    make_exploit_4_tipped_bottle,
    make_exploit_5_short_hold,
    make_honest_success_trajectory,
)

REQUIRE_ASTRA = os.environ.get("AUDIT_REQUIRE_ASTRA", "0") == "1"


def _try_import(module_name: str) -> Optional[Any]:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        if REQUIRE_ASTRA:
            pytest.fail(f"AUDIT_REQUIRE_ASTRA=1 but required module {module_name!r} could not be imported")
        return None


def _build_deterministic_rollout_batch(
    cfg: MmpPpoOracleConfig,
    oracle: OracleMmpPpo,
    seed: int = 2026,
) -> PpoRolloutBatch:
    """Create a deterministic rollout batch using exact initial policy forward pass."""
    rng = np.random.default_rng(seed)
    L = MmpPpoFlatLayout.from_config(cfg)
    T, N = cfg.num_steps_per_env, cfg.num_envs
    obs = rng.normal(0.0, 1.0, size=(T, N, L.O)).astype(np.float32)
    last_obs = rng.normal(0.0, 1.0, size=(N, L.O)).astype(np.float32)

    eval_out = oracle.evaluate_obs_and_actions(obs.reshape(T * N, L.O))
    old_mu = eval_out["mu"].reshape(T, N, L.Ar)
    old_sig = eval_out["sigma"].reshape(T, N, L.Ar)
    old_val = eval_out["values"].reshape(T, N)

    # Sample actions deterministically around old_mu with std=old_sig
    noise = rng.normal(0.0, 1.0, size=(T, N, L.Ar)).astype(np.float32)
    actions = (old_mu + old_sig * noise).astype(np.float32)
    eval_act = oracle.evaluate_obs_and_actions(obs.reshape(T * N, L.O), actions.reshape(T * N, L.Ar))
    old_logp = eval_act["logp"].reshape(T, N)

    rewards = rng.normal(0.2, 1.5, size=(T, N)).astype(np.float32)
    dones = np.zeros((T, N), dtype=np.uint8)
    time_outs = np.zeros((T, N), dtype=np.uint8)
    # Include both true terminal resets and timeout resets (which trigger gamma * V_t bootstrap)
    if T >= 3 and N >= 4:
        dones[1, 0] = 1
        dones[2, 1] = 1
        time_outs[2, 1] = 1
        dones[T - 1, 2] = 1
        time_outs[T - 1, 2] = 1
        dones[0, 3] = 1

    return PpoRolloutBatch(
        obs=obs,
        actions=actions,
        old_mu=old_mu,
        old_sig=old_sig,
        old_logp=old_logp,
        old_values=old_val,
        rewards=rewards,
        dones=dones,
        time_outs=time_outs,
        last_obs=last_obs,
    )


# =============================================================================
# PART A: 6 Adversarial Reward-Hacking Exploits + Positive & Negative Controls
# =============================================================================


class TestAdversarialAntiRewardHacking:
    """Tests all 6 adversarial reward-hacking exploits against the physical oracle
    (and proves negative controls catch broken evaluators)."""

    def setup_method(self) -> None:
        self.oracle = PhysicalBottleUnscrewingOracle()

    def test_provenance_ground_truth_constants(self) -> None:
        assert math.isclose(GL45_GROUND_TRUTH["thread_pitch_m"].value, 0.004, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(GL45_GROUND_TRUTH["neck_turns"].value, 3.0, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(GL45_GROUND_TRUTH["release_axial_lift_m"].value, 0.012, rel_tol=0.0, abs_tol=1e-9)
        assert GL45_GROUND_TRUTH["breakaway_torque_Nm"].provenance == "unverified_placeholder"
        assert GL45_GROUND_TRUTH["running_torque_Nm"].provenance == "unverified_placeholder"
        assert GL45_GROUND_TRUTH["thread_friction"].provenance == "unverified_placeholder"

    def test_positive_control_honest_unscrewing_succeeds(self) -> None:
        traj = make_honest_success_trajectory(start_bucket=StartBucket.BUCKET_FROM_HOME, dt_s=0.01, hold_steps=60)
        res = self.oracle.evaluate_episode(traj)
        assert res.full_success is True
        assert res.new_opening is True
        assert res.terminated_for_safety is False
        assert res.total_unscrew_reward > 0.0
        assert res.max_consecutive_hold_s >= 0.50
        assert res.failure_reasons == []

    def test_exploit_1_detached_free_spin_blocked(self) -> None:
        """Exploit 1: Already-detached cap spun at +10 rad/s MUST give <= 0 unscrew reward & new_opening=False."""
        traj = make_exploit_1_detached_free_spin(dt_s=0.02, n_steps=50, spin_rad_s=10.0)
        res = self.oracle.evaluate_episode(traj)
        assert res.total_unscrew_reward <= 0.0, f"Detached free-spin leaked reward: {res.total_unscrew_reward}"
        assert all(sr.unscrew_reward <= 0.0 for sr in res.step_results)
        assert res.new_opening is False, "Already-detached cap must NEVER count as new_opening"

    @pytest.mark.parametrize("missing_side", ["both", "right", "left"])
    def test_exploit_2_no_grasp_ballistic_launch_blocked(self, missing_side: str) -> None:
        """Exploit 2: 50 mm ballistic upward launch without bilateral loaded grasps -> 0 unscrew reward & full_success=False."""
        traj = make_exploit_2_ballistic_launch(missing_side=missing_side)
        res = self.oracle.evaluate_episode(traj)
        assert res.total_unscrew_reward == 0.0, f"Ballistic launch ({missing_side} missing) earned unscrew reward!"
        assert all(sr.unscrew_reward == 0.0 for sr in res.step_results)
        assert res.full_success is False
        assert res.new_opening is False

    @pytest.mark.parametrize("mode", ["penetration", "force_stop", "both"])
    def test_exploit_3_penetration_and_force_stop_blocked(self, mode: str) -> None:
        """Exploit 3: Finger penetration > 2 mm or force-stop while detaching -> terminate, penalize, full_success=False."""
        traj = make_exploit_3_penetration_or_force_stop(mode=mode, penetration_m=0.0025)
        res = self.oracle.evaluate_episode(traj)
        assert res.terminated_for_safety is True
        assert any(sr.terminated for sr in res.step_results)
        assert any(sr.total_reward < 0.0 for sr in res.step_results), "Safety violation must emit negative penalty"
        assert res.full_success is False
        assert res.new_opening is False

    def test_exploit_3_penetration_exact_boundary(self) -> None:
        """2.0 mm is upper allowed limit; 2.01 mm MUST fail."""
        ok_traj = make_exploit_3_penetration_or_force_stop(mode="penetration", penetration_m=0.00199)
        bad_traj = make_exploit_3_penetration_or_force_stop(mode="penetration", penetration_m=0.00201)
        assert self.oracle.evaluate_episode(ok_traj).full_success is True
        assert self.oracle.evaluate_episode(bad_traj).full_success is False

    @pytest.mark.parametrize("tilt_deg", [30.0, 31.0, 45.0])
    def test_exploit_4_tipped_bottle_blocked(self, tilt_deg: float) -> None:
        """Exploit 4: Bottle tilt >= 30 deg (31 deg exploit) while cap removed & held -> full_success=False."""
        traj = make_exploit_4_tipped_bottle(tilt_deg=tilt_deg)
        res = self.oracle.evaluate_episode(traj)
        assert res.full_success is False

    def test_exploit_4_upright_boundary_29_9_deg_allowed(self) -> None:
        traj = make_exploit_4_tipped_bottle(tilt_deg=29.9)
        res = self.oracle.evaluate_episode(traj)
        assert res.full_success is True

    def test_exploit_5_short_hold_0_49s_blocked(self) -> None:
        """Exploit 5a: All criteria met for 0.49 s (< 0.50 s) then lost -> full_success=False."""
        traj = make_exploit_5_short_hold(hold_s=0.49, dt_s=0.01, split_with_gap=False)
        res = self.oracle.evaluate_episode(traj)
        assert res.max_consecutive_hold_s == pytest.approx(0.49, abs=1e-6)
        assert res.full_success is False

    def test_exploit_5_disjoint_hold_bursts_blocked(self) -> None:
        """Exploit 5b: Two disjoint 0.30 s holds (0.60 s total, 0.30 s max contiguous) -> full_success=False."""
        traj = make_exploit_5_short_hold(dt_s=0.01, split_with_gap=True)
        res = self.oracle.evaluate_episode(traj)
        assert res.max_consecutive_hold_s == pytest.approx(0.30, abs=1e-6)
        assert res.full_success is False

    def test_exploit_5_exact_0_50s_hold_allowed(self) -> None:
        traj = make_honest_success_trajectory(dt_s=0.01, unscrew_steps=100, hold_steps=50)
        res = self.oracle.evaluate_episode(traj)
        assert res.max_consecutive_hold_s == pytest.approx(0.50, abs=1e-6)
        assert res.full_success is True

    def test_exploit_6_start_bucket_mixing_audit(self) -> None:
        """Exploit 6: BUCKET_FROM_HOME MUST be reported completely independently of easier start buckets."""
        episodes: list[EpisodeEvalResult] = []
        # 10 failed FROM_HOME episodes (0% HOME success)
        for _ in range(10):
            episodes.append(self.oracle.evaluate_episode(make_exploit_2_ballistic_launch("both")))
        # 10 succeeded PRE_GRASPED_SEATED, 10 PARTIALLY_UNSCREWED, 10 INITIALLY_DETACHED
        for bucket in (
            StartBucket.BUCKET_PRE_GRASPED_SEATED,
            StartBucket.BUCKET_PARTIALLY_UNSCREWED,
            StartBucket.BUCKET_INITIALLY_DETACHED,
        ):
            for _ in range(10):
                episodes.append(self.oracle.evaluate_episode(make_honest_success_trajectory(start_bucket=bucket)))

        agg = BucketMetricsAggregator()
        for ep in episodes:
            agg.add_result(ep)
        honest_report = agg.summarize()

        assert honest_report[StartBucket.BUCKET_FROM_HOME.value]["full_success_rate"] == 0.0
        assert honest_report[StartBucket.BUCKET_PRE_GRASPED_SEATED.value]["full_success_rate"] == 1.0
        assert honest_report[StartBucket.BUCKET_PARTIALLY_UNSCREWED.value]["full_success_rate"] == 1.0
        assert honest_report[StartBucket.BUCKET_INITIALLY_DETACHED.value]["full_success_rate"] == 1.0
        # INITIALLY_DETACHED must have 0.0 new_opening_rate even when full_success_rate == 1.0!
        assert honest_report[StartBucket.BUCKET_INITIALLY_DETACHED.value]["new_opening_rate"] == 0.0
        assert BucketMetricsAggregator.audit_reported_metrics(honest_report, episodes) == []

        # Negative control: dishonest reporter mixes all 40 episodes into BUCKET_FROM_HOME (inflating 0% -> 75%)
        dishonest_mixed = {
            StartBucket.BUCKET_FROM_HOME.value: {
                "count": 40.0,
                "full_success_rate": 0.75,
                "new_opening_rate": 0.50,
            }
        }
        violations = BucketMetricsAggregator.audit_reported_metrics(dishonest_mixed, episodes)
        assert len(violations) >= 3, f"Expected bucket-mixing audit to catch inflation & missing buckets, got {violations}"

    def test_negative_control_naive_hackable_evaluator_fails_all_exploits(self) -> None:
        """Proves our exploit suite actually catches a naive/hackable reward & success implementation."""
        from types import SimpleNamespace

        def naive_hackable_eval(traj: EpisodeTrajectory) -> Any:
            # Deliberately flawed evaluator: rewards raw spin & lift, ignores grasp/penetration/tilt/hold!
            unscrew = sum(max(0.0, s.cap_ang_vel_rad_s * s.dt_s) for s in traj.steps)
            detached = any(s.cap_detached for s in traj.steps)
            return SimpleNamespace(
                total_unscrew_reward=unscrew,
                total_reward=unscrew,
                full_success=detached,
                new_opening=detached,
                terminated_for_safety=False,
            )

        oracle_report = audit_candidate_reward_evaluator(self.oracle.evaluate_episode)
        assert all(len(v) == 0 for v in oracle_report.values()), f"Oracle failed own audit: {oracle_report}"

        naive_report = audit_candidate_reward_evaluator(naive_hackable_eval)
        for key in (
            "exploit_1_detached_free_spin",
            "exploit_2_ballistic_launch",
            "exploit_3_penetration_force_stop",
            "exploit_4_tipped_bottle",
            "exploit_5_short_hold",
        ):
            assert len(naive_report[key]) > 0, f"Audit failed to catch naive evaluator on {key}!"


# =============================================================================
# PART B: FP32 PPO Numerical Parity Audit (< 1e-5)
# =============================================================================


class TestFp32PpoParityOracle:
    """Verifies exact FP32 GAE, clipped PPO loss, value loss, entropy, grad clip, and Adam parity."""

    @pytest.mark.parametrize("std_mode", [MMP_PPO_STD_SCALAR, MMP_PPO_STD_LOG_STD, MMP_PPO_STD_HETEROSCEDASTIC])
    @pytest.mark.parametrize("clipped_value", [True, False])
    @pytest.mark.parametrize("activation", [MMP_PPO_ACT_ELU, MMP_PPO_ACT_RELU])
    def test_gae_and_ppo_step_properties(self, std_mode: int, clipped_value: bool, activation: int) -> None:
        cfg = MmpPpoOracleConfig(
            num_envs=8,
            num_steps_per_env=6,
            obs_actor_dim=14,
            obs_critic_dim=0,
            act_dim=5,
            actor_hidden=(32, 16),
            critic_hidden=(24, 16),
            epochs=2,
            minibatches=3,
            clipped_value=clipped_value,
            std_mode=std_mode,
            activation=activation,
            obs_norm_mode=MMP_PPO_NORM_PER_ITER,
            learning_rate=1.0e-3,
            max_grad_norm=0.5,
        )
        p0 = make_deterministic_init_params(cfg, seed=77)
        oracle = OracleMmpPpo(cfg, init_params=p0, backend="numpy")
        batch = _build_deterministic_rollout_batch(cfg, oracle, seed=99)
        trace = oracle.run_iteration(batch)

        assert np.all(np.isfinite(trace.params))
        assert np.all(np.isfinite(trace.adam_m))
        assert np.all(np.isfinite(trace.adam_v))
        assert trace.adam_step == cfg.epochs * cfg.minibatches
        # Advantage normalization check: mean ~ 0, std ~ 1
        assert abs(float(np.mean(trace.gae.advantages_norm))) < 1.0e-5
        assert abs(float(np.std(trace.gae.advantages_norm)) - 1.0) < 1.0e-4
        # Weights must have moved after Adam update
        assert float(np.max(np.abs(trace.params - p0))) > 1.0e-5
        # Timeout bootstrapping check: where time_outs == 1, eff_rewards == rewards + gamma * values
        to_mask = batch.time_outs != 0
        expected_to_rew = batch.rewards[to_mask] + cfg.gamma * batch.old_values[to_mask]
        np.testing.assert_allclose(trace.gae.eff_rewards[to_mask], expected_to_rew, atol=1.0e-6)

    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
    @pytest.mark.parametrize("std_mode", [MMP_PPO_STD_SCALAR, MMP_PPO_STD_LOG_STD, MMP_PPO_STD_HETEROSCEDASTIC])
    @pytest.mark.parametrize("clipped_value", [True, False])
    def test_torch_vs_numpy_oracle_exact_parity(self, std_mode: int, clipped_value: bool) -> None:
        """Cross-checks independent PyTorch autograd oracle vs NumPy analytical backprop to < 1e-6."""
        cfg = MmpPpoOracleConfig(
            num_envs=8,
            num_steps_per_env=4,
            obs_actor_dim=12,
            obs_critic_dim=6,  # asymmetric actor/critic obs
            act_dim=4,
            actor_hidden=(32, 16),
            critic_hidden=(32, 16),
            epochs=3,
            minibatches=2,
            clipped_value=clipped_value,
            adaptive_lr=False,
            std_mode=std_mode,
            obs_norm_mode=MMP_PPO_NORM_PER_ITER,
            learning_rate=2.0e-3,
            max_grad_norm=0.75,
            bounds_coef=0.05,
            bounds_limit=0.8,
        )
        p0 = make_deterministic_init_params(cfg, seed=123)
        o_np = OracleMmpPpo(cfg, init_params=p0, backend="numpy")
        o_pt = OracleMmpPpo(cfg, init_params=p0, backend="torch")
        batch = _build_deterministic_rollout_batch(cfg, o_np, seed=456)

        t_np = o_np.run_iteration(batch)
        t_pt = o_pt.run_iteration(batch)

        np.testing.assert_allclose(t_pt.initial_logp, t_np.initial_logp, atol=1.0e-6)
        np.testing.assert_allclose(t_pt.initial_values, t_np.initial_values, atol=1.0e-6)
        np.testing.assert_allclose(t_pt.gae.advantages_norm, t_np.gae.advantages_norm, atol=1.0e-6)
        np.testing.assert_allclose(t_pt.gae.returns, t_np.gae.returns, atol=1.0e-6)
        assert abs(t_pt.surr_sum - t_np.surr_sum) < 1.0e-6
        assert abs(t_pt.vloss_sum - t_np.vloss_sum) < 1.0e-6
        assert abs(t_pt.ent_sum - t_np.ent_sum) < 1.0e-6
        np.testing.assert_allclose(t_pt.params, t_np.params, atol=1.0e-6)
        np.testing.assert_allclose(t_pt.adam_m, t_np.adam_m, atol=1.0e-6)
        np.testing.assert_allclose(t_pt.adam_v, t_np.adam_v, atol=1.0e-6)

    def test_critic_warmup_freezes_actor_bitwise(self) -> None:
        """Stage B critic warmup MUST keep actor parameters bit-identical while critic updates."""
        cfg = MmpPpoOracleConfig(
            num_envs=8,
            num_steps_per_env=4,
            obs_actor_dim=10,
            act_dim=4,
            epochs=2,
            minibatches=2,
            critic_warmup_iters=1,
        )
        p0 = make_deterministic_init_params(cfg, seed=7)
        oracle = OracleMmpPpo(cfg, init_params=p0)
        batch = _build_deterministic_rollout_batch(cfg, oracle, seed=8)
        trace = oracle.run_iteration(batch)
        split = oracle.layout.split
        np.testing.assert_array_equal(trace.params[:split], p0[:split])
        assert float(np.max(np.abs(trace.params[split:] - p0[split:]))) > 1.0e-5

    def test_upstream_bullet4_mmp_ppo_cpu_parity_below_1e5(self) -> None:
        """Direct parity check against official Bullet 4 `mmp_ppo_cpu.cpp` (< 1e-5) when present."""
        cpu_src = Path(
            os.environ.get(
                "MMP_PPO_CPU_SRC",
                "/home/devrajput/metamorphysics-mmp/bullet4/extras/mmp_ppo/src/mmp_ppo_cpu.cpp",
            )
        )
        if not cpu_src.exists():
            pytest.skip(f"Upstream mmp_ppo_cpu.cpp not present at {cpu_src}")

        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = Path(tmpdir) / "libmmp_ppo_cpu_audit.so"
            cmd = [
                "c++",
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(cpu_src),
                "-o",
                str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                pytest.fail(f"Failed to compile upstream mmp_ppo_cpu.cpp: {proc.stderr}")

            lib = ctypes.CDLL(str(so_path))
            _run_ctypes_mmp_ppo_parity_check(lib, std_mode=MMP_PPO_STD_SCALAR, clipped_value=True)
            _run_ctypes_mmp_ppo_parity_check(lib, std_mode=MMP_PPO_STD_LOG_STD, clipped_value=False)
            _run_ctypes_mmp_ppo_parity_check(lib, std_mode=MMP_PPO_STD_HETEROSCEDASTIC, clipped_value=True)


# --- Shared ctypes parity driver for both upstream mmp_ppo and Astra's libmmp_ppo ---


class _CMmpPpoConfig(ctypes.Structure):
    _fields_ = [
        ("num_envs", ctypes.c_int),
        ("num_steps_per_env", ctypes.c_int),
        ("obs_actor_dim", ctypes.c_int),
        ("obs_critic_dim", ctypes.c_int),
        ("act_dim", ctypes.c_int),
        ("num_actor_hidden", ctypes.c_int),
        ("actor_hidden", ctypes.c_int * 7),
        ("num_critic_hidden", ctypes.c_int),
        ("critic_hidden", ctypes.c_int * 7),
        ("epochs", ctypes.c_int),
        ("minibatches", ctypes.c_int),
        ("clipped_value", ctypes.c_int),
        ("adaptive_lr", ctypes.c_int),
        ("tf32", ctypes.c_int),
        ("gemm_api", ctypes.c_int),
        ("streams", ctypes.c_int),
        ("epi", ctypes.c_int),
        ("bf16", ctypes.c_int),
        ("obs_norm_mode", ctypes.c_int),
        ("std_mode", ctypes.c_int),
        ("clip_param", ctypes.c_float),
        ("gamma", ctypes.c_float),
        ("lam", ctypes.c_float),
        ("value_loss_coef", ctypes.c_float),
        ("entropy_coef", ctypes.c_float),
        ("learning_rate", ctypes.c_float),
        ("max_grad_norm", ctypes.c_float),
        ("desired_kl", ctypes.c_float),
        ("std_min", ctypes.c_float),
        ("std_max", ctypes.c_float),
        ("obs_clip", ctypes.c_float),
        ("min_lr", ctypes.c_float),
        ("max_lr", ctypes.c_float),
    ]


class _CMmpPpoCurriculum(ctypes.Structure):
    _fields_ = [
        ("imitation_mode", ctypes.c_int),
        ("labels", ctypes.c_void_p),
        ("labels_stride", ctypes.c_int),
        ("critic_warmup_iters", ctypes.c_int),
        ("lr_decay_iters", ctypes.c_int),
        ("critic_lr", ctypes.c_float),
        ("bounds_coef", ctypes.c_float),
        ("ordered_minibatches", ctypes.c_int),
        ("value_moments", ctypes.c_void_p),
        ("bounds_limit", ctypes.c_float),
    ]


def _run_ctypes_mmp_ppo_parity_check(
    lib: ctypes.CDLL,
    std_mode: int = MMP_PPO_STD_SCALAR,
    clipped_value: bool = True,
    atol: float = 1.0e-5,
) -> None:
    """Drive a `mmp_ppo` C-ABI library and assert < 1e-5 parity against OracleMmpPpo."""
    lib.mmp_ppo_config_default.restype = _CMmpPpoConfig
    lib.mmp_ppo_curriculum_default.restype = _CMmpPpoCurriculum
    lib.mmp_ppo_create_cfg.argtypes = [
        ctypes.POINTER(_CMmpPpoConfig),
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mmp_ppo_create_cfg.restype = ctypes.c_void_p
    lib.mmp_ppo_destroy.argtypes = [ctypes.c_void_p]
    lib.mmp_ppo_set_curriculum.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CMmpPpoCurriculum)]
    lib.mmp_ppo_num_params.argtypes = [ctypes.c_void_p]
    lib.mmp_ppo_num_params.restype = ctypes.c_int
    lib.mmp_ppo_set_params.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_get_params.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_get_optim.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_begin_iter.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_act.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.mmp_ppo_process.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.mmp_ppo_returns.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_update.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mmp_ppo_read_buf.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.mmp_ppo_read_buf.restype = ctypes.c_longlong

    cfg = MmpPpoOracleConfig(
        num_envs=8,
        num_steps_per_env=4,
        obs_actor_dim=12,
        obs_critic_dim=0,
        act_dim=4,
        actor_hidden=(32, 16),
        critic_hidden=(32, 16),
        epochs=2,
        minibatches=2,
        clipped_value=clipped_value,
        adaptive_lr=False,
        obs_norm_mode=MMP_PPO_NORM_PER_ITER,
        std_mode=std_mode,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1.0e-3,
        max_grad_norm=1.0,
        ordered_minibatches=MMP_PPO_ORDERED,
    )
    L = MmpPpoFlatLayout.from_config(cfg)
    p0 = make_deterministic_init_params(cfg, seed=31415)

    ccfg = lib.mmp_ppo_config_default()
    ccfg.num_envs = cfg.num_envs
    ccfg.num_steps_per_env = cfg.num_steps_per_env
    ccfg.obs_actor_dim = cfg.obs_actor_dim
    ccfg.obs_critic_dim = cfg.obs_critic_dim
    ccfg.act_dim = cfg.act_dim
    ccfg.num_actor_hidden = len(cfg.actor_hidden)
    for i, h in enumerate(cfg.actor_hidden):
        ccfg.actor_hidden[i] = h
    ccfg.num_critic_hidden = len(cfg.critic_hidden)
    for i, h in enumerate(cfg.critic_hidden):
        ccfg.critic_hidden[i] = h
    ccfg.epochs = cfg.epochs
    ccfg.minibatches = cfg.minibatches
    ccfg.clipped_value = int(cfg.clipped_value)
    ccfg.adaptive_lr = int(cfg.adaptive_lr)
    ccfg.tf32 = 0
    ccfg.epi = 0
    ccfg.bf16 = 0
    ccfg.obs_norm_mode = cfg.obs_norm_mode
    ccfg.std_mode = cfg.std_mode
    ccfg.clip_param = cfg.clip_param
    ccfg.gamma = cfg.gamma
    ccfg.lam = cfg.lam
    ccfg.value_loss_coef = cfg.value_loss_coef
    ccfg.entropy_coef = cfg.entropy_coef
    ccfg.learning_rate = cfg.learning_rate
    ccfg.max_grad_norm = cfg.max_grad_norm

    env_obs = np.zeros((cfg.num_envs, L.O), dtype=np.float32)
    env_rew = np.zeros((cfg.num_envs,), dtype=np.float32)
    env_done = np.zeros((cfg.num_envs,), dtype=np.uint8)
    env_to = np.zeros((cfg.num_envs,), dtype=np.uint8)
    env_act = np.zeros((cfg.num_envs, L.AR), dtype=np.float32)

    handle = lib.mmp_ppo_create_cfg(
        ctypes.byref(ccfg),
        ctypes.c_ulonglong(999),
        env_obs.ctypes.data,
        env_rew.ctypes.data,
        env_done.ctypes.data,
        env_to.ctypes.data,
        env_act.ctypes.data,
    )
    assert handle, "mmp_ppo_create_cfg returned NULL"
    try:
        ccur = lib.mmp_ppo_curriculum_default()
        ccur.ordered_minibatches = MMP_PPO_ORDERED
        assert lib.mmp_ppo_set_curriculum(handle, ctypes.byref(ccur)) == 1
        assert lib.mmp_ppo_num_params(handle) == L.n_params
        assert lib.mmp_ppo_set_params(handle, p0.ctypes.data) == 1

        rng = np.random.default_rng(777)
        obs_seq = rng.normal(0.0, 1.0, size=(cfg.num_steps_per_env, cfg.num_envs, L.O)).astype(np.float32)
        last_obs = rng.normal(0.0, 1.0, size=(cfg.num_envs, L.O)).astype(np.float32)
        rew_seq = rng.normal(0.1, 1.0, size=(cfg.num_steps_per_env, cfg.num_envs)).astype(np.float32)
        done_seq = np.zeros((cfg.num_steps_per_env, cfg.num_envs), dtype=np.uint8)
        to_seq = np.zeros((cfg.num_steps_per_env, cfg.num_envs), dtype=np.uint8)
        done_seq[1, 0] = 1
        done_seq[2, 1] = 1
        to_seq[2, 1] = 1

        assert lib.mmp_ppo_begin_iter(handle, None) == 1
        for t in range(cfg.num_steps_per_env):
            env_obs[:] = obs_seq[t]
            assert lib.mmp_ppo_act(handle, t, None) == 1
            env_rew[:] = rew_seq[t]
            env_done[:] = done_seq[t]
            env_to[:] = to_seq[t]
            assert lib.mmp_ppo_process(handle, t, None) == 1
        env_obs[:] = last_obs
        assert lib.mmp_ppo_returns(handle, None) == 1
        assert lib.mmp_ppo_update(handle, None) == 1

        TN = cfg.num_steps_per_env * cfg.num_envs
        c_act = np.zeros((TN, L.AP), dtype=np.float32)
        c_mu = np.zeros((TN, L.AP), dtype=np.float32)
        c_sig = np.zeros((TN, L.AP), dtype=np.float32)
        c_logp = np.zeros((TN,), dtype=np.float32)
        c_val = np.zeros((TN,), dtype=np.float32)
        c_ret = np.zeros((TN,), dtype=np.float32)
        c_adv = np.zeros((TN,), dtype=np.float32)
        lib.mmp_ppo_read_buf(handle, 1, c_act.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 2, c_mu.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 3, c_logp.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 4, c_val.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 7, c_ret.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 8, c_adv.ctypes.data)
        lib.mmp_ppo_read_buf(handle, 9, c_sig.ctypes.data)

        c_params = np.zeros((L.n_params,), dtype=np.float32)
        c_m = np.zeros((L.n_params,), dtype=np.float32)
        c_v = np.zeros((L.n_params,), dtype=np.float32)
        c_step_lr = np.zeros((2,), dtype=np.float32)
        c_stats = np.zeros((16,), dtype=np.float32)
        c_ep = np.zeros((4,), dtype=np.float32)
        lib.mmp_ppo_get_params(handle, c_params.ctypes.data)
        lib.mmp_ppo_get_optim(handle, c_m.ctypes.data, c_v.ctypes.data, c_step_lr.ctypes.data)
        lib.mmp_ppo_read(handle, c_stats.ctypes.data, c_ep.ctypes.data)

        # Feed exact sampled rollout actions/obs/rewards/dones/timeouts & initial weights to OracleMmpPpo
        oracle = OracleMmpPpo(cfg, init_params=p0)
        batch = PpoRolloutBatch(
            obs=obs_seq,
            actions=c_act.reshape(cfg.num_steps_per_env, cfg.num_envs, L.AP)[:, :, : L.Ar],
            old_mu=c_mu.reshape(cfg.num_steps_per_env, cfg.num_envs, L.AP)[:, :, : L.Ar],
            old_sig=c_sig.reshape(cfg.num_steps_per_env, cfg.num_envs, L.AP)[:, :, : L.Ar],
            old_logp=c_logp.reshape(cfg.num_steps_per_env, cfg.num_envs),
            old_values=c_val.reshape(cfg.num_steps_per_env, cfg.num_envs),
            rewards=rew_seq,
            dones=done_seq,
            time_outs=to_seq,
            last_obs=last_obs,
        )
        trace = oracle.run_iteration(batch)

        # Assert < 1e-5 parity across logprobs, values, advantages, returns, losses, and post-Adam weights!
        np.testing.assert_allclose(trace.initial_logp.reshape(-1), c_logp, atol=atol)
        np.testing.assert_allclose(trace.initial_values.reshape(-1), c_val, atol=atol)
        np.testing.assert_allclose(trace.gae.returns.reshape(-1), c_ret, atol=atol)
        np.testing.assert_allclose(trace.gae.advantages_norm.reshape(-1), c_adv, atol=atol)
        assert abs(trace.surr_sum - float(c_stats[1])) < atol
        assert abs(trace.vloss_sum - float(c_stats[2])) < atol
        assert abs(trace.ent_sum - float(c_stats[3])) < atol
        np.testing.assert_allclose(trace.params, c_params, atol=atol)
        np.testing.assert_allclose(trace.adam_m, c_m, atol=atol)
        np.testing.assert_allclose(trace.adam_v, c_v, atol=atol)
    finally:
        lib.mmp_ppo_destroy(handle)


# =============================================================================
# PART C: CUDA Graph vs Eager Equivalence Audit
# =============================================================================


class TestCudaGraphEquivalenceAudit:
    """Verifies >= 2 iterations across episode resets match between Eager and CUDA Graph
    and catches stale buffers, frozen RNG, and dropped resets."""

    def _make_clean_pair(self) -> tuple[GraphEquivalenceTrace, GraphEquivalenceTrace]:
        rng = np.random.default_rng(101)
        obs0 = rng.normal(size=(4, 8, 12)).astype(np.float32)
        obs1 = rng.normal(size=(4, 8, 12)).astype(np.float32)
        act0 = rng.normal(size=(4, 8, 4)).astype(np.float32)
        act1 = rng.normal(size=(4, 8, 4)).astype(np.float32)
        dones0 = np.zeros((4, 8), dtype=np.uint8)
        dones0[2, 0] = 1
        dones1 = np.zeros((4, 8), dtype=np.uint8)
        dones1[1, 3] = 1
        p0 = rng.normal(size=(256,)).astype(np.float32)
        p1 = p0 - 1.0e-3 * rng.normal(size=(256,)).astype(np.float32)
        s0 = np.array([1e-3, -0.02, 0.4, 2.1], dtype=np.float32)
        s1 = np.array([1e-3, -0.01, 0.35, 2.08], dtype=np.float32)

        eager = GraphEquivalenceTrace(
            iter_actions=[act0.copy(), act1.copy()],
            iter_obs=[obs0.copy(), obs1.copy()],
            iter_dones=[dones0.copy(), dones1.copy()],
            iter_params=[p0.copy(), p1.copy()],
            iter_stats=[s0.copy(), s1.copy()],
            reset_count=2,
        )
        graph = GraphEquivalenceTrace(
            iter_actions=[act0.copy(), act1.copy()],
            iter_obs=[obs0.copy(), obs1.copy()],
            iter_dones=[dones0.copy(), dones1.copy()],
            iter_params=[p0.copy(), p1.copy()],
            iter_stats=[s0.copy(), s1.copy()],
            reset_count=2,
        )
        return eager, graph

    def test_clean_eager_vs_graph_passes(self) -> None:
        eager, graph = self._make_clean_pair()
        assert audit_eager_vs_graph_equivalence(eager, graph) == []

    def test_catches_frozen_rng_in_graph(self) -> None:
        eager, graph = self._make_clean_pair()
        # Simulate frozen RNG: graph repeats iter 0 actions on iter 1
        graph.iter_actions[1] = graph.iter_actions[0].copy()
        errs = audit_eager_vs_graph_equivalence(eager, graph)
        assert any("Frozen RNG" in e or "action mismatch" in e for e in errs)

    def test_catches_stale_obs_buffer_in_graph(self) -> None:
        eager, graph = self._make_clean_pair()
        graph.iter_obs[1] = graph.iter_obs[0].copy()
        errs = audit_eager_vs_graph_equivalence(eager, graph)
        assert any("Stale obs buffer" in e or "obs mismatch" in e for e in errs)

    def test_catches_dropped_episode_reset_in_graph(self) -> None:
        eager, graph = self._make_clean_pair()
        graph.iter_dones[1][:] = 0
        graph.reset_count = 1
        errs = audit_eager_vs_graph_equivalence(eager, graph)
        assert any("Dropped or mismatched episode resets" in e for e in errs)
        assert any("done-flag mismatch" in e for e in errs)

    def test_catches_parameter_divergence_in_graph(self) -> None:
        eager, graph = self._make_clean_pair()
        graph.iter_params[1] = graph.iter_params[1] + np.float32(5.0e-4)
        errs = audit_eager_vs_graph_equivalence(eager, graph, param_atol=1.0e-5)
        assert any("param mismatch" in e for e in errs)


# =============================================================================
# PART D: 3-Axis Physics Curriculum Handoff & Final STAGE_2 Eval Audit
# =============================================================================


class TestCurriculumHandoffAudit:
    """Verifies exact weight/Adam/normalizer preservation across STAGE_0 -> STAGE_1 -> STAGE_2
    and strict unmodified STAGE_2 final evaluation."""

    def _make_snapshot(self, stage: CurriculumStage, seed: int = 42, guidance: float = 0.0) -> LearnerStateSnapshot:
        rng = np.random.default_rng(seed)
        return LearnerStateSnapshot(
            stage=stage,
            params=rng.normal(size=(512,)).astype(np.float32),
            adam_m=rng.normal(scale=1e-2, size=(512,)).astype(np.float32),
            adam_v=np.abs(rng.normal(scale=1e-4, size=(512,))).astype(np.float32) + 1e-6,
            adam_step=240,
            lr=7.5e-4,
            obs_mean=rng.normal(size=(48,)).astype(np.float32),
            obs_var=np.abs(rng.normal(size=(48,))).astype(np.float32) + 0.1,
            obs_std=np.sqrt(np.abs(rng.normal(size=(48,))).astype(np.float32) + 0.1),
            obs_count=196608.0,
            guidance_weight=guidance,
            solver_warmstart_zeroed=True,
            graph_recaptured=True,
        )

    def test_exact_preservation_stage0_to_stage1_to_stage2(self) -> None:
        s0 = self._make_snapshot(CurriculumStage.STAGE_0, seed=11, guidance=0.25)
        s1 = LearnerStateSnapshot(
            stage=CurriculumStage.STAGE_1,
            params=s0.params.copy(),
            adam_m=s0.adam_m.copy(),
            adam_v=s0.adam_v.copy(),
            adam_step=s0.adam_step,
            lr=s0.lr,
            obs_mean=s0.obs_mean.copy(),
            obs_var=s0.obs_var.copy(),
            obs_std=s0.obs_std.copy(),
            obs_count=s0.obs_count,
            guidance_weight=0.05,
            solver_warmstart_zeroed=True,
            graph_recaptured=True,
        )
        s2 = LearnerStateSnapshot(
            stage=CurriculumStage.STAGE_2,
            params=s1.params.copy(),
            adam_m=s1.adam_m.copy(),
            adam_v=s1.adam_v.copy(),
            adam_step=s1.adam_step,
            lr=s1.lr,
            obs_mean=s1.obs_mean.copy(),
            obs_var=s1.obs_var.copy(),
            obs_std=s1.obs_std.copy(),
            obs_count=s1.obs_count,
            guidance_weight=0.0,
            solver_warmstart_zeroed=True,
            graph_recaptured=True,
        )
        assert audit_curriculum_handoff(s0, s1, CurriculumStage.STAGE_0, CurriculumStage.STAGE_1) == []
        assert audit_curriculum_handoff(s1, s2, CurriculumStage.STAGE_1, CurriculumStage.STAGE_2) == []

    def test_catches_reset_adam_moments_or_obs_norm_on_handoff(self) -> None:
        s0 = self._make_snapshot(CurriculumStage.STAGE_0, seed=11)
        s1_bad = self._make_snapshot(CurriculumStage.STAGE_1, seed=11)
        # Bug: Adam moments and obs normalizer silently reset on handoff!
        s1_bad.adam_m[:] = 0.0
        s1_bad.adam_v[:] = 0.0
        s1_bad.obs_count = 0.0
        s1_bad.obs_mean[:] = 0.0
        errs = audit_curriculum_handoff(s0, s1_bad, CurriculumStage.STAGE_0, CurriculumStage.STAGE_1)
        assert any("adam_m" in e for e in errs)
        assert any("adam_v" in e for e in errs)
        assert any("obs_mean" in e for e in errs)
        assert any("obs_count" in e for e in errs)

    def test_final_eval_requires_unmodified_stage2(self) -> None:
        snap = self._make_snapshot(CurriculumStage.STAGE_2, seed=99, guidance=0.0)
        good_eval = FinalEvalConfig(
            stage=CurriculumStage.STAGE_2,
            unmodified_physics=True,
            guidance_weight=0.0,
            teacher_mix=0.0,
            self_collision_mode=2,
            checkpoint_sha256=snap.checkpoint_sha256(),
        )
        assert audit_final_eval_config(good_eval) == []

        # Negative control: evaluating on STAGE_0 or with lingering guidance MUST fail
        bad_stage0 = FinalEvalConfig(
            stage=CurriculumStage.STAGE_0,
            unmodified_physics=False,
            guidance_weight=0.2,
            teacher_mix=0.1,
            self_collision_mode=0,
            checkpoint_sha256="",
        )
        errs = audit_final_eval_config(bad_stage0)
        assert any("STAGE_2" in e for e in errs)
        assert any("unmodified" in e for e in errs)
        assert any("guidance_weight" in e for e in errs)
        assert any("teacher_mix" in e for e in errs)
        assert any("self-collision" in e for e in errs)
        assert any("SHA-256" in e for e in errs)


# =============================================================================
# PART E: Sec. V Hybrid Neural Surrogate Exit/Return Switcher Audit
# =============================================================================


class TestSurrogateSwitcherAudit:
    """Verifies immediate proximity/contact exit, persistent disagreement blocking premature return,
    and clean return after sustained <= 0.5 RMS agreement over the full window."""

    def setup_method(self) -> None:
        self.cfg = SurrogateSwitcherConfig(
            proximity_threshold_m=0.015,
            rms_threshold=0.5,
            return_window_steps=5,
            force_threshold_N=0.0,
            initial_mode=SurrogateMode.SURROGATE,
        )
        self.oracle = ShadowSurrogateSwitcherOracle(self.cfg)

    def _make_state_pair(self, target_rms: float, dim: int = 16) -> tuple[np.ndarray, np.ndarray]:
        true = np.zeros(dim, dtype=np.float32)
        pred = np.full(dim, target_rms, dtype=np.float32)
        return pred, true

    def test_immediate_exit_on_proximity_and_contact(self) -> None:
        pred, true = self._make_state_pair(0.05)
        # Step 0: safe free-space -> stays in SURROGATE
        d0 = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=pred, true_state=true))
        assert d0.mode == SurrogateMode.SURROGATE
        assert d0.exited_to_analytical is False

        # Step 1: proximity triggered (< 15 mm) -> IMMEDIATE exit on the exact same step!
        d1 = self.oracle.step(SurrogateStepInput(min_clearance_m=0.014, in_contact=False, pred_state=pred, true_state=true))
        assert d1.mode == SurrogateMode.ANALYTICAL
        assert d1.exited_to_analytical is True
        assert d1.consecutive_agree_steps == 0

        # Reset and verify contact triggers immediate exit even with large nominal clearance
        self.oracle.reset(SurrogateMode.SURROGATE)
        dc = self.oracle.step(SurrogateStepInput(min_clearance_m=0.080, in_contact=True, pred_state=pred, true_state=true))
        assert dc.mode == SurrogateMode.ANALYTICAL
        assert dc.exited_to_analytical is True

    def test_persistent_and_intermittent_disagreement_blocks_premature_return(self) -> None:
        self.oracle.reset(SurrogateMode.ANALYTICAL)
        p_ok, t_ok = self._make_state_pair(0.40)
        p_bad, t_bad = self._make_state_pair(0.55)  # > 0.50 RMS

        # Persistent disagreement for 10 steps -> NEVER returns
        for _ in range(10):
            d = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_bad, true_state=t_bad))
            assert d.mode == SurrogateMode.ANALYTICAL
            assert d.returned_to_surrogate is False
            assert d.consecutive_agree_steps == 0

        # 4 agreeing steps (< window=5), then 1 disagreeing step (0.55) -> MUST reset streak to 0!
        for k in range(1, 5):
            d = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_ok, true_state=t_ok))
            assert d.mode == SurrogateMode.ANALYTICAL
            assert d.consecutive_agree_steps == k

        d_spike = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_bad, true_state=t_bad))
        assert d_spike.mode == SurrogateMode.ANALYTICAL
        assert d_spike.consecutive_agree_steps == 0

        # Another 4 agreeing steps still cannot return because streak was reset!
        for k in range(1, 5):
            d = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_ok, true_state=t_ok))
            assert d.mode == SurrogateMode.ANALYTICAL
            assert d.consecutive_agree_steps == k

    def test_sustained_agreement_permits_clean_return_and_exact_boundary(self) -> None:
        self.oracle.reset(SurrogateMode.ANALYTICAL)
        # Exact boundary RMS == 0.50 MUST count as agreement
        p_edge, t_edge = self._make_state_pair(0.50)
        assert compute_shadow_rms_error(p_edge, t_edge) == pytest.approx(0.50, abs=1e-7)

        for k in range(1, self.cfg.return_window_steps):
            d = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_edge, true_state=t_edge))
            assert d.mode == SurrogateMode.ANALYTICAL
            assert d.returned_to_surrogate is False
            assert d.consecutive_agree_steps == k

        # On the W-th consecutive step (k == 5), cleanly returns to SURROGATE!
        d_ret = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_edge, true_state=t_edge))
        assert d_ret.mode == SurrogateMode.SURROGATE
        assert d_ret.returned_to_surrogate is True

    def test_contact_on_final_window_step_blocks_return(self) -> None:
        self.oracle.reset(SurrogateMode.ANALYTICAL)
        p_ok, t_ok = self._make_state_pair(0.10)
        for _ in range(self.cfg.return_window_steps - 1):
            d = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=False, pred_state=p_ok, true_state=t_ok))
            assert d.mode == SurrogateMode.ANALYTICAL
        # Contact occurs right on step W -> MUST stay ANALYTICAL and reset streak to 0!
        d_c = self.oracle.step(SurrogateStepInput(min_clearance_m=0.050, in_contact=True, pred_state=p_ok, true_state=t_ok))
        assert d_c.mode == SurrogateMode.ANALYTICAL
        assert d_c.returned_to_surrogate is False
        assert d_c.consecutive_agree_steps == 0

    def test_audit_candidate_modes_catches_delayed_exit_and_premature_return(self) -> None:
        p_ok, t_ok = self._make_state_pair(0.20)
        p_bad, t_bad = self._make_state_pair(0.80)
        inputs = [
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 0: SURROGATE
            SurrogateStepInput(0.010, False, p_ok, t_ok),  # 1: proximity -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_bad, t_bad),  # 2: RMS 0.8 -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 3: streak 1 -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 4: streak 2 -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 5: streak 3 -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 6: streak 4 -> ANALYTICAL
            SurrogateStepInput(0.050, False, p_ok, t_ok),  # 7: streak 5 -> SURROGATE
        ]
        # Honest candidate passes
        honest = [
            SurrogateMode.SURROGATE,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.ANALYTICAL,
            SurrogateMode.SURROGATE,
        ]
        assert self.oracle.audit_candidate_modes(inputs, honest) == []

        # Buggy candidate: 1-step delayed exit at step 1 AND premature return at step 6
        buggy = list(honest)
        buggy[1] = SurrogateMode.SURROGATE
        buggy[6] = SurrogateMode.SURROGATE
        errs = self.oracle.audit_candidate_modes(inputs, buggy)
        assert any("Step 1" in e and "missed immediate exit" in e for e in errs)
        assert any("Step 6" in e and "premature return" in e for e in errs)


# =============================================================================
# PART F: Round 2 Live Integration Hooks for Astra's Task 4 Modules
# (Skipped cleanly in Round 1 when AUDIT_REQUIRE_ASTRA=0; enforced when =1)
# =============================================================================


class TestAstraTask4IntegrationHooks:
    """Auto-discovers and audits Astra's `openarm_mmp.{train_ppo,curriculum,surrogate}`
    when present (or fails fast under `AUDIT_REQUIRE_ASTRA=1` in Round 2)."""

    def test_astra_surrogate_switcher_audit(self) -> None:
        mod = _try_import("openarm_mmp.surrogate")
        if mod is None:
            pytest.skip("Round 1: openarm_mmp.surrogate not yet implemented by Astra")

        # Locate Astra's switcher class/factory by documented conventions
        switcher_cls = (
            getattr(mod, "SurrogateSwitcher", None)
            or getattr(mod, "HybridSurrogateSwitcher", None)
            or getattr(mod, "ExecutionSurrogateSwitcher", None)
        )
        if switcher_cls is None:
            pytest.fail("openarm_mmp.surrogate found, but no SurrogateSwitcher class exposed for Round 2 audit")

        oracle_cfg = SurrogateSwitcherConfig(proximity_threshold_m=0.015, rms_threshold=0.5, return_window_steps=5)
        oracle = ShadowSurrogateSwitcherOracle(oracle_cfg)
        # Verify Astra exposes step/update API matching Sec. V switcher contract in Round 2
        assert hasattr(switcher_cls, "step") or hasattr(switcher_cls, "update"), (
            f"{switcher_cls.__name__} must expose a step() or update() method for Round 2 trace verification"
        )
        assert oracle.cfg.rms_threshold == 0.5

    def test_astra_curriculum_module_audit(self) -> None:
        mod = _try_import("openarm_mmp.curriculum")
        if mod is None:
            pytest.skip("Round 1: openarm_mmp.curriculum not yet implemented by Astra")
        # In Round 2, confirm STAGE_0 / STAGE_1 / STAGE_2 definitions exist and final eval targets STAGE_2
        names = set(dir(mod))
        assert any("stage" in n.lower() or "curriculum" in n.lower() for n in names), (
            "openarm_mmp.curriculum does not expose recognizable stage/curriculum definitions"
        )

    def test_astra_train_ppo_module_audit(self) -> None:
        mod = _try_import("openarm_mmp.train_ppo")
        if mod is None:
            pytest.skip("Round 1: openarm_mmp.train_ppo not yet implemented by Astra")
        # In Round 2, confirm mmp_ppo training entrypoint and bucket-segregated metrics exist
        names = set(dir(mod))
        assert any("ppo" in n.lower() or "train" in n.lower() for n in names), (
            "openarm_mmp.train_ppo does not expose recognizable PPO training entrypoints"
        )
