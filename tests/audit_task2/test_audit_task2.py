"""Independent adversarial physics audit suite for Task 2 (OpenArm v1 + GL45 CUDA simulator).

Sections:
  1. Standalone Independent Physics Oracle Self-Verification (always runs, Round 1 & 2):
     - URDF topology, inertial positive-definiteness, left/right asymmetries, hand lumping.
     - CRBA mass matrix & RNEA inverse dynamics verified against independent Euler-Lagrange
       finite differences of L = T - U.
     - Mimic-coupled impulse response (G (G^T M G)^{-1} G^T vs Lagrange Schur complement).
     - Analytical rigid-body, DIN 168-1 GL45 helical thread, and Damiao MIT benchmarks.
  2. Live CUDA Simulator Adversarial Audit (runs against ``openarm_mmp.fast_sim.FastSim`` &
     ``bench_openarm`` when present; set ``AUDIT_REQUIRE_SIM=1`` in Round 2 to fail hard
     instead of skipping if simulator artifacts are missing):
     - FK parity across all 30 links (< 1e-4 m pos, < 1e-3 rad rot).
     - ABA free dynamics & contact-impulse response parity (< 1e-3).
     - Damiao MIT wire clamp (kd=12 == kd=5, kp=800 == kp=500) & 4.88 ms LPF lag.
     - Anti-reward-hack traps: unglued bottle tipping, 5 s resting stability (< 0.2 mm pen,
       < 0.5 mm drift), DIN 168-1 cap thread engagement/breakaway/4 mm pitch/3-turn release,
       and mimic-finger load coupling.
     - FP32 bitwise determinism, compute-sanitizer (memcheck/racecheck/synccheck/initcheck),
       and anti-fake-benchmark audit of ``bench_openarm`` under ``flock``.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from .oracle_openarm_physics import (
    ACTUATED_JOINT_ORDER_16,
    DAMIAO_KD_MAX,
    DAMIAO_KP_MAX,
    DAMIAO_LPF_TAU_S,
    DEFAULT_TABLE_Z_M,
    LEFT_MOVABLE_JOINTS,
    MOVABLE_JOINT_ORDER_18,
    MOVABLE_LINK_ORDER_18,
    RIGHT_MOVABLE_JOINTS,
    BallisticFreeFallBenchmark,
    CoulombSlidingBenchmark,
    CylinderTippingBenchmark,
    DamiaoActuatorOracle,
    GL45ThreadOracle,
    OpenArmOracle,
    quat_geodesic_error,
    quat_xyzw_to_rot,
    rot_geodesic_error,
    rot_to_quat_xyzw,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRE_SIM = os.environ.get("AUDIT_REQUIRE_SIM", "0").strip().lower() in ("1", "true", "yes")
COMPUTE_SANITIZER = os.environ.get("COMPUTE_SANITIZER", "/usr/local/cuda-12.3/bin/compute-sanitizer")


# ---------------------------------------------------------------------------
# Fixtures & Live Simulator Discovery Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def oracle() -> OpenArmOracle:
    return OpenArmOracle()


@pytest.fixture(scope="module")
def thread_oracle() -> GL45ThreadOracle:
    try:
        return GL45ThreadOracle.from_bottle_json()
    except FileNotFoundError:
        return GL45ThreadOracle()


@pytest.fixture(scope="module")
def damiao_oracle() -> DamiaoActuatorOracle:
    return DamiaoActuatorOracle()


def _import_fast_sim() -> Any:
    """Import ``FastSim`` from ``openarm_mmp.fast_sim``, skipping in Round 1 unless required."""
    try:
        from openarm_mmp.fast_sim import FastSim  # type: ignore[import-not-found]
    except Exception as exc:
        if REQUIRE_SIM:
            pytest.fail(f"AUDIT_REQUIRE_SIM=1 but could not import openarm_mmp.fast_sim.FastSim: {exc}")
        pytest.skip(f"Task 2 FastSim not available yet (Round 1): {exc}")
    return FastSim


def _create_fast_sim(num_envs: int, dt: float = 0.001, stage: int = 2, mode: int = 0) -> Any:
    FastSim = _import_fast_sim()
    try:
        return FastSim(num_envs, dt=dt, stage=stage, mode=mode)
    except Exception as exc:
        if REQUIRE_SIM:
            pytest.fail(f"AUDIT_REQUIRE_SIM=1 but FastSim(...) failed to initialize: {exc}")
        pytest.skip(f"FastSim runtime unavailable on this host: {exc}")


def _find_bench_binary() -> Optional[Path]:
    """Locate compiled ``bench_openarm`` executable if present."""
    env_bin = os.environ.get("OPENARM_BENCH_BIN")
    candidates = [
        Path(env_bin) if env_bin else None,
        REPO_ROOT / "build" / "src" / "sim" / "bench_openarm",
        REPO_ROOT / "build" / "bench_openarm",
        REPO_ROOT / "src" / "sim" / "build" / "bench_openarm",
    ]
    for cand in candidates:
        if cand is not None and cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _default_params_row(
    th: GL45ThreadOracle,
    table_mu: float = 0.6,
    pad_mu: float = 0.8,
    cap_mass: float = 0.015,
    table_z: float = DEFAULT_TABLE_Z_M,
    gravity: float = 9.81,
) -> np.ndarray:
    """Build a (10,) float32 params row matching FastSim's documented layout:
    [breakaway, running, seal_angle, damping, thread_mu, pad_mu, table_mu, cap_mass, table_z, gravity].
    """
    return np.array(
        [
            th.breakaway_torque_Nm,
            th.running_torque_Nm,
            th.seal_release_angle_rad,
            th.damping_Nm_s_per_rad,
            th.thread_friction,
            pad_mu,
            table_mu,
            cap_mass,
            table_z,
            gravity,
        ],
        dtype=np.float32,
    )


def _solve_arm_position_ik(
    oracle: OpenArmOracle,
    side: str,
    link_name: str,
    target_world_xyz: np.ndarray,
    q9_init: Optional[np.ndarray] = None,
    max_iters: int = 120,
    tol_m: float = 1e-4,
) -> np.ndarray:
    """Independent damped-least-squares position IK using our oracle's FK & Jacobian."""
    arm = oracle.left if side == "left" else oracle.right
    lo18, hi18 = oracle.joint_limits_18()
    lo = lo18[:9] if side == "left" else lo18[9:]
    hi = hi18[:9] if side == "left" else hi18[9:]
    q9 = (0.5 * (lo + hi)).copy() if q9_init is None else np.asarray(q9_init, dtype=np.float64).copy()
    q9[7] = 0.025
    q9[8] = 0.025
    target = np.asarray(target_world_xyz, dtype=np.float64)

    for _ in range(max_iters):
        q18 = np.zeros(18, dtype=np.float64)
        if side == "left":
            q18[:9] = q9
        else:
            q18[9:] = q9
        tf = oracle.forward_kinematics_all30(q18)[link_name]
        err = target - tf[:3, 3]
        if float(np.linalg.norm(err)) < tol_m:
            break
        _, J_lin = arm.link_jacobian(q9, link_name)
        J7 = J_lin[:, :7]  # solve with the 7 revolute arm joints
        dq7 = J7.T @ np.linalg.solve(J7 @ J7.T + 1e-4 * np.eye(3), err)
        q9[:7] = np.clip(q9[:7] + 0.5 * dq7, lo[:7] + 0.02, hi[:7] - 0.02)
    return q9


def _bottle_tilt_rad(pose7: np.ndarray) -> float:
    """Angle in radians between bottle local +Z axis and world +Z axis."""
    R = quat_xyzw_to_rot(pose7[3:7])
    z_up = float(R[2, 2])
    return float(math.acos(max(-1.0, min(1.0, z_up))))


# ===========================================================================
# SECTION 1: INDEPENDENT PHYSICS ORACLE SELF-VERIFICATION (ALWAYS RUNS)
# ===========================================================================


class TestIndependentOracleSelfVerification:
    """Self-verification of our independent URDF/CRBA/RNEA/analytical physics oracle."""

    def test_urdf_structure_inertials_and_asymmetries(self, oracle: OpenArmOracle) -> None:
        urdf = oracle.urdf
        assert urdf.robot_name == "openarm_v1"
        assert len(urdf.links) == 30, f"Expected 30 URDF links, got {len(urdf.links)}"
        assert len(urdf.joints) == 29, f"Expected 29 URDF joints, got {len(urdf.joints)}"

        movable = [j.name for j in urdf.joints if j.is_movable]
        assert len(movable) == 18
        assert set(movable) == set(MOVABLE_JOINT_ORDER_18)

        # Verify critical left/right URDF asymmetries that naive mirroring gets wrong
        lj7 = urdf.joint_by_name["left_joint_7"]
        rj7 = urdf.joint_by_name["right_joint_7"]
        np.testing.assert_allclose(lj7.axis, [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(rj7.axis, [0.0, +1.0, 0.0], atol=1e-12)

        lj2 = urdf.joint_by_name["left_joint_2"]
        rj2 = urdf.joint_by_name["right_joint_2"]
        assert lj2.rpy[0] < -1.5 and rj2.rpy[0] > +1.5
        assert lj2.lower < -3.0 and rj2.upper > +3.0

        # Verify mimic tags on finger_joint2
        lf2 = urdf.joint_by_name["left_finger_joint2"]
        rf2 = urdf.joint_by_name["right_finger_joint2"]
        assert lf2.mimic_joint == "left_finger_joint1" and lf2.mimic_multiplier == 1.0
        assert rf2.mimic_joint == "right_finger_joint1" and rf2.mimic_multiplier == 1.0

        # Verify hand (0.7 kg) is properly lumped onto link7 in both arm trees
        for arm, prefix in ((oracle.left, "left"), (oracle.right, "right")):
            link7_mass = urdf.link_by_name[f"{prefix}_link7"].mass
            hand_mass = urdf.link_by_name[f"{prefix}_hand"].mass
            assert math.isclose(hand_mass, 0.7, rel_tol=1e-9)
            lumped_mass = float(arm.nodes[6].lumped_spatial_inertia[3, 3])
            assert math.isclose(lumped_mass, link7_mass + hand_mass, rel_tol=1e-12), (
                f"{prefix}_hand mass was not lumped onto {prefix}_link7"
            )

        # Verify every massive link inertia tensor is symmetric & strictly positive definite
        for link in urdf.links:
            if link.mass > 0.0:
                I = link.inertia_com
                np.testing.assert_allclose(I, I.T, atol=1e-15)
                eigvals = np.linalg.eigvalsh(I)
                assert np.all(eigvals > 0.0), f"Non-PD inertia on link {link.name}: {eigvals}"

    def test_crba_rnea_euler_lagrange_parity(self, oracle: OpenArmOracle) -> None:
        rng = np.random.default_rng(20261229)
        q_samples = oracle.sample_random_q18(rng, n=8, enforce_mimic=False)
        gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)

        for idx in range(len(q_samples)):
            q18 = q_samples[idx]
            qd18 = rng.uniform(-2.0, 2.0, size=18)
            qdd18 = rng.uniform(-3.0, 3.0, size=18)

            for arm, sl in ((oracle.left, slice(0, 9)), (oracle.right, slice(9, 18))):
                q9, qd9, qdd9 = q18[sl], qd18[sl], qdd18[sl]

                # 1. CRBA mass matrix symmetry & strict positive definiteness
                M = arm.crba_mass_matrix(q9)
                np.testing.assert_allclose(M, M.T, atol=1e-14)
                eigvals = np.linalg.eigvalsh(M)
                assert np.all(eigvals > 0.0), f"{arm.side} M(q) not PD: min eig = {eigvals.min()}"

                # 2. Kinetic energy identity: 0.5 * qd^T M(q) qd == T_FK(q, qd)
                T_crba = 0.5 * float(qd9 @ M @ qd9)
                T_direct = arm.kinetic_energy(q9, qd9)
                assert abs(T_crba - T_direct) < 1e-12

                # 3. RNEA linearity: RNEA(q, qd, qdd) == M(q) qdd + RNEA(q, qd, 0)
                tau_full = arm.rnea_inverse_dynamics(q9, qd9, qdd9, gravity=gravity)
                C = arm.coriolis_and_gravity(q9, qd9, gravity=gravity)
                np.testing.assert_allclose(tau_full, M @ qdd9 + C, rtol=1e-12, atol=1e-12)

                # 4. Gravity torque == gradient of potential energy U(q)
                g_rnea = arm.gravity_torque(q9, gravity=gravity)
                eps = 1e-6
                g_fd = np.zeros(9, dtype=np.float64)
                for k in range(9):
                    e = np.zeros(9, dtype=np.float64)
                    e[k] = eps
                    g_fd[k] = (
                        arm.potential_energy(q9 + e, gravity=gravity)
                        - arm.potential_energy(q9 - e, gravity=gravity)
                    ) / (2.0 * eps)
                np.testing.assert_allclose(g_rnea, g_fd, rtol=1e-7, atol=1e-7)

                # 5. Full independent Euler-Lagrange residual check (on first 3 configs for speed)
                if idx < 3:
                    res = arm.euler_lagrange_residual(q9, qd9, qdd9, gravity=gravity, eps=1e-4)
                    assert res < 1e-6, f"{arm.side} Euler-Lagrange residual too high: {res:.3e}"

    def test_mimic_impulse_response_schur_identity(self, oracle: OpenArmOracle) -> None:
        rng = np.random.default_rng(4242)
        q18 = oracle.sample_random_q18(rng, n=1, enforce_mimic=True)[0]
        tf_all = oracle.forward_kinematics_all30(q18)

        for arm, sl, f2_link in (
            (oracle.left, slice(0, 9), "left_left_finger"),
            (oracle.right, slice(9, 18), "right_left_finger"),
        ):
            q9 = q18[sl]
            T_f2 = tf_all[f2_link]
            # Push along mimic finger's local +Y prismatic axis
            push_dir_w = T_f2[:3, :3] @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            imp = 0.05 * push_dir_w
            p_w = T_f2[:3, 3] + T_f2[:3, :3] @ np.array([0.0, 0.015, 0.03], dtype=np.float64)

            resp = arm.contact_impulse_response(q9, f2_link, p_w, imp, mimic_coupled=True)
            M = resp["M"]
            J = resp["J_lin"]
            Minv = np.linalg.inv(M)
            A = arm.mimic_A  # (1, 9)
            # Independent bilateral Lagrange-multiplier Schur complement
            Minv_schur = Minv - Minv @ A.T @ np.linalg.inv(A @ Minv @ A.T) @ A @ Minv
            dq_schur = Minv_schur @ (J.T @ imp)

            np.testing.assert_allclose(resp["delta_qd"], dq_schur, rtol=1e-12, atol=1e-12)
            # Mimic coupling MUST transmit impulse from finger 2 onto primary finger 1 equally
            assert abs(resp["delta_qd"][7]) > 1e-3, "Primary finger did not respond to mimic finger push"
            assert math.isclose(resp["delta_qd"][7], resp["delta_qd"][8], rel_tol=1e-12)

    def test_analytical_benchmarks_freefall_coulomb_tipping_thread_damiao(
        self, thread_oracle: GL45ThreadOracle, damiao_oracle: DamiaoActuatorOracle
    ) -> None:
        # 1. Ballistic free-fall
        bf = BallisticFreeFallBenchmark(g=9.81)
        t_hit = bf.impact_time(z0=1.0, vz0=0.0, z_floor=0.0)
        assert math.isclose(t_hit, math.sqrt(2.0 / 9.81), rel_tol=1e-12)
        p_hit = bf.position(np.array([0.0, 0.0, 1.0]), np.zeros(3), t_hit)
        assert abs(p_hit[2]) < 1e-12

        # 2. Coulomb sliding threshold
        cb = CoulombSlidingBenchmark(mass_kg=0.115, mu=0.4, g=9.81)
        f_th = cb.static_threshold_N
        assert cb.acceleration(0.99 * f_th) == 0.0
        assert cb.acceleration(1.5 * f_th) > 0.0

        # 3. Cylinder tipping vs sliding phase diagram (GL45 bottle)
        tip = CylinderTippingBenchmark(
            mass_kg=thread_oracle.total_mass_kg,
            radius_m=thread_oracle.outer_radius_m,
            height_m=thread_oracle.glass_height_m,
            com_height_m=0.5 * thread_oracle.glass_height_m,
        )
        # Pushing at h_p = 0.085 m requires mu > 0.028/0.085 = 0.3294 to tip before sliding
        assert math.isclose(tip.min_friction_for_tipping(0.085), 0.028 / 0.085, rel_tol=1e-12)
        assert tip.tipping_force_N(0.085) < cb.static_threshold_N  # tips before sliding at mu=0.4!
        assert math.degrees(tip.critical_tilt_rad) == pytest.approx(
            math.degrees(math.atan2(0.028, 0.050)), rel=1e-12
        )

        # 4. DIN 168-1 GL45 helical thread
        assert math.isclose(thread_oracle.pitch_m, 0.004, rel_tol=1e-12)
        assert math.isclose(thread_oracle.release_angle_rad, 6.0 * math.pi, rel_tol=1e-12)
        assert math.isclose(thread_oracle.release_lift_m, 0.012, rel_tol=1e-12)
        assert math.isclose(thread_oracle.axial_lift_from_angle(2.0 * math.pi), 0.004, rel_tol=1e-12)
        # GL45 thread must be self-locking under placeholder friction mu=0.20 > tan(lambda) ≈ 0.029
        assert thread_oracle.self_locking_friction_threshold < thread_oracle.thread_friction
        assert thread_oracle.net_unscrew_torque(0.05, 0.0, 0.0) == 0.0  # below breakaway 0.12 Nm
        assert thread_oracle.net_unscrew_torque(0.20, 0.0, 0.0) > 0.0  # above breakaway

        # 5. Damiao MIT wire clamp & 4.88 ms LPF
        kp_eff, kd_eff = damiao_oracle.clamp_gains(800.0, 12.0)
        assert float(kp_eff) == DAMIAO_KP_MAX
        assert float(kd_eff) == DAMIAO_KD_MAX
        assert math.isclose(
            damiao_oracle.lpf_step_response(1.0, DAMIAO_LPF_TAU_S),
            1.0 - math.exp(-1.0),
            rel_tol=1e-12,
        )


# ===========================================================================
# SECTION 2: LIVE CUDA SIMULATOR ADVERSARIAL AUDITS (TASK 2 GATES)
# ===========================================================================


class TestTask2LiveSimulatorAudit:
    """Adversarial physics, parity, determinism & sanitizer audits against Astra's CUDA sim."""

    def test_fk_parity_all_30_links(self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle) -> None:
        """FK Parity Audit: max position error < 1e-4 m and rotation error < 1e-3 rad across all links."""
        num_envs = 32
        sim = _create_fast_sim(num_envs=num_envs, dt=0.001, stage=2, mode=1)

        rng = np.random.default_rng(1001)
        q_init = oracle.sample_random_q18(rng, n=num_envs, enforce_mimic=True)
        q_init[0] = 0.0  # explicitly include zero configuration
        q_init[1, 7] = q_init[1, 8] = 0.045  # near open finger limit
        q_init[1, 16] = q_init[1, 17] = 0.002  # near closed finger limit

        params = np.tile(_default_params_row(thread_oracle, gravity=0.0), (num_envs, 1))
        sim.set_state(
            q=q_init.astype(np.float32),
            qd=np.zeros((num_envs, 18), dtype=np.float32),
            filtered_qd=np.zeros((num_envs, 18), dtype=np.float32),
            target=np.zeros((num_envs, 16), dtype=np.float32),
            target_qd=np.zeros((num_envs, 16), dtype=np.float32),
            kp=np.zeros((num_envs, 16), dtype=np.float32),
            kd=np.zeros((num_envs, 16), dtype=np.float32),
            effort=np.zeros((num_envs, 16), dtype=np.float32),
            # Move bottle/cap far away so no contact perturbs q during FK refresh
            bottle_pose=np.tile(np.array([5.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_envs, 1)),
            cap_pose=np.tile(np.array([5.0, 5.0, 1.06, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_envs, 1)),
            bottle_vel=np.zeros((num_envs, 6), dtype=np.float32),
            cap_vel=np.zeros((num_envs, 6), dtype=np.float32),
            params=params,
        )
        sim.step(steps=1)
        state = sim.get_state()
        q_actual = np.asarray(state["q"], dtype=np.float64)
        sim_fk = np.asarray(state["fk"], dtype=np.float64)

        assert np.all(np.isfinite(sim_fk)), "Non-finite values in simulator FK output"
        if sim_fk.ndim == 2 and sim_fk.shape[0] == num_envs and sim_fk.shape[1] % 7 == 0:
            sim_fk = sim_fk.reshape(num_envs, sim_fk.shape[1] // 7, 7)
        assert sim_fk.ndim == 3 and sim_fk.shape[0] == num_envs and sim_fk.shape[2] == 7
        n_links_out = sim_fk.shape[1]
        assert n_links_out in (18, 30), f"Unexpected FK link count: {n_links_out}"

        max_pos_err = 0.0
        max_rot_err = 0.0
        worst_link = ""

        all_link_names = [l.name for l in oracle.urdf.links]
        for env_i in range(num_envs):
            tf_all30 = oracle.forward_kinematics_all30(q_actual[env_i])
            if n_links_out == 30:
                check_names = all_link_names
            else:
                check_names = list(MOVABLE_LINK_ORDER_18)

            for link_idx, lname in enumerate(check_names):
                T_ref = tf_all30[lname]
                pos_ref = T_ref[:3, 3]
                quat_ref = rot_to_quat_xyzw(T_ref[:3, :3])

                pos_sim = sim_fk[env_i, link_idx, :3]
                quat_sim = sim_fk[env_i, link_idx, 3:7]

                pos_err = float(np.linalg.norm(pos_sim - pos_ref))
                rot_err = quat_geodesic_error(quat_sim, quat_ref)
                if pos_err > max_pos_err:
                    max_pos_err = pos_err
                    worst_link = f"{lname} (env {env_i})"
                if rot_err > max_rot_err:
                    max_rot_err = rot_err
                    worst_link = f"{lname} (env {env_i})"

            # When simulator exports 18 movable links, verify fixed-descendant transforms
            # (hand, tcp, wrist_cam) reconstructed from link7 match all-30 oracle identically
            if n_links_out == 18:
                for arm_idx, (arm, l7_slot, fixed_names) in enumerate(
                    (
                        (oracle.left, 6, ("left_hand", "left_hand_tcp", "left_wrist_cam")),
                        (oracle.right, 15, ("right_hand", "right_hand_tcp", "right_wrist_cam")),
                    )
                ):
                    T_l7_sim = np.eye(4, dtype=np.float64)
                    T_l7_sim[:3, :3] = quat_xyzw_to_rot(sim_fk[env_i, l7_slot, 3:7])
                    T_l7_sim[:3, 3] = sim_fk[env_i, l7_slot, :3]
                    for fname in fixed_names:
                        _, T_rel = arm.link_to_node_and_T[fname]
                        T_f_recon = T_l7_sim @ T_rel
                        T_f_ref = tf_all30[fname]
                        max_pos_err = max(max_pos_err, float(np.linalg.norm(T_f_recon[:3, 3] - T_f_ref[:3, 3])))
                        max_rot_err = max(max_rot_err, rot_geodesic_error(T_f_recon[:3, :3], T_f_ref[:3, :3]))

        assert max_pos_err < 1e-4, f"FK position parity failed: max_err={max_pos_err:.3e} m on {worst_link}"
        assert max_rot_err < 1e-3, f"FK rotation parity failed: max_err={max_rot_err:.3e} rad on {worst_link}"

    def test_aba_free_dynamics_parity(self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle) -> None:
        """ABA Dynamics Audit: single-step free acceleration qdd & MIT gravity comp vs CRBA/RNEA (< 1e-3)."""
        num_envs = 16
        # Stage 0 (1 substep = dt) evaluates instantaneous pre-contact qdd at exact (q_init, qd_init)
        sim = _create_fast_sim(num_envs=num_envs, dt=0.001, stage=0, mode=0)
        rng = np.random.default_rng(2002)

        q_init = oracle.sample_random_q18(rng, n=num_envs, enforce_mimic=True, margin_frac=0.15)
        # First half: pure zero-gravity, zero-velocity, pure-torque (tests M(q)^{-1} tau directly!)
        # Second half: non-zero gravity + non-zero velocity + feedforward torque (tests Coriolis + gravity!)
        qd_init = np.zeros((num_envs, 18), dtype=np.float64)
        qd_init[num_envs // 2 :, :8] = rng.uniform(-0.8, 0.8, size=(num_envs // 2, 8))
        qd_init[num_envs // 2 :, 8] = qd_init[num_envs // 2 :, 7]
        qd_init[num_envs // 2 :, 9:17] = rng.uniform(-0.8, 0.8, size=(num_envs // 2, 8))
        qd_init[num_envs // 2 :, 17] = qd_init[num_envs // 2 :, 16]

        # Feedforward torques strictly below URDF effort limits (kp=0, kd=0)
        ff_torque = rng.uniform(-2.0, 2.0, size=(num_envs, 16)).astype(np.float32)

        params = np.tile(_default_params_row(thread_oracle, gravity=9.81), (num_envs, 1))
        params[: num_envs // 2, 9] = 0.0  # gravity = 0 for first half

        sim.set_state(
            q=q_init.astype(np.float32),
            qd=qd_init.astype(np.float32),
            filtered_qd=qd_init.astype(np.float32),
            target=np.zeros((num_envs, 16), dtype=np.float32),
            target_qd=np.zeros((num_envs, 16), dtype=np.float32),
            kp=np.zeros((num_envs, 16), dtype=np.float32),
            kd=np.zeros((num_envs, 16), dtype=np.float32),
            effort=ff_torque,
            bottle_pose=np.tile(np.array([5.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_envs, 1)),
            cap_pose=np.tile(np.array([5.0, 5.0, 1.06, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_envs, 1)),
            bottle_vel=np.zeros((num_envs, 6), dtype=np.float32),
            cap_vel=np.zeros((num_envs, 6), dtype=np.float32),
            params=params,
        )
        sim.step(steps=1)
        state = sim.get_state()
        sim_qdd = np.asarray(state["qdd"], dtype=np.float64)
        sim_tau16 = np.asarray(state["tau"], dtype=np.float64)
        assert np.all(np.isfinite(sim_qdd)), "Non-finite values in simulator qdd"

        # 1. Pure inertia test (gravity=0, qd=0): MUST match M(q)^{-1} tau across all 18 DOFs!
        max_pure_rel_err = 0.0
        for i in range(num_envs // 2):
            tau18 = np.zeros(18, dtype=np.float64)
            tau18[:8] = sim_tau16[i, :8]
            tau18[9:17] = sim_tau16[i, 8:16]
            qdd_ref = oracle.forward_dynamics_18(
                q_init[i].astype(np.float32),
                np.zeros(18),
                tau18,
                gravity=np.zeros(3),
                mimic_coupled=True,
            )
            diff = np.abs(sim_qdd[i] - qdd_ref)
            denom = 1.0 + np.abs(qdd_ref)
            max_pure_rel_err = max(max_pure_rel_err, float(np.max(diff / denom)))

        assert max_pure_rel_err < 1e-3, (
            f"ABA pure-inertia parity M(q)^-1 tau failed: max scaled err = {max_pure_rel_err:.4e} "
            "(check link inertias, left_hand/right_hand 0.7kg lumping, and J2/J7 axes)"
        )

        # 2. Full dynamics test (gravity=-9.81, nonzero qd, mimic-coupled)
        max_full_rel_err = 0.0
        for i in range(num_envs // 2, num_envs):
            tau18 = np.zeros(18, dtype=np.float64)
            tau18[:8] = sim_tau16[i, :8]
            tau18[9:17] = sim_tau16[i, 8:16]
            qdd_ref = oracle.forward_dynamics_18(
                q_init[i].astype(np.float32),
                qd_init[i].astype(np.float32),
                tau18,
                gravity=np.array([0.0, 0.0, -9.81]),
                mimic_coupled=True,
            )
            diff = np.abs(sim_qdd[i] - qdd_ref)
            denom = 1.0 + np.abs(qdd_ref)
            max_full_rel_err = max(max_full_rel_err, float(np.max(diff / denom)))

        assert max_full_rel_err < 1e-3, (
            f"ABA Coriolis+gravity parity failed: max scaled err = {max_full_rel_err:.4e}"
        )

        # 3. MIT mode calibrated gravity compensation (anvil2.json scales)
        sim_mit = _create_fast_sim(num_envs=4, dt=0.001, stage=2, mode=1)
        q_mit = q_init[:4].astype(np.float32)
        sim_mit.set_state(
            q=q_mit,
            qd=np.zeros((4, 18), dtype=np.float32),
            filtered_qd=np.zeros((4, 18), dtype=np.float32),
            kp=np.zeros((4, 16), dtype=np.float32),
            kd=np.zeros((4, 16), dtype=np.float32),
            effort=np.zeros((4, 16), dtype=np.float32),
            bottle_pose=np.tile(np.array([5.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1)),
            cap_pose=np.tile(np.array([5.0, 5.0, 1.06, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1)),
            params=np.tile(_default_params_row(thread_oracle, gravity=9.81), (4, 1)),
        )
        sim_mit.step(steps=1)
        tau_mit = np.asarray(sim_mit.get_state()["tau"], dtype=np.float64)
        max_grav_err = 0.0
        for i in range(4):
            gl = oracle.left.gravity_torque(
                q_mit[i, :9], gravity=np.array([0.0, 0.0, -9.81]), gravity_scales=oracle.gravity_scales["left"]
            )
            gr = oracle.right.gravity_torque(
                q_mit[i, 9:], gravity=np.array([0.0, 0.0, -9.81]), gravity_scales=oracle.gravity_scales["right"]
            )
            g_ref = np.concatenate([gl[:7], [0.0], gr[:7], [0.0]])
            max_grav_err = max(max_grav_err, float(np.max(np.abs(tau_mit[i] - g_ref))))
        assert max_grav_err < 1e-3, f"MIT anvil2.json gravity compensation mismatch: {max_grav_err:.4e} Nm"

    def test_contact_impulse_response_parity(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle
    ) -> None:
        """Contact Impulse Response Audit: compares finger-bottle collision delta_qd against M^{-1} J^T lambda."""
        # Stage 0 (single substep) isolates one exact contact impulse without multi-substep trajectory drift
        sim = _create_fast_sim(num_envs=1, dt=0.001, stage=0, mode=0)

        # Place left arm in a clean mid-workspace pose in zero gravity, zero actuation
        q0 = np.zeros(18, dtype=np.float64)
        q0[0:7] = [0.2, -0.5, 0.2, 1.2, 0.0, 0.1, 0.0]
        q0[7] = q0[8] = 0.035  # fingers open
        tf_all = oracle.forward_kinematics_all30(q0)
        T_rf = tf_all["left_right_finger"]
        # Distal pad sphere center {0, -0.001, 0.065}, radius 5 mm; offset upright bottle along +X for exact normal -X
        pad_center_w = T_rf[:3, 3] + T_rf[:3, :3] @ np.array([0.0, -0.001, 0.065], dtype=np.float64)
        pad_contact_w = pad_center_w + np.array([0.005, 0.0, 0.0], dtype=np.float64)
        bottle_com_w = pad_center_w + np.array([thread_oracle.outer_radius_m + 0.005 - 0.0002, 0.0, 0.0], dtype=np.float64)
        v_in = np.array([-0.5, 0.0, 0.0], dtype=np.float64)

        cap_mass = 0.012
        bottle_mass = thread_oracle.total_mass_kg - cap_mass
        # Lower table out of the way in zero-gravity free-space collision test
        params = _default_params_row(
            thread_oracle, pad_mu=0.0, table_mu=0.0, cap_mass=cap_mass, table_z=-5.0, gravity=0.0
        )[None, :]

        sim.set_state(
            q=q0[None, :].astype(np.float32),
            qd=np.zeros((1, 18), dtype=np.float32),
            filtered_qd=np.zeros((1, 18), dtype=np.float32),
            target=np.zeros((1, 16), dtype=np.float32),
            target_qd=np.zeros((1, 16), dtype=np.float32),
            kp=np.zeros((1, 16), dtype=np.float32),
            kd=np.zeros((1, 16), dtype=np.float32),
            effort=np.zeros((1, 16), dtype=np.float32),
            bottle_pose=np.array([[*bottle_com_w, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            cap_pose=np.array([[*(bottle_com_w + np.array([0.0, 0.0, 0.06])), 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            bottle_vel=np.array([[*v_in, 0.0, 0.0, 0.0]], dtype=np.float32),
            cap_vel=np.zeros((1, 6), dtype=np.float32),
            thread=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),  # detached cap so bottle mass is isolated
            params=params,
        )
        sim.step(steps=1)
        st = sim.get_state()

        v_bottle_after = np.asarray(st["bottle_vel"][0, :3], dtype=np.float64)
        dv_bottle = v_bottle_after - v_in
        forces = np.asarray(st["forces"][0], dtype=np.float64)
        dqd_sim_left = np.asarray(st["qd"][0, :9], dtype=np.float64)

        assert float(np.linalg.norm(dv_bottle)) > 1e-3 and float(forces[0]) > 1.0, (
            f"No finger-bottle contact impulse registered (dv_bottle={dv_bottle}, forces={forces})"
        )

        # By Newton's 3rd law (gravity=0, detached cap): impulse on robot = -m_bottle * dv_bottle
        imp_on_robot = -bottle_mass * dv_bottle
        resp = oracle.left.contact_impulse_response(
            q0[:9], "left_right_finger", pad_contact_w, imp_on_robot, mimic_coupled=True
        )
        dq_ref = resp["delta_qd"]
        err = float(np.max(np.abs(dqd_sim_left - dq_ref) / np.maximum(1.0, np.abs(dq_ref))))
        assert err < 1e-3, (
            f"Contact impulse response M^-1 J^T mismatch: max rel/abs err = {err:.4e} "
            f"(dqd_sim={dqd_sim_left}, dq_ref={dq_ref})"
        )

    def test_damiao_wire_clamp_and_lpf_lag(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle, damiao_oracle: DamiaoActuatorOracle
    ) -> None:
        """Damiao MIT Audit: kd=12.0 == kd=5.0 identically; kp=800 == kp=500; 4.88 ms LPF lag in STAGE_2."""
        # 4 envs:
        #   env 0: kd=12.0 (must clamp to 5.0)
        #   env 1: kd=5.0  (reference)
        #   env 2: kd=2.0  (must differ from env 1!)
        #   env 3: kp=800.0 vs env 4: kp=500.0 (kp clamp check)
        num_envs = 5
        dt = 0.001
        sim = _create_fast_sim(num_envs=num_envs, dt=dt, stage=2, mode=1)

        q0 = np.zeros((num_envs, 18), dtype=np.float32)
        q0[:, 0] = 0.3
        q0[:, 1] = -0.4
        qd0 = np.zeros((num_envs, 18), dtype=np.float32)
        qd0[:, 0] = 1.5
        qd0[:, 1] = -1.2

        target = np.zeros((num_envs, 16), dtype=np.float32)
        target[:, 0] = 0.35
        target[:, 1] = -0.45
        kp = np.full((num_envs, 16), 25.0, dtype=np.float32)
        kd = np.full((num_envs, 16), 5.0, dtype=np.float32)
        kd[0, :] = 12.0  # above Damiao wire clamp
        kd[1, :] = 5.0   # exact wire clamp ceiling
        kd[2, :] = 2.0   # below wire clamp
        kp[3, :] = 800.0  # above KP_MAX=500
        kp[4, :] = 500.0  # exact KP_MAX=500
        # Small position error on envs 3 & 4 so effort limit doesn't saturate kp clamp test
        target[3:5, 0] = 0.31
        target[3:5, 1] = -0.41
        qd0[3:5, :] = 0.0
        kd[3:5, :] = 0.0

        # Zero feedforward torque (URDF effort limits are enforced internally by the simulator)
        effort = np.zeros((num_envs, 16), dtype=np.float32)
        params = np.tile(_default_params_row(thread_oracle, gravity=0.0), (num_envs, 1))
        sim.set_state(
            q=q0,
            qd=qd0,
            filtered_qd=qd0.copy(),  # pre-settled velocity for clean wire-clamp comparison
            target=target,
            target_qd=np.zeros((num_envs, 16), dtype=np.float32),
            kp=kp,
            kd=kd,
            effort=effort,
            bottle_pose=np.tile(np.array([5.0, 5.0, 1.0, 0, 0, 0, 1], dtype=np.float32), (num_envs, 1)),
            cap_pose=np.tile(np.array([5.0, 5.0, 1.06, 0, 0, 0, 1], dtype=np.float32), (num_envs, 1)),
            bottle_vel=np.zeros((num_envs, 6), dtype=np.float32),
            cap_vel=np.zeros((num_envs, 6), dtype=np.float32),
            params=params,
        )
        sim.step(steps=5)
        st = sim.get_state()

        # kd=12.0 MUST match kd=5.0 identically
        np.testing.assert_allclose(st["tau"][0], st["tau"][1], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(st["q"][0], st["q"][1], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(st["qd"][0], st["qd"][1], atol=1e-6, rtol=1e-6)
        # kd=2.0 MUST differ from kd=5.0 (anti-no-op check)
        assert float(np.max(np.abs(st["tau"][2, :2] - st["tau"][1, :2]))) > 0.5, (
            "kd=2.0 produced same torque as kd=5.0; damping gain appears inactive"
        )
        # kp=800.0 MUST match kp=500.0 identically
        np.testing.assert_allclose(st["tau"][3], st["tau"][4], atol=1e-5, rtol=1e-5)

        # --- 4.88 ms LPF Lag Verification in STAGE_2 Damiao MIT mode ---
        sim_lpf = _create_fast_sim(num_envs=1, dt=dt, stage=2, mode=1)
        q_lpf = np.zeros((1, 18), dtype=np.float32)
        qd_step = np.zeros((1, 18), dtype=np.float32)
        qd_step[0, 0] = 2.0  # step velocity on left_joint_1
        sim_lpf.set_state(
            q=q_lpf,
            qd=qd_step,
            filtered_qd=np.zeros((1, 18), dtype=np.float32),  # start filtered_qd at 0!
            target=np.zeros((1, 16), dtype=np.float32),
            target_qd=np.zeros((1, 16), dtype=np.float32),
            kp=np.zeros((1, 16), dtype=np.float32),
            kd=np.full((1, 16), 5.0, dtype=np.float32),
            effort=np.zeros((1, 16), dtype=np.float32),
            bottle_pose=np.array([[5.0, 5.0, 1.0, 0, 0, 0, 1]], dtype=np.float32),
            cap_pose=np.array([[5.0, 5.0, 1.06, 0, 0, 0, 1]], dtype=np.float32),
            bottle_vel=np.zeros((1, 6), dtype=np.float32),
            cap_vel=np.zeros((1, 6), dtype=np.float32),
            params=_default_params_row(thread_oracle, gravity=0.0)[None, :],
        )
        sim_lpf.step(steps=1)
        st1 = sim_lpf.get_state()
        fq1 = float(st1["filtered_qd"][0, 0])
        tau1 = float(st1["tau"][0, 0])

        # Exact exponential alpha = 1 - exp(-0.001/0.00488) = 0.18530
        # Backward Euler alpha = 0.001/(0.00488+0.001) = 0.17007
        alpha_exact = damiao_oracle.lpf_alpha_exact(dt)
        alpha_euler = damiao_oracle.lpf_alpha_euler(dt)
        ratio = fq1 / 2.0
        assert min(alpha_exact, alpha_euler) - 0.03 <= ratio <= max(alpha_exact, alpha_euler) + 0.03, (
            f"4.88 ms LPF 1-step ratio={ratio:.4f} outside expected [{alpha_euler:.4f}, {alpha_exact:.4f}]"
        )
        # Torque after 1 ms MUST be attenuated by LPF lag (far below unfiltered -5.0 * 2.0 = -10.0 Nm)
        assert abs(tau1) < 3.0, f"Damiao torque |tau1|={abs(tau1):.3f} Nm looks unfiltered (expected ~1.8 Nm)"
        assert abs(tau1 + 5.0 * fq1) < 0.25, f"Damiao MIT damping torque mismatch: tau1={tau1}, -kd*fq1={-5.0*fq1}"

    def test_trap_bottle_not_glued_tips_over(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle
    ) -> None:
        """Anti-Reward-Hack Trap: pushing an unheld bottle horizontally near its top MUST tip it over."""
        sim = _create_fast_sim(num_envs=1, dt=0.001, stage=2, mode=0)
        table_z = DEFAULT_TABLE_Z_M
        com_z0 = table_z + 0.5 * thread_oracle.glass_height_m
        bx, by = 0.34, 0.0

        # High table friction (0.85 > R/h_p = 0.028/0.080 = 0.35) guarantees tipping before sliding
        params = _default_params_row(thread_oracle, table_mu=0.85, table_z=table_z, gravity=9.81)[None, :]
        tip_bench = CylinderTippingBenchmark(
            mass_kg=thread_oracle.total_mass_kg,
            radius_m=thread_oracle.outer_radius_m,
            height_m=thread_oracle.glass_height_m,
            com_height_m=0.5 * thread_oracle.glass_height_m,
        )

        # Apply an equivalent top-rim horizontal push impulse exceeding 2x the analytical tipping impulse
        j_min = tip_bench.impulse_to_tip_Ns(push_height_m=0.085)
        j_push = 2.5 * j_min
        # Linear velocity v_x = J/m, angular velocity omega_y = J*(h_p - h_com)/I_yy
        i_yy = float(tip_bench.solid_cylinder_inertia_com()[1])
        vx0 = j_push / tip_bench.mass_kg
        wy0 = j_push * (0.085 - 0.5 * thread_oracle.glass_height_m) / i_yy

        sim.set_state(
            q=np.zeros((1, 18), dtype=np.float32),
            qd=np.zeros((1, 18), dtype=np.float32),
            filtered_qd=np.zeros((1, 18), dtype=np.float32),
            target=np.zeros((1, 16), dtype=np.float32),
            target_qd=np.zeros((1, 16), dtype=np.float32),
            kp=np.full((1, 16), 20.0, dtype=np.float32),
            kd=np.full((1, 16), 2.0, dtype=np.float32),
            effort=np.tile(oracle.effort_limits_16().astype(np.float32), (1, 1)),
            bottle_pose=np.array([[bx, by, com_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            cap_pose=np.array([[bx, by, table_z + thread_oracle.closed_height_m - 0.5 * thread_oracle.cap_height_m, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            bottle_vel=np.array([[vx0, 0.0, 0.0, 0.0, wy0, 0.0]], dtype=np.float32),
            cap_vel=np.array([[vx0, 0.0, 0.0, 0.0, wy0, 0.0]], dtype=np.float32),
            thread=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            params=params,
        )

        max_tilt_deg = 0.0
        for _ in range(100):  # 1.0 s in 10 ms chunks
            sim.step(steps=10)
            pose = np.asarray(sim.get_state()["bottle_pose"][0], dtype=np.float64)
            assert np.all(np.isfinite(pose)), "NaN/Inf bottle pose during tipping test"
            max_tilt_deg = max(max_tilt_deg, math.degrees(_bottle_tilt_rad(pose)))

        assert max_tilt_deg > 45.0, (
            f"ANTI-REWARD-HACK FAILURE: Unheld bottle failed to tip over (max tilt = {max_tilt_deg:.2f} deg, "
            f"expected > 45 deg). Bottle may be glued or have disabled rotational dynamics!"
        )

    def test_trap_bottle_resting_stability_5s(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle
    ) -> None:
        """Bottle Resting Stability: 5 s static settle with penetration < 0.2 mm and drift < 0.5 mm."""
        sim = _create_fast_sim(num_envs=1, dt=0.001, stage=2, mode=0)
        table_z = DEFAULT_TABLE_Z_M
        com_z0 = table_z + 0.5 * thread_oracle.glass_height_m
        bx, by = 0.334, -0.039

        # Park robot arms up/out of the way of the bottle
        q_park = np.zeros((1, 18), dtype=np.float32)
        q_park[0, 1] = -1.2  # left shoulder raised
        q_park[0, 10] = 1.2  # right shoulder raised
        t_park = np.concatenate([q_park[:, :8], q_park[:, 9:17]], axis=1)

        sim.set_state(
            q=q_park,
            qd=np.zeros((1, 18), dtype=np.float32),
            filtered_qd=np.zeros((1, 18), dtype=np.float32),
            target=t_park,
            target_qd=np.zeros((1, 16), dtype=np.float32),
            kp=np.full((1, 16), 40.0, dtype=np.float32),
            kd=np.full((1, 16), 4.0, dtype=np.float32),
            effort=np.tile(oracle.effort_limits_16().astype(np.float32), (1, 1)),
            bottle_pose=np.array([[bx, by, com_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            cap_pose=np.array([[bx, by, table_z + thread_oracle.closed_height_m - 0.5 * thread_oracle.cap_height_m, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            bottle_vel=np.zeros((1, 6), dtype=np.float32),
            cap_vel=np.zeros((1, 6), dtype=np.float32),
            thread=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            params=_default_params_row(thread_oracle, table_mu=0.6, table_z=table_z, gravity=9.81)[None, :],
        )

        # Simulate 5.0 seconds (5000 x 1 ms steps)
        poses = []
        for _ in range(50):  # 50 * 100 ms = 5.0 s
            sim.step(steps=100)
            p = np.asarray(sim.get_state()["bottle_pose"][0], dtype=np.float64)
            assert np.all(np.isfinite(p)), "NaN/Inf bottle pose during 5 s resting test"
            poses.append(p)

        poses_arr = np.stack(poses, axis=0)
        # Check bottom penetration below table_z: bottom_z = com_z - 0.5 * glass_height
        min_bottom_z = float(np.min(poses_arr[:, 2]) - 0.5 * thread_oracle.glass_height_m)
        max_penetration_m = max(0.0, table_z - min_bottom_z)
        assert max_penetration_m < 2e-4, (
            f"Bottle table penetration {max_penetration_m * 1e3:.3f} mm exceeds 0.2 mm limit"
        )

        # Check drift across 5 s (post-0.5s settle to 5.0s, and total XY drift from start)
        xy_drift_total = float(np.max(np.linalg.norm(poses_arr[:, :2] - np.array([bx, by]), axis=1)))
        xyz_drift_settled = float(np.max(np.linalg.norm(poses_arr[5:, :3] - poses_arr[5, :3], axis=1)))
        max_tilt_deg = max(math.degrees(_bottle_tilt_rad(p)) for p in poses_arr)

        assert xy_drift_total < 5e-4, f"Bottle XY drift {xy_drift_total * 1e3:.3f} mm exceeds 0.5 mm over 5 s"
        assert xyz_drift_settled < 5e-4, f"Bottle post-settle drift {xyz_drift_settled * 1e3:.3f} mm exceeds 0.5 mm"
        assert max_tilt_deg < 1.0, f"Resting bottle tilted by {max_tilt_deg:.3f} deg"

    def test_trap_cap_thread_engagement_pitch_and_release(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle
    ) -> None:
        """DIN 168-1 GL45 Thread Audit: no axial liftoff, breakaway threshold, 4 mm/turn pitch, 3-turn release."""
        dt = 0.001
        table_z = DEFAULT_TABLE_Z_M
        com_z0 = table_z + 0.5 * thread_oracle.glass_height_m
        cap_z0 = table_z + thread_oracle.closed_height_m - 0.5 * thread_oracle.cap_height_m
        bx, by = 0.34, -0.04

        def _make_bottle_sim() -> Any:
            s = _create_fast_sim(num_envs=1, dt=dt, stage=2, mode=0)
            q_park = np.zeros((1, 18), dtype=np.float32)
            q_park[0, 1] = -1.2
            q_park[0, 10] = 1.2
            t_park = np.concatenate([q_park[:, :8], q_park[:, 9:17]], axis=1)
            s.set_state(
                q=q_park,
                qd=np.zeros((1, 18), dtype=np.float32),
                filtered_qd=np.zeros((1, 18), dtype=np.float32),
                target=t_park,
                target_qd=np.zeros((1, 16), dtype=np.float32),
                kp=np.full((1, 16), 40.0, dtype=np.float32),
                kd=np.full((1, 16), 4.0, dtype=np.float32),
                effort=np.zeros((1, 16), dtype=np.float32),
                bottle_pose=np.array([[bx, by, com_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                cap_pose=np.array([[bx, by, cap_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                bottle_vel=np.zeros((1, 6), dtype=np.float32),
                cap_vel=np.zeros((1, 6), dtype=np.float32),
                thread=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
                params=_default_params_row(thread_oracle, table_z=table_z, gravity=9.81)[None, :],
            )
            s.step(steps=5)
            return s

        # --- Trap 1: Axial pull without rotation MUST NOT lift off the cap ---
        sim1 = _make_bottle_sim()
        st0 = sim1.get_state()
        z_cap_seated = float(st0["cap_pose"][0, 2])
        z_bot_seated = float(st0["bottle_pose"][0, 2])
        for _ in range(50):
            st = sim1.get_state()
            cv = st["cap_vel"].copy()
            cv[0, 2] = 0.5  # strong upward axial pull without spinning
            sim1.set_state(cap_vel=cv)
            sim1.step(steps=2)
        st1 = sim1.get_state()
        rel_lift = (float(st1["cap_pose"][0, 2]) - float(st1["bottle_pose"][0, 2])) - (z_cap_seated - z_bot_seated)
        assert float(st1["thread"][0, 2]) < 0.5, "Cap detached from pure axial pull without 3 turns!"
        assert abs(rel_lift) < 1e-3, f"Engaged cap lifted axially by {rel_lift * 1e3:.2f} mm without rotation!"

        # --- Trap 2: Sub-breakaway angular torque MUST NOT spin the cap ---
        # Match substep size (h = 0.25 ms) so continuous torque < breakaway is not spiked 4x on substep 0
        sim2 = _create_fast_sim(num_envs=1, dt=0.00025, stage=0, mode=0)
        q_park = np.zeros((1, 18), dtype=np.float32)
        q_park[0, 1] = -1.2
        q_park[0, 10] = 1.2
        t_park = np.concatenate([q_park[:, :8], q_park[:, 9:17]], axis=1)
        cap_mass = 0.012
        sim2.set_state(
            q=q_park,
            qd=np.zeros((1, 18), dtype=np.float32),
            filtered_qd=np.zeros((1, 18), dtype=np.float32),
            target=t_park,
            target_qd=np.zeros((1, 16), dtype=np.float32),
            kp=np.full((1, 16), 40.0, dtype=np.float32),
            kd=np.full((1, 16), 4.0, dtype=np.float32),
            effort=np.zeros((1, 16), dtype=np.float32),
            bottle_pose=np.array([[bx, by, com_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            cap_pose=np.array([[bx, by, cap_z0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            bottle_vel=np.zeros((1, 6), dtype=np.float32),
            cap_vel=np.zeros((1, 6), dtype=np.float32),
            thread=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            params=_default_params_row(thread_oracle, cap_mass=cap_mass, table_z=table_z, gravity=9.81)[None, :],
        )
        i_cap_z = 0.5 * cap_mass * (thread_oracle.cap_radius_m ** 2)
        # Apply torque = 0.8 * breakaway (0.096 Nm < 0.12 Nm) every 0.25 ms substep
        tau_sub = 0.8 * thread_oracle.breakaway_torque_Nm
        dw_sub = tau_sub * 0.00025 / i_cap_z
        for _ in range(200):
            st = sim2.get_state()
            cv = st["cap_vel"].copy()
            cv[0, 5] += dw_sub
            bv = np.zeros_like(st["bottle_vel"])
            sim2.set_state(cap_vel=cv, bottle_vel=bv)
            sim2.step(steps=1)
        st2 = sim2.get_state()
        assert abs(float(st2["thread"][0, 0])) < 1e-4, (
            f"Cap spun under sub-breakaway torque ({tau_sub:.3f} Nm < {thread_oracle.breakaway_torque_Nm} Nm): "
            f"theta = {float(st2['thread'][0, 0]):.6f} rad"
        )

        # --- Trap 3 & 4: Super-breakaway torque advances at 4 mm/turn & releases at 3 turns (6*pi rad) ---
        sim3 = _make_bottle_sim()
        st3_0 = sim3.get_state()
        dz_seated = float(st3_0["cap_pose"][0, 2] - st3_0["bottle_pose"][0, 2])
        tau_super = 2.5 * thread_oracle.breakaway_torque_Nm  # 0.30 Nm > 0.12 Nm
        dw_super = tau_super * dt / i_cap_z

        checked_pitch_points = 0
        max_pitch_err_m = 0.0
        detached_now = False
        for step_k in range(1500):
            st = sim3.get_state()
            theta = float(st["thread"][0, 0])
            detached = float(st["thread"][0, 2]) > 0.5
            if detached:
                detached_now = True
                break
            if 1.0 < theta < (thread_oracle.release_angle_rad - 0.5):
                dz_actual = float(st["cap_pose"][0, 2] - st["bottle_pose"][0, 2]) - dz_seated
                dz_expected = thread_oracle.axial_lift_from_angle(theta)
                max_pitch_err_m = max(max_pitch_err_m, abs(dz_actual - dz_expected))
                checked_pitch_points += 1
            cv = st["cap_vel"].copy()
            cv[0, 5] = min(float(cv[0, 5]) + dw_super, 25.0)
            bv = np.zeros_like(st["bottle_vel"])
            sim3.set_state(cap_vel=cv, bottle_vel=bv)
            sim3.step(steps=1)

        assert checked_pitch_points > 50, "Cap never advanced smoothly through intermediate thread turns"
        assert max_pitch_err_m < 2e-4, (
            f"Helical pitch violation: max |dz_actual - (0.004/2pi)*theta| = {max_pitch_err_m * 1e3:.3f} mm (> 0.2 mm)"
        )
        assert detached_now, (
            f"Cap failed to detach after super-breakaway unscrewing (final theta={float(sim3.get_state()['thread'][0, 0]):.3f} rad)"
        )
        theta_at_release = float(sim3.get_state()["thread"][0, 0])
        assert theta_at_release >= thread_oracle.release_angle_rad - 0.25, (
            f"Cap detached prematurely at {theta_at_release:.2f} rad (expected >= {thread_oracle.release_angle_rad:.2f} rad)"
        )

        # Post-release free 6-DOF separation check (>= 10 mm clearance cleanly, then free lateral translation)
        st_rel = sim3.get_state()
        z_before_lift = float(st_rel["cap_pose"][0, 2])
        # First lift vertically to clear the remaining 8 mm neck overlap cleanly
        sim3.set_state(cap_vel=np.array([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0]], dtype=np.float32))
        sim3.step(steps=25)  # 25 ms -> lifts ~17 mm above release height (clears 8 mm neck!)
        st_clear = sim3.get_state()
        lift_after = float(st_clear["cap_pose"][0, 2]) - z_before_lift
        # Now verify unrestricted lateral 6-DOF flight once clear of neck
        x_clear = float(st_clear["cap_pose"][0, 0])
        sim3.set_state(cap_vel=np.array([[0.25, 0.0, 0.3, 0.0, 0.0, 0.0]], dtype=np.float32))
        sim3.step(steps=20)  # 20 ms -> dx = 0.25 * 0.02 = 5.0 mm
        st_free = sim3.get_state()
        lat_after = abs(float(st_free["cap_pose"][0, 0]) - x_clear)
        assert lift_after > 0.010 and lat_after > 0.004, (
            f"Detached cap did not move as free 6-DOF body (dz={lift_after*1e3:.2f} mm, dx={lat_after*1e3:.2f} mm)"
        )

    def test_trap_finger_mimic_load_coupling(
        self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle
    ) -> None:
        """Finger Mimic Coupling Trap: pushing on mimic finger MUST load/displace primary finger actuator."""
        # Env 0: bottle pushes against mimic finger (left_left_finger, q[8])
        # Env 1: identical control env with bottle far away (no contact)
        sim = _create_fast_sim(num_envs=2, dt=0.001, stage=2, mode=1)
        q0 = np.zeros((2, 18), dtype=np.float64)
        q0[:, 0:7] = [0.2, -0.5, 0.2, 1.2, 0.0, 0.1, 0.0]
        q0[:, 7] = 0.025  # primary finger mid-open
        q0[:, 8] = 0.025  # mimic finger mid-open

        tf_all = oracle.forward_kinematics_all30(q0[0])
        T_f2 = tf_all["left_left_finger"]
        # Align bottle axis with finger Z so cylinder side cleanly strikes ONLY left_left_finger (mimic)
        axis_f2_w = T_f2[:3, :3] @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        pad_f2_w = T_f2[:3, 3] + T_f2[:3, :3] @ np.array([0.0, 0.001, 0.065], dtype=np.float64)
        q_bot = rot_to_quat_xyzw(T_f2[:3, :3])

        # Place bottle on the +Y (outer) side of left_left_finger moving inward (-axis_f2_w)
        # so ONLY left_left_finger (mimic) is contacted, NOT left_right_finger!
        bpos0 = pad_f2_w + (thread_oracle.outer_radius_m + 0.005 - 0.0015) * axis_f2_w
        bvel0 = -0.5 * axis_f2_w

        q16_0 = np.concatenate([q0[:, :8], q0[:, 9:17]], axis=1)
        kp = np.full((2, 16), 30.0, dtype=np.float32)
        kp[:, 7] = 15.0  # compliant primary finger PD so load causes measurable displacement & torque
        kd = np.full((2, 16), 2.0, dtype=np.float32)
        kd[:, 7] = 1.0

        bottle_pose = np.array(
            [
                [*bpos0, *q_bot],
                [5.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        cap_pose = np.array(
            [
                [*(bpos0 + T_f2[:3, :3] @ np.array([0.0, 0.0, 0.06])), *q_bot],
                [5.0, 5.0, 1.06, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        bottle_vel = np.array([[*bvel0, 0.0, 0.0, 0.0], [0, 0, 0, 0, 0, 0]], dtype=np.float32)

        sim.set_state(
            q=q0.astype(np.float32),
            qd=np.zeros((2, 18), dtype=np.float32),
            filtered_qd=np.zeros((2, 18), dtype=np.float32),
            target=q16_0.astype(np.float32),
            target_qd=np.zeros((2, 16), dtype=np.float32),
            kp=kp,
            kd=kd,
            effort=np.zeros((2, 16), dtype=np.float32),
            bottle_pose=bottle_pose,
            cap_pose=cap_pose,
            bottle_vel=bottle_vel,
            cap_vel=np.zeros((2, 6), dtype=np.float32),
            thread=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            params=np.tile(_default_params_row(thread_oracle, gravity=0.0), (2, 1)),
        )

        max_dq_primary = 0.0
        max_dtau_primary = 0.0
        max_f1_force = 0.0
        max_f2_or_peak_force = 0.0
        for _ in range(25):
            sim.step(steps=1)
            st = sim.get_state()
            max_f1_force = max(max_f1_force, float(abs(st["forces"][0, 0]) + abs(st["forces"][0, 1])))
            f2_now = float(abs(st["forces"][0, 2]) + abs(st["forces"][0, 3]))
            peak_diag = float(st["diagnostics"][0, 1]) if "diagnostics" in st else 0.0
            max_f2_or_peak_force = max(max_f2_or_peak_force, f2_now, peak_diag)
            max_dq_primary = max(max_dq_primary, float(abs(st["q"][0, 7] - st["q"][1, 7])))
            max_dtau_primary = max(max_dtau_primary, float(abs(st["tau"][0, 7] - st["tau"][1, 7])))
            bv = st["bottle_vel"].copy()
            bv[0, :3] = bvel0.astype(np.float32)
            sim.set_state(bottle_vel=bv)

        st_end = sim.get_state()
        mimic_err = float(abs(st_end["q"][0, 8] - st_end["q"][0, 7]))
        assert max_f1_force < 1e-6, f"Primary finger unexpectedly contacted bottle (f1={max_f1_force} N)"
        assert max_f2_or_peak_force > 1e-2, "Mimic finger never registered contact force from bottle push"
        assert max_dq_primary > 1e-4 and max_dtau_primary > 1e-3, (
            f"ANTI-REWARD-HACK FAILURE: Pushing on mimic finger produced NO primary actuator response "
            f"(max_dq1={max_dq_primary:.3e} m, max_dtau1={max_dtau_primary:.3e} N, peak_f={max_f2_or_peak_force:.3e} N). "
            "Mimic finger may be purely kinematic copy with broken load coupling!"
        )
        assert mimic_err < 1e-5, f"Mimic finger diverged from primary finger by {mimic_err * 1e3:.3f} mm"

    def test_fp32_bitwise_determinism(self, oracle: OpenArmOracle, thread_oracle: GL45ThreadOracle) -> None:
        """Determinism Audit: two independent GPU runs MUST be FP32 bitwise identical."""
        num_envs = 32
        rng = np.random.default_rng(7777)
        q0 = oracle.sample_random_q18(rng, n=num_envs, enforce_mimic=True).astype(np.float32)
        qd0 = rng.uniform(-0.5, 0.5, size=(num_envs, 18)).astype(np.float32)
        targets = [
            rng.uniform(-0.5, 0.5, size=(num_envs, 16)).astype(np.float32) for _ in range(10)
        ]
        params = np.tile(_default_params_row(thread_oracle, table_z=DEFAULT_TABLE_Z_M), (num_envs, 1))
        bpose = np.tile(
            np.array([0.34, -0.04, DEFAULT_TABLE_Z_M + 0.05, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            (num_envs, 1),
        )
        cpose = np.tile(
            np.array([0.34, -0.04, DEFAULT_TABLE_Z_M + 0.0925, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            (num_envs, 1),
        )

        def _run_once() -> Dict[str, np.ndarray]:
            s = _create_fast_sim(num_envs=num_envs, dt=0.001, stage=2, mode=1)
            s.set_state(
                q=q0.copy(),
                qd=qd0.copy(),
                filtered_qd=qd0.copy(),
                target=targets[0].copy(),
                target_qd=np.zeros((num_envs, 16), dtype=np.float32),
                kp=np.full((num_envs, 16), 40.0, dtype=np.float32),
                kd=np.full((num_envs, 16), 3.0, dtype=np.float32),
                effort=np.tile(oracle.effort_limits_16().astype(np.float32), (num_envs, 1)),
                bottle_pose=bpose.copy(),
                cap_pose=cpose.copy(),
                bottle_vel=np.zeros((num_envs, 6), dtype=np.float32),
                cap_vel=np.zeros((num_envs, 6), dtype=np.float32),
                thread=np.zeros((num_envs, 3), dtype=np.float32),
                params=params.copy(),
            )
            for tgt in targets:
                s.step(target=tgt, steps=20)
            return {k: np.array(v, copy=True) for k, v in s.get_state().items()}

        run_a = _run_once()
        run_b = _run_once()
        for key in ("q", "qd", "filtered_qd", "tau", "bottle_pose", "bottle_vel", "cap_pose", "cap_vel", "thread", "forces", "fk", "qdd"):
            if key not in run_a:
                continue
            a_u32 = np.ascontiguousarray(run_a[key], dtype=np.float32).view(np.uint32)
            b_u32 = np.ascontiguousarray(run_b[key], dtype=np.float32).view(np.uint32)
            assert np.array_equal(a_u32, b_u32), f"Non-deterministic FP32 bits detected in state[{key!r}]"

    @pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck", "initcheck"])
    def test_compute_sanitizer_zero_errors(self, tool: str) -> None:
        """Sanitizer Audit: compute-sanitizer must report 0 errors across all 4 tools."""
        bench = _find_bench_binary()
        if bench is None:
            if REQUIRE_SIM:
                pytest.fail("AUDIT_REQUIRE_SIM=1 but compiled bench_openarm binary was not found")
            pytest.skip("bench_openarm binary not built yet (Round 1)")
        if not Path(COMPUTE_SANITIZER).is_file() and shutil.which("compute-sanitizer") is None:
            if REQUIRE_SIM:
                pytest.fail(f"compute-sanitizer not found at {COMPUTE_SANITIZER}")
            pytest.skip("compute-sanitizer not available on this host")

        san_bin = COMPUTE_SANITIZER if Path(COMPUTE_SANITIZER).is_file() else "compute-sanitizer"
        # Correctness sanitizer check (not a timed benchmark — does not need /tmp/mmp_gpu_bench.lock).
        # bench_openarm takes positional args: <ticks> <runs> <only_worlds>
        cmd = [san_bin, "--tool", tool, "--error-exitcode", "1", str(bench), "2", "1", "64"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        combined = proc.stdout + "\n" + proc.stderr
        assert proc.returncode == 0, f"compute-sanitizer --tool {tool} failed:\n{combined}"
        zero_ok = (
            "ERROR SUMMARY: 0 errors" in combined
            or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in combined
        )
        assert zero_ok, f"compute-sanitizer --tool {tool} did not report 0 errors/hazards:\n{combined}"

    def test_bench_openarm_anti_fake_benchmark_audit(self) -> None:
        """Anti-Fake-Benchmark Audit: verifies synchronized CUDA events, flock discipline, and real work."""
        # 1. Source-level audit of bench_openarm.cu + C API readback
        sim_dir = REPO_ROOT / "src" / "sim"
        bench_sources = list(sim_dir.glob("*bench*.cu")) if sim_dir.is_dir() else []
        if not bench_sources:
            if REQUIRE_SIM:
                pytest.fail("AUDIT_REQUIRE_SIM=1 but no src/sim/*bench*.cu found")
            pytest.skip("Task 2 src/sim benchmark source not present yet (Round 1)")

        src_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in bench_sources)
        api_text = "\n".join(
            p.read_text(encoding="utf-8", errors="replace") for p in sim_dir.glob("*.cu")
        )
        assert "cudaEventRecord" in src_text and "cudaEventSynchronize" in src_text, (
            "Benchmark source must use synchronized CUDA events (cudaEventRecord + cudaEventSynchronize)"
        )
        assert "cudaEventElapsedTime" in src_text, "Benchmark source must measure GPU time with cudaEventElapsedTime"
        assert ("cudaMemcpy" in src_text or "b.get(" in src_text) and "cudaMemcpy" in api_text, (
            "Benchmark must read back and checksum device state to prevent dead-code elimination"
        )

        # 2. Runtime execution under flock mutex (per SPEC.md GPU benchmark discipline)
        bench = _find_bench_binary()
        if bench is None:
            if REQUIRE_SIM:
                pytest.fail("AUDIT_REQUIRE_SIM=1 but compiled bench_openarm binary was not found")
            pytest.skip("bench_openarm binary not built yet")

        flock_bin = shutil.which("flock")
        cmd = [str(bench), "10", "3", "1024"]
        if flock_bin:
            cmd = [flock_bin, "-w", "300", "/tmp/mmp_gpu_bench.lock"] + cmd
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
        out = proc.stdout + "\n" + proc.stderr
        assert proc.returncode == 0, f"bench_openarm exited with {proc.returncode}:\n{out}"
        # Verify positive finite numeric throughput AND non-zero loaded worlds & checksum
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln[0].isdigit()]
        assert len(lines) >= 3, f"Expected Stage 0/1/2 rows from bench_openarm:\n{out}"
        for ln in lines:
            cols = ln.split(",")
            assert len(cols) >= 7, f"Unexpected bench_openarm CSV row: {ln}"
            ms = float(cols[3])
            tps = float(cols[4])
            loaded = int(cols[5])
            checksum = float(cols[6])
            assert ms > 0.0 and tps > 0.0 and math.isfinite(checksum) and abs(checksum) > 1.0
            assert loaded == 1024, f"Expected all 1024 worlds actively loaded with contacts, got {loaded} ({ln})"
