# Task 2 Independent Physics Oracle & Adversarial Audit Criteria (Neon)

This document specifies the mathematical derivation, asset provenance, self-verification residuals, and Round 2 pass/fail gates for the independent Task 2 physics oracle ([oracle_openarm_physics.py](../tests/audit_task2/oracle_openarm_physics.py)) and adversarial audit suite ([test_audit_task2.py](../tests/audit_task2/test_audit_task2.py)).

The oracle is implemented strictly in pure Python + NumPy (`float64`) from first principles (Featherstone, *Rigid Body Dynamics Algorithms*, 2008) with **zero shared code** against `src/sim/`, `generated/`, Bullet 4, or Pinocchio.

---

## 1. Ground-Truth Asset Extraction & Provenance

All physical constants are loaded directly from the read-only workcell assets on `ssh popdesk`:

| Parameter Group | Source File | Provenance Tag | Key Verified Facts |
|---|---|---|---|
| Robot kinematics, inertials, limits, mimic | `/home/devrajput/metamorphysics-assets/sim-workflows-testing/assets/robot/openarm_v1.urdf` | `openarm_v1_urdf` | 30 links, 29 joints, 18 movable (16 actuated + 2 mimic). Left/right arm mass `6.6000 kg` each; torso `body_link0` `13.89 kg`. |
| Gravity calibration scales | `/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/gravity/anvil2.json` | `anvil2_sysid` | Left J1–J7 `[0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074]`; Right J1–J7 `[0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867]`. |
| Workcell table height | `.../photoreal-sim-env/scene.json` | `dec9_calib` | `table_z = 0.29794823 m`, `bottle_live_base_m = [0.3340, -0.0391, 0.3351]`. |
| GL45 bottle & DIN 168-1 thread geometry | `/home/devrajput/metamorphysics-assets/sim-workflows-testing/config/bottle.json` | `din_168_1` | `R_glass = 0.028 m`, `H_glass = 0.100 m`, `R_cap = 0.027 m`, `H_cap = 0.025 m`, `H_closed = 0.105 m`, `m_total = 0.115 kg`, pitch `p = 0.004 m`, 1 start, 3 neck turns (`12 mm` / `6*pi rad`), neck `45.0 / 42.3 mm`, cap `45.15 / 42.45 mm`. |
| GL45 thread resistance dynamics | `bottle.json` (`thread_dynamics` & `contact.friction`) | `unverified_placeholder` | `breakaway = 0.12 N·m`, `running = 0.004 N·m`, `seal_release_angle = 0.25 rad`, `damping = 0.002 N·m·s/rad`, `thread_mu = 0.20` (must be domain-randomized in RL; never treated as measured ground truth). |
| Damiao MIT actuator hardware limits | `SPEC.md` | `anvil2_sysid` | Wire clamp `kp_eff = min(kp, 500.0)`, `kd_eff = min(kd, 5.0)`; velocity LPF time constant `tau = 4.88 ± 0.28 ms`. |

### Critical URDF Structural Traps Captured by the Oracle
1. **Branching Arm Tree (NOT a serial 9-link chain)**: Both `*_finger_joint1` (`*_right_finger`) and `*_finger_joint2` (`*_left_finger`) attach directly to `*_hand` (fixed to `*_link7`). Each arm has branching parent array `[-1, 0, 1, 2, 3, 4, 5, 6, 6]`.
2. **Mandatory Fixed-Link Mass Lumping**: `left_hand` and `right_hand` (`0.700 kg` each, CoM `(0, 0.002, 0.03)`) attach via fixed joints (`xyz=(0,0,0.1001)`) to `left_link7` and `right_link7`. Omitting their spatial congruence $I_7 \leftarrow I_7 + ({}^7 X_{\text{hand}}^*) I_{\text{hand}} ({}^{\text{hand}} X_7)$ corrupts wrist mass/inertia by >150%.
3. **Left/Right Sign Asymmetries**:
   - `left_joint_7` axis is `(0, -1, 0)` vs `right_joint_7` axis `(0, +1, 0)`.
   - `left_joint_2` origin `rpy=(-pi/2, 0, 0)`, limits `[-3.3161, 0.1745]` vs `right_joint_2` `rpy=(+pi/2, 0, 0)`, limits `[-0.1745, 3.3161]`.
4. **Fingertip Pad Geometry**: From `policy_hulls/{left_right,left_left}_finger_c*.obj`, the fingertip pads (`z > 0.05 m`) span `y ∈ [-0.007, +0.007]`, `z ∈ [0.050, 0.088]` in each finger frame (`z = 0.065 m` aligns with `*_hand_tcp` at `z_hand = 0.080 m`).

---

## 2. Independent Oracle Mathematical Formulation

### 2.1 Forward Kinematics (All 30 Links)
URDF fixed-axis `rpy` transforms use $R(\phi, \theta, \psi) = R_z(\psi) R_y(\theta) R_x(\phi)$. Revolute joints apply Rodrigues' rotation $R(\hat{a}, q)$ and prismatic joints translate by $q \hat{a}$. All 30 links are evaluated in topological order from `world`.

### 2.2 Spatial Vector Algebra, CRBA & RNEA
Using Featherstone's 6D motion $[\omega; v_O]$ and force $[n_O; f]$ convention:
- Motion transform ${}^A X_B = \begin{bmatrix} R_{AB} & 0 \\ [p_{AB}]_\times R_{AB} & R_{AB} \end{bmatrix}$, inverse ${}^B X_A = \begin{bmatrix} R_{AB}^T & 0 \\ -R_{AB}^T [p_{AB}]_\times & R_{AB}^T \end{bmatrix}$, force transform ${}^A X_B^* = ({}^B X_A)^T$.
- Spatial inertia at frame origin: $I_O = \begin{bmatrix} I_C - m [c]_\times^2 & m [c]_\times \\ -m [c]_\times & m I_3 \end{bmatrix}$.
- **CRBA** computes the exact $9 \times 9$ symmetric positive-definite mass matrix $M(q)$ for each branching arm.
- **RNEA** computes exact inverse dynamics $\tau = M(q)\ddot{q} + c(q, \dot{q}) + g(q)$ and bias vector $C(q,\dot{q})$.
- **Contact Impulse Response**: For world impulse $\lambda \in \mathbb{R}^3$ on link $k$ at point $p_W$ with linear Jacobian $J_{\text{lin}} \in \mathbb{R}^{3 \times 9}$:
  - Unconstrained 9-DOF: $\Delta \dot{q} = M^{-1} J_{\text{lin}}^T \lambda$.
  - Mimic-coupled 8-DOF ($q_{f2} = q_{f1}$, projection $G \in \mathbb{R}^{9 \times 8}$):
    $$\Delta \dot{q}_{\text{mimic}} = G (G^T M G)^{-1} G^T J_{\text{lin}}^T \lambda = \left(M^{-1} - M^{-1} A^T (A M^{-1} A^T)^{-1} A M^{-1}\right) J_{\text{lin}}^T \lambda.$$

### 2.3 Analytical Rigid-Body, Thread & Damiao Benchmarks
- **Ballistic Free-Fall**: $z(t) = z_0 + v_0 t - \frac{1}{2} g t^2$, impact time $t^* = (v_{z0} + \sqrt{v_{z0}^2 + 2 g (z_0 - z_{\text{floor}})}) / g$.
- **Coulomb Sliding**: Static threshold $F_s = \mu m g$; acceleration $a = \text{sign}(F)\max(0, (|F| - \mu m g)/m)$.
- **Cylinder Tipping (GL45 Bottle)**:
  - Tipping force at push height $h_p = 0.085\text{ m}$: $F_{\text{tip}} = m g R / h_p = 0.3716\text{ N}$.
  - Tipping-before-sliding friction boundary: $\mu > R / h_p = 0.3294$.
  - Critical CoM tilt angle: $\theta_{\text{crit}} = \arctan(R / h_{\text{com}}) = 29.25^\circ$.
  - Minimum pivot-constrained horizontal impulse at $h_p = 0.085\text{ m}$: $J_{\text{tip}} = 0.03364\text{ N}\cdot\text{s}$.
- **DIN 168-1 GL45 Helical Thread**:
  - Helical lift: $\Delta z(\theta) = \frac{p}{2\pi}\theta = 0.6366\text{ mm/rad}$ ($4.0\text{ mm/turn}$, $12.0\text{ mm}$ at $6\pi\text{ rad}$).
  - Pitch diameter $d_2 = 43.65\text{ mm}$, lead angle $\lambda = 1.671^\circ$, self-locking threshold $\mu_{\text{lock}} = \tan\lambda = 0.0292 < 0.20$.
- **Damiao MIT Clamp & 4.88 ms LPF**:
  - Gain clamps: $k_{p,\text{eff}} = \text{clip}(k_p, 0, 500)$, $k_{d,\text{eff}} = \text{clip}(k_d, 0, 5)$.
  - 1 ms discrete smoothing factor: $\alpha_{\text{exact}} = 1 - e^{-\Delta t / 0.00488} = 0.18529$ (backward-Euler $\alpha_{\text{euler}} = 0.17007$).

---

## 3. Round 1 Oracle Self-Verification Results (`popdesk`)

Executed via `/home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/audit_task2/test_audit_task2.py` against real assets on `popdesk` (8 random full-range bimanual configs, both left & right 9-DOF trees):

| Internal Consistency Check | Measured Max Error | Gate | Status |
|---|---|---|---|
| CRBA mass matrix symmetry $\|M - M^T\|_\infty$ | `0.000e+00` | `< 1e-14` | PASS |
| CRBA mass matrix min eigenvalue $\lambda_{\min}(M)$ | `4.6921e-04` | `> 0` | PASS |
| Kinetic energy identity $|\frac{1}{2}\dot{q}^T M \dot{q} - T_{\text{FK}}|$ | `6.661e-16` | `< 1e-12` | PASS |
| RNEA linearity $\|\tau_{\text{RNEA}} - (M\ddot{q} + C)\|_\infty$ | `5.329e-15` | `< 1e-12` | PASS |
| Gravity torque vs potential energy gradient $\|g_{\text{RNEA}} - \nabla_q U\|_\infty$ | `8.656e-09` | `< 1e-7` | PASS |
| Independent Euler-Lagrange residual $\|\frac{d}{dt}\frac{\partial L}{\partial\dot{q}} - \frac{\partial L}{\partial q} - \tau_{\text{RNEA}}\|_\infty$ | `1.366e-07` | `< 1e-6` | PASS |
| Mimic projection $G(G^T M G)^{-1}G^T$ vs Schur complement | `< 1e-12` | `< 1e-12` | PASS |

---

## 4. Round 2 Adversarial Audit Criteria (Strict Gates)

In Round 2, run with `AUDIT_REQUIRE_SIM=1` on `ssh popdesk` so missing simulator artifacts fail rather than skip:

```bash
AUDIT_REQUIRE_SIM=1 /home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/audit_task2/test_audit_task2.py
```

| Audit Gate | Test Name | Pass Criterion |
|---|---|---|
| **FK Parity (All 30 Links)** | `test_fk_parity_all_30_links` | Max position error `< 1e-4 m` and geodesic rotation error `< 1e-3 rad` across 32 valid poses (including zero pose & finger extremes) and all 30 links. |
| **ABA Free Dynamics Parity** | `test_aba_free_dynamics_parity` | Single-step `qdd` matches CRBA/RNEA oracle within `< 1e-3` rel/abs on pure-inertia (`g=0, qd=0`) and Coriolis+gravity (`g=-9.81, qd!=0`) regimes. |
| **Contact Impulse Response** | `test_contact_impulse_response_parity` | Finger-bottle collision $\Delta \dot{q}$ matches $M^{-1} J_{\text{lin}}^T \lambda$ within `< 1e-3` rel/abs. |
| **Damiao Wire Clamp & LPF** | `test_damiao_wire_clamp_and_lpf_lag` | `kd=12.0` matches `kd=5.0` identically (`< 1e-6`), `kd=2.0` differs, `kp=800.0` matches `kp=500.0`; `STAGE_2` 1 ms LPF step ratio matches `4.88 ms` filter (`~0.170–0.185`). |
| **Bottle Not Glued Trap** | `test_trap_bottle_not_glued_tips_over` | Unheld bottle on high-friction table (`mu=0.85`) pushed near top (`2.5x J_tip`) MUST tilt `> 45 deg`. |
| **Bottle 5 s Resting Stability** | `test_trap_bottle_resting_stability_5s` | Over 5.0 s (`5000` steps), table penetration `< 0.2 mm`, total XY & post-settle XYZ drift `< 0.5 mm`, tilt `< 1 deg`. |
| **GL45 Thread Engagement & Release** | `test_trap_cap_thread_engagement_pitch_and_release` | (1) Axial pull without rotation lifts `< 1.0 mm` & `detached == 0`; (2) `0.4x` breakaway torque yields `|theta| < 0.05 rad`; (3) `2.5x` breakaway advances smoothly at `4 mm/turn` pitch (`< 0.2 mm` error); (4) detaches at `>= 6*pi rad` (`12 mm`) and separates freely in 6-DOF (`> 10 mm`). |
| **Finger Mimic Load Coupling** | `test_trap_finger_mimic_load_coupling` | External load solely on mimic finger (`left_left_finger`) produces non-zero contact force, measurable displacement/torque response on primary actuator `left_finger_joint1`, and mimic tracking error `< 2 mm`. |
| **FP32 Bitwise Determinism** | `test_fp32_bitwise_determinism` | Exact `uint32` bitwise identity across two independent 32-env, 200-step GPU runs across all state tensors. |
| **CUDA Compute Sanitizer** | `test_compute_sanitizer_zero_errors` | `compute-sanitizer --tool {memcheck,racecheck,synccheck,initcheck}` exits 0 with `ERROR SUMMARY: 0 errors`. |
| **Anti-Fake Benchmark Audit** | `test_bench_openarm_anti_fake_benchmark_audit` | Source uses `cudaEventRecord` + `cudaEventSynchronize` + `cudaEventElapsedTime` + device-to-host readback/checksum; binary runs cleanly under `flock -w 300 /tmp/mmp_gpu_bench.lock` with finite positive throughput. |
