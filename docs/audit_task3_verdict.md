# Task 3 Round 2 Adversarial Audit Verdict

**VERDICT: `PASS`**

- **Audited Commit (Task 3 Astra):** `c1b659fa09194e679f24e611c394dd622ea0d3e9` (`t3/task-3-astra-real2sim-sysid-anvil-mcap`)
- **Auditor:** Neon (Task 3 Overseer & Independent Real2Sim / SysID / 4-Camera Oracle)
- **Audit Environment:** `ssh popdesk`, isolated directory `~/metamorphysics-mmp/work/task3_audit/`, Python 3.11.9 (`mcap 1.7.0`, `mcap-protobuf-support 0.6.0`, `mujoco 4.2.0`, `numpy 2.4.6`, `scipy 1.17.1`, `opencv-python-headless 5.1.0.95`, `pytest 9.2.0`)
- **Test Results:**
  - Independent Strict Adversarial Audit Suite (`MMP_AUDIT_STRICT=1 pytest -v tests/audit_task3/test_audit_task3.py`): **28 passed, 0 failed, 0 skipped** (`10.66 s`)
  - Astra Task 3 Integration Suite (`pytest -v tests/test_task3_real2sim.py`): **10 passed, 0 failed, 0 skipped** (`12.03 s`)
  - **Total:** **38 / 38 passed**

---

## 1. Gate-by-Gate Independent Verification Summary

| Audit Gate | Status | Independent Measurement / Evidence |
|---|---|---|
| **1. 4-Camera Calibrated Projection (`plumb_bob` + `equidistant`)** | **PASS** | Max pixel discrepancy vs independent NumPy analytical oracle across dense 627-point FOV grids + optical axis (`tolerance < 1e-3 px`): `chest_cam` **`1.137e-13 px`**, `waist_cam` **`1.271e-13 px`**, `left_wrist_cam` **`1.271e-13 px`**, `right_wrist_cam` **`1.271e-13 px`**. Unprojection max error `<= 1.11e-15` (including all 4 `640x480` corners for `plumb_bob` and identical `>90 deg` outer-corner hemisphere NaN masking for `equidistant`). All 4 `K`, `D`, `T_parent_cam` match Dec 9 calibrations `< 1e-12`. |
| **2. Zero Train/Held-Out Leakage & Open-Loop SysID** | **PASS** | Strictly disjoint splits verified by path, canonical key, SHA-256, and wall-clock `start_log_ns..end_log_ns`: `27` train (`actuator-sysid-*` only), `5` held-out (`friction-left-j4`, `friction-right-j3`, `tones-right-j1/j4/j6`), `4` `human-bottle-unscrew`, `3` `live-teleop` (**0 overlap**). `sysid.fit()` refuses non-train inputs. Live recomputation of all 5 held-out episodes reproduces saved RMSEs (`0.004148 rad` joint, `2.475 mm` TCP) to `< 1e-9`; wildly corrupting `q[1:] = 99.0`, `qd[1:] = -50.0`, `tau[1:] = 123.0` produces **bit-identical** open-loop trajectories (`q`, `qd`, `jaw_torque`). Damiao clamps `KP_MAX = 500.0`, `KD_MAX = 5.0` enforced; independently fitted velocity LPF lag (no hardcoded prior) has mean **`4.871 ms`** (`[4.706, 5.053] ms`, matching `SPEC.md`'s `4.88 ± 0.28 ms`). Gravity scales match `popdesk:anvil2.json` and `anvil:~/.anvil/workcell.json` bit-for-bit (`< 1e-12`); software offsets verified `0.0`. |
| **3. No-Jaw-Position-Leakage Replay Audit** | **PASS** | Manual audit (`python/openarm_mmp/real2sim.py:32-104`) and behavioral obstruction probes on `human-bottle-unscrew/0001.mcap` confirm zero measured-jaw leakage. Direct `+10 mm` (`0.5716 rad`) simulated jaw offset alters `motor_torque` by `0.0572 N·m` (`= kp_jaw * dq = 0.1 * 0.5716`, exact). Injecting a physical `28 mm` bottle jaw-stop obstruction into `real2sim.simulate()` under identical recorded commands yields **`max_jaw_pos_diff = 28.00 mm`** and **`max_jaw_tau_diff = 1.3338 N·m`**, matching `motor_torque(q_sim, qd_sim, cmd)` to `< 1e-12 N·m`, while corrupting `e.q[1:]` leaves `jaw_torque` bit-identical. |
| **4. HOME Seed Purity Audit** | **PASS** | All `6` seeds in `configs/real_home_seeds.json` verified via independent URDF FK oracle: open fingers `49.08–49.87 mm` (`<= 50.0 mm` URDF limit), centered on hardware HOME (`[0,0,0,pi/2,0,0,0] ± 0.04 rad`), stationary `>= 100 ms` (`|qd| <= 0.1 rad/s`). Left/right TCP clearances from `scene.json` bottle base: `173.0–181.9 mm` (left) / `103.6–111.5 mm` (right); from `human-0001` triangulated base: `269.7–278.3 mm` (left) / `31.0–39.9 mm` vertically above the closed cap (right). Independently verified `human-bottle-unscrew/0003.mcap` reaches `50.78 mm > 50.0 mm` right-finger travel at reset and was honestly excluded rather than clamped. |
| **5. Provenance, Real `t_ns` Timestamps & Read-Only `anvil`** | **PASS** | `validate_configs_provenance("configs/")` reports **0 violations** across all 4 JSON configs; zero unmarked PopSim values (`finger_damping_ns_m=60.5` and `finger_friction_n=9.26` verified directly in `openarm_v1.urdf`; unverified `jaw_rotor_kg_m2=0.002` and divergence thresholds explicitly tagged `unverified_placeholder`). All **39 / 39** cached MCAPs verified live against manifest SHA-256 and real hardware `t_ns` jitter (`dt_std_ms` in **`[0.1203, 1.4938] ms`**, zero synthetic uniform timestamps). Static & manual audit of `scripts/fetch_anvil_data.py` confirms strictly read-only `anvil` access (`scp -3 anvil:<src> popdesk:<dst>.partial` and `ssh anvil ".../python -B - <src>"` streaming from `io.BytesIO` to stdout; **0** writes, installs, or robot commands). |

---

## 2. Measured Discrepancies vs Independent Oracle

- **Camera Forward Projection (`chest_cam`, `waist_cam`, `left_wrist_cam`, `right_wrist_cam`):** `1.14e-13 – 1.27e-13 px` (requirement `< 1e-3 px`)
- **Camera Unprojection (interior + corners):** `4.44e-16 – 1.11e-15` normalized units; fisheye forward-hemisphere masking identical to oracle
- **Synthetic `cameras.align_pose` Stress Test (all 4 cameras):**
  - `2 mm` depth noise, unoccluded: `0.21–0.31 mm` translation error, `0.07–0.30 deg` axis error (`4/4` converged)
  - `2 mm` depth noise + `20%` bottom silhouette occlusion: `3.15–4.33 mm` translation error, `2.09–2.94 deg` axis error (`4/4` converged)
- **Held-Out Open-Loop Replay RMSE vs Saved `configs/anvil2_sysid.json`:** `< 1e-9` exact match across all 5 held-out episodes (`0.004148 rad` joint / `2.475 mm` TCP), `human-bottle-unscrew/0001.mcap` (`0.008590 rad` / `7.528 mm` TCP / `17.80 mm` finger), and `live-teleop/0005.mcap` (`0.009636 rad` / `8.587 mm` TCP / `14.08 mm` finger)
- **Fitted Velocity LPF vs `SPEC.md` (`4.88 ± 0.28 ms`):** `4.871 ms` mean (`-0.009 ms` delta; range `4.706–5.053 ms`)
- **Gravity Scales vs `anvil:~/.anvil/workcell.json`:** `< 1e-12` exact match across all 14 arm joints

---

## 3. Non-Blocking Caveats (No Blocking Findings)

1. **`configs/bottle_gl45.json` not emitted:** `SPEC.md` (line 77) lists `configs/bottle_gl45.json` under Task 3 alongside `anvil2_sysid.json` and `workcell_config.json`. Astra placed the DIN 168-1 bottle/cap cylinder dimensions and mass inside `configs/workcell_config.json` (`geometry`, tagged `din_168_1`), without emitting a separate `configs/bottle_gl45.json` carrying DIN 168-1 thread geometry (`pitch_m=0.004`, `starts=1`, `neck_turns=3`, `neck_major/minor`, `cap_major/minor`) and `unverified_placeholder`-tagged thread resistance (`breakaway_torque_Nm`, `running_torque_Nm`, `seal_release_angle_rad`, `damping`, `thread_friction`). Zero unmarked PopSim parameters were leaked; downstream integration should ensure `configs/bottle_gl45.json` is added if Task 1/2/4 consumers expect that filename.
2. **Jaw velocity LPF omitted in `real2sim.simulate`:** `python/openarm_mmp/real2sim.py:90-99` applies the fitted `~4.87 ms` first-order LPF to the 14 arm joints (`v[ARMS]`) but steps `v[JAWS]` without LPF (and uses `unverified_placeholder` `jaw_rotor_kg_m2 = 0.002` since jaws were not excited in actuator SysID sweeps). Documented transparently in `docs/task3_real2sim_report.md`.
3. **`cameras.align_pose` uses L2 LM without robust loss:** `python/openarm_mmp/cameras.py:242` uses `least_squares(..., method="lm")` on convex-hull support distances, which achieves sub-millimeter accuracy (`0.21–0.31 mm`) on unoccluded noisy depth but incurs `3.15–4.33 mm` bias under `20%` partial silhouette occlusion. Switching to a robust loss (`soft_l1`/`huber` with `trf`) would improve occluded tracking in future work.
4. **Pre-existing Round 1 audit test-adapter adjustments:** During Round 2 integration, our pre-written Round 1 adapter in `tests/audit_task3/test_audit_task3.py` was updated (without touching any of Astra's production files) to: (a) replace process-salted `hash(cam_name)` with deterministic `zlib.crc32` in our own oracle self-test, and (b) invoke Astra's actual API names (`cameras.load_cameras`, `real2sim.motor_torque`, `real2sim.simulate`, and direct live `sysid.read_episode` `t_ns` inspection on cached MCAPs) for direct behavioral verification rather than brittle name/string matching.
