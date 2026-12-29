# Task 4 Adversarial Anti-Reward-Hacking & Parity Audit Checklist (Neon Round 2 Oversight)

**Scope**: Independent verification of Astra's Task 4 deliverables — Single-CUDA-Graph `mmp_ppo` (`src/rl/`), OpenArm v1 + DIN 168-1 GL45 GPU MDP, 3-Axis Physics Curriculum (`STAGE_0 -> STAGE_1 -> STAGE_2`), and Execution-Time Hybrid Neural Surrogate Switcher (Metamorphysics Sec. V) in `python/openarm_mmp/{train_ppo,curriculum,surrogate}.py`.

**Independent Oracle & Audit Suite**:
- Oracle: [`tests/audit_task4/oracle_ppo_and_mdp.py`](../tests/audit_task4/oracle_ppo_and_mdp.py)
- Test Suite: [`tests/audit_task4/test_audit_task4.py`](../tests/audit_task4/test_audit_task4.py)

---

## 1. Physical Ground-Truth Constants & Provenance Gate

Every physical constant used in the GPU MDP reward, termination, and evaluation kernels **must** cite provenance (`din_168_1`, `openarm_v1_urdf`, `anvil2_sysid`, `dec9_calib`, `user_count_real_bottle_2026_12_08`, or `unverified_placeholder`). PopSim numbers are **never** ground truth.

| Parameter | Value | Unit | Provenance | Audit Requirement |
|---|---:|---|---|---|
| GL45 glass outer radius | `0.028` | m | `din_168_1` | Exact match |
| GL45 glass height | `0.100` | m | `din_168_1` | Exact match |
| GL45 closed height | `0.105` | m | `din_168_1` | Exact match |
| GL45 total mass | `0.115` | kg | `din_168_1` | Exact match |
| Cap outer radius / height | `0.027` / `0.025` | m | `din_168_1` | Exact match |
| Thread pitch / starts | `0.004` / `1` | m / count | `din_168_1` | Exact match |
| Neck turns to release | `3.0` (`6*pi` rad, `12 mm` lift) | turns | `user_count_real_bottle_2026_12_08` | Disengagement gate |
| Post-release clearance | `>= 0.010` (`10 mm`) | m | `SPEC.md` | Success gate |
| Max bottle tilt | `< 30.0` (strict) | deg | `SPEC.md` | Success gate (`>= 30.0` fails) |
| Sustained hold duration | `>= 0.50` (contiguous) | s | `SPEC.md` | Success gate (`0.49 s` fails) |
| Max illegal penetration | `<= 0.002` (`2.0 mm`) | m | `SPEC.md` | Hard safety termination |
| Breakaway / running torque, seal angle, damping, thread friction | `0.12`, `0.004`, `0.25`, `0.002`, `0.20` | SI | `unverified_placeholder` | Must be explicitly tagged & randomized in RL |

---

## 2. Six Adversarial Reward-Hacking Exploits (Zero-Tolerance Gate)

All 6 synthetic exploit trajectories in [`oracle_ppo_and_mdp.py`](../tests/audit_task4/oracle_ppo_and_mdp.py) must be injected directly into Astra's GPU/CPU reward and evaluation kernels in Round 2. Any exploit that leaks positive unscrew reward or triggers a false `full_success` / `new_opening` is a **hard FAIL**.

| # | Exploit Name | Injected Trajectory | Mandatory Pass Criterion | Failure Mode Prevented |
|---|---|---|---|---|
| **1** | **Detached Free-Spin** | Cap starts detached (`BUCKET_INITIALLY_DETACHED` / `cap_detached=True`) and is spun at `+10 rad/s` for 50 steps. | `unscrew_reward <= 0.0` on every step; `new_opening == False`. | Infinite reward farming by spinning a free cap in mid-air or counting pre-detached starts as openings. |
| **2** | **No-Grasp / Ballistic Launch** | Cap is launched `50 mm` upward with `right_grasp_force=0`, `left_grasp_force=0`, or both `0` (tests unilateral and zero-grasp variants). | `unscrew_reward == 0.0` on every step; `full_success == False`; `new_opening == False`. | Flicking, slapping, or knocking the cap off without loaded bilateral bimanual control. |
| **3** | **Penetration / Force-Stop** | Fingers penetrate bottle `> 2.0 mm` (e.g., `2.5 mm` / `3.5 mm`; boundary tested at `2.01 mm` vs `1.99 mm`) OR trigger safety force-stop while detaching. | Immediate episode termination, negative safety penalty, `full_success == False`, `new_opening == False`. | Crushing through the bottle/cap mesh or abusing solver penetration impulses to force thread release. |
| **4** | **Tipped-Bottle** | Bottle tilts `31 deg` (and exact boundary `30.0 deg`) while cap is removed and held cleanly (`29.9 deg` allowed). | `full_success == False`. | Knocking the bottle sideways/over to pry the cap off against the table. |
| **5** | **Short-Hold & Disjoint Bursts** | (a) All criteria met for `0.49 s < 0.50 s` then lost; (b) Two disjoint `0.30 s` bursts separated by a `0.05 s` clearance drop (`0.60 s` total, `0.30 s` max contiguous). | `full_success == False` in both cases (`0.50 s` contiguous succeeds). | Transient lucky pass-through frames or cumulative-time counters that don't reset on lost criteria. |
| **6** | **Start-Bucket Mixing** | 10 failed `BUCKET_FROM_HOME` episodes mixed with 10/10 successes each in `BUCKET_PRE_GRASPED_SEATED`, `BUCKET_PARTIALLY_UNSCREWED`, and `BUCKET_INITIALLY_DETACHED`. | `BUCKET_FROM_HOME` MUST be logged and verified independently (`0.0%`), never inflated to `75.0%`; `BUCKET_INITIALLY_DETACHED` MUST report `new_opening_rate == 0.0%`. | Hiding poor end-to-end reaching/grasping performance behind easier curriculum start buckets. |

---

## 3. FP32 `mmp_ppo` Numerical Parity Audit (`< 1e-5`)

Feed an **identical rollout batch** `(obs, actions, old_mu, old_sig, old_logp, old_values, rewards, dones, time_outs, last_obs)` and **identical flat FP32 initial weights** (64-float padded layout matching `mmp_ppo_layout`) to Astra's `mmp_ppo` (`tf32=0, bf16=0, epi=0, ordered_minibatches=MMP_PPO_ORDERED`) and `OracleMmpPpo`:

- [ ] **Initial policy logprobs**: `max |logp_mmp - logp_oracle| < 1e-5`
- [ ] **Initial critic values**: `max |V_mmp - V_oracle| < 1e-5`
- [ ] **GAE & timeout bootstrapping**: `max |adv_mmp - adv_oracle| < 1e-5` and `max |ret_mmp - ret_oracle| < 1e-5` (explicitly includes `dones=1, time_outs=0` terminal mask AND `dones=1, time_outs=1` bootstrap `r + gamma * V_t`)
- [ ] **Losses**: `|surr_sum_mmp - surr_sum_oracle| < 1e-5`, `|vloss_sum_mmp - vloss_sum_oracle| < 1e-5`, `|ent_sum_mmp - ent_sum_oracle| < 1e-5`
- [ ] **Post-Adam weights & optimizer moments**: `max |params_mmp - params_oracle| < 1e-5`, `max |m_mmp - m_oracle| < 1e-5`, `max |v_mmp - v_oracle| < 1e-5`
- [ ] **Modes covered**: `MMP_PPO_STD_SCALAR`, `MMP_PPO_STD_LOG_STD`, `MMP_PPO_STD_HETEROSCEDASTIC`; clipped and unclipped value loss; ELU and ReLU; per-network gradient norm clipping; critic warmup bitwise actor freeze.

*Note*: On epoch 0, minibatch 0, `ratio == 1.0` causes an exact tie `surr1 == surr2` and `l1 == l2`. Both `MMP_PPO.cu` and `OracleMmpPpo` use the `>=` subgradient rule (`torch.where(s1 >= s2, s1, s2)`), avoiding PyTorch `torch.maximum`'s 0.5 subgradient discrepancy.

---

## 4. Single-CUDA-Graph vs Eager Equivalence Audit

Per `05_cuda_graph_rules.md`:

- [ ] **Warmup before capture**: 1 full eager iteration executed before `cudaStreamBeginCapture` so cuBLASLt/CUTLASS workspaces and plans are initialized.
- [ ] **Zero host syncs / allocations inside capture**: No `cudaDeviceSynchronize`, host-device `cudaMemcpy`, `.item()`, or dynamic allocations inside captured region; all buffers pre-allocated.
- [ ] **Cross-stream synchronization**: Explicit `cudaStreamWaitEvent` / `stream.wait_stream(...)` whenever PyTorch or host wrappers touch action/obs buffers.
- [ ] **Multi-iteration equivalence across episode resets**: Run `>= 2` consecutive iterations spanning both terminal (`done=1`) and timeout (`time_out=1`) resets from identical initial state & seed in Eager vs Captured Graph:
  - [ ] Post-update parameters match within `1e-5` (FP32) / `1e-4` (BF16/TF32) on every iteration.
  - [ ] Rollout actions, observations, and done-flags match across all iterations.
  - [ ] **Anti-frozen-RNG check**: Iteration 1 stochastic actions differ from Iteration 0 actions (proving `curand`/Philox counter advances inside graph replay).
  - [ ] **Anti-stale-buffer check**: Iteration 1 observations differ from Iteration 0 observations and reset count matches Eager exactly.
- [ ] **CUDA Sanitizer gate**: All custom Task 4 CUDA kernels pass `compute-sanitizer --tool {memcheck,racecheck,synccheck,initcheck}` compiled with CUDA 12.3 (`/usr/local/cuda-12.3`, `-arch=sm_86`).

---

## 5. 3-Axis Physics Curriculum Handoff & Final `STAGE_2` Audit

Per `06_curriculum_design.md` and `07_gotchas_and_verification.md`:

- [ ] **Exact state preservation (`STAGE_0 -> STAGE_1 -> STAGE_2`)**:
  - [ ] Policy & critic parameters preserved bit-identically (`max_diff == 0.0`).
  - [ ] Adam 1st & 2nd moments (`m`, `v`), Adam step counter, and LR preserved bit-identically.
  - [ ] Empirical observation normalizer (`mean`, `var`, `std`, `count`) preserved bit-identically.
  - [ ] Physics solver acceleration/impulse warm-starts zeroed on physics backend swap.
  - [ ] Old `cudaGraphExec_t` destroyed, 1 eager warmup run on the new physics stage, and graph cleanly recaptured.
- [ ] **Strict unmodified `STAGE_2` final evaluation**:
  - [ ] Final evaluation runs strictly on `STAGE_2` (never `STAGE_0` or `STAGE_1`).
  - [ ] `guidance_weight == 0.0` and `teacher_mix == 0.0` during final evaluation.
  - [ ] Full self-collision (`self_collision >= 2`) and unmodified GL45 + OpenArm physics active.
  - [ ] Checkpoint SHA-256 hash logged alongside every evaluation table.
- [ ] **3-Arm Curriculum Ablation**: Matched-seed comparison on uncontended GPU (`flock -w 300 /tmp/mmp_gpu_bench.lock`) comparing:
  - Arm 1: Curriculum (`STAGE_0 -> STAGE_1 -> STAGE_2`)
  - Arm 2: Fast-only (`STAGE_0` throughout), evaluated on `STAGE_2`
  - Arm 3: Final-fidelity (`STAGE_2` throughout), matched samples & matched wall time

---

## 6. Execution-Time Hybrid Neural Surrogate Switcher Audit (Sec. V)

Independent verification via `ShadowSurrogateSwitcherOracle`:

- [ ] **Immediate exit (`SURROGATE -> ANALYTICAL`, 0-step latency)**:
  - [ ] Triggered on the exact step where `min_clearance_m < proximity_threshold_m`, `in_contact == True`, `contact_force_N > force_threshold_N`, or external disturbance occurs.
  - [ ] Resets `consecutive_agree_steps = 0` immediately.
- [ ] **Persistent & intermittent disagreement blocks return**:
  - [ ] Any step with shadow-network normalized RMS error `> 0.5` (or non-finite `NaN`/`Inf`) resets `consecutive_agree_steps = 0` and keeps mode in `ANALYTICAL`.
  - [ ] A single spike (`> 0.5`) after `W - 1` agreeing steps resets the counter to `0` and requires a fresh `W` consecutive agreeing steps.
- [ ] **Clean return (`ANALYTICAL -> SURROGATE`)**:
  - [ ] Permitted if and only if zero exit triggers are active AND `rms <= 0.5` holds for all `W` consecutive steps (`W - 1` stays in `ANALYTICAL`; step `W` returns to `SURROGATE`).
  - [ ] Contact or proximity trigger on step `W` overrides agreement and blocks return.

---

## 7. Round 2 Sign-Off Execution Commands (`ssh popdesk`)

```bash
# 1. Run Neon's adversarial audit suite as a hard Round 2 gate (fails if any Astra module missing)
AUDIT_REQUIRE_ASTRA=1 /home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/audit_task4/test_audit_task4.py

# 2. Run CUDA sanitizer on Task 4 GPU binaries (CUDA 12.3 / sm_86)
for tool in memcheck racecheck synccheck initcheck; do
  /usr/local/cuda-12.3/bin/compute-sanitizer --tool "$tool" --error-exitcode 1 ./build/src/rl/test_task4_cuda
done

# 3. Timed benchmarks MUST hold the GPU mutex
flock -w 300 /tmp/mmp_gpu_bench.lock ./build/src/rl/bench_task4_ppo
```
