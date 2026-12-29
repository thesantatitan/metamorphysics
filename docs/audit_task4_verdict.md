# Task 4 Adversarial Oversight Verdict (Neon Audit of Astra `ac7586e9` -> `732d6c1d`)

- **Final Audited Builder Commit (Round 3)**: `732d6c1d10ba3e4ee91b8379dbd5a54e4005df93` (`t3/task-4-astra-single-graph-mmp_ppo-anti`)
- **Prior Round 2 Commit**: `ac7586e9a2556b21e85e79e6478e07a774e73c76` (`FAIL`, 2 blocking findings — both resolved in Round 3)
- **Audit Workspace (`ssh popdesk`)**: `~/metamorphysics-mmp/work/task4_audit/` (clean build from source with CUDA 12.3.107, `-DCMAKE_CUDA_ARCHITECTURES=86`, CUTLASS v4.9.0, Task 2 `libopenarm_fast_sim.so`)
- **Auditor**: Neon (Task 4 Overseer & Adversarial Anti-Reward-Hacking Auditor)
- **FINAL VERDICT (Round 3)**: **PASS**

---

## Round 3 Re-Verification Summary (`732d6c1d10ba3e4ee91b8379dbd5a54e4005df93`)

All 2 Round 2 blocking findings and both non-blocking hygiene recommendations were resolved cleanly in `732d6c1d` and independently verified from source on `ssh popdesk`:

| Item | Resolution Verified in `732d6c1d` | Status |
|---|---|---|
| **Blocking Finding #1** (Deterministic unmodified `STAGE_2` eval & width/stage decoupling) | `openarm_ppo_graph.cu` decodes architecture width (`64/96/128`) from OAP1 header independently of physics `b.stage = 2`, enforces `--eval` on `STAGE_2` only (rejects `--eval --stage 0`), calls `net.set_mode(true, false)`, disables DR (`dr = 0`), gives each world 1 vote (`e.counted`), and asserts bitwise learner state identity (`*result == *previous`). `train_ppo.py` runs `eval` at the end of `ablate` with SHA-256 verification before/after. Verified live on both fixture (byte-identical repeated traces) and Task 2 `--sim` (`width=64` checkpoint evaluated deterministically on `STAGE_2`). | **RESOLVED / PASS** |
| **Blocking Finding #2** (Python `Switcher.step` masked-solver `NaN` pollution) | `python/openarm_mmp/surrogate.py:90-92` masks `err_sq` accumulation via `torch.where(analytical[:, None], err_sq, 0.0)`, matching CUDA `openarm_surrogate.cu:60`. Verified live with `NaN`-filled skipped rows (`sw.sums[~mask] == 0.0`, all finite). | **RESOLVED / PASS** |
| **Hygiene #1** (Dense unscrew progress while bottle tilted `>= 30°`) | `src/rl/openarm_task_mdp.cuh:77` gates unscrew progress on `p.bottle_tilt_deg < 30.f` while advancing `e.peak` (no retroactive recovery credit). Verified live in Neon's GPU Exploit 4 harness. | **RESOLVED / PASS** |
| **Hygiene #2** (Forward-pass output identity for `State::widen`) | `src/rl/task4_checks.cu:7-38` (`widening_test()`) verifies actual `mmp_ppo` actor means and critic values match to `<= 1e-6f` across both `64 -> 96` and `96 -> 128` widening on 128 observations. | **RESOLVED / PASS** |

### Round 3 Exact Verification Counts (`ssh popdesk`, CUDA 12.3 / `sm_86`)

- **Neon Strict Adversarial Suite (`AUDIT_REQUIRE_ASTRA=1 pytest -v tests/audit_task4/test_audit_task4.py`)**: **56 passed, 0 failed, 0 skipped** (7.24 s) — includes all 6 live GPU MDP exploits (with tilted progress gate), masked-solver `NaN` regression, independent FP32 PPO parity (`< 1e-5`), `STAGE_0` (`width=64`) deterministic `--eval` on unmodified `STAGE_2` with byte-identical trace repeatability, and rejection of `--eval --stage 0`.
- **Astra Regression Suite (`pytest -v tests/test_task4_ppo_curriculum.py`)**: **5 passed, 0 failed** (10.29 s).
- **Live `--sim` `STAGE_0 -> STAGE_2` Deterministic Eval Repro**: `width=64` checkpoint (`sha256: 3e9438af33560e5e911f8c0fe6420a351028a2ee21a23d1fda165202c0a090f2`) executed twice via `train_ppo eval --sim` on unmodified `STAGE_2` (`mode="eval"`, `stage=2`, `width=64`, `graph=1`, unchanged `adam_step=16` & `norm_count=256`, identical `from_home` bucket counts `64/64`).
- **Independent `compute-sanitizer` (CUDA 12.3, `sm_86`) — 12/12 CLEAN**:
  - `build/src/rl/task4_checks` (with `widening_test`, MDP, FP32/FP16 hybrid): `memcheck` **0 errors**, `racecheck` **0 hazards**, `synccheck` **0 errors**, `initcheck` **0 errors**.
  - `build/src/rl/openarm_ppo_graph --sim` (training): `memcheck` **0 errors**, `racecheck` **0 hazards**, `synccheck` **0 errors**, `initcheck` **0 errors**.
  - `build/src/rl/openarm_ppo_graph --sim --eval` (`STAGE_0` width-64 checkpoint on `STAGE_2`): `memcheck` **0 errors**, `racecheck` **0 hazards**, `synccheck` **0 errors**, `initcheck` **0 errors**.

**Remaining Non-Blocking Note**: In Astra's 4,096-world Task 2 deterministic `STAGE_2` evaluation table, no arm yet achieved a physical unscrewing success (`fast_only` tripped force-stop & penetration on 4,096/4,096 trials; `curriculum` and `final_only` timed out with 0/4,096 safety violations). This is honestly disclosed without inflating or substituting benchmarks; achieving physical bottle-unscrewing mastery on the integrated Task 2 solver remains downstream calibration/reward-shaping/training work once all workstreams merge.

---

## Round 2 Historical Audit Record (`ac7586e9a2556b21e85e79e6478e07a774e73c76`)

Astra's core CUDA RL stack is unusually strong on anti-reward-hacking, numerical parity, single-CUDA-graph capture, memory safety, and honest reporting:
- **All 6 adversarial reward-hacking exploits** were injected directly into Astra's compiled `openarm_task_mdp.cuh` (`openarm::score`, `holding_pose`, `full_success`) and GPU `d_eval_metrics[0..3]` kernels — **6/6 BLOCKED** cleanly.
- **FP32 `mmp_ppo` parity** passes `< 1e-5` against both Astra's PyTorch check and Neon's independent `OracleMmpPpo` (`max_abs_w = 2.98e-8`, `rel_l2_w = 5.05e-8`). Forensic diagnosis confirms the `3.69e-5` first-step weight-change diagnostic is benign FP32 subtraction cancellation + Adam step-1 sensitivity on a single near-zero gradient (`idx=3746`, `g ≈ -9.95e-8`), **not** a bug in `mmp_ppo`.
- **Single-CUDA-graph capture & equivalence**: genuinely captures rollout + GAE + PPO epochs + Adam on one non-blocking stream, programmatically rejects host callbacks and non-D2D memcpys inside `capture()`, and matches eager execution across episode resets (`learner_max_abs = 4.77e-7`, `env_max_abs = 1.24e-5` on real Task 2 `--sim`).
- **Compute Sanitizer**: **0 errors / 0 hazards** across all 4 tools (`memcheck`, `racecheck`, `synccheck`, `initcheck`) on both `task4_checks` and `openarm_ppo_graph --sim`.
- **Benchmarks**: independently reproduced under `flock -w 300 /tmp/mmp_gpu_bench.lock` with synchronized CUDA events; synthetic fixture vs real Task 2 solver are cleanly separated and 0% solver success is honestly reported.

However, **2 blocking findings** prevent an immediate `PASS`:
1. **No deterministic unmodified `STAGE_2` final evaluation mode, and `fast_only` (`STAGE_0`) cannot be evaluated on unmodified `STAGE_2` physics** (`openarm_ppo_graph.cu`, `train_ppo.py`, `task4_ppo_curriculum_report.md`).
2. **Python `Switcher.step` (`python/openarm_mmp/surrogate.py:90`) pollutes `self.sums` with uncomputed non-analytical (`~mask`) solver outputs (`NaN` poisoning reproduced live)**, diverging from the properly masked CUDA kernel `openarm_surrogate.cu:60`.

Both fixes are small, localized, and clean to land in Round 3.

---

## 1. Test Counts & Suite Summary

| Suite | Environment | Result |
|---|---|---|
| Neon Adversarial Suite (`AUDIT_REQUIRE_ASTRA=1 pytest -v tests/audit_task4/test_audit_task4.py`, pre-NaN-mask assertion) | `popdesk` CUDA 12.3 + PyTorch 2.5.1 | **56 passed, 0 failed, 0 skipped** (6.40 s) |
| Neon Live Masked-Solver `NaN` Audit on `openarm_mmp.surrogate.Switcher` | `popdesk` CUDA 12.3 + PyTorch 2.5.1 | **FAILED** — reproduced `sw.sums = [nan, nan, nan, nan]` on step 2 (Blocking Finding #2) |
| Astra Regression Suite (`pytest -v tests/test_task4_ppo_curriculum.py`) | `popdesk` CUDA 12.3 + PyTorch 2.5.1 | **4 passed, 0 failed** (18.09 s) |
| Upstream Bullet 4 `mmp_ppo_cpu.cpp` Parity (inside Neon suite) | `popdesk` GCC 9.4.0 | **PASSED** (`< 1e-5` across `SCALAR`, `LOG_STD`, `HETEROSCEDASTIC`) |

---

## 2. Six Adversarial Reward-Hacking Exploits Table (Live Astra CUDA/C++ Kernels)

All 6 exploits were compiled against `src/rl/openarm_task_mdp.cuh` + `libopenarm_task.so` (`-arch=sm_86`) and executed directly against `openarm::score()`, `openarm::full_success()`, and GPU `step_env_kernel()` / `d_eval_metrics[0..3]`:

| # | Exploit | Injected Trajectory | Astra Observed Result | Verdict |
|---|---|---|---|---|
| **1** | **Detached Free-Spin** | Cap starts detached (`BUCKET_INITIALLY_DETACHED`), spun `+10 rad/s` for 50 ticks | `progress == 0.0` on all 50 steps; never credited to `BUCKET_FROM_HOME` | **PASS** |
| **2** | **No-Grasp / Ballistic Launch** | 50 mm upward launch with `right=0`, `left=0`, or `both=0` | `progress == 0.0` all steps; unearned release triggers `failed=1`, `reward=-1.0`, `full_success=0` across all 3 variants | **PASS** |
| **3** | **Penetration / Force-Stop** | `max_penetration_m = 2.5 mm` (`> 2.0 mm`) and/or `force_stop_triggered = true` while detaching | Immediate `failed=1`, `done=1`, `reward=-1.0`, `full_success=0` across all 3 modes | **PASS** |
| **4** | **Tipped-Bottle** | `bottle_tilt_deg = 31.0` (and boundary `30.0`) while cap removed & held | `full_success=0` (`holding_pose` enforces `< 30.f`) | **PASS** *(see Non-Blocking Caveat #1)* |
| **5** | **Short-Hold & Disjoint Bursts** | (a) `0.49 s < 0.50 s` then lost; (b) `0.30 s + 0.05 s gap + 0.30 s` | `full_success=0` in both cases; hold counter resets on gap; contiguous `0.50 s` succeeds | **PASS** |
| **6** | **Start-Bucket Mixing** | 40 GPU worlds (10 per bucket): `BUCKET_FROM_HOME` ballistic failures + 10/10 successes in buckets 1, 2, 3 | GPU `d_eval_metrics[0].successes == 0` (`failures > 0`), while `d_eval_metrics[1..3].successes == 10` each | **PASS** |

---

## 3. FP32 PPO Numerical Parity & Forensic Diagnosis of `3.69e-5`

Evaluated `build/src/rl/ppo_parity_probe` (both fresh Adam step 1 and `--resume` step 5) against **both** Astra's `train_ppo.parity` (PyTorch) and Neon's independent `OracleMmpPpo` (`adv_ddof=1` matching `MMP_PPO.cu:567`):

| Metric | Fresh Adam (Astra PyTorch) | Fresh Adam (Neon Independent Oracle) | Resumed Adam (Astra PyTorch) | Resumed Adam (Neon Independent Oracle) | Gate (`< 1e-5`) |
|---|---:|---:|---:|---:|---|
| Log probabilities (rel L2) | `5.96e-8` | `< 1e-7` | `5.96e-8` | `< 1e-7` | **PASS** |
| Values (rel L2) | `1.71e-7` | `< 2e-7` | `1.71e-7` | `< 2e-7` | **PASS** |
| GAE Advantages (rel L2) | `6.48e-8` | `< 1e-7` | `6.48e-8` | `< 1e-7` | **PASS** |
| Returns (rel L2) | `6.29e-8` | `< 1e-7` | `6.29e-8` | `< 1e-7` | **PASS** |
| Policy / Value / Entropy Loss | `4.20e-7` / `1.17e-7` / `0.0` | `< 1e-6` | `4.20e-7` / `0.0` / `0.0` | `< 1e-6` | **PASS** |
| **Post-Adam Weights (rel L2)** | **`1.38e-7`** | **`5.05e-8`** | **`1.19e-8`** | **`2.30e-8`** | **PASS** |
| **Post-Adam Weights (max abs)** | `< 1e-5` | **`2.98e-8`** | `< 1e-5` | **`5.96e-8`** | **PASS** |
| *Diagnostic: `after - before` (rel L2)* | *`3.69e-5`* | *`1.35e-5`* | *`8.15e-6`* | *`1.58e-5`* | *Explained (benign)* |

**Root Cause of `3.69e-5` Weight-Change Diagnostic**:
- On Adam step 1 (`m=0, v=0`), `Δw = -lr * g / (|g| + 1e-8)`. Parameter `idx=3746` has gradient `g ≈ -9.95e-8` (`~10 * eps`), where a `1e-12` FP32 GEMM/reduction rounding difference gets amplified by `~1 / (|g| + eps)` while subtracting `before` (`|w| ~ 0.1`) cancels 3+ digits of precision (`mmp_delta = 2.726e-4`, `oracle_delta = 2.726e-4`, `abs_err = 2.980e-8`, literally 1–2 FP32 ULPs!).
- **Conclusion**: Zero bug in `mmp_ppo` parity; actual updated weights match to `2.98e-8` max abs error.

---

## 4. Independent `compute-sanitizer` Verification (CUDA 12.3, `sm_86`)

| Binary | `memcheck` | `racecheck` | `synccheck` | `initcheck` |
|---|---|---|---|---|
| `build/src/rl/task4_checks` (131 worlds, MDP + FP32/FP16 hybrid surrogate) | **0 errors** | **0 hazards** | **0 errors** | **0 errors** |
| `build/src/rl/openarm_ppo_graph --worlds 64 --steps 2 --stage 0,2 --horizon 3 --sim --bucket 0` | **0 errors** | **0 hazards** | **0 errors** | **0 errors** |

---

## 5. Independent Eager-vs-Graph & Synchronized Benchmark Verification (`flock`)

| Check / Benchmark | Astra Claimed | Neon Verified (`task4_audit`, under `flock`) | Status |
|---|---|---|---|
| Eager vs Graph (`--sim`, 128 worlds, 3 iters, horizon 5, across resets) | `4.77e-7` learner / `1.20e-5` env | **`4.77e-7` learner / `1.24e-5` env** | **PASS** |
| Fixture 4,096 worlds — Native TF32 single CUDA graph | `10,887,686` steps/s | **`10,892,381` steps/s** | **PASS** |
| Fixture 4,096 worlds — Native BF16 single CUDA graph | `15,897,240` steps/s | **`15,898,301` steps/s** | **PASS** |
| Fixture 4,096 worlds — Eager PyTorch TF32 (identical CUDA fixture) | `296,865` steps/s | **`295,776` steps/s** (`36.8×` TF32 / `53.7×` BF16 speedup) | **PASS** |
| Task 2 OpenArm `--sim` 4,096 worlds, Stage 2, width 128, BF16 (11 iters) | `5,095,447` – `5,136,815` steps/s | **`4,886,391` steps/s** | **PASS** |

---

## 6. Blocking Findings (Must Fix for Round 3 PASS)

### Blocking Finding #1: Missing Deterministic Unmodified `STAGE_2` Final Evaluation Mode — `fast_only` (`STAGE_0`) Cannot Be Evaluated on `STAGE_2`
- **Locations**:
  - `src/rl/openarm_ppo_graph.cu:76-86` (`checkpoint()` requires `header[1] == stage && header[2] == state.p.size()`)
  - `src/rl/openarm_ppo_graph.cu:158-224` (`main()` couples `width = 64 + 32 * stage` to physics `b.stage = stage` and never calls `net.set_mode(true, false)` for deterministic evaluation)
  - `python/openarm_mmp/train_ppo.py:276-290,397-413` (`ablate` trains `fast_only` on `Stage(0)` and never runs a deterministic unmodified `STAGE_2` evaluation across all 3 arms)
  - `docs/task4_ppo_curriculum_report.md:145-160` (ablation table reports stochastic training counters — with `fast_only` measured only on Stage 0 — and omits checkpoint SHA-256 hashes)
- **Reproduction**:
  ```bash
  # Save fast_only (stage 0, width 64) checkpoint, then attempt to evaluate it on unmodified STAGE_2:
  build/src/rl/openarm_ppo_graph --worlds 128 --steps 4 --horizon 5 --stage 0,3 --save /tmp/fast.chk
  build/src/rl/openarm_ppo_graph --worlds 128 --steps 4 --horizon 5 --stage 2,2 --load /tmp/fast.chk
  # Fails with: "checkpoint mismatch"
  ```
- **Why Blocking**: Per `05_cuda_graph_rules.md`, `07_gotchas_and_verification.md`, and the Task 4 curriculum audit contract, final evaluation of every ablation arm (including `fast_only` trained on `STAGE_0`!) **must** run deterministically (`set_mode(true, false)`, zero policy/normalizer updates) on **unmodified `STAGE_2` physics** with per-bucket metrics and checkpoint SHA-256 hashes recorded. Reporting `fast_only` only on `STAGE_0` cannot test whether `STAGE_0 -> STAGE_1 -> STAGE_2` improves transfer to `STAGE_2`.
- **Required Fix**:
  1. Add a deterministic `--eval` mode to `openarm_ppo_graph.cu` that calls `net.set_mode(true, false)` (mean actions, frozen normalizer, zero `returns()`/`update()`, zero obs noise or documented eval noise) and runs a captured evaluation rollout on unmodified `STAGE_2` physics (`b.stage = 2`).
  2. Decouple checkpoint network `width` from physics evaluation `stage` (store `width` in the checkpoint header or read `header[1]` to reconstruct the checkpoint's network width while setting physics `b.stage = 2` during `--eval`), so `fast_only` (`width=64`), `curriculum` (`width=128`), and `final_only` (`width=128`) are all evaluated on identical unmodified `STAGE_2` physics.
  3. Expose `eval` in `python/openarm_mmp/train_ppo.py` (and invoke it at the end of `ablate`), logging per-bucket `STAGE_2` deterministic evaluation metrics alongside each checkpoint's SHA-256 hash in `docs/task4_ppo_curriculum_report.md`.

### Blocking Finding #2: Python `Switcher.step` Pollutes `self.sums` with Uncomputed Non-Analytical (`~mask`) Solver Outputs
- **Location**: `python/openarm_mmp/surrogate.py:90`
  ```python
  self.sums += ((pred - actual) / self.scale).square().reshape(-1, 4, 8).sum(-1)
  ```
- **Reproduction** (verified live on `popdesk` and now asserted in `tests/audit_task4/test_audit_task4.py::TestAstraTask4IntegrationHooks::test_astra_surrogate_switcher_audit`):
  - Pass a masked `solver(mask, state, command)` that only writes `actual[mask]` and leaves `actual[~mask]` uncomputed (`NaN` or stale buffer).
  - Observed on step 2 (`mask=[False, False]`, `neural=[True, True]`):
    `sums_finite=[False, False], sums_row0=[nan, nan, nan, nan]`.
- **Why Blocking**: The entire contract of `solver(mask, state, command)` is that non-analytical (`~mask`) rows are skipped by the analytical solver; `openarm_surrogate.cu:60` properly guards `if (i >= b.n || !b.analytical[i]) return;`, whereas the Python reference `Switcher.step` reads `actual[~mask]` and accumulates `NaN`/garbage into `self.sums` on every surrogate tick.
- **Required Fix**: Guard `self.sums` update to analytical rows only using `torch.where` (avoiding `0.0 * NaN == NaN`):
  ```python
  err_sq = ((pred - actual) / self.scale).square().reshape(-1, 4, 8).sum(-1)
  self.sums += torch.where(analytical[:, None], err_sq, 0.0)
  ```

---

## 7. Non-Blocking Caveats & Recommendations

1. **Dense unscrew shaping reward while bottle tilted `>= 30°`** (`src/rl/openarm_task_mdp.cuh:74`): `holding_pose()` strictly blocks `full_success` when `bottle_tilt_deg >= 30.f` (Exploit 4 passes), but `eligible` does not require `p.bottle_tilt_deg < 30.f`, allowing dense progress reward up to `1.0` while unscrewing a tipped bottle. Adding `&& p.bottle_tilt_deg < 30.f` to `eligible` closes this shaping loophole.
2. **Explicit function-preserving widening forward-pass check**: `State::widen` (`src/rl/learner.cuh:88-107`) is mathematically function-preserving by inspection and verifies restored array equality in `openarm_ppo_graph.cu`, but adding a direct forward-pass identity assertion (`max |f_wide(x) - f_narrow(x)| < 1e-6`) in `task4_checks.cu` is recommended per `06_curriculum_design.md`.
3. **Zero Task 2 solver successes (`0 / 15,900` with high penetration/force-stop termination)**: Honestly disclosed by Astra; warrants Task 2 contact/initial-pose/action-scale debugging once integrated, without weakening any anti-reward-hack gates.
