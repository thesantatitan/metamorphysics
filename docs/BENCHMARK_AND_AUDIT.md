# Integrated benchmark and audit

Measured on 29 December 2026 on `popdesk` with one RTX A6000, driver 545.23.08, CUDA 12.3.107 and `sm_86`. [Build and reproduction instructions](../README.md) use the shared Python 3.12.16 environment and one Release CMake tree.

## Executive summary

**236 passed, 0 failed, 0 skipped** across 64 unit tests, 164 strict audit tests and 8 integration tests. The CUDA reference, specialist solver, graph learner, offline recordings and EGL viewer run together. **None of the three learned policies achieved a physical unscrew in 4,096 deterministic Stage 2 trials per policy.** The largest remaining replay discrepancy in Human 0001 is finger travel, approximately 18 mm RMS. Neither simulator has demonstrated transfer to a physical workcell.

## Master benchmark table

Rates are rounded to the nearest world step or two decimal places for camera quartets. They measure different work. A 240 Hz stock frame, a 1 ms pre-grasped physics tick, a 2 ms RL control step and a four-image render are distinct units. Dividing across those rows would give misleading speedups.

| Workload | Batch or resolution | Measured result |
|---|---|---|
| Stock Bullet 4 CUDA, screw joint | 1 / 32 worlds | 484.80 / 9,230.05 env steps/s |
| FastSim implicit PD, Stages 0 / 1 / 2 | 16,384 loaded worlds | 41,884,817 / 15,357,849 / 5,468,000 world ticks/s |
| PPO fixture, graph TF32 / graph BF16 / PyTorch TF32 | 4,096 worlds | 11,015,238 / 15,375,991 / 306,473 steps/s |
| PPO fixture, graph TF32 / graph BF16 / PyTorch TF32 | 16,384 worlds | 16,047,273 / 25,661,244 / 1,157,302 steps/s |
| PPO with FastSim MIT Stage 2, BF16, train / eval | 4,096 worlds | 4,457,590 / 5,958,028 steps/s |
| Four-camera fitted EGL, RGB / RGB + depth + segmentation | 320×240 per view | 508.65 / 194.75 quartets/s |
| Four-camera fitted EGL, RGB / RGB + depth + segmentation | 640×480 per view | 272.61 / 57.74 quartets/s |
| CUDA TinyPathTracer pinhole overview | 960×720, 128 accumulated samples | 2.421 s for one still, compiled kernel cached |
| Fitted SysID on held-out actuator runs | 5 episodes | 0.004148 rad joint / 2.475 mm TCP RMSE |
| Stage 2 MIT replay on Human 0001 | 3,589 samples | 0.009706 rad joint / 7.817 mm TCP RMSE |

### Timing and scaling

Timed runs held `flock -w 300 /tmp/mmp_gpu_bench.lock`. Existing services remained active. The mutex serializes cooperating jobs and cannot guarantee sole GPU use. These are observations from one host, without confidence intervals.

| Worlds | Stage 0 ticks/s | Stage 1 ticks/s | Stage 2 ticks/s |
|---:|---:|---:|---:|
| 64 | 576,568 | 242,833 | 101,543 |
| 1,024 | 9,587,727 | 4,001,601 | 1,650,165 |
| 4,096 | 19,905,140 | 9,149,916 | 4,180,070 |
| 16,384 | 41,884,817 | 15,357,849 | 5,468,000 |
| 65,536 | 37,947,709 | 14,026,532 | 5,035,201 |

* Stock timed 240 frames after 20 warmups with synchronized stream events and the Python control loop. Event durations were 495.052 and 832.065 ms. Wall rates were 484.78 and 9,229.92 steps/s.
* FastSim reports the median of seven ten-tick launches after warmup. Reset, fixture preparation, policy and host readback are outside the timed region. Every row retained four positive pad loads in every world at final readback. Checksums at 16,384 worlds were 215226.419, 218881.847 and 219905.545. A short seated squeeze does not establish sustained task success.
* PPO training rates include inference, task stepping, GAE, two optimizer epochs and four minibatches per epoch. CUDA events exclude the initial eager rollout, graph capture and checkpoint I/O. The 31-iteration tests timed 30 iterations of eight steps. The width-64 fixture uses a 128-tick horizon. Eager PyTorch shares the CUDA fixture with the native trainer but uses different initialization and sampling. The ratios include all implementation and precision differences. The real solver uses width 128, MIT mode, a different reset and a 4,096-tick horizon. Its separate short-training checkpoint had zero successes and both guards fired on all 4,096 evaluation worlds. Eager versus graph FP32 checks across resets gave maximum absolute differences of 4.77e−7 for learner state and 1.24e−5 for environment outputs.
* EGL used 4× MSAA, 60 changing poses, ten warmups and 240 timed quartets with GL completion and host readback. Rates include the fitted ISP, exclude simulation and video encoding, and count four cameras per quartet. Geometric RGB / RGB plus auxiliaries measured 169.95 / 93.57 at 320×240 and 71.94 / 37.81 at 640×480. TinyPathTracer wall time includes scene assembly, rendering, synchronization and readback with the asset bundle and poses already loaded. First-use NVRTC compilation took about 40 s separately. It renders one overview without the calibrated policy lenses or ISP.

## What the tests establish

| Suite | Unit | Strict audit | Coverage |
|---|---:|---:|---|
| [Stock Bullet 4](audit_task1_verdict.md) | 29 | 37 | CUDA pointers, CPU parity, wire gains, drop, tipping, scoring, throughput |
| [FastSim](audit_task2_verdict.md) | 12 | 18 | Regenerated model, stock comparison, FP64 oracle, load and release, sanitizer, real-work checks |
| [Real2Sim](audit_task3_verdict.md) | 10 | 28 | Cached recordings, split integrity, calibration, open-loop feedback, provenance |
| [PPO](audit_task4_verdict.md) | 5 | 56 | PPO/Adam parity, reward exploits, graph capture, checkpoint transfer, surrogate switching |
| [Rendering](audit_task5_verdict.md) | 8 | 25 | EGL hardware, analytical calibration and depth, fitted ISP, viewer, MP4 and offline CUDA still |
| **Subtotal** | **64** | **164** | All optional GPU tests enabled |

The linked verdicts document earlier, independent component reviews. The counts here come from rerunning the unmodified audit suites with their strict flags on the integrated checkout. They do not constitute a new independent verdict on the merge.

The [integration tests](../tests/test_integrated_e2e.py) check runtime gain mutation, calibration rejection, GL45 dimensions and solver defaults, two live physics-to-camera paths, the wire torque transform, full-episode replay, a Stage 0 checkpoint evaluated twice at Stage 2 and both HTTP backends. The server starts on loopback port 8789, changes engine over HTTP and exits on SIGINT. Its final socket check requires the listener to be gone.

### Simulation fidelity

* The baked header reproduced byte for byte. Native parity covered 48 arms with maximum FK position error 3.60e−7 m and scaled acceleration error 5.68e−5. The six stage and mode combinations each matched 24,115 FP32 values bitwise on repeat.
* In the stock comparison, the peak gravity torque difference was 2.456e−6 N m. Over 20 steps of 1 ms before impact, peak joint discrepancy was 2.464e−4 in joint units and both object position differences were zero at FP32 precision. This comparison covers two initial postures in free fall. Loaded trajectories and learned policy transfer to Bullet remain unverified.
* FastSim models opposing distal pad samples, the table plane, screw engagement and free cap dynamics. It omits non-pad link collisions, self-collision, inter-arm collision and table sides. Stage 0 uses one substep and one sweep, Stage 1 uses two and four, and Stage 2 uses four and eight. Implicit PD retains stabilizing armature during effort saturation. The reported pad forces refer to the last substep. The RL guard also checks peak force across substeps.
* Stock uses the screw-joint reference and policy hulls. Its experimental convex thread mode can jam under lateral impulses. Stock omits the motor velocity lag. Every stock step now checks finite gains and clips them to [0, 500] and [0, 5]. Loading rejects nonzero software offsets and a mismatched URDF hash.
* [GL45 configuration](../configs/bottle_gl45.json) follows the Task 3 schema. The oracle accepts a closed list of provenance categories. The GL45 family uses `din_168_1`, while `source` and `turn_count_source` identify `user_measurement_20261208`. DIN supplies the thread dimensions. The three-turn engagement is a user count, and the modeled release at 6π radians and 12 mm assumes complete engagement. Breakaway, running torque, seal angle, damping and friction remain `unverified_placeholder`. This file is a checked specification. Stock reads the workcell asset and FastSim uses the baked model.

### Policy evaluation

Each arm trained for 516 iterations, eight steps per rollout, 4,096 worlds, seed 17, BF16, 4,128 Adam updates and 16,908,288 normalization samples. The curriculum allocated 172 iterations per stage. All evaluations used a fresh solver, 4,096 ticks at 2 ms per tick, fixed seed, mean actions, nominal resistance, seeded observation noise and frozen learner state. A world votes only once. The two guard columns can overlap.

| Training arm | Network width | Stage 2 successes / trials | Timeouts | Force stops | Penetrations |
|---|---:|---:|---:|---:|---:|
| Curriculum | 128 | 0 / 4,096 | 0 | 4,096 | 4,096 |
| Fast only | 64 | 0 / 4,096 | 4,096 | 0 | 0 |
| Final only | 128 | 0 / 4,096 | 4,096 | 0 | 0 |

Repeating each evaluation from disk reproduced all fields except timing, including the checkpoint hashes below. The integrated run reverses which of curriculum and fast-only hit safety guards compared with the [earlier standalone run](task4_ppo_curriculum_report.md). The cause is unresolved. These single-seed runs cannot rank curricula. The physical gate requires opposing loaded grasps on the designated parts, a witnessed three-turn release, at least 10 mm clearance, tilt below 30°, at least 0.5 s continuous hold, no illegal penetration and no force stop.

| Start condition | Solver evaluation |
|---|---|
| `from_home` | Rows above, using the solver reset of zero arm angles and 40 mm finger travel. This differs from the measured HOME posture with J4 near π/2. |
| `pre_grasped_seated` | No solver evaluation trials. The short loaded benchmark uses this setup. |
| `partially_unscrewed` | No solver evaluation trials. |
| `initially_detached` | No solver evaluation trials. Detached holds cannot establish an unscrew. |

Only the synthetic fixture supports all four start buckets. Its counters do not enter the physical table. No surrogate was used for any training measurement.

| Checkpoint | SHA-256 |
|---|---|
| curriculum | `209e7591bd0bd813e07d376cc5414c9593f6f0753628532fe1353017454b4b37` |
| fast_only | `905ee8a00bb6655fbda35a217274d71d84e3e900d74fc7a3a7206b786c3e25eb` |
| final_only | `d65389a8e5fba5a4dd6e0c747fc96745d4b0e58be430aaeae3f392cedf160d8c` |

### MCAP replay

| Model and split | Samples | Joint RMSE (rad) | Velocity RMSE (rad/s) | TCP RMSE (mm) | Finger RMSE (mm) |
|---|---:|---:|---:|---:|---:|
| Fitted free-space, 5 held-out actuator episodes | 11,410 | 0.004148 | 0.021058 | 2.475 | 0.811 |
| Fitted free-space, 4 human bottle episodes | 18,554 | 0.009636 | 0.057198 | 8.853 | 17.809 |
| Fitted free-space, 3 live teleop episodes | 3,127 | 0.008616 | 0.053324 | 7.291 | 12.261 |
| Fitted free-space, Human 0001 alone | 3,589 | 0.008590 | 0.051043 | 7.528 | 17.802 |
| FastSim Stage 2 MIT, Human 0001 alone | 3,589 | 0.009706 | 0.060737 | 7.817 | 17.951 |

The 12 evaluation episodes were rescored using [the saved fit](../configs/anvil2_sysid.json). The 27 training recordings were not refitted. The fitted mean velocity lag is 4.871 ms. The single-episode rows overlap the human split. Scores pool complete samples, 14 arm angles, per-hand TCP Euclidean distances from the same URDF FK and travel of one finger per jaw. The measured TCP reference is derived from encoders.

[FastSim replay](../python/openarm_mmp/fast_replay.py) spans 35.873995099 s of cached `human-bottle-unscrew/0001.mcap`. It resets once from measured positions and velocities. Each hardware interval holds the previous command for equal CUDA ticks of at most 1 ms with four substeps each. Raw commands already include gravity. The replay path applies wire gains in motor coordinates, converts arm torque using Task 3's assumed gravity scales and converts jaw torque to prismatic force using −0.0174948945 m/rad, before URDF effort limits. Ordinary MIT stepping retains its own gravity feedforward. The GPU uses a fixed 4.88 ms velocity filter and lacks the fitted drive friction, reflected inertia and separate jaw rotor of the free-space model.

Replacing every measured state after reset and all measured torque samples with NaNs left positions, filtered velocities, TCP and diagnostic jaw torque unchanged. FastSim registered five divergence events. The bottle starts at the nominal solver location, without per-episode visual registration or reconstruction of human contact. Recorded commands can themselves contain upstream feedback. The finger error limits any inference about grasp or contact fidelity.

### Live cameras and registration

The renderer read the simulator joint state and both object poses after motion. At the physics HOME inspection pose the left gripper nearly hides the glass. Both tests rolled the left wrist and moved the right shoulder to expose both parts, with all gripper meshes present. Each of the four 320×240 views had distinct bottle and cap labels, blue cap pixels and finite depth. Back-projected points had to fit the live object envelopes within 2 mm. The glass mesh origin is 16 mm below the simulated COM. The static mesh and shadow plane shift from the reconstructed 335.118 mm height to the solver's 297.948 mm table. Fixed image plates still reflect the original room.

On a separate held-out Human 0001 quartet, fitted RGB mean absolute error fell from 58.02 to 26.19 on the 8-bit scale and mean SSIM rose from 0.431 to 0.600. Wrist-based bottle registration gave waist/chest cap centroid errors of 0.72/1.46 px and in-sample wrist errors of 1.85/1.99 px. Fixed-camera-only registration produced much larger wrist residuals of 18.05/40.57 px. State-to-image offsets were 25.8–33.4 ms. These results cover one frame, with no physical depth reference. See the [visual inspection artifacts](task5_photoreal_report.md) and [calibration limitations](task3_real2sim_report.md).

### Environment and operational checks

* Official Metamorphysics `5bde24e` and Bullet 4 `837b91d`, CMake 3.31.10, GCC 9.4.0, CUTLASS v4.9.0. The optional host binding used GCC 11 and the verification run explicitly selected NVRTC 12.3. An earlier preliminary still test found the PyTorch NVRTC 12.1 runtime, so the verifier now pins the library and a separate build-local cache.
* The editable install used the existing upstream environment. Numba 0.68.1 required NumPy below 2.6 and the resolver selected 2.5.5 in place of 2.6.0. SciPy 1.18.1, MuJoCo 4.2.0, PyTorch 2.5.1+cu121, ModernGL 5.13.0, OpenCV headless 5.1.0.95, Pillow 13.0.0, MCAP 1.7.0, protobuf support 0.6.0, imageio-ffmpeg 0.8.2 and pytest 9.2.0 passed dependency checks. Pre/post SHA-256 values matched for both original Metamorphysics extensions.
* Python 3.12 changed floating-point summation. An initial exact equality check found a one-ULP difference from the Python 3.11 aggregate. Explicit ordered accumulation reproduces the saved scores. No tolerances or independent tests were changed.
* Stock initialization can print upstream `min org` diagnostics with nonsensical values. In Bullet 4's `gpu_narrow_phase_cuda.cpp` the condition uses the original child index but the diagnostic prints a BVH node index into the child array. This host-side diagnostic can read outside that array. The upstream checkout and binary were left unchanged. GPU sanitizer results do not clear this host-side issue.
* All 24 Compute Sanitizer checks reported zero errors or race hazards. The four tools were memcheck, racecheck, synccheck and initcheck. The six workloads were the Task 2 audit's small benchmark, native parity, a two-world replay torque probe, Task 4 checks, small solver training and frozen solver evaluation. The checks cover representative paths and sizes. They do not instrument the large throughput runs.
* Before and after verification, port 8767 belonged to PID 544614 and port 8780 to PID 553778. No listener was present on 8299 at either check. Neither viewer port 8785 nor 8789 had a listener afterward, and no test server process remained. All recordings came from the local cache. No commands were sent to the robot host.

## Evidence and reproduction

[Machine-readable measurements](artifacts/integrated_measurements.json) preserve the JUnit counts, simulator checksums, graph metrics, replay scores, viewer rates and sanitizer summaries. The raw logs and checkpoints are under `~/metamorphysics-mmp/integrated/build/verify.GLI4oUgZ` on popdesk. The four benchmark sanitizer checks are recorded in the Task 2 audit XML. The remaining 20 have individual logs.

Run [the verifier](../scripts/run_integrated_verify.sh) after the [README setup](../README.md). It builds all targets, runs 11 test groups, measures the 4,096-world fixture and solver, captures visual timings and runs the sanitizer probes. The replay sanitizer probe was run separately during this verification and is now included in the script. The 16,384-world fixture, three-arm ablation, checkpoint re-evaluations, single-frame visual comparison and rescoring of saved fits were additional runs. The README includes their commands. To rescore all evaluation splits without retraining or overwriting any configurations, use the following in the activated environment.

```bash
python - <<'PY'
import json
from openarm_mmp import real2sim as twin
params = json.loads((twin.CONFIG / "anvil2_sysid.json").read_text())
rows = [twin.evaluate((r, params))[0] for r in params["episodes"] if r["split"] != "train"]
print(json.dumps(twin.aggregate(rows), indent=2))
PY
```
