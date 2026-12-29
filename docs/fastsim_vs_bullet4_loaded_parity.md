# FastSim Stage 2 under load against Stock Bullet 4 CUDA

On popdesk, the scripted three-turn grasp released at **12.180 s in Stock** and **12.178 s in FastSim**. Cap position RMS error over 13.6 s fell from **1.033 to 0.195 mm**. Stock witnessed a loaded release but recorded **0.754 mm** maximum overlap, above the **0.10 mm** gate. This run fails physical success. These are solver comparisons on scripted inputs, with no policy or hardware transfer claim.

## Matched trajectories

[The driver](../python/openarm_mmp/loaded_parity.py) starts a fresh Stock screw-joint world per case. It records the initial poses, twists and joints, then every clipped position target, gain and gravity feedforward actually sent to Bullet. Both FastSim builds replay that same tape once from reset, using implicit PD and their own simulated joint feedback. There is no object forcing, pose correction from Stock, or synchronization to a reference release. The step is 2 ms with four 0.5 ms substeps, gains 500 and 5, gravity 9.81 m/s², and the table at 297.948 mm. Stock has no MIT velocity filter. This comparison leaves Stage 2 MIT and its 4.88 ms lag intact.

* **Drop** starts 80 mm above the table. **Slide** and **tip** start with equivalent lateral impulses at the support surface. Glass COM speed is +0.40 or +0.62 m/s along X, angular velocity about Y is 0 or 16 rad/s, and the cap velocity includes ω × offset. These 0.6 s probes measure the response after the push. Base displacement tracks the bottom centre, so rocking is distinct from COM translation.
* **Squeeze** starts with both jaws open at 34 mm in an IK approach, then closes right on glass and left on the cap over 120 ms. **Twist** repeats the approach, drives 18 strokes of 1.1 rad about the left wrist, opens and returns between strokes, then commands another 26 mm lift and holds. The left arm follows a timed height spline. Only friction drives the screw. The lighter twist repeats the full script with 3 mm less left and 4 mm less right closure.
* The IK uses `openarm_v1_urdf` and `dec9_calib`, gravity scales use `anvil2_sysid`, and the GL45 envelope and 4 mm lead use `din_168_1` and the supplied dimensions. Three turns are user-measured. The 103/12 g split, friction, pad approximation, compliance, controller settings, impulses and resistance are `unverified_placeholder`. The native speed fixture produced about 6.8 mm of initial robot overlap in Stock, so it is used only for throughput.

### Error against Stock

Each pair is **original → revised**. RMS uses every aligned post-step sample, Euclidean position differences, geodesic orientation differences, 14 arm angles, two driven prismatic positions and four pad resultant magnitudes. The two engines sum touching normal impulses across all four substeps, exclude neck contacts and apply the same 0.1 N opposing-load test. The legacy last-substep force output remains available. Full precision results are in the [metrics file](artifacts/fastsim_loaded_parity.json).

| Probe | Glass mm | Cap mm | Tilt ° | Jaws mm | Pad N |
|---|---:|---:|---:|---:|---:|
| Drop | 0.138 → 0.029 | 0.227 → 0.049 | 0.113 → 0.029 | — | — |
| Slide | 12.448 → 2.651 | 13.329 → 4.486 | 4.285 → 2.287 | — | — |
| Tip | 3.812 → 1.458 | 3.717 → 1.412 | 1.155 → 0.505 | — | — |
| Squeeze | 0.079 → 0.034 | 0.142 → 0.047 | 0.070 → 0.029 | 1.821 → 0.047 | 0.547 → 0.426 |
| Twist | 0.413 → 0.162 | 1.033 → 0.195 | 0.739 → 0.110 | 1.762 → 0.067 | 0.415 → 0.368 |
| Lighter twist | 0.333 → 0.200 | 0.915 → 0.261 | 0.543 → 0.132 | 1.785 → 0.071 | 0.460 → 0.313 |

| Measurement | Stock | Original | Revised |
|---|---:|---:|---:|
| Drop, first rim gap below 0.1 mm | 128 ms | 128 ms | 128 ms |
| Drop, peak COM height above level rest after impact | 0.084 mm | 0.192 mm | 0.000 mm |
| Drop, peak base rim penetration | 0.028 mm | 0.081 mm | 0.001 mm |
| Drop, last 100 ms mean COM z | 347.946 mm | 347.948 mm | 347.948 mm |
| Slide, final base X displacement | 5.235 mm | 18.021 mm | 5.671 mm |
| Slide, peak tilt | 8.25° | 0.001° | 7.62° |
| Tip, first crossing of 30° | 50 ms | 50 ms | 50 ms |
| Tip, peak tilt | 96.07° | 93.21° | 94.95° |
| Squeeze, first bilateral load | 50 ms | 54 ms | 48 ms |
| Squeeze, final left / right travel | 26.44 / 28.28 mm | 24.99 / 26.00 mm | 26.40 / 28.30 mm |
| Squeeze, last 100 ms mean N per pad, right then left | 5.02, 4.98, 4.48, 4.56 | 4.98, 5.02, 4.24, 4.26 | 5.01, 4.99, 4.57, 4.63 |
| Twist, loaded release time / lift | 12.180 s / 12.003 mm | 12.170 s / 12.007 mm | 12.178 s / 12.005 mm |
| Twist, final clearance / continuous loaded time above 10 mm | 17.37 mm / 804 ms | 19.63 mm / 826 ms | 17.50 mm / 800 ms |
| Lighter twist, loaded release time / final clearance | 12.184 s / 16.96 mm | 12.164 s / 19.43 mm | 12.178 s / 17.45 mm |

The nominal twist reduced RMS error in engaged angle from 0.0205 to 0.0096 rad, axial lift from 0.560 to 0.020 mm, arm angles from 0.228 to 0.113 mrad and cap orientation from 0.949° to 0.616°. Bilateral-load disagreement fell from 0.90% to 0.21% of ticks. Both Stock runs crossed 6π under load with valid continuous travel and no force stop. With lighter compression Stock reached 6π one tick before its follower reached 12 mm (11.9989 mm at the first angular crossing). The test requires both conditions together. Peak overlap in the lighter run was 0.633 mm. Both failed the penetration gate. Neither FastSim's sampled depth nor the reported hold time establishes success.

## Diagnosis and changes

* **Table.** Stock PGS multiplies material coefficients. FastSim's default of 0.45 was below the tipping threshold for the horizontal sliding probe. Matching 0.8 × √0.7 restored rocking and reduced base displacement RMS error from 12.24 to 0.45 mm. A level impact now starts the Stage 2 solver with a symmetric impulse accounting for the remaining gap. This removes most of the spurious tilt caused by sequential rim solves. It also underpredicts Stock's small rebound. The table height already agreed.
* **Pad geometry.** Near local z = 65 mm, sampled policy hulls reach roughly 6.2–6.6 mm inward. The old proxy reached 4 mm. Stage 2 now reaches 6.3 mm, uses a narrower distal sample and extends its tip to 86.25 mm. The shared glass shoulder ends 2 mm below the seated skirt as in Stock. This prevents an extra glass row during cap contact. The shared shoulder and default table friction also affect Stages 0 and 1.
* **Contact response.** A rigid correction of an initially overlapping pad could eject the finger. Stage 2 limits pad separation bias to 0.12 m/s, seeds opposing inner contacts with the impulse for stopping free jaw closure and reverses pad order on alternate substeps. PGS can remove the entire initial guess. With only the geometry and table changes, repeated grasps still accumulated about 1.25° peak tilt. Finite pad shear compliance (dimensionless regularization 0.020) allows small slip under torque. Without it the revised grasp advanced too far per stroke and released about 32 ms early. These numerical choices were tuned on this setup.
* **Remaining gaps.** Stock uses faceted hulls, friction anchors, compliant seal torque and a coupled follower. FastSim retains analytical cylinders, sampled pads, a dry breakaway threshold, load-dependent screw friction and a split release substep. Stock shows small reverse travel on regrasp and residual rocking during slide that FastSim damps sooner. FastSim omits self, inter-arm, non-pad link and table-side collisions. Contact generation, depth and force-stop coverage differ. The drop uses a common post-step rim calculation, while each solver's maximum overlap spans its own contacts. Only the scripted open approach was tested for unscrewing. No from-home policy, preloaded policy, partially unscrewed or initially detached success rate is inferred.

## Performance and verification

RTX A6000, driver 545.23.08, CUDA 12.3.107, sm_86, Release, Bullet 4 `837b91d` and Metamorphysics `5bde24e`. [Paired measurements](artifacts/fastsim_loaded_throughput.csv) used five alternating-order pairs under one GPU lock. Each entry below is the median of five runs of the unchanged native benchmark, each with warmup and seven synchronized event timings of ten 1 ms ticks. Every final readback had four positive pad loads in every world. These are short pre-grasped speed trials. The wider pad geometry starts with greater overlap in this old fixture, so checksums and the separating transient change.

| Worlds | Stage | Original ticks/s | Revised ticks/s | Change |
|---:|---:|---:|---:|---:|
| 4,096 | 0 | 20,394,506 | 21,267,051 | +4.28% |
| 4,096 | 1 | 9,121,162 | 9,479,515 | +3.93% |
| 4,096 | 2 | 4,185,058 | 4,318,474 | +3.19% |
| 16,384 | 0 | 42,218,099 | 42,393,230 | +0.41% |
| 16,384 | 1 | 15,351,726 | 15,222,466 | −0.84% |
| 16,384 | 2 | 5,431,617 | 5,389,893 | −0.77% |

The original pre-edit Stage 2 run gave 4,063,840 and 5,423,396 ticks/s. The paired rerun uses that saved binary and library to reduce clock and load differences. The mutex only serializes cooperating jobs. Small differences may reflect host variation.

Native parity matched **24,895 FP32 values bitwise** per stage/mode pair, including the new force output. Both 6,800-tick twists also repeated bitwise in all captured FastSim channels. Compute Sanitizer reported zero errors or hazards across memcheck, racecheck, synccheck and initcheck on native parity and the strict audit's small benchmark (8 checks). The full throughput sizes were not instrumented. Tests passed with the Stock, strict and integrated flags enabled, including 6 loaded, 12 existing Task 2, 18 strict Task 2, 5 Task 4, 56 strict Task 4, 8 integrated and 29 Stock tests. No audit tolerances changed.

## Reproduction

On popdesk in `/home/devrajput/metamorphysics-mmp/work/fastsim-bullet4-parity`, with the checkout and read-only assets from [SPEC](../SPEC.md). For a source-only sync, extract the baseline archive from the local Git checkout into the indicated remote directory. The baseline for throughput was the original build at `3dcbeb4`. The contact comparison uses `a493e39`, which only adds the matched force measurement. On the five primary tapes its saved joint positions, poses, screw angle, release flags, peak forces and depth samples matched the original library exactly. The driver writes controls, initial states, per-tick traces and JSON. A current-only run can omit the archive, baseline build and `--baseline-lib`.

```bash
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
source ../../.venv/bin/activate
export PYTHONPATH="$PWD/python:$PWD"
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
mkdir -p build/instrumented
git archive a493e39 CMakeLists.txt src/sim generated | tar -x -C build/instrumented
cmake -S build/instrumented -B build/instrumented/build -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_BUILD_TYPE=Release -DOPENARM_MMP_BUILD_RL=OFF
cmake --build build/instrumented/build -j4
locked() { flock -w 300 /tmp/mmp_gpu_bench.lock "$@"; }
locked python -m openarm_mmp.loaded_parity --output build/parity \
    --baseline-lib build/instrumented/build/src/sim/libopenarm_fast_sim.so
locked env OPENARM_STOCK_PARITY=1 python -m pytest -q tests/test_task2_*.py
for n in 4096 16384; do locked build/src/sim/bench_openarm 10 7 "$n"; done
for tool in memcheck racecheck synccheck initcheck; do
    locked compute-sanitizer --tool "$tool" --error-exitcode 99 build/src/sim/parity_openarm
done
```
