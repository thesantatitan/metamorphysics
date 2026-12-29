# Task 4 — OpenArm PPO, physics curriculum and hybrid execution

## Scope

The trainer links Bullet 4's unmodified `extras/mmp_ppo` at commit
`837b91d84b52795633b62cff944a6a57e7417f65`. Tests ran on the RTX A6000
on popdesk using CUDA 12.3.107, sm_86, CUTLASS v4.9.0 and PyTorch 2.5.1+cu121.
The fixture exercises the graph with synthetic dynamics. Only runs labeled
`openarm` use Task 2's GPU contact solver. Neither constitutes stock Bullet 4
physics validation or evidence of hardware success.

## Reproduction

Run from the repository root. The helper exports the required CUDA 12.3 paths.
These commands keep generated files in the excluded remote build directory.
The remote environment used here contains NumPy, pytest and CUDA PyTorch in
`build/venv`. To provision it on a fresh workspace, use
`uv venv --python 3.11 build/venv` and install those packages with
`uv pip install --python build/venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121 numpy pytest`.

```bash
./scripts/popdesk_run.sh task4 '
  set -e
  test -d build/cutlass || git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git build/cutlass
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DMMP_PPO_CUTLASS=$PWD/build/cutlass
  cmake --build build -j4
  export PATH=$PWD/build/venv/bin:$PATH PYTHONPATH=python OPENARM_RL_BUILD=$PWD/build/src/rl
  pytest -q tests/test_task4_ppo_curriculum.py
  for tool in memcheck racecheck synccheck initcheck; do
    flock -w 300 /tmp/mmp_gpu_bench.lock compute-sanitizer --error-exitcode=2 --tool $tool build/src/rl/task4_checks
  done
  for n in 4096 16384; do
    flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_ppo benchmark --worlds $n --iterations 31
  done'
```

The integrated tree detects the `openarm_fast_sim` target. For a separate Task 2
checkout, as used for this report, pass both additional configure flags
`-DOPENARM_SIM_LIBRARY=$PWD/../task2/build/src/sim/libopenarm_fast_sim.so`
and `-DOPENARM_SIM_INCLUDE=$PWD/../task2/src/sim`. A standalone build without
either target supports the fixture. BF16 requires CUTLASS. The trainer checks
the selected native precision and rejects unsupported requests.

```bash
./scripts/popdesk_run.sh task4 '
  set -e
  export PATH=$PWD/build/venv/bin:$PATH PYTHONPATH=python
  for tool in memcheck racecheck synccheck initcheck; do
    flock -w 300 /tmp/mmp_gpu_bench.lock compute-sanitizer --error-exitcode=2 --tool $tool \
      build/src/rl/openarm_ppo_graph --worlds 64 --steps 2 --stage 0,2 --horizon 3 --sim --bucket 0
  done
  flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_ppo equivalence --sim
  flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_ppo ablate \
      --sim --worlds 4096 --iterations 516 --steps 8 --precision bf16 --save build/audit2
  flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_ppo eval \
      --sim --precision bf16 --load build/audit2.fast_only
  for tool in memcheck racecheck synccheck initcheck; do
    flock -w 300 /tmp/mmp_gpu_bench.lock compute-sanitizer --error-exitcode=2 --tool $tool \
      build/src/rl/openarm_ppo_graph --worlds 64 --steps 2 --horizon 3 --sim --eval --load build/audit2.fast_only
  done
  flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_ppo train \
      --sim --stage 2 --load build/audit2.curriculum --save build/resumed --precision bf16'
```

## Contracts and limits

* One nonblocking stream enqueues policy sampling, action projection, physics,
  scoring, masked resets and observations at each rollout step, then GAE and
  all minibatches including Adam. One eager iteration counts toward each
  stage's budget. One graph captures all subsequent iterations one replay at
  a time. Capture rejects host callbacks and host copies. Event timing excludes
  capture, warmup, checkpoint I/O, graph destruction and stage transitions.
* The actor and critic share 48 floats. They read positions, velocities,
  normalized screw and bottle state, grasp flags, attachment, hold fraction
  and eight contact forces. The 16 commands occupy the first half of the
  native 32-float action row. Indices 8 and 17 of the simulator's 18-joint
  state are mimics. Joint limits come from `openarm_v1_urdf`.
* The four bucket IDs are fixed for each world across resets. The fixture
  supports all four, including a half-unscrewed initialization. The Task 2
  solver exposes only its home reset. The adapter snapshots that reset,
  restores simulator state on ended rows and refuses other buckets.
  An initially detached hold can count only in that bucket.
* Positive progress is the increase above the episode's historical unwrapped
  angle peak, capped at three turns and divided by 6π. Both ends of a rewarded
  interval must have loaded grasps. The bottle must be below 30° at scoring.
  Unloaded or tilted travel advances the peak without credit.
  Detachment earns no progress. A release without prior and current load,
  reattachment, inconsistent detachment or a guard violation ends the episode
  with −1. A genuine continuous hold earns +1 once. The DIN 168-1 task gate
  requires release at 6π and 12 mm, clearance ≥10 mm, tilt <30°, both grasps,
  at least 500 ms, no force stop and penetration ≤2 mm. Timeouts alone
  bootstrap the value. Invalid measurements fail closed.
* Solver integration uses 2 ms MIT ticks, per-step maxima in diagnostics 0–1,
  lift and clearance in 4–5, xyzw bottle orientation, both right pads on glass
  and both left pads on the cap. The 0.5 N per-pad load and 30 N stop,
  command scales, EMA gain, noise, fixture constants, and resistance priors
  are `unverified_placeholder`. They need calibration before deployment.
* Fresh training stages 0/1/2 select 1/2/4 substeps, two hidden ELU layers of width 64/96/128
  and ±10/20/30% independent resistance randomization on resets. Observation
  noise also increases. New units receive random inputs and zero outgoing
  connections to existing units. Old weights and Adam entries retain their
  logical coordinates. The trainer reads back and verifies restored learner
  arrays, learning rate, step and normalization count. Live physics, episode
  history, targets and environment RNG survive recapture. A new process
  restores learner state and starts fresh worlds. The OAP1 header's original
  stage index identifies the saved architecture (64, 96 or 128), independently
  of the physics selected for inference or continued training.
  The learner's internal sampling sequence restarts on reconstruction.
* Hybrid inference is a separate execution API. Train `Dynamics` only on
  contact-free transitions, export its flat FP16 or FP32 weights and supply
  normalized q, qdot and commands. Run `predict`, advance the analytical
  rows indicated by its mask, publish budget exhaustion, then `reconcile`.
  The caller supplies conservative swept AABB separation and extent bounds,
  disturbance flags and positive feature scales. Touching or invalid geometry
  exits immediately. Shadows evolve open-loop over W frames. Each of four
  eight-feature groups must have normalized RMS ≤0.5 for every prefix.
  A failed window or exhausted solver resets agreement. Zero the shadow on
  episode reset. The Python switcher accepts a masked solver callback.
  Solver outputs on skipped rows may contain NaNs. Only analytical rows
  contribute squared errors to the agreement counters.
  The training benchmarks use no surrogate. The synthetic switch tests
  establish routing behavior only. No trained free-motion weights or
  production collision bounds were supplied or validated.

## Measurements on popdesk

Each row below is a single synchronized CUDA-event run under
`flock -w 300 /tmp/mmp_gpu_bench.lock`. Rates count individual world control
steps and include inference, task, returns and optimization. The fixture
comparison uses 8 steps per rollout, 2 epochs, 4 minibatches, 64×64 ELU,
16 actions, horizon 128 and 30 timed iterations after one eager iteration.
PyTorch uses the identical CUDA fixture through a tensor-pointer ABI, eager
autograd, TF32 enabled and fused Adam. Initialization and random samplers
differ. These rates compare implementations, not the isolated effect of
graph capture.

| Fixture worlds | Native TF32, steps/s | Native BF16, steps/s | Eager PyTorch, steps/s |
|---:|---:|---:|---:|
| 4,096 | 10,887,686 | 15,897,240 | 296,865 |
| 16,384 | 15,899,173 | 25,725,024 | 1,178,446 |

## Stochastic training on the Task 2 solver

All arms used 4,096 worlds, 516 iterations, 8 ticks
per rollout, a 4,096-tick horizon (8.192 s), seed 17 and BF16. Each finished
with 4,128 Adam steps and 16,908,288 normalization samples. Curriculum stages
received 172 iterations each. Episodes spanning a transition are credited
to their finishing stage. Guard columns may overlap. All rows are from home.
The three assisted buckets were unavailable to the solver and had zero trials.

| Arm | Stage | Steps/s | Ended | Success | Timeout | Force stop | Penetration |
|---|---:|---:|---:|---:|---:|---:|---:|
| curriculum | 0 | 9,799,304 | 11,563 | 0 | 0 | 8,053 | 11,549 |
| curriculum | 1 | 7,611,737 | 2,561 | 0 | 0 | 2,367 | 1,202 |
| curriculum | 2 | 5,169,814 | 225 | 0 | 53 | 172 | 19 |
| fast_only | 0 | 9,981,763 | 15,705 | 0 | 13 | 11,730 | 13,828 |
| final_only | 2 | 5,196,370 | 4,343 | 0 | 4,042 | 298 | 300 |

## Deterministic final evaluation on unmodified Stage 2

Each arm loaded its own checkpoint into a fresh process. Native `--eval`
selects Stage 2, uses the solver's nominal parameters without resistance
randomization, and calls `net.set_mode(true, false)`. The graph contains
inference and task steps only. The trainer checks all parameters, Adam
moments, step, learning rate and normalization arrays and count against
the loaded snapshot after evaluation. Python checks the checkpoint SHA-256
before and after. Use `ablate --save PREFIX` to retain all three files.
Without a prefix, the runner uses temporary checkpoints. A second evaluation
of each saved checkpoint reproduced all metrics except timing. Two 128-world
fixture evaluations of a width-64 checkpoint produced byte-identical traces.

All rows used BF16, seed 17, the same seeded observation noise, 4,096
home starts and an 8.192 s horizon (512 rollouts of 8 ticks). Only the
first completed episode per world counts, so early failures cannot receive
extra trials. There were no assisted-start solver trials. The two safety
columns can count the same episode.

| Arm | Width | Stage | Ended | Success | Timeout | Force stop | Penetration |
|---|---:|---:|---:|---:|---:|---:|---:|
| curriculum | 128 | 2 | 4,096 | 0 | 4,096 | 0 | 0 |
| fast_only | 64 | 2 | 4,096 | 0 | 0 | 4,096 | 4,096 |
| final_only | 128 | 2 | 4,096 | 0 | 4,096 | 0 | 0 |

| Saved checkpoint | SHA-256 |
|---|---|
| `build/audit2.curriculum` | `c882fba77442816a01a9e993bdf99bda11783f739d61f9d927ed8db1dd1cc2d1` |
| `build/audit2.fast_only` | `e9a8c334e877645aacc821b45ed627c12d4ee57e626ef3c1d912465e701da59c` |
| `build/audit2.final_only` | `79dcabf7677ad93d5e49806eae9fe7a41345fc9cf16f408df1bb9064139de03e` |

**No arm unscrewed the bottle successfully.** The fast-only policy tripped
both safety guards in every final trial. The other policies reached the
time limit. This single-seed test provides no evidence of a curriculum
advantage or transfer. New training runs may produce different checkpoints.

## Numerical checks

The FP32 trace stores the two parameter snapshots, raw observations, old-policy
actions and log probabilities, rewards, dones, timeouts, values, GAE, returns,
loss components and post-Adam weights. The update has a shifted mean and
value bias to exercise clipping. PyTorch reconstructs the rollout independently,
then uses the identical stored batch for one minibatch. Relative errors below
are L2 norms of differences divided by reference L2 norms. The fresh and
resumed probes use the same trace inputs. The resumed probe sets Adam step 5
and a synthetic second moment of 5e−9.

| Quantity | Relative error, fresh Adam |
|---|---:|
| Log probabilities | 5.96e−8 |
| Values | 1.71e−7 |
| GAE | 6.48e−8 |
| Returns | 6.29e−8 |
| Policy loss | 4.20e−7 |
| Value loss | 1.17e−7 |
| Entropy | 0 |
| Updated weights | 1.38e−7 |

All requested tensors passed 1e−5 relative L2. Maximum absolute parameter
error also passed 1e−5. For the separate diagnostic on **weight changes**
after subtracting the starting weights, fresh Adam gave 3.69e−5 relative
L2, above 1e−5. This diagnostic has a much smaller denominator and is
sensitive to near-zero first-step gradients. Resumed Adam gave 8.15e−6 on
changes and 1.19e−8 on updated weights.

Eager versus graph used 128 worlds, three 4-step iterations (one shared
warmup and two measured iterations), and resets every five steps. Done and
timeout masks and bucket counters matched exactly. Maximum absolute errors
for the fixture were 7.83e−8 in learner arrays and 4.77e−7 in the environment
trace. For the Task 2 solver they were 4.77e−7 and 1.20e−5. The acceptance
threshold was 1e−4. The trace covers observations, positions, targets and
rewards. The checkpoint covers parameters, both moments and normalization.

All five pytest regressions passed on popdesk. Compute Sanitizer reported
zero memcheck, synccheck or initcheck errors and zero racecheck hazards on
`task4_checks` (including FP16 and FP32 shadow paths), integrated solver
training and Stage 2 evaluation (64 worlds, FP32, eager plus graph). Checks cover exact
predicate boundaries, unsafe transitions, interrupted holds, unloaded travel,
reverse/redo motion, bucket reductions, per-group disagreement, contact,
disturbances, early budget exhaustion, handoff and checkpoint continuation.

The widening test compares native actor means and critic values on 128
identical observations for both 64→96 and 96→128 transitions with a
maximum absolute tolerance of 1e−6. The Python masked-solver test supplies
NaNs on every skipped row and verifies finite state and zero agreement error.
