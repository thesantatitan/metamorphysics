#pragma once
#include <cuda_runtime.h>

namespace openarm {
constexpr int FEATURES = 32, HIDDEN = 64, GROUPS = 4;
constexpr int WEIGHTS = 48 * 64 + 64 + 64 * 32 + 32;
struct Shadow {
    float state[FEATURES], sum_sq[GROUPS];
    int frames, neural;
};
struct Hybrid {
    int n, window;
    bool fp16;
    const void *weights;          // row-major PyTorch W0,b0,W1,b1
    float *state;                 // normalized q[16],qd[16], overwritten by solver on masked rows
    const float *command, *scale; // [N,16], positive agreement scales [32]
    // [N, 8]: separation vector xyz between conservative swept AABB centers,
    // summed half-extents xyz, disturbance flag, exhausted flag (post-solver).
    const float *geometry;
    Shadow *shadow;  // zero-initialized, reset on episode boundaries
    int *analytical; // [N] solver mask for this tick
};
// predict -> caller advances only analytical rows -> reconcile. Same CUDA stream.
void predict(Hybrid, cudaStream_t);
void reconcile(Hybrid, cudaStream_t);
} // namespace openarm
