#include "openarm_surrogate.cuh"
#include "openarm_task_mdp.cuh"
#include <cuda_fp16.h>

namespace openarm {
namespace {
__device__ bool exit_test(const float *g) {
    bool separated = false;
    for (int j = 0; j < 3; j++) {
        if (!isfinite(g[j]) || !isfinite(g[3 + j]) || g[3 + j] < 0)
            return true;
        separated |= fabsf(g[j]) > g[3 + j];
    }
    return !separated || g[6] != 0 || g[7] != 0;
}
template <class T> __global__ void rollout(Hybrid b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto &h = b.shadow[i];
    auto x = b.state + i * 32;
    auto u = b.command + i * 16;
    auto w = static_cast<const T *>(b.weights);
    b.analytical[i] = 1;
    if (exit_test(b.geometry + i * 8)) {
        h = {};
        return;
    }
    float hidden[64];
    // Shadow runs open-loop from the beginning of its agreement window.
    auto input = h.neural || !h.frames ? x : h.state;
    for (int j = 0; j < 64; j++) {
        float z = float(w[48 * 64 + j]);
        for (int k = 0; k < 48; k++)
            z += float(w[48 * j + k]) * (k < 32 ? input[k] : u[k - 32]);
        if (!isfinite(z)) {
            h = {};
            return;
        }
        hidden[j] = fmaxf(0.f, z);
    }
    w += 48 * 64 + 64;
    for (int j = 0; j < 32; j++) {
        float z = float(w[32 * 64 + j]);
        for (int k = 0; k < 64; k++)
            z += float(w[j * 64 + k]) * hidden[k];
        h.state[j] = input[j] + z;
        if (!isfinite(h.state[j]) || !isfinite(x[j]) || !isfinite(b.scale[j]) || b.scale[j] <= 0) {
            h = {};
            return;
        }
    }
    if (h.neural) {
        for (int j = 0; j < 32; j++)
            x[j] = h.state[j];
        b.analytical[i] = 0;
    } else
        ++h.frames;
}
__global__ void agreement(Hybrid b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n || !b.analytical[i])
        return;
    auto &h = b.shadow[i];
    if (!h.frames || exit_test(b.geometry + i * 8)) {
        h = {};
        return;
    }
    for (int g = 0; g < GROUPS; g++) {
        float sq = 0;
        for (int j = g * 8; j < g * 8 + 8; j++) {
            float error = (h.state[j] - b.state[32 * i + j]) / b.scale[j];
            sq += error * error;
        }
        h.sum_sq[g] += sq;
        // Abort a bad prefix as well as a bad full window. Every group must pass.
        if (!isfinite(h.sum_sq[g]) || h.sum_sq[g] > .25f * 8 * h.frames) {
            h = {};
            return;
        }
    }
    if (h.frames >= b.window) {
        h = {};
        h.neural = 1;
    }
}
} // namespace
void predict(Hybrid b, cudaStream_t s) {
    if (b.window < 1 || b.n < 1)
        throw std::invalid_argument("hybrid dimensions");
    if (b.fp16)
        rollout<__half><<<(b.n + 127) / 128, 128, 0, s>>>(b);
    else
        rollout<float><<<(b.n + 127) / 128, 128, 0, s>>>(b);
    check(cudaGetLastError());
}
void reconcile(Hybrid b, cudaStream_t s) {
    agreement<<<(b.n + 127) / 128, 128, 0, s>>>(b);
    check(cudaGetLastError());
}
} // namespace openarm
