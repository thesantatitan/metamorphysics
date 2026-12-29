#pragma once
#include "learner.cuh"
#include "openarm_c_api.h"
namespace openarm {
#define SIM_ROWS(X)                                                                                        \
    X(q, 18)                                                                                               \
    X(qd, 18)                                                                                              \
    X(filtered_qd, 18) X(qdd, 18) X(fk, 126) X(target, 16) X(target_qd, 16) X(kp, 16) X(kd, 16)            \
        X(effort, 16) X(tau, 16) X(bottle_pose, 7) X(cap_pose, 7) X(bottle_vel, 6) X(cap_vel, 6)           \
            X(thread, 3) X(forces, 8) X(params, 10) X(diagnostics, 6)

__global__ void reset_home(OpenArmEnvBuffers b, OpenArmEnvBuffers home) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n || !b.d_dones[i])
        return;
#define COPY_ROW(name, width)                                                                              \
    for (int j = 0; j < width; j++)                                                                        \
        b.name[i * width + j] = home.name[j];
    SIM_ROWS(COPY_ROW)
#undef COPY_ROW
    // Unmeasured resistance terms (unverified_placeholder), in Task 2 order.
    auto &rng = b.episodes[i].rng;
    for (int j = 0; !b.evaluation && j < 5; j++) {
        rng = 1664525u * rng + 1013904223u;
        b.params[i * 10 + j] *= 1.f + .1f * (1 + b.stage) * (float(rng >> 8) / 8388608.f - 1);
    }
    b.physics[i] = {0, 0, 0, 0, 0, true, false, false, false, false};
}

__global__ void measure(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto d = b.diagnostics + 6 * i, t = b.thread + 3 * i, f = b.forces + 8 * i,
         q = b.bottle_pose + 7 * i + 3;
    float cos_tilt = 1.f - 2.f * (q[0] * q[0] + q[1] * q[1]);
    float tilt = acosf(fminf(1.f, fmaxf(-1.f, cos_tilt))) * 57.29577951f;
    // unverified_placeholder thresholds in N. Require BOTH pads on the
    // designated object. Diagnostics carry maxima across solver substeps.
    bool stop = d[1] > 30.f || d[1] < 0 || !isfinite(d[1]) || !(t[2] == 0 || t[2] == 1);
    for (int j = 0; j < 8; j++)
        stop |= !isfinite(f[j]) || f[j] < 0 || f[j] > 30.f;
    for (int j = 0; j < 7; j++)
        stop |= !isfinite(b.bottle_pose[7 * i + j]) || !isfinite(b.cap_pose[7 * i + j]);
    for (int k = 0; k < 2; k++) {
        float *r = (k ? b.cap_pose : b.bottle_pose) + 7 * i + 3;
        float norm2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
        stop |= fabsf(1.f - norm2) > .001f;
    }
    b.physics[i] = {t[0],
                    d[4],
                    d[5],
                    tilt,
                    d[0],
                    t[2] == 0,
                    t[2] == 1,
                    f[4] >= .5f && f[6] >= .5f,
                    f[1] >= .5f && f[3] >= .5f,
                    stop};
}
struct SimBackend {
    void *sim = nullptr;
    void *initial = nullptr;
    OpenArmEnvBuffers home{};
    ~SimBackend() {
        openarm_destroy(initial);
        openarm_destroy(sim);
    }
    static void bind(void *handle, OpenArmEnvBuffers &b) {
        require(handle, "sim init");
#define BIND(name, width)                                                                                  \
    b.name = static_cast<float *>(openarm_ptr(handle, #name));                                             \
    require(b.name &&openarm_width(#name) == width, "sim ABI " #name);
        SIM_ROWS(BIND)
#undef BIND
    }
    Backend attach(OpenArmEnvBuffers &b, cudaStream_t &stream) {
        b.dt_us = 2000;
        sim = openarm_create(b.n, .002f);
        initial = openarm_create(1, .002f);
        bind(sim, b);
        bind(initial, home);
        check(cudaStreamDestroy(stream));
        stream = static_cast<cudaStream_t>(openarm_stream(sim));
        return {[](OpenArmEnvBuffers b, void *ctx, cudaStream_t s) {
                    require(openarm_step(static_cast<SimBackend *>(ctx)->sim, b.stage, 1, 1) == 0,
                            "sim step");
                    measure<<<(b.n + 127) / 128, 128, 0, s>>>(b);
                },
                [](OpenArmEnvBuffers b, void *ctx, cudaStream_t s) {
                    reset_home<<<(b.n + 127) / 128, 128, 0, s>>>(b, static_cast<SimBackend *>(ctx)->home);
                },
                this};
    }
};
#undef SIM_ROWS
} // namespace openarm
