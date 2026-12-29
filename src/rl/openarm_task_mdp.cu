#include "openarm_task_mdp.cuh"
#include <memory>

namespace openarm {
namespace {
// openarm_v1_urdf, left 7 + jaw, right 7 + jaw
__constant__ float lo[16] = {-2.4435f, -3.3161f, -1.570796f, 0, -1.570796f, -.785398f, -1.570796f, 0,
                             -2.4435f, -.1745f,  -1.570796f, 0, -1.570796f, -.785398f, -1.570796f, 0};
__constant__ float hi[16] = {2.4435f, .1745f,  1.570796f, 2.443461f, 1.570796f, .785398f, 1.570796f, .05f,
                             2.4435f, 3.3161f, 1.570796f, 2.443461f, 1.570796f, .785398f, 1.570796f, .05f};

__device__ float noise(unsigned &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(state >> 8) * (2.f / 16777216.f) - 1.f;
}
__global__ void start(OpenArmEnvBuffers b, unsigned seed, int bucket) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    Episode e{};
    e.bucket = bucket < 0 ? i % 4 : bucket;
    e.rng = (seed + i * 2654435761u) | 1u;
    noise(e.rng);
    b.episodes[i] = e;
    b.d_dones[i] = 1;
}
__global__ void k_pre(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    for (int j = 0; j < ACTIONS; j++) {
        float a = b.d_actions[i * ACTION_ROW + j], old = b.target[i * 16 + j];
        if (!isfinite(a) || !isfinite(old))
            b.episodes[i].invalid = true;
        float scale = (j % 8 == 7) ? .005f : .08f;
        float goal = b.q[18 * i + joint(j)] + scale * fminf(1.f, fmaxf(-1.f, a));
        b.target[16 * i + j] = fminf(hi[j], fmaxf(lo[j], .6f * old + .4f * goal));
    }
}
__global__ void k_post1(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto &e = b.episodes[i];
    for (int j = 0; j < 16; j++)
        e.invalid |= !isfinite(b.q[18 * i + joint(j)]) || !isfinite(b.qd[18 * i + joint(j)]);
    for (int j = 0; j < 8; j++)
        e.invalid |= !isfinite(b.forces[8 * i + j]) || b.forces[8 * i + j] < 0;
    auto r = score(e, b.physics[i], b.dt_us);
    ++e.steps;
    bool timeout = e.steps >= b.horizon && !r.failed && !r.full_success;
    b.d_timeouts[i] = timeout;
    b.d_dones[i] = r.failed || r.full_success || timeout;
    b.d_rewards[i] = r.failed ? -1.f : r.progress / RELEASE + float(r.full_success);
}
__global__ void k_post2(OpenArmEnvBuffers b, bool initial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto &e = b.episodes[i];
    auto p = b.physics[i];
    if (b.d_dones[i]) {
        // Eval gives each world one vote, even if it fails and resets early.
        if (!initial && (!b.evaluation || !e.counted)) {
            e.counted = true;
            auto &m = b.d_eval_metrics[e.bucket];
            atomicAdd(&m.episodes, 1ULL);
            if (e.force_stop)
                atomicAdd(&m.force_stops, 1ULL);
            if (e.penetration)
                atomicAdd(&m.penetrations, 1ULL);
            if (b.d_timeouts[i])
                atomicAdd(&m.timeouts, 1ULL);
            else if (e.invalid)
                atomicAdd(&m.failures, 1ULL);
            else if (e.hold_us >= 500000)
                atomicAdd(&m.successes, 1ULL);
        }
        e.steps = e.hold_us = 0;
        e.peak = fmaxf(0.f, p.unwrapped_angle_rad);
        e.previous_loaded = p.left_loaded_grasp && p.right_loaded_grasp;
        e.released = p.cap_detached;
        e.invalid = !safe(p) || e.released != (e.bucket == BUCKET_INITIALLY_DETACHED);
    }
    float *o = b.d_obs + OBS * i;
    float sigma = .00025f * (1 + b.stage);
    for (int j = 0; j < 16; j++) {
        o[j] = b.q[18 * i + joint(j)] + sigma * noise(e.rng);
        o[16 + j] = b.qd[18 * i + joint(j)] + sigma * noise(e.rng);
    }
    o[32] = p.unwrapped_angle_rad / RELEASE;
    o[33] = p.axial_lift_m * 50;
    o[34] = p.cap_clearance_m * 50;
    o[35] = p.bottle_tilt_deg / 180;
    o[36] = p.left_loaded_grasp;
    o[37] = p.right_loaded_grasp;
    o[38] = p.cap_attached;
    o[39] = e.hold_us / 500000.f;
    for (int j = 0; j < 8; j++)
        o[40 + j] = b.forces[8 * i + j] * .1f;
}

// Synthetic fixture only. All gains, noise, grasp thresholds and resistance
// distributions here are unverified_placeholder. No claim of contact fidelity.
__global__ void reset_fixture(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n || !b.d_dones[i])
        return;
    auto &e = b.episodes[i];
    bool held = e.bucket != BUCKET_FROM_HOME;
    bool detached = e.bucket == BUCKET_INITIALLY_DETACHED;
    float angle = detached ? RELEASE : e.bucket == BUCKET_PARTIALLY_UNSCREWED ? RELEASE * .5f : 0.f;
    for (int j = 0; j < 16; j++) {
        float x = j % 8 == 7 ? (held ? .02f : .045f) : 0.f;
        b.q[18 * i + joint(j)] = x;
        b.qd[18 * i + joint(j)] = 0;
        b.target[16 * i + j] = x;
    }
    b.q[18 * i + 8] = b.q[18 * i + 7];
    b.q[18 * i + 17] = b.q[18 * i + 16];
    float dr = b.evaluation ? 0.f : .1f * (b.stage + 1);
    const float base[5] = {.12f, .004f, .25f, .002f, .20f};
    for (int j = 0; j < 5; j++)
        b.params[10 * i + j] = base[j] * (1 + dr * noise(e.rng));
    b.physics[i] = {angle, .012f * angle / RELEASE, 0, 0, 0, !detached, detached, held, held, false};
    for (int j = 0; j < 8; j++)
        b.forces[8 * i + j] = held && (j == 1 || j == 3 || j == 4 || j == 6) ? 1.f : 0.f;
}
__global__ void advance_fixture(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto &p = b.physics[i];
    float *q = b.q + 18 * i;
    int sub = 1 << b.stage;
    for (int j = 0; j < 16; j++) {
        float x = q[joint(j)];
        for (int k = 0; k < sub; k++)
            q[joint(j)] += (b.target[16 * i + j] - q[joint(j)]) * (.7f / sub);
        b.qd[18 * i + joint(j)] = (q[joint(j)] - x) * (1e6f / b.dt_us);
    }
    q[8] = q[7];
    q[17] = q[16];
    p.left_loaded_grasp = q[7] < .028f;
    p.right_loaded_grasp = q[16] < .028f;
    float *f = b.forces + 8 * i;
    f[1] = f[3] = p.left_loaded_grasp;
    f[4] = f[6] = p.right_loaded_grasp;
    if (p.left_loaded_grasp && p.right_loaded_grasp) {
        if (p.cap_attached) {
            float *r = b.params + i * 10;
            float torque = b.qd[18 * i + 6] * .2f;
            float drag = (p.unwrapped_angle_rad < r[2] ? r[0] : r[1]) + r[3] * fabsf(torque) + .1f * r[4];
            float travel = copysignf(fmaxf(0.f, fabsf(torque) - drag), torque);
            p.unwrapped_angle_rad = fminf(RELEASE, fmaxf(0.f, p.unwrapped_angle_rad + travel));
            p.axial_lift_m = .012f * (p.unwrapped_angle_rad / RELEASE);
            p.cap_detached = p.unwrapped_angle_rad >= RELEASE;
            p.cap_attached = !p.cap_detached;
        } else {
            p.cap_clearance_m = fmaxf(0.f, p.cap_clearance_m + .001f * b.qd[i * 18 + 3]);
            p.axial_lift_m = .012f + p.cap_clearance_m;
        }
    }
}
int blocks(OpenArmEnvBuffers b) { return (b.n + 127) / 128; }
} // namespace

Backend adapter() {
    return {
        [](OpenArmEnvBuffers b, void *, cudaStream_t s) { advance_fixture<<<blocks(b), 128, 0, s>>>(b); },
        [](OpenArmEnvBuffers b, void *, cudaStream_t s) { reset_fixture<<<blocks(b), 128, 0, s>>>(b); },
        nullptr};
}
void initialize(OpenArmEnvBuffers b, Backend backend, unsigned seed, int bucket, cudaStream_t s) {
    if (bucket < -1 || bucket > 3 || b.stage < 0 || b.stage > 2)
        throw std::invalid_argument("bucket/stage");
    check(cudaMemsetAsync(b.d_eval_metrics, 0, 4 * sizeof(Metrics), s));
    start<<<blocks(b), 128, 0, s>>>(b, seed, bucket);
    backend.reset(b, backend.context, s);
    k_post2<<<blocks(b), 128, 0, s>>>(b, true);
    check(cudaMemsetAsync(b.d_dones, 0, b.n, s));
    check(cudaMemsetAsync(b.d_timeouts, 0, b.n, s));
    check(cudaGetLastError());
}
void step_env_kernel(OpenArmEnvBuffers b, Backend backend, cudaStream_t s) {
    k_pre<<<blocks(b), 128, 0, s>>>(b);
    backend.advance(b, backend.context, s);
    k_post1<<<blocks(b), 128, 0, s>>>(b);
    backend.reset(b, backend.context, s);
    k_post2<<<blocks(b), 128, 0, s>>>(b, false);
    check(cudaGetLastError());
}

Environment::Environment(int n, int horizon) {
    if (n <= 0 || n > 1000000 || horizon < 1)
        throw std::invalid_argument("worlds/horizon");
    b.n = n;
    b.horizon = horizon;
    b.dt_us = 20000;
    size_t offset = 0;
    auto bind = [&](auto *&ptr, size_t count) {
        if (storage)
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(static_cast<char *>(storage) +
                                                                           offset);
        offset = (offset + count * sizeof(*ptr) + 255) & ~size_t(255);
    };
    auto layout = [&] {
        bind(b.d_obs, n * OBS);
        bind(b.d_actions, n * ACTION_ROW);
        bind(b.d_rewards, n);
        bind(b.d_dones, n);
        bind(b.d_timeouts, n);
        bind(b.d_eval_metrics, 4);
        bind(b.episodes, n);
        bind(b.physics, n);
        bind(b.q, n * 18);
        bind(b.qd, n * 18);
        bind(b.target, n * 16);
        bind(b.params, n * 10);
        bind(b.forces, n * 8);
    };
    layout();
    check(cudaMalloc(&storage, offset));
    check(cudaMemset(storage, 0, offset));
    offset = 0;
    layout();
    b.d_critic_obs = b.d_obs;
    check(cudaDeviceSynchronize());
}
} // namespace openarm

// Small C ABI for the PyTorch baseline. Caller owns the CUDA tensors and stream.
using namespace openarm;
extern "C" Environment *fixture_create(int n, int horizon, int stage, float *obs, float *actions,
                                       float *reward, unsigned char *done, unsigned char *timeout,
                                       cudaStream_t s) {
    try {
        auto env = std::make_unique<Environment>(n, horizon);
        auto &b = env->b;
        b.stage = stage;
        b.d_obs = b.d_critic_obs = obs;
        b.d_actions = actions;
        b.d_rewards = reward;
        b.d_dones = done;
        b.d_timeouts = timeout;
        initialize(b, adapter(), 17, -1, s);
        return env.release();
    } catch (...) {
        return nullptr;
    }
}
extern "C" int fixture_step(Environment *env, cudaStream_t s) {
    try {
        step_env_kernel(env->b, adapter(), s);
        return 0;
    } catch (...) {
        return 1;
    }
}
extern "C" void fixture_destroy(Environment *env) { delete env; }
