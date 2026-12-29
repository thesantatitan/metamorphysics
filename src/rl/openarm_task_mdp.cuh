#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace openarm {
__host__ __device__ inline int joint(int j) { return j + j / 8; } // 7 revolutes + two fingers per side
inline void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

enum Bucket {
    BUCKET_FROM_HOME = 0,
    BUCKET_PRE_GRASPED_SEATED = 1,
    BUCKET_PARTIALLY_UNSCREWED = 2,
    BUCKET_INITIALLY_DETACHED = 3
};

constexpr int OBS = 48, ACTIONS = 16, ACTION_ROW = 32;
constexpr float RELEASE = 18.84955592153876f; // DIN 168-1 GL45, three revolutions
struct Physics {
    float unwrapped_angle_rad, axial_lift_m, cap_clearance_m, bottle_tilt_deg, max_penetration_m;
    bool cap_attached, cap_detached, right_loaded_grasp, left_loaded_grasp, force_stop_triggered;
};
struct Episode {
    int bucket, steps, hold_us;
    float peak;
    bool released, invalid, previous_loaded, force_stop, penetration, counted;
    unsigned rng;
};
struct Metrics {
    unsigned long long episodes, successes, failures, timeouts, force_stops, penetrations;
};
struct Result {
    float progress;
    bool full_success, failed;
};

__host__ __device__ inline bool safe(const Physics &p) {
    return isfinite(p.unwrapped_angle_rad) && isfinite(p.axial_lift_m) && isfinite(p.cap_clearance_m) &&
           isfinite(p.bottle_tilt_deg) && p.bottle_tilt_deg >= 0 && p.bottle_tilt_deg <= 180 &&
           p.max_penetration_m >= 0 && p.max_penetration_m <= .002f && !p.force_stop_triggered &&
           p.cap_attached != p.cap_detached;
}
__host__ __device__ inline bool holding_pose(const Physics &p) {
    return safe(p) && p.right_loaded_grasp && p.left_loaded_grasp && p.cap_detached &&
           p.unwrapped_angle_rad >= RELEASE && p.axial_lift_m >= .012f && p.cap_clearance_m >= .010f &&
           p.bottle_tilt_deg < 30.f;
}
__host__ __device__ inline bool full_success(const Physics &p, float hold_duration_s) {
    return holding_pose(p) && isfinite(hold_duration_s) && hold_duration_s >= .50f;
}

// Advance the high-water mark even on ineligible samples. A re-grasp cannot
// redeem unloaded travel, reverse/redo travel or a partial start's initial turn.
__host__ __device__ inline Result score(Episode &e, const Physics &p, int dt_us) {
    bool loaded = p.right_loaded_grasp && p.left_loaded_grasp;
    bool disengaged = p.unwrapped_angle_rad >= RELEASE && p.axial_lift_m >= .012f;
    e.force_stop = p.force_stop_triggered;
    e.penetration = p.max_penetration_m > .002f;
    e.invalid |= !safe(p) || dt_us <= 0 || dt_us > 500000 || (e.released && p.cap_attached) ||
                 (p.cap_detached && !disengaged);
    float angle = fminf(RELEASE, fmaxf(0.f, p.unwrapped_angle_rad));
    float delta = fmaxf(0.f, angle - e.peak);
    e.peak = fmaxf(e.peak, angle);
    bool eligible = !e.invalid && loaded && e.previous_loaded;
    // An unearned release must not turn into a terminal bonus by re-grasping.
    if (!e.released && p.cap_detached && !eligible)
        e.invalid = true;
    e.released |= p.cap_detached;
    e.previous_loaded = loaded;
    bool holding = !e.invalid && holding_pose(p);
    e.hold_us = holding ? (e.hold_us >= 500000 ? 500000 : e.hold_us + dt_us) : 0;
    return {eligible && p.cap_attached && p.bottle_tilt_deg < 30.f ? delta : 0.f,
            !e.invalid && full_success(p, e.hold_us * 1.e-6f),
            e.invalid};
}

struct OpenArmEnvBuffers {
    int n, horizon, dt_us, stage;
    bool evaluation;
    float *d_obs, *d_critic_obs, *d_actions, *d_rewards; // shared obs, action stride ACTION_ROW
    unsigned char *d_dones, *d_timeouts;
    Metrics *d_eval_metrics; // four, by immutable episode start
    Episode *episodes;
    Physics *physics;
    // Task 2 row-major buffers (indices 8 and 17 are mimics).
    float *q, *qd, *target, *thread, *forces, *params, *bottle_pose, *cap_pose;
    float *filtered_qd, *target_qd, *kp, *kd, *effort, *tau, *bottle_vel, *cap_vel, *fk, *qdd, *diagnostics;
};

// Enqueue only on the capture stream. The solver publishes measured Physics
// (including substep maxima) before scoring. Reset uses d_dones as a mask,
// honors episodes[i].bucket and initializes targets and solver caches.
using Enqueue = void (*)(OpenArmEnvBuffers, void *, cudaStream_t);
struct Backend {
    Enqueue advance, reset;
    void *context;
};
Backend adapter();
void initialize(OpenArmEnvBuffers, Backend, unsigned seed, int bucket, cudaStream_t);
void step_env_kernel(OpenArmEnvBuffers, Backend, cudaStream_t);
struct Environment {
    OpenArmEnvBuffers b{};
    void *storage = nullptr;
    Environment(int n, int horizon);
    Environment(const Environment &) = delete;
    ~Environment() { cudaFree(storage); }
};
} // namespace openarm
