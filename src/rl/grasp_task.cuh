#pragma once
#include "arm.cuh"

// Stage 2, 500 Hz MIT. See reset_bank.validate_and_settle_batch and Pads::report.
// Task thresholds, gains and action scales are unverified_placeholder.
namespace grasp {
using namespace openarm;
constexpr int obs_dim = 64, act_dim = 8, repeat = 5, horizon = 200, dwell = 250;
struct Row {
    float q[18], target[16], bottle[7], cap[7], thread[3], substage;
};
static_assert(sizeof(Row) == 52 * sizeof(float));

struct Trial {
    unsigned rng;
    int stage, age, hold, longest;
    V origin;
    float prev[8], cost, peak_force, depth;
    bool unsafe, bilateral, counted;
};
struct Totals {
    unsigned episodes, success, unsafe, timeout, contact, longest, max_hold, length;
    float cost, peak_force, depth;
};
struct Batch {
    Buffers sim;
    Trial *trials;
    Totals *stats;
    Row *bank;
    float *obs, *act, *reward;
    unsigned char *done, *timeout;
    int n, rows, stride;
    bool eval;

    D Buffers world(int i) const {
        auto w = sim;
#define SHIFT(name, width) w.name += i * width;
        OPENARM_FIELDS(SHIFT)
#undef SHIFT
        return w;
    }
};
D unsigned random_word(unsigned &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
D void reset(Batch b, int i, Buffers w, unsigned rng) {
    int idx = b.eval ? i % b.rows : __umulhi(random_word(rng), unsigned(b.rows));
    const Row &r = b.bank[idx];
    Trial e{};
    e.origin = load(r.bottle);
    e.stage = int(r.substage);
    for (int j = 0; j < 18; ++j) {
        w.q[j] = r.q[j];
        w.qd[j] = w.filtered_qd[j] = w.qdd[j] = 0;
    }
    for (int j = 0; j < 16; ++j) {
        w.target[j] = r.target[j];
        w.kp[j] = j % 8 == 7 ? 400 : 80;
        w.kd[j] = j % 8 == 7 ? 5 : 4;
        w.effort[j] = w.target_qd[j] = w.tau[j] = 0;
    }
    for (int j = 0; j < 7; ++j) {
        w.bottle_pose[j] = r.bottle[j];
        w.cap_pose[j] = r.cap[j];
    }
    for (int j = 0; j < 3; ++j) w.thread[j] = r.thread[j];
    for (int j = 0; j < 6; ++j) w.bottle_vel[j] = w.cap_vel[j] = w.diagnostics[j] = 0;
    for (int j = 0; j < 8; ++j) w.forces[j] = 0;
    for (int j = 0; j < 12; ++j) w.step_pad_vectors[j] = 0;
    for (int j = 0; j < 24; ++j) w.contact_normals[j] = 0;
    // Rebase every randomization on the baked nominal model.
    const float nominal[] = {float(model::breakaway_torque_Nm), float(model::running_torque_Nm),
                             float(model::seal_release_angle_rad), float(model::damping_Nm_s_per_rad),
                             float(model::thread_friction)};
    for (int j = 0; j < 5; ++j)
        w.params[j] = nominal[j] * (b.eval ? 1.f : .7f + .6f * (random_word(rng) >> 8) / 16777216.f);
    e.rng = rng;
    b.trials[i] = e;
    for (int side = 0; side < 2; ++side) {
        Arm arm;
        arm.read(w, side);
        arm.write(w, side);
    }
}
struct Pose {
    Q inv;
    V rel, up;
    D explicit Pose(Buffers w) {
        float *a = w.fk + 16 * 7;
        inv = {load(a + 3) * -1, a[6]};
        V mid = (load(a) + load(a + 7)) * .5f;
        rel = rot(inv, load(w.bottle_pose) - mid) - Z * .065f;
        up = rot({load(w.bottle_pose + 3), w.bottle_pose[6]}, Z);
    }
};
D void observe(Batch b, int i, Buffers w) {
    const auto &e = b.trials[i];
    float *o = b.obs + i * obs_dim;
    for (int j = 0; j < 8; ++j) {
        const auto &m = joints[9 + j];
        float q = w.q[9 + j];
        o[j] = 2 * (q - m.lower) / (m.upper - m.lower) - 1;
        o[8 + j] = w.qd[9 + j] / m.velocity;
        o[16 + j] = w.filtered_qd[9 + j] / m.velocity;
        o[24 + j] = (w.target[8 + j] - q) / (j == 7 ? .01f : .1f);
        o[32 + j] = e.prev[j];
    }
    Pose p(w);
    store(o + 40, p.rel * 10);
    store(o + 43, rot(p.inv, p.up));
    store(o + 46, load(w.bottle_vel) * 2);
    store(o + 49, load(w.bottle_vel + 3) * .2f);
    store(o + 52, (load(w.bottle_pose) - e.origin) * 20);
    store(o + 55, rot(p.inv, load(w.step_pad_vectors + 6)) * .2f);
    store(o + 58, rot(p.inv, load(w.step_pad_vectors + 9)) * .2f);
    o[61] = float(e.hold) / dwell;
    o[62] = 1.f - float(e.age) / horizon;
    o[63] = p.up.z;
}
__global__ void initialize(Batch b, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n) return;
    auto w = b.world(i);
    unsigned rng = seed ^ (2654435761u * (i + 1));
    reset(b, i, w, rng ? rng : 1u);
    b.done[i] = b.timeout[i] = 0;
    b.reward[i] = 0;
    observe(b, i, w);
}
__global__ void control(Batch b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n) return;
    auto w = b.world(i);
    auto &e = b.trials[i];
    float jitter = 0;
    for (int j = 0; j < 8; ++j) {
        float raw = b.act[i * b.stride + j];
        e.unsafe |= !isfinite(raw);
        float a = clamp(raw, -1, 1), delta = (a - e.prev[j]) * .5f;
        jitter += delta * delta;
        e.prev[j] = a;
        float &t = w.target[8 + j];
        float q = w.q[9 + j], limit = j == 7 ? .012f : .10f;
        const auto &m = joints[9 + j];
        t = clamp(clamp(t + a * (j == 7 ? .001f : .015f), q - limit, q + limit), m.lower, m.upper);
    }
    b.reward[i] = -.0005f * jitter / 8;
    e.cost -= b.reward[i];
}
D bool finite(const float *p, int n) {
    for (int k = 0; k < n; ++k) if (!isfinite(p[k])) return false;
    return true;
}
// Inspect every 2 ms tick. step_pad_vectors integrates touching body impulses
// over all four substeps, whereas forces is just the last substep.
__global__ void measure(Batch b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n) return;
    auto w = b.world(i);
    auto &e = b.trials[i];
    Pose p(w);
    V drift = load(w.bottle_pose) - e.origin;
    float xy2 = drift.x * drift.x + drift.y * drift.y;
    float depth = w.diagnostics[0], peak = w.diagnostics[1];
    e.depth = fmaxf(e.depth, depth);
    e.peak_force = fmaxf(e.peak_force, peak);
    e.unsafe |= !finite(w.q,18) || !finite(w.qd,18) || !finite(w.filtered_qd,18) ||
        !finite(w.bottle_pose,7) || !finite(w.cap_pose,7) || !finite(w.bottle_vel,6) ||
        !finite(w.cap_vel,6) || !finite(w.thread,3) || !finite(w.diagnostics,6) ||
        !finite(w.forces,8) || !finite(w.step_pad_vectors,12) || w.thread[2] != 0 ||
        depth > .0015f || peak > 20 || p.up.z <= .8660254f || sq(drift) > .05f * .05f;
    V a = rot(p.inv, load(w.step_pad_vectors + 6));
    V c = rot(p.inv, load(w.step_pad_vectors + 9));
    float fa = sqrtf(sq(a)), fc = sqrtf(sq(c));
    float lo = fminf(fa, fc), hi = fmaxf(fa, fc);
    bool both = lo >= .5f && dot(a,c) <= -.8f * fa * fc;
    e.bilateral |= both;
    bool clean = w.forces[5] <= .05f && w.forces[7] <= .05f;
    for (int k = 0; k < 4; ++k) clean &= w.forces[k] <= .05f;
    bool pinch = both && hi <= 10 && lo >= .4f * hi && fabsf(a.y) >= .8f * fa &&
        fabsf(c.y) >= .8f * fc && clean && w.q[16] >= .025f && w.q[16] <= .031f &&
        w.q[16] == w.q[17] && p.rel.x >= -.005f && p.rel.x <= .030f &&
        fabsf(p.rel.y) <= .004f && p.rel.z >= -.023f && p.rel.z <= .008f;
    bool stable = p.up.z >= .9961947f && xy2 <= .015f * .015f && fabsf(drift.z) <= .005f &&
        sq(load(w.bottle_vel)) <= .03f * .03f && sq(load(w.bottle_vel + 3)) <= .25f;
    e.hold = !e.unsafe && pinch && stable ? e.hold + 1 : 0;
    e.longest = max(e.longest, e.hold);
}
__global__ void finish(Batch b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n) return;
    auto &e = b.trials[i];
    auto w = b.world(i);
    bool success = !e.unsafe && e.longest >= dwell;
    bool timeout = ++e.age >= horizon && !success && !e.unsafe;
    bool done = success || timeout || e.unsafe;
    b.done[i] = done;
    b.timeout[i] = timeout;
    b.reward[i] += float(success);
    if (done) {
        if (!b.eval || (!e.counted && i < b.rows)) {
            auto &m = b.stats[e.stage];
            atomicAdd(&m.episodes, 1u);
            atomicAdd(&m.success, unsigned(success));
            atomicAdd(&m.unsafe, unsigned(e.unsafe));
            atomicAdd(&m.timeout, unsigned(timeout));
            atomicAdd(&m.contact, unsigned(e.bilateral));
            atomicAdd(&m.longest, unsigned(e.longest));
            atomicMax(&m.max_hold, unsigned(e.longest));
            atomicAdd(&m.length, unsigned(e.age));
            atomicAdd(&m.cost, e.cost);
            atomicAdd(&m.peak_force, e.peak_force);
            atomicAdd(&m.depth, e.depth);
        }
        reset(b, i, w, e.rng);
        b.trials[i].counted = b.eval;
    }
    observe(b, i, w);
}
} // namespace grasp
