#include "contacts.cuh"
namespace openarm {
__device__ Buffers world(Buffers b, int i) {
#define OFFSET(name, width) b.name += i * width;
    OPENARM_FIELDS(OFFSET)
#undef OFFSET
    return b;
}
__global__ void resetKernel(Buffers data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Buffers b = world(data, i);
    for (int k = 0; k < 16; k++) {
        bool finger = k % 8 == 7;
        b.kp[k] = finger ? 400 : 80;
        b.kd[k] = finger ? 8 : 4;
        if (finger)
            b.target[k] = .04f;
    }
    for (int k = 0; k < 2; k++) {
        b.q[9 * k + 7] = b.q[9 * k + 8] = .04f;
        Arm a;
        a.read(b, k);
        a.write(b, k);
    }
    float *p = b.params;
    p[BREAKAWAY] = model::breakaway_torque_Nm;
    p[RUNNING] = model::running_torque_Nm;
    p[SEAL_ANGLE] = model::seal_release_angle_rad;
    p[DAMPING] = model::damping_Nm_s_per_rad;
    p[THREAD_MU] = model::thread_friction;
    // unverified_placeholder: friction pair, cap mass, initial gains and posture.
    p[PAD_MU] = .8f;
    // Stock PGS multiplies object (0.8) and default table (sqrt(0.7)) friction.
    p[TABLE_MU] = .8f * sqrtf(.7f);
    p[CAP_MASS] = .012f;
    p[TABLE_Z] = tz0;
    p[GRAVITY] = 9.81f;
    V center{float(model::bottle_live_base_m[0]), float(model::bottle_live_base_m[1]), p[TABLE_Z] + hb};
    pose(b.bottle_pose, center, {{}, 1});
    pose(b.cap_pose, center + Z * seat, {{}, 1});
}
__device__ __noinline__ void runArm(Arm &arm, Buffers b, int side, float h, int stage, int mode) {
    arm.aba(b, side, h, stage, mode);
}
__device__ __noinline__ void detect(Pads &pads, Arm &arm, Body &b, Body &c, float table, float margin,
                                    int stage) {
    pads.build(arm, b, c, table, margin, stage);
    if (stage == STAGE_2)
        pads.seed(arm, b, c);
}
// Adapted depth-triggered split projection: correct residual position errors
// without injecting velocity. Keep the ideal screw transform during correction.
D void projectDepth(Body &b, Body &c, const Screw &screw, const Pads *pads, float table, float *diag) {
    V delta[2]{};
    for (int side = 0; side < 2; side++)
        for (int i = 0; i < pads[side].count; i++) {
            const Jaw &j = pads[side].rows[i];
            if (j.object == 2)
                continue;
            int id = screw.detached ? j.object : 0;
            float depth = -j.a.gap - .00035f + dot(delta[id], j.a.n);
            delta[id] = delta[id] - j.a.n * clamp(depth * .2f, 0, .0003f);
        }
    b.x = b.x + delta[0];
    c.x = c.x + delta[screw.detached ? 1 : 0];
    Rim rim;
    rim.build(b, false, table, 0);
    float db = rim.depth();
    rim.build(c, true, table, 0);
    float dc = rim.depth();
    diag[0] = fmaxf(diag[0], fmaxf(db, dc));
    if (!screw.detached)
        db = dc = fmaxf(db, dc);
    b.x.z += fmaxf(0.f, db - .00002f);
    c.x.z += fmaxf(0.f, dc - .00002f);
}
__global__ void advanceKernel(Buffers data, int n, float dt, int stage, int mode, int steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Buffers w = world(data, i);
    float *p = w.params;
    Arm arms[2];
    Body b, c;
    arms[0].read(w, 0);
    arms[1].read(w, 1);
    b.read(w.bottle_pose, w.bottle_vel, float(model::mass_kg) - p[CAP_MASS], rb, hb);
    c.read(w.cap_pose, w.cap_vel, p[CAP_MASS], rc, hc);
    Screw screw{clamp(w.thread[0], 0, release), w.thread[1], 0, 0, w.thread[2] > .5f};
    int subs = stage == 0 ? 1 : (stage == 1 ? 2 : 4);
    int sweeps = stage == 0 ? 1 : (stage == 1 ? 4 : 8);
    float h = dt / subs, margin = stage ? fmaxf(.0005f, 3 * h) : .00001f;
    float *diag = w.diagnostics;
    for (int j = 0; j < 6; j++)
        diag[j] = 0;
    for (int j = 0; j < 12; j++)
        w.step_pad_vectors[j] = 0;
    for (int tick = 0; tick < steps; tick++) {
        for (int sub = 0; sub < subs; sub++) {
            if (!screw.detached)
                screw.align(b, c);
            b.v.z -= h * p[GRAVITY];
            c.v.z -= h * p[GRAVITY];
            Pads pads[2];
            for (int side = 0; side < 2; side++) {
                runArm(arms[side], w, side, h, stage, mode);
                detect(pads[side], arms[side], b, c, p[TABLE_Z], margin, stage);
            }
            Rim glass, lid;
            glass.build(b, false, p[TABLE_Z], margin);
            lid.build(c, true, p[TABLE_Z], margin);
            Loose loose;
            loose.count = 0;
            if (screw.detached)
                loose.build(b, c, margin);
            screw.friction = screw.axialImpulse = 0;
            float gImpulse = fmaxf(p[GRAVITY], 0.f) * h;
            bool seeded = glass.seed(b, b.mass + (screw.detached ? 0 : c.mass), h, gImpulse, stage);
            if (screw.detached)
                lid.seed(c, c.mass, h, gImpulse, stage);
            else if (seeded)
                screw.solve(b, c, p, h);
            for (int iter = 0; iter < sweeps; iter++) {
                glass.sweep(b, h, stage, p[TABLE_MU], iter & 1);
                lid.sweep(c, h, stage, p[TABLE_MU], iter & 1);
                // Balance the residual from solving one finger last across substeps.
                for (int side = 0; side < 2; side++)
                    pads[side].sweep(arms[side], b, c, h, stage, p, stage == STAGE_2 && (sub & 1));
                if (screw.detached)
                    loose.sweep(b, c, h, stage, p[THREAD_MU]);
                else
                    screw.solve(b, c, p, h);
            }
            for (int j = 0; j < 8; j++)
                w.forces[j] = 0;
            for (int j = 0; j < 24; j++)
                w.contact_normals[j] = 0;
            for (int side = 0; side < 2; side++) {
                float *mean = tick + 1 == steps ? w.step_pad_vectors + 6 * side : nullptr;
                pads[side].report(w.forces + 4 * side, w.contact_normals + 12 * side, diag, h,
                                  mean, 1 - side, b, dt);
                arms[side].integrate(side, h);
            }
            diag[0] = fmaxf(diag[0], fmaxf(glass.depth(), lid.depth()));
            for (int j = 0; j < loose.count; j++)
                diag[0] = fmaxf(diag[0], -loose.rows[j].gap);
            diag[2] = 0;
            for (int j = 0; j < glass.count; j++)
                diag[2] += glass.rows[j].normal / h;
            diag[3] = screw.friction / h;
            screw.step(b, c, h);
            if (stage == STAGE_2)
                projectDepth(b, c, screw, pads, p[TABLE_Z], diag);
        }
    }
    diag[4] = dot(c.x - b.x, b.z) - seat;
    diag[5] = dot(c.x - b.x, b.z) - hb - hc * fabsf(dot(c.z, b.z)) - rc * sqrtf(sq(cross(c.z, b.z)));
    arms[0].write(w, 0);
    arms[1].write(w, 1);
    b.write(w.bottle_pose, w.bottle_vel);
    c.write(w.cap_pose, w.cap_vel);
    w.thread[0] = screw.angle;
    w.thread[1] = screw.rate;
    w.thread[2] = screw.detached ? 1 : 0;
}
cudaError_t launch(Buffers b, int n, float dt, int stage, int mode, int steps, cudaStream_t stream) {
    advanceKernel<<<(n + 63) / 64, 64, 0, stream>>>(b, n, dt, stage, mode, steps);
    return cudaGetLastError();
}
cudaError_t initialize(Buffers b, int n, cudaStream_t stream) {
    resetKernel<<<(n + 63) / 64, 64, 0, stream>>>(b, n);
    return cudaGetLastError();
}
} // namespace openarm
