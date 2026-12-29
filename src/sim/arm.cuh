#pragma once
#include "spatial.cuh"
namespace openarm {
// Immutable on every CUDA device; creating or resetting one batch cannot
// race a live graph reading the joint table on another stream.
__device__ __constant__ model::Joint joints[18] = {
    model::arms[0],  model::arms[1],  model::arms[2],  model::arms[3],  model::arms[4],
    model::arms[5],  model::arms[6],  model::arms[7],  model::arms[8],  model::arms[9],
    model::arms[10], model::arms[11], model::arms[12], model::arms[13], model::arms[14],
    model::arms[15], model::arms[16], model::arms[17]};
struct Row9 {
    float x[9];
};
D float dot(const Row9 &a, const Row9 &b) {
    float r = 0;
    UNROLL for (int i = 0; i < 9; i++) r += a.x[i] * b.x[i];
    return r;
}
// Spatial motion and dual force vectors use the same world-aligned frame at J7.
// The two terminal prisms are siblings. Neither contributes to the other's subtree.
struct Arm {
    V pos[9];
    Q rotq[9];
    S axis[9], U[9];
    float inv[9];
    Row9 q, v, filter, mimic;
    float mimic_inv;
    D void read(Buffers b, int side) {
        UNROLL for (int i = 0; i < 9; i++) {
            int k = 9 * side + (i == 8 ? 7 : i);
            q.x[i] = b.q[k];
            v.x[i] = b.qd[k];
            filter.x[i] = b.filtered_qd[k];
        }
    }
    D void fk(int side) {
        UNROLL for (int i = 0; i < 9; i++) {
            const auto &j = joints[side * 9 + i];
            int parent = i == 8 ? 6 : i - 1;
            Q base = i ? rotq[parent] : Q{{}, 1};
            pos[i] = (i ? pos[parent] : V{}) + rot(base, load(j.xyz));
            Q origin = base * Q{load(j.quat), float(j.quat[3])};
            V a = rot(origin, load(j.axis));
            rotq[i] = i < 7 ? norm(origin * turn(load(j.axis), q.x[i])) : origin;
            if (i >= 7)
                pos[i] = pos[i] + a * q.x[i];
            axis[i] = i < 7 ? S{{}, a} : S{a, {}};
        }
        UNROLL for (int i = 0; i < 7; i++) axis[i].v = cross(pos[i] - pos[6], axis[i].w);
    }
    // Factor back-substitution for M^-1 times generalized impulse; uses the
    // same articulated inertia (including implicit PD) as unconstrained ABA.
    D Row9 response(Row9 f) const {
        S p{};
        UNROLL for (int i = 8; i >= 0; i--) {
            float t = (f.x[i] - (i < 7 ? dot(axis[i], p) : 0.f)) * inv[i];
            f.x[i] = t;
            p = p + U[i] * t;
        }
        S a{};
        UNROLL for (int i = 0; i < 9; i++) {
            f.x[i] -= inv[i] * dot(U[i], a);
            if (i < 7)
                a = a + axis[i] * f.x[i];
        }
        return f;
    }
    D void project(Row9 &r) const {
        float lambda = (r.x[8] - r.x[7]) * mimic_inv;
        UNROLL for (int i = 0; i < 9; i++) r.x[i] -= mimic.x[i] * lambda;
        r.x[8] = r.x[7];
    }
    D void aba(Buffers b, int side, float h, int stage, int mode) {
        fk(side);
        S vel[9], bias[9];
        UNROLL for (int i = 0; i < 9; i++) {
            S pv = i ? vel[i == 8 ? 6 : i - 1] : S{};
            S vj = axis[i] * v.x[i];
            vel[i] = pv + vj;
            bias[i] = crm(pv, vj);
        }
        Inertia sum{};
        S force{}, grav{};
        Row9 accel{};
        float gravity = b.params[GRAVITY];
        float alpha = (stage == STAGE_2 && mode == MIT) ? -expm1f(-h / .00488f) : 1.f; // anvil2_sysid
        UNROLL for (int i = 8; i >= 0; i--) {
            const auto &j = joints[9 * side + i];
            V c = pos[i] - pos[6] + rot(rotq[i], load(j.com));
            Inertia ia = inertia(j, c, rotq[i]);
            S p = crf(vel[i], ia.mul(vel[i]));
            V weight = Z * (float(j.mass) * gravity);
            grav = grav + S{weight, cross(c, weight)};
            if (i < 7) {
                ia.add(sum);
                p = p + force;
            }
            float tau = 0, armature = 0;
            filter.x[i] += alpha * (v.x[i] - filter.x[i]);
            if (i < 8) {
                int k = 8 * side + i;
                float kp = fmaxf(b.kp[k], 0.f), kd = fmaxf(b.kd[k], 0.f);
                float e = b.target[k] - q.x[i];
                if (mode == MIT) {
                    kp = fminf(kp, 500.f);
                    kd = fminf(kd, 5.f);
                    if (b.wire_jaw_m_per_rad != 0) {
                        // Recorded feedforward includes gravity. Match Task 3's wire-to-joint
                        // torque assumption and evaluate both jaw feedback terms in motor radians.
                        float scale = i == 7 ? b.wire_jaw_m_per_rad : 1.f;
                        float motor = kp * (b.target[k] - q.x[i] / scale) +
                                      kd * (b.target_qd[k] - filter.x[i] / scale) + b.effort[k];
                        tau = motor / (i == 7 ? scale : float(j.gravity));
                    } else {
                        tau = kp * e + kd * (b.target_qd[k] - filter.x[i]) + b.effort[k] +
                              float(j.gravity) * dot(axis[i], grav);
                    }
                } else {
                    tau = kp * (e - h * v.x[i]) + kd * (b.target_qd[k] - v.x[i]) + b.effort[k];
                    armature = h * (kd + h * kp);
                }
                tau = clamp(tau, -j.effort, j.effort);
                b.tau[k] = tau;
            }
            U[i] = ia.mul(axis[i]);
            inv[i] = 1.f / (dot(axis[i], U[i]) + armature);
            accel.x[i] = (tau - dot(axis[i], p)) * inv[i];
            ia.reduce(U[i], inv[i]);
            p = p + ia.mul(bias[i]) + U[i] * accel.x[i];
            if (i == 7) {
                sum.add(ia);
                force = force + p;
            } else {
                sum = ia;
                force = p;
            }
        }
        S a{Z * gravity, {}};
        UNROLL for (int i = 0; i < 9; i++) {
            S t = a + bias[i];
            accel.x[i] -= inv[i] * dot(U[i], t);
            if (i < 7)
                a = t + axis[i] * accel.x[i];
        }
        // One bilateral row per independent block. Scalar Cholesky of J M^-1 J^T.
        Row9 J{};
        J.x[7] = -1;
        J.x[8] = 1;
        mimic = response(J);
        float Linv = rsqrtf(mimic.x[8] - mimic.x[7]);
        mimic_inv = Linv * Linv;
        project(accel);
        UNROLL for (int i = 0; i < 9; i++) {
            b.qdd[9 * side + i] = accel.x[i];
            v.x[i] += h * accel.x[i];
        }
    }
    D void integrate(int side, float h) {
        UNROLL for (int i = 0; i < 8; i++) {
            const auto &j = joints[side * 9 + i];
            float u = clamp(v.x[i], -j.velocity, j.velocity);
            float x = q.x[i] + h * u;
            v.x[i] = (x < j.lower || x > j.upper) ? 0.f : u;
            q.x[i] = clamp(x, j.lower, j.upper);
        }
        q.x[8] = q.x[7];
        v.x[8] = v.x[7];
        filter.x[8] = filter.x[7];
    }
    D void write(Buffers b, int side) {
        fk(side);
        UNROLL for (int i = 0; i < 9; i++) {
            int k = 9 * side + i;
            b.q[k] = q.x[i];
            b.qd[k] = v.x[i];
            b.filtered_qd[k] = filter.x[i];
            pose(b.fk + 7 * k, pos[i], rotq[i]);
        }
    }
};
} // namespace openarm
