#pragma once
#include "arm.cuh"
#include "rigid.cuh"
namespace openarm {
struct Jaw {
    Contact a;
    int finger, object;
    Row9 j[4], resp[4];
    float k[4];
    D void build(Arm &arm, Body &body, int f, int obj, V point, V normal, float gap) {
        finger = f;
        object = obj;
        a.init(point - body.x, normal, gap);
        V r = point - arm.pos[6];
        UNROLL for (int l = 0; l < 4; l++) {
            V dir = l == 1 ? a.t : (l == 2 ? a.u : a.n);
            UNROLL for (int i = 0; i < 9; i++) {
                S s = arm.axis[i];
                j[l].x[i] = (i < 7 || i == f) ? dot(dir, l == 3 ? s.w : at(s, r)) : 0.f;
            }
            resp[l] = arm.response(j[l]);
            arm.project(resp[l]);
            k[l] = dot(j[l], resp[l]);
            if (obj < 2)
                k[l] += l == 3 ? dot(dir, body.inverse(dir)) : body.response(a.r, dir);
            k[l] = fmaxf(k[l], 1e-6f);
        }
    }
    D void sweep(Arm &arm, Body &body, float h, int stage, float mu) {
        V vel = a.n * dot(j[0], arm.v) + a.t * dot(j[1], arm.v) + a.u * dot(j[2], arm.v);
        float spin = dot(j[3], arm.v);
        if (object < 2) {
            vel = vel - body.velocity(a.r);
            spin -= dot(a.n, body.w);
        }
        float twist;
        V impulse = a.solve(vel, spin, k[0], k[1], k[2], k[3], mu, h, stage, twist);
        if (object < 2)
            body.push(a.r, impulse * (-1), a.n * (-twist));
        float dn = dot(a.n, impulse), dt = dot(a.t, impulse), du = dot(a.u, impulse);
        UNROLL for (int i = 0; i < 9; i++) arm.v.x[i] +=
            resp[0].x[i] * dn + resp[1].x[i] * dt + resp[2].x[i] * du + resp[3].x[i] * twist;
    }
};
struct Pads {
    Jaw rows[6];
    int count;
    D void build(Arm &arm, Body &b, Body &c, float table, float margin, int stage) {
        count = 0;
        for (int f = 7; f < 9; f++) {
            // Sphere samples on the distal pad. Local offsets fitted to the
            // policy hull envelope; unverified_placeholder for pad compliance.
            V center = arm.pos[f] + rot(arm.rotq[f], {0, f == 7 ? -.001f : .001f, .065f});
            for (int obj = 0; obj < 3; obj++) {
                Body &body = obj == 1 ? c : b;
                if (obj == 2 && center.z - table > .024f + margin)
                    continue;
                if (obj < 2 && sq(center - body.x) > .01f)
                    continue;
                float gap = margin;
                V point{}, normal{};
                for (int sample = 0; sample < (stage ? 5 : 1); sample++) {
                    V offset = sample == 0
                                   ? V{}
                                   : (sample <= 2 ? X * .60f : Z) * ((sample & 1) ? .011f : -.011f);
                    V p = center + rot(arm.rotq[f], offset);
                    V n;
                    float d;
                    if (obj == 2) {
                        if (!onTable(p))
                            continue;
                        d = p.z - table;
                        n = Z;
                    } else if (obj == 1)
                        d = cylinder(p - c.x, c.z, rc, hc, n);
                    else {
                        d = cylinder(p - b.x - b.z * ((shoulder - hb) * .5f), b.z, rb,
                                     (hb + shoulder) * .5f, n);
                        V axis;
                        float dn = cylinder(p - b.x - b.z * ((hb + shoulder) * .5f), b.z, neck,
                                            (hb - shoulder) * .5f, axis);
                        if (dn < d) {
                            n = axis;
                            d = dn;
                        }
                    }
                    d -= .005f;
                    if (d < gap) {
                        gap = d;
                        point = p - n * .005f;
                        normal = n;
                    }
                }
                if (gap < margin)
                    rows[count++].build(arm, body, f, obj, point, normal, gap);
            }
        }
    }
    D void sweep(Arm &arm, Body &b, Body &c, float h, int stage, float *p) {
        for (int i = 0; i < count; i++) {
            Jaw &row = rows[i];
            row.sweep(arm, row.object == 1 ? c : b, h, stage, p[row.object == 2 ? TABLE_MU : PAD_MU]);
        }
    }
    D void report(float *forces, float *normals, float *diag, float h, float *mean,
                  int target, const Body &glass, float dt) const {
        for (int i = 0; i < count; i++) {
            const auto &r = rows[i];
            float force = r.a.normal / h;
            if (r.object < 2) {
                int k = 2 * (r.finger - 7) + r.object;
                forces[k] = force;
                if (force > 0)
                    store(normals + 3 * k, r.a.n);
                // Stock scores touching points only, excluding neck contacts.
                if (mean && r.object == target && r.a.gap <= .0001f &&
                    (target == 1 || dot(r.a.r, glass.z) <= .028f)) {
                    float *out = mean + 3 * (r.finger - 7);
                    store(out, load(out) + r.a.n * (r.a.normal / dt));
                }
            }
            diag[0] = fmaxf(diag[0], -r.a.gap);
            diag[1] = fmaxf(diag[1], force);
        }
    }
};
// A released cap is hollow. Sample its skirt against the shoulder/neck and the
// underside of the lid against the neck. Avoid a fictitious solid plug at release.
struct Loose {
    Contact rows[9];
    int count;
    D void build(const Body &b, const Body &c, float margin) {
        count = 0;
        if (sq(c.x - b.x) > .01f)
            return;
        V x = rot(c.q, X), y = rot(c.q, Y);
        for (int i = 0; i < 9; i++) {
            float s, co;
            sincosf(i * (pi / 4), &s, &co);
            V r = i == 8 ? c.z * (hc - .002f)
                         : (x * co + y * s) * (.5f * float(model::cap_major_diameter_m)) - c.z * hc;
            V p = c.x + r - b.x, n, axis;
            float gap = cylinder(p - b.z * ((shoulder - hb) * .5f), b.z, rb, (hb + shoulder) * .5f, n);
            float d =
                cylinder(p - b.z * ((hb + shoulder) * .5f), b.z, neck, (hb - shoulder) * .5f, axis);
            if (d < gap) {
                gap = d;
                n = axis;
            }
            if (gap < margin)
                rows[count++].init(r, n, gap);
        }
    }
    D void sweep(Body &b, Body &c, float h, int stage, float mu) {
        for (int i = 0; i < count; i++) {
            Contact &a = rows[i];
            V r = c.x + a.r - b.x;
            float spin = dot(c.w - b.w, a.n), twist;
            V f = a.solve(
                c.velocity(a.r) - b.velocity(r), spin, c.response(a.r, a.n) + b.response(r, a.n),
                c.response(a.r, a.t) + b.response(r, a.t), c.response(a.r, a.u) + b.response(r, a.u),
                dot(a.n, c.inverse(a.n) + b.inverse(a.n)), mu, h, stage, twist);
            c.push(a.r, f, a.n * twist);
            b.push(r, f * (-1), a.n * (-twist));
        }
    }
};
} // namespace openarm
