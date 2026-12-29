#pragma once
#include "spatial.cuh"
namespace openarm {
constexpr float pi = 3.14159265358979323846f;
constexpr float lead = model::pitch_m * model::starts / (2 * pi), release = 2 * pi * model::neck_turns;
constexpr float rb = model::outer_radius_m, rc = model::cap_radius_m;
constexpr float hb = model::glass_height_m * .5, hc = model::cap_height_m * .5;
constexpr float seat = model::closed_height_m - hc - hb;
// Match Stock's unverified_placeholder 2 mm step below the seated skirt.
constexpr float shoulder = seat - hc - .002f, neck = model::neck_major_diameter_m * .5;
struct Body {
    V x, v, w, z;
    Q q;
    float mass, im, perp, axial;
    D void read(const float *pose, const float *vel, float m, float r, float half) {
        x = load(pose);
        q = norm({load(pose + 3), pose[6]});
        z = rot(q, Z);
        v = load(vel);
        w = load(vel + 3);
        mass = m;
        im = 1 / m;
        // Uniform cylinder inertia and mass split: unverified_placeholder.
        perp = m * (3 * r * r + 4 * half * half) / 12;
        axial = .5f * m * r * r;
    }
    D void write(float *p, float *u) const {
        pose(p, x, q);
        store(u, v);
        store(u + 3, w);
    }
    D V inertia(V a) const { return a * perp + z * ((axial - perp) * dot(z, a)); }
    D V inverse(V a) const { return a * (1 / perp) + z * ((1 / axial - 1 / perp) * dot(z, a)); }
    D V velocity(V r) const { return v + cross(w, r); }
    D float response(V r, V n) const {
        V a = cross(r, n);
        return im + dot(a, inverse(a));
    }
    D void push(V r, V impulse, V torque) {
        v = v + impulse * im;
        w = w + inverse(cross(r, impulse) + torque);
    }
    D void freeStep(float h) {
        V L = inertia(w);
        x = x + v * h;
        q = advance(q, w, h);
        z = rot(q, Z);
        w = inverse(L);
    }
};
// Eliminate the five ideal screw rows analytically. The six assembly momenta
// plus relative screw speed uniquely determine both bodies' velocities.
struct Screw {
    float angle, rate, friction, axialImpulse;
    bool detached;
    D void align(Body &b, Body &c) const {
        c.x = b.x + b.z * (seat + lead * angle);
        c.q = norm(b.q * turn(Z, angle));
        c.z = b.z;
    }
    D void setVelocity(Body &b, Body &c, V mean, V L, float speed) const {
        float d = seat + lead * angle;
        float frac = c.mass / (b.mass + c.mass);
        V z = b.z;
        float l = dot(z, L);
        V omega = (L - z * l) * (1 / (b.perp + c.perp + b.mass * frac * d * d));
        b.w = omega + z * ((l - c.axial * speed) / (b.axial + c.axial));
        c.w = b.w + z * speed;
        V dv = cross(omega, z) * d + z * (lead * speed);
        b.v = mean - dv * frac;
        c.v = b.v + dv;
    }
    D V momentum(const Body &b, const Body &c) const {
        return b.inertia(b.w) + c.inertia(c.w) +
               cross(c.x - b.x, c.v - b.v) * (b.mass * c.mass / (b.mass + c.mass));
    }
    D void solve(Body &b, Body &c, const float *p, float h) {
        float mu = b.mass * c.mass / (b.mass + c.mass);
        float iz = b.axial * c.axial / (b.axial + c.axial);
        float eff = iz + mu * lead * lead;
        float slip = dot(b.z, c.w - b.w), axial = dot(b.z, c.v - b.v);
        float drive = iz * slip + mu * lead * axial - friction;
        // Retain the accumulated axial constraint reaction, including previous
        // sweeps. Otherwise an already projected row loses its friction budget.
        axialImpulse += mu * (lead * slip - axial) * iz / eff;
        float load = fabsf(axialImpulse);
        float limit =
            h * (angle < p[SEAL_ANGLE] ? p[BREAKAWAY] : p[RUNNING]) + p[THREAD_MU] * neck * load;
        float dry = clamp(drive, -limit, limit);
        rate = fmaxf(-angle / h, (drive - dry) / (eff + h * p[DAMPING]));
        friction = eff * rate - drive; // accumulated impulse, not another full budget per sweep
        setVelocity(b, c, (b.v * b.mass + c.v * c.mass) * (1 / (b.mass + c.mass)), momentum(b, c),
                    rate);
    }
    D void step(Body &b, Body &c, float h) {
        if (detached) {
            b.freeStep(h);
            c.freeStep(h);
            return;
        }
        V L = momentum(b, c);
        float frac = c.mass / (b.mass + c.mass);
        V mean = b.v + (c.v - b.v) * frac;
        V center = b.x + (c.x - b.x) * frac + mean * h;
        float t = h;
        if (angle >= release || (rate > 0 && angle + h * rate >= release)) {
            t = angle >= release ? 0 : clamp((release - angle) / rate, 0, h);
            angle = release;
            detached = true;
        } else
            angle = fmaxf(0, angle + rate * h);
        b.q = advance(b.q, b.w, t);
        b.z = rot(b.q, Z);
        b.x = center - mean * (h - t) - b.z * ((seat + lead * angle) * frac);
        align(b, c);
        setVelocity(b, c, mean, L, rate);
        if (detached) {
            b.freeStep(h - t);
            c.freeStep(h - t);
        }
    }
};
struct Contact {
    V r, n, t, u;
    float gap, normal, tx, ty, tw;
    D void init(V point, V axis, float distance) {
        r = point;
        n = axis;
        t = unit(cross(fabsf(n.z) < .8f ? Z : X, n));
        u = cross(n, t);
        gap = distance;
        normal = tx = ty = tw = 0;
    }
    // Incremental impulses, compliance on the normal and projection onto a
    // circular Coulomb disk. Positive gaps permit just enough closing speed.
    D V solve(V vel, float spin, float kn, float kt, float ku, float kw, float mu, float h, int stage,
              float &torque, bool pad = false) {
        float softness = stage == 2 ? .003f : .025f;
        // Bound separation from deep pad overlap to avoid ejecting light
        // fingers under compression. Numerical values: unverified_placeholder.
        float maxPush = pad ? .12f : .6f;
        float bias = gap >= 0 ? gap / h : fmaxf(-maxPush, gap * (stage == 0 ? .12f : .22f) / h);
        float next =
            fmaxf(0.f, normal - (dot(n, vel) + bias + softness * kn * normal) / (kn * (1 + softness)));
        // Finite pad shear compliance (unverified_placeholder). Regularize
        // the accumulated tangent impulse, retaining the same Coulomb disk.
        float shear = pad ? .020f : 0.f;
        float a = (tx - dot(t, vel) / kt) / (1.f + shear);
        float b = (ty - dot(u, vel) / ku) / (1.f + shear);
        float scale = fminf(1.f, mu * next * rsqrtf(fmaxf(1e-30f, a * a + b * b)));
        a *= scale;
        b *= scale;
        float bound = stage ? mu * next * .003f : 0;
        float twist = clamp(tw - spin / kw, -bound, bound);
        V impulse = n * (next - normal) + t * (a - tx) + u * (b - ty);
        torque = twist - tw;
        normal = next;
        tx = a;
        ty = b;
        tw = twist;
        return impulse;
    }
};
constexpr float tx0 = model::table_center_m[0];
constexpr float ty0 = model::table_center_m[1];
constexpr float tz0 = model::table_center_m[2];
constexpr float tableW = model::table_size_m[0];
constexpr float tableD = model::table_size_m[1];
D bool onTable(V x) {
    float dx = x.x - tx0, dy = x.y - ty0;
    float co = cosf(model::table_yaw), si = sinf(model::table_yaw);
    return fabsf(dx * co + dy * si) <= .5f * tableW && fabsf(dy * co - dx * si) <= .5f * tableD;
}
struct Rim {
    Contact rows[12];
    int count;
    D void build(const Body &body, bool cap, float table, float margin) {
        count = 0;
        if (body.x.z - table > (cap ? hc + rc : hb + rb) + margin)
            return;
        V x = rot(body.q, X), y = rot(body.q, Y);
        // Include the support extremum when tilted, regardless of yaw.
        if (fabsf(body.z.z) < .9999f) {
            x = unit(body.z * body.z.z - Z);
            y = cross(body.z, x);
        }
        // Both ends support a tipped or inverted vessel. The shoulder is wider
        // than the neck and supplies a third ring on the glass.
        for (int i = 0; i < (cap ? 8 : 12); i++) {
            float radius = cap ? rc : (i >= 8 ? neck : rb);
            float height = cap ? (i < 4 ? -hc : hc) : (i < 4 ? -hb : (i < 8 ? shoulder : hb));
            V r = body.z * height + ((i & 1) ? y : x) * ((i & 2) ? -radius : radius);
            float gap = body.x.z + r.z - table;
            if (gap <= margin && onTable(body.x + r))
                rows[count++].init(r, Z, gap);
        }
    }
    // Symmetric starting guess for a level four-point manifold. PGS can
    // remove all of this impulse (e.g. when lifting, sliding or tipping).
    D bool seed(Body &b, float mass, float h, float gravityDelta, int stage) {
        if (count != 4 || b.z.z < .999999f)
            return false;
        float supportImpulse = mass * gravityDelta;
        if (stage == STAGE_2 && b.v.z < -.03f) {
            // A level impact needs a symmetric stopping impulse, not just
            // support against gravity. Leave the speculative closing speed.
            float gap = rows[0].gap;
            UNROLL for (int j = 1; j < 4; j++) if (fabsf(rows[j].gap - gap) > 1e-5f)
                return false;
            supportImpulse = mass * fmaxf(0.f, -b.v.z - fmaxf(0.f, gap) / h);
        } else {
            if (fabsf(b.v.z) > .03f)
                return false;
            UNROLL for (int j = 0; j < 4; j++) if (fabsf(rows[j].gap) > 1e-5f) return false;
        }
        UNROLL for (int j = 0; j < 4; j++) {
            rows[j].normal = .25f * supportImpulse;
            b.push(rows[j].r, Z * rows[j].normal, {});
        }
        return true;
    }
    D void sweep(Body &b, float h, int stage, float mu, bool reverse) {
        for (int i = 0; i < count; i++) {
            Contact &a = rows[reverse ? count - 1 - i : i];
            float twist;
            V f = a.solve(b.velocity(a.r), dot(b.w, Z), b.response(a.r, Z), b.response(a.r, a.t),
                          b.response(a.r, a.u), dot(Z, b.inverse(Z)), mu, h, stage, twist);
            b.push(a.r, f, Z * twist);
        }
    }
    D float depth() const {
        float d = 0;
        for (int i = 0; i < count; i++)
            d = fmaxf(d, -rows[i].gap);
        return d;
    }
};
// Signed distance and outward normal of a capped cylinder, including corners.
D float cylinder(V x, V z, float radius, float half, V &n) {
    float a = dot(x, z);
    V radial = x - z * a;
    float r = sqrtf(sq(radial));
    V side = r > 1e-7f ? radial * (1 / r) : unit(cross(z, fabsf(z.z) > .8f ? X : Z));
    V end = z * copysignf(1.f, a);
    float dr = r - radius, dh = fabsf(a) - half;
    if (dr > 0 && dh > 0) {
        n = unit(side * dr + end * dh);
        return sqrtf(dr * dr + dh * dh);
    }
    n = dr > dh ? side : end;
    return fmaxf(dr, dh);
}
} // namespace openarm
