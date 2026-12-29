#pragma once
#include "openarm_kernel.cuh"
#define D __device__ __forceinline__
#define UNROLL _Pragma("unroll")
namespace openarm {
struct V {
    float x, y, z;
    D float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
D V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
D V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
D V operator*(V a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}
D float dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
D V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
D float sq(V a) {
    return dot(a, a);
}
D V unit(V a) {
    return a * rsqrtf(fmaxf(sq(a), 1e-30f));
}
D float clamp(float x, float a, float b) {
    return fminf(b, fmaxf(a, x));
}
__device__ constexpr V Z{0, 0, 1}, X{1, 0, 0}, Y{0, 1, 0};
template <typename T> D V load(const T *p) {
    return {float(p[0]), float(p[1]), float(p[2])};
}
D void store(float *p, V a) {
    p[0] = a.x;
    p[1] = a.y;
    p[2] = a.z;
}
struct Q {
    V v;
    float w;
};
D Q operator*(Q a, Q b) {
    return {b.v * a.w + a.v * b.w + cross(a.v, b.v), a.w * b.w - dot(a.v, b.v)};
}
D V rot(Q a, V b) {
    return b + cross(a.v, cross(a.v, b) + b * a.w) * 2.f;
}
D Q norm(Q a) {
    float s = rsqrtf(sq(a.v) + a.w * a.w);
    return {a.v * s, a.w * s};
}
D Q turn(V axis, float angle) {
    float s, c;
    sincosf(.5f * angle, &s, &c);
    return {axis * s, c};
}
D Q advance(Q q, V w, float h) {
    float a = sqrtf(sq(w));
    return norm((a * h < .01f ? Q{w * (.5f * h), 1} : turn(w * (1 / a), a * h)) * q);
}
D void pose(float *p, V x, Q q) {
    store(p, x);
    store(p + 3, q.v);
    p[6] = q.w;
}
struct S {
    V v, w;
};
D S operator+(S a, S b) {
    return {a.v + b.v, a.w + b.w};
}
D S operator-(S a, S b) {
    return {a.v - b.v, a.w - b.w};
}
D S operator*(S a, float b) {
    return {a.v * b, a.w * b};
}
D float dot(S a, S b) {
    return dot(a.v, b.v) + dot(a.w, b.w);
}
D S crm(S a, S b) {
    return {cross(a.w, b.v) + cross(a.v, b.w), cross(a.w, b.w)};
}
D S crf(S a, S b) {
    return {cross(a.w, b.v), cross(a.w, b.w) + cross(a.v, b.v)};
}
D V at(S s, V x) {
    return s.v + cross(s.w, x);
}
struct Mat {
    V a, b, c; // rows
    D V mul(V x) const { return {dot(a, x), dot(b, x), dot(c, x)}; }
    D V tmul(V x) const { return a * x.x + b * x.y + c * x.z; }
};
D Mat operator+(Mat a, Mat b) {
    return {a.a + b.a, a.b + b.b, a.c + b.c};
}
D Mat outer(V a, V b) {
    return {b * a.x, b * a.y, b * a.z};
}
D Mat diag(float m) {
    return {X * m, Y * m, Z * m};
}
D Mat skew(V x) {
    return {{0, -x.z, x.y}, {x.z, 0, -x.x}, {-x.y, x.x, 0}};
}
struct Inertia {
    Mat m, b, i;
    D S mul(S x) const { return {m.mul(x.v) + b.tmul(x.w), b.mul(x.v) + i.mul(x.w)}; }
    D void add(Inertia k) {
        m = m + k.m;
        b = b + k.b;
        i = i + k.i;
    }
    D void reduce(S u, float inv) {
        m = m + outer(u.v, u.v * (-inv));
        b = b + outer(u.w, u.v * (-inv));
        i = i + outer(u.w, u.w * (-inv));
    }
};
D Inertia inertia(const model::Joint &j, V c, Q q) {
    const float m = j.mass;
    Mat R{rot(q, X), rot(q, Y), rot(q, Z)};
    Mat I{load(j.inertia), load(j.inertia + 3), load(j.inertia + 6)};
    Mat world{R.tmul(I.mul(R.mul(X))), R.tmul(I.mul(R.mul(Y))), R.tmul(I.mul(R.mul(Z)))};
    return {diag(m), skew(c * m), world + diag(m * sq(c)) + outer(c, c * (-m))};
}
} // namespace openarm
