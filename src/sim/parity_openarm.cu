#include "fixture.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
using namespace fixture;
namespace ref {
// FP64 reference over the original 30-link tree. Rotations use matrices,
// mimic coordinates are eliminated directly, and inertia is assembled densely.
using V = std::array<double, 3>;
using A = std::array<double, 8>;
struct M {
    V r[3];
};
V operator+(V a, V b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
V operator-(V a, V b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
V operator*(V a, double s) {
    return {a[0] * s, a[1] * s, a[2] * s};
}
double dot(V a, V b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
V v(const double *x) {
    return {x[0], x[1], x[2]};
}
V operator*(M m, V x) {
    return {dot(m.r[0], x), dot(m.r[1], x), dot(m.r[2], x)};
}
M T(M m) {
    M out;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            out.r[i][j] = m.r[j][i];
    return out;
}
M operator*(M a, M b) {
    M out;
    for (int i = 0; i < 3; i++)
        out.r[i] = T(b) * a.r[i];
    return out;
}
M turn(V u, double a) {
    double c = cos(a), s = sin(a);
    M out{};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++)
            out.r[i][j] = (i == j ? c : 0) + u[i] * u[j] * (1 - c);
        out.r[i][(i + 1) % 3] -= s * u[(i + 2) % 3];
        out.r[i][(i + 2) % 3] += s * u[(i + 1) % 3];
    }
    return out;
}
struct Frame {
    V p, c;
    M R;
};
using Tree = std::array<Frame, 30>;
Tree fk(A q, int side) {
    Tree out{};
    for (int i = 0; i < 30; i++) {
        auto &l = openarm::model::links[i];
        Frame f = l.parent < 0 ? Frame{{}, {}, turn({1, 0, 0}, 0)} : out[l.parent];
        V p = f.p + f.R * v(l.xyz);
        M R = f.R * turn({0, 0, 1}, l.rpy[2]) * turn({0, 1, 0}, l.rpy[1]) * turn({1, 0, 0}, l.rpy[0]);
        if (l.dof >= 0 && l.dof / 9 == side) {
            int d = l.dof % 9;
            if (d >= 7)
                p = p + R * v(l.axis) * q[7];
            else
                R = R * turn(v(l.axis), q[d]);
        }
        out[i] = {p, p + R * v(l.com), R};
    }
    return out;
}
struct Energy {
    double mass[8][8]{}, potential{};
};
Energy energy(A q, int side) {
    Energy e;
    Tree x = fk(q, side);
    V J[30][8], W[30][8];
    constexpr double h = 1e-5;
    for (int j = 0; j < 8; j++) {
        A plus = q, minus = q;
        plus[j] += h;
        minus[j] -= h;
        Tree a = fk(plus, side), b = fk(minus, side);
        for (int i = 0; i < 30; i++) {
            J[i][j] = (a[i].c - b[i].c) * (.5 / h);
            M d = T(b[i].R) * a[i].R;
            W[i][j] =
                V{d.r[2][1] - d.r[1][2], d.r[0][2] - d.r[2][0], d.r[1][0] - d.r[0][1]} * (.25 / h);
        }
    }
    for (int i = 0; i < 30; i++) {
        auto &l = openarm::model::links[i];
        auto t = l.inertia;
        M I{{v(t), v(t + 3), v(t + 6)}};
        e.potential += 9.81 * l.mass * x[i].c[2];
        for (int j = 0; j < 8; j++)
            for (int k = 0; k < 8; k++)
                e.mass[j][k] += l.mass * dot(J[i][j], J[i][k]) + dot(W[i][j], I * W[i][k]);
    }
    return e;
}
A accel(A q, A vel, A effort, int side) {
    Energy base = energy(q, side);
    double d[8][8][8], eps = 1e-4;
    for (int k = 0; k < 8; k++) {
        A a = q, b = q;
        a[k] += eps;
        b[k] -= eps;
        Energy p = energy(a, side), m = energy(b, side);
        effort[k] -= (p.potential - m.potential) / (.0002);
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                d[k][i][j] = (p.mass[i][j] - m.mass[i][j]) / (2 * eps);
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            for (int k = 0; k < 8; k++)
                effort[i] -= .5 * (d[k][i][j] + d[j][i][k] - d[i][j][k]) * vel[j] * vel[k];
    auto &m = base.mass;
    for (int i = 0; i < 8; i++) {
        for (int j = i + 1; j < 8; j++) {
            double s = m[j][i] / m[i][i];
            effort[j] -= s * effort[i];
            for (int k = i; k < 8; k++)
                m[j][k] -= s * m[i][k];
        }
    }
    for (int i = 7; i >= 0; i--) {
        for (int j = i + 1; j < 8; j++)
            effort[i] -= m[i][j] * effort[j];
        effort[i] /= m[i][i];
    }
    return effort;
}
} // namespace ref

void dynamics() {
    constexpr int n = 24;
    Batch b(n);
    auto q = b.get("q"), v = b.get("qd"), tau = b.get("effort");
    std::mt19937 rng(3427);
    std::uniform_real_distribution<float> random(-1, 1);
    for (int w = 0; w < n; w++)
        for (int j = 0; j < 18; j++) {
            const auto &link = openarm::model::arms[j];
            int i = w * 18 + j;
            q[i] = .5 * (link.upper + link.lower) + .38 * random(rng) * (link.upper - link.lower);
            v[i] = random(rng) * (j % 9 < 7 ? .65f : .06f);
            if (j % 9 == 8) {
                q[i] = q[i - 1];
                v[i] = v[i - 1];
            } else
                tau[w * 16 + j - j / 9] = .3f * random(rng);
        }
    std::vector<float> zero(n * 16);
    b.set("q", q);
    b.set("qd", v);
    b.set("kp", zero);
    b.set("kd", zero);
    b.set("effort", tau);
    b.step(0, 0, 1);
    auto out = b.get("qdd"), after = b.get("q"), fk = b.get("fk");
    double err = 0, rel = 0, pos = 0, rot = 0;
    for (int w = 0; w < n; w++)
        for (int side = 0; side < 2; side++) {
            ref::A x, u, f, q1;
            int offset = w * 18 + side * 9;
            for (int j = 0; j < 8; j++) {
                x[j] = q[offset + j];
                u[j] = v[offset + j];
                f[j] = tau[w * 16 + 8 * side + j];
                q1[j] = after[offset + j];
            }
            auto a = ref::accel(x, u, f, side);
            for (int j = 0; j < 9; j++) {
                double y = a[std::min(j, 7)], diff = std::abs(out[offset + j] - y);
                err = std::max(err, diff);
                rel = std::max(rel, diff / (1 + std::abs(y)));
            }
            auto tree = ref::fk(q1, side);
            for (int i = 0; i < 30; i++) {
                int j = openarm::model::links[i].dof;
                if (j < 0 || j / 9 != side)
                    continue;
                float *r = fk.data() + 7 * (w * 18 + j);
                for (int k = 0; k < 3; k++)
                    pos = std::max(pos, std::abs(tree[i].p[k] - r[k]));
                double co = 1 - 2 * (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]);
                for (int k = 0; k < 3; k++)
                    for (int l = 0; l < 3; l++) {
                        double m = (k == l ? co : 0) + 2 * r[3 + k] * r[3 + l];
                        if (k != l)
                            m += (l == (k + 1) % 3 ? -2 : 2) * r[6] * r[6 - k - l];
                        rot = std::max(rot, std::abs(m - tree[i].R.r[k][l]));
                    }
            }
        }
    printf("48 arms: max FK xyz %.9g m, R %.9g; ABA abs %.9g, scaled %.9g\n", pos, rot, err, rel);
    if (pos > 2e-6 || rot > 4e-6 || rel > 5e-4 || err > .01)
        throw std::runtime_error("dynamics parity");
}
std::vector<float> rollout(int stage, int mode) {
    Batch b(65);
    b.grasp();
    auto t = b.get("thread"), v = b.get("cap_vel"), c = b.get("cap_pose");
    for (int i = 1; i < 65; i += 2) {
        t[3 * i + 2] = 1;
        c[7 * i] += .1f;
        c[7 * i + 2] -= .08f;
        v[6 * i + 2] = -.2f;
    }
    b.set("thread", t);
    b.set("cap_pose", c);
    b.set("cap_vel", v);
    b.step(stage, mode, 5);
    std::vector<float> all;
#define ADD(name, width)                                                                               \
    {                                                                                                  \
        auto a = b.get(#name);                                                                         \
        all.insert(all.end(), a.begin(), a.end());                                                     \
    }
    OPENARM_FIELDS(ADD)
#undef ADD
    auto q = b.get("q"), u = b.get("qd");
    for (int i = 7; i < 65 * 18; i += 9)
        if (q[i] != q[i + 1] || u[i] != u[i + 1])
            throw std::runtime_error("mimic");
    return all;
}
void capture() {
    Batch b(17);
    auto stream = static_cast<cudaStream_t>(openarm_stream(b.s));
    cudaGraph_t g;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    b.step(2, 1, 2);
    check(cudaStreamEndCapture(stream, &g));
    check(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaGraphLaunch(exec, stream));
    auto a = b.get("q");
    check(openarm_reset(b.s));
    b.step(2, 1, 2);
    b.step(2, 1, 2);
    if (a != b.get("q"))
        throw std::runtime_error("graph mismatch");
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(g));
}
int main() {
    dynamics();
    capture();
    for (int stage = 0; stage < 3; stage++)
        for (int mode = 0; mode < 2; mode++) {
            auto a = rollout(stage, mode), b = rollout(stage, mode);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
                throw std::runtime_error("nondeterministic");
            printf("stage %d mode %d: %zu FP32 values bitwise identical\n", stage, mode, a.size());
        }
    puts("PASS");
}
