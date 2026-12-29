#pragma once
#include "openarm_kernel.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <stdexcept>

namespace fixture {
inline void check(int e) {
    if (e)
        throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(e)));
}
struct Batch {
    int n;
    void *s;
    Batch(int size) : n(size), s(openarm_create(size, .001f)) {
        if (!s)
            throw std::runtime_error("openarm_create failed");
    }
    ~Batch() { openarm_destroy(s); }
    std::vector<float> get(const char *name) {
        std::vector<float> out(n * openarm_width(name));
        check(openarm_copy(s, name, out.data(), 0));
        for (float x : out)
            if (!std::isfinite(x))
                throw std::runtime_error(name);
        return out;
    }
    void set(const char *name, std::vector<float> &a) {
        if (a.size() != size_t(n) * openarm_width(name))
            throw std::runtime_error("batch shape");
        check(openarm_copy(s, name, a.data(), 1));
    }
    void step(int stage, int mode, int ticks) { check(openarm_step(s, stage, mode, ticks)); }
    void grasp() {
        // URDF IK at scene bottle xy. L pad midpoint on cap, R on glass.
        const float start[] = {-.16908555f, .14898148f, .9412634f,  .9052523f,  -.55323075f,
                               .78539795f,  -.655421f,  .02495f,    .02495f,    .17786443f,
                               .00190609f,  -.91266f,   .72698244f, .76154577f, -.54659147f,
                               .89112084f,  .02595f,    .02595f};
        auto q = get("q"), target = get("target"), params = get("params");
        for (int w = 0; w < n; w++) {
            for (int i = 0; i < 18; i++)
                q[18 * w + i] = start[i];
            for (int j = 0; j < 16; j++)
                target[16 * w + j] = start[j + j / 8] - (j % 8 == 7 ? .01f : 0.f);
            params[10 * w] *= .8f + .4f * (w % 127) / 126.f;
            target[16 * w] += .0005f * std::sin(.13f * w);
        }
        set("q", q);
        set("target", target);
        set("params", params);
    }
};
} // namespace fixture
