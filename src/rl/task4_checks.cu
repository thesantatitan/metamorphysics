#include "learner.cuh"
#include "openarm_surrogate.cuh"
#include <cuda_fp16.h>
#include <iostream>
using namespace openarm;
namespace {
void widening_test() {
    constexpr int n = 128;
    Environment env(n, 26);
    auto b = env.b;
    initialize(b, adapter(), 123, -1, nullptr);
    // Exercise actual mmp_ppo inference on the same mixed reset observations.
    auto forward = [](Net &net) {
        net.set_mode(true, false);
        net.act(0, nullptr);
        Vec output(n * (ACTIONS + 1));
        require(mmp_ppo_read_buf(net.handle(), 2, output.data()) == n * ACTIONS &&
                    mmp_ppo_read_buf(net.handle(), 4, output.data() + n * ACTIONS) == n,
                "read means and values");
        return output;
    };
    for (int width : {64, 96}) {
        auto a = config(n, 1, width, "fp32"), c = config(n, 1, width + 32, "fp32");
        Net small(a, 1, b.d_obs, b.d_rewards, b.d_dones, b.d_timeouts, b.d_actions);
        Net large(c, 2, b.d_obs, b.d_rewards, b.d_dones, b.d_timeouts, b.d_actions);
        Layout src(small, a), dst(large, c);
        small.set_params(src.initial(small.num_params(), 17));
        auto before = forward(small);
        State state(small);
        state.widen(src, dst, large.num_params(), 29);
        state.restore(large);
        auto after = forward(large);
        for (int i = 0; i < n * (ACTIONS + 1); ++i)
            require(std::abs(before[i] - after[i]) <= 1e-6f,
                    i < n * ACTIONS ? "actor changed on growth" : "critic changed on growth");
    }
}
template <class T> T *memory(int n) {
    T *p;
    check(cudaMallocManaged(&p, sizeof(T) * n));
    std::fill_n(p, n, T{});
    return p;
}
void hybrid_test(bool half) {
    constexpr int n = 131;
    auto h = memory<Shadow>(n);
    auto geo = memory<float>(n * 8), scale = memory<float>(32), state = memory<float>(n * 32),
         u = memory<float>(n * 16);
    auto w = memory<float>(WEIGHTS);
    auto mask = memory<int>(n);
    if (half) {
        auto hw = reinterpret_cast<__half *>(w);
        hw[32] = hw[48 * 64 + 64] = __float2half(1);
    } else
        w[32] = w[48 * 64 + 64] = 1;
    for (int i = 0; i < n; i++) {
        geo[8 * i] = 2;
        geo[8 * i + 3] = 1;
        u[16 * i] = .125f;
    }
    std::fill_n(scale, 32, 1.f);
    Hybrid b{n, 3, half, w, state, u, scale, geo, h, mask};
    for (int t = 0; t < 4; t++) {
        predict(b, nullptr);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < n; i++) {
            require(mask[i] == (t < 3 || i == 1 || i == 2), "unexpected solver mask");
            if (mask[i])
                state[32 * i] += .125f;
        }
        state[32 + 8] += 2.f; // one failing group, even if global RMS passes
        if (t == 2)
            geo[2 * 8 + 7] = 1; // solver exhausted budget
        reconcile(b, nullptr);
        check(cudaDeviceSynchronize());
        geo[2 * 8 + 7] = 0;
    }
    require(state[0] == .5f && h[0].neural, "bad surrogate");
    geo[0] = 1;
    geo[8 * 3 + 6] = 1;
    geo[8 * 4] = NAN;
    predict(b, nullptr);
    check(cudaDeviceSynchronize());
    require(mask[0] && mask[3] && mask[4] && !mask[5] && state[0] == .5f, "immediate exit");
    reconcile(b, nullptr);
    check(cudaDeviceSynchronize());
    check(cudaFree(h));
    check(cudaFree(geo));
    check(cudaFree(scale));
    check(cudaFree(state));
    check(cudaFree(u));
    check(cudaFree(w));
    check(cudaFree(mask));
}
__global__ void adversary(OpenArmEnvBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n)
        return;
    auto &p = b.physics[i];
    p = {RELEASE, .012f, .010f, 29.999f, .002f, false, true, true, true, false};
    if (i == 0)
        p.force_stop_triggered = true;
    if (i == 1)
        p.max_penetration_m = .00201f;
    if (i == 2)
        p.left_loaded_grasp = false;
    if (i == 3)
        p.bottle_tilt_deg = 30;
    if (i == 4)
        p.unwrapped_angle_rad = NAN;
}
void task_test() {
    Environment env(131, 26);
    auto b = env.b;
    initialize(b, adapter(), 2, -1, nullptr);
    for (int k = 0; k < 53; k++)
        step_env_kernel(b, adapter(), nullptr);
    Metrics metrics[4];
    check(cudaMemcpy(metrics, b.d_eval_metrics, sizeof metrics, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; i++)
        require(metrics[i].timeouts == 2 * (i == 3 ? 32 : 33), "reset separation");
    auto test = adapter();
    test.advance = [](OpenArmEnvBuffers b, void *, cudaStream_t s) { adversary<<<2, 128, 0, s>>>(b); };
    initialize(b, test, 19, 1, nullptr);
    for (int k = 0; k < 25; k++)
        step_env_kernel(b, test, nullptr);
    check(cudaMemcpy(metrics, b.d_eval_metrics, sizeof metrics, cudaMemcpyDeviceToHost));
    require(metrics[1].successes == 126 && metrics[1].failures == 100 && metrics[0].episodes == 0,
            "hold/guards");
    require(metrics[1].force_stops == 25 && metrics[1].penetrations == 25, "guard attribution");
    Physics p{0, 0, 0, 0, 0, true, false, true, true, false};
    Episode e{};
    e.previous_loaded = true;
    for (float x : {1.f, 0.f, 1.f, 2.f}) {
        p.unwrapped_angle_rad = x;
        float expected = x > e.peak ? 1 : 0;
        require(score(e, p, 20000).progress == expected, "duplicate progress");
    }
    p.bottle_tilt_deg = 30;
    p.unwrapped_angle_rad = 4;
    require(!score(e, p, 20000).progress, "tilted progress");
    p.bottle_tilt_deg = 0;
    require(!score(e, p, 20000).progress, "tilted progress credited after recovery");
    p.left_loaded_grasp = false;
    p.unwrapped_angle_rad = 8;
    require(!score(e, p, 20000).progress, "unloaded reward");
    p.left_loaded_grasp = true;
    require(!score(e, p, 20000).progress, "credit on regrasp");
    p = {RELEASE, .012f, .01f, 0, 0, false, true, true, true, false};
    for (int j = 0; j < 11; ++j) {
        auto suspect = p;
        switch (j) {
        case 0:
            suspect.right_loaded_grasp = false;
            break;
        case 1:
            suspect.left_loaded_grasp = false;
            break;
        case 2:
            suspect.cap_attached = true;
            break;
        case 3:
            suspect.cap_detached = false;
            break;
        case 4:
            suspect.unwrapped_angle_rad = nextafterf(RELEASE, 0.f);
            break;
        case 5:
            suspect.axial_lift_m = nextafterf(.012f, 0.f);
            break;
        case 6:
            suspect.cap_clearance_m = nextafterf(.010f, 0.f);
            break;
        case 7:
            suspect.bottle_tilt_deg = 30;
            break;
        case 8:
            suspect.max_penetration_m = nextafterf(.002f, 1.f);
            break;
        case 9:
            suspect.force_stop_triggered = true;
            break;
        case 10:
            suspect.axial_lift_m = INFINITY;
            break;
        }
        require(!full_success(suspect, .5f), "false positive");
    }
    require(!full_success(p, nextafterf(.50f, 0.f)) && full_success(p, .50f), "hold threshold");
    require(!score(e, p, 20000).progress, "detached reward");
    for (int i = 0; i < 23; i++)
        require(!score(e, p, 20000).full_success, "short hold");
    p.cap_clearance_m = .00999f;
    require(!score(e, p, 20000).full_success && e.hold_us == 0, "broken hold");
    p.cap_clearance_m = .010f;
    for (int i = 0; i < 25; i++)
        require(score(e, p, 20000).full_success == (i == 24), "contiguous hold");
}
} // namespace
int main() try {
    widening_test();
    task_test();
    hybrid_test(false);
    hybrid_test(true);
    check(cudaDeviceSynchronize());
    std::cout << "MDP and FP32/FP16 hybrid checks passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
