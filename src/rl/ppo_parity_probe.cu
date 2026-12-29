#include "learner.cuh"
#include <iostream>
using namespace openarm;

// Binary float32 trace, with a 13-int header. Compare with train_ppo.parity.
int main(int argc, char **argv) try {
    require(argc == 2 || argc == 3, "ppo_parity_probe TRACE [--resume]");
    constexpr int N = 128, T = 4, M = N * T;
    Environment env(N, 10);
    auto b = env.b;
    auto cfg = config(N, T, 64, "fp32");
    cfg.epochs = cfg.minibatches = 1;
    cfg.obs_norm_mode = MMP_PPO_NORM_OFF;
    cfg.obs_clip = 0;
    Net net(cfg, 17, b.d_obs, b.d_rewards, b.d_dones, b.d_timeouts, b.d_actions);
    auto cur = mmp_ppo_curriculum_default();
    cur.ordered_minibatches = MMP_PPO_ORDERED;
    net.set_curriculum(cur);
    Layout layout(net, cfg);
    auto old = layout.initial(net.num_params(), 21);
    net.set_params(old);
    Vec x((T + 1) * N * OBS), r(M), dn(M), to(M);
    std::mt19937 g(11);
    std::normal_distribution<float> dist;
    for (auto &v : x)
        v = dist(g);
    for (int i = 0; i < M; i++) {
        r[i] = dist(g);
        dn[i] = i % 9 == 0;
        to[i] = i % 27 == 0;
    }
    net.begin_iter(nullptr);
    for (int t = 0; t <= T; t++) {
        check(cudaMemcpy(b.d_obs, x.data() + t * N * OBS, N * OBS * sizeof(float), cudaMemcpyHostToDevice));
        if (t == T)
            break;
        net.act(t, nullptr);
        std::vector<unsigned char> d(dn.begin() + t * N, dn.begin() + (t + 1) * N),
            u(to.begin() + t * N, to.begin() + (t + 1) * N);
        check(cudaMemcpy(b.d_rewards, r.data() + t * N, N * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.d_dones, d.data(), N, cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.d_timeouts, u.data(), N, cudaMemcpyHostToDevice));
        net.process(t, nullptr);
    }
    net.returns(nullptr);
    check(cudaDeviceSynchronize());
    // Simulate an off-policy minibatch so the clipped branches are active.
    auto before = old;
    before[layout.b(2)] += .33f;
    before[layout.b(5)] += .27f;
    net.set_params(before);
    if (argc == 3) {
        require(std::string(argv[2]) == "--resume", "expected --resume");
        State state(net);
        state.step_lr[0] = 5;
        std::fill(state.m.begin(), state.m.end(), 0.f);
        std::fill(state.v.begin(), state.v.end(), 5e-9f);
        state.restore(net);
    }
    net.update(nullptr);
    check(cudaDeviceSynchronize());
    float stats[16], ep[4];
    net.read(stats, ep);
    std::ofstream out(argv[1], std::ios::binary);
    int count = net.num_params();
    out.write((char *)&count, 4);
    for (int off : layout.offsets)
        out.write((char *)&off, 4);
    auto write = [&](const Vec &v) { out.write((const char *)v.data(), v.size() * sizeof(float)); };
    write(old);
    write(before);
    write(x);
    write(r);
    write(dn);
    write(to);
    for (int which : {1, 3, 4, 8, 7}) {
        Vec buf(M * (which == 1 ? ACTIONS : 1));
        require(mmp_ppo_read_buf(net.handle(), which, buf.data()) == int(buf.size()), "trace buffer");
        write(buf);
    }
    write(Vec(stats + 1, stats + 4));
    write(net.get_params());
    out.close();
    require(bool(out), "trace write");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
