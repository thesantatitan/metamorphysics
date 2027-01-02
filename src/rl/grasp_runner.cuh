#pragma once
// Shared native GL45 grasp PPO runner used by the trainer and rollout replay CLI.
#include "graph_capture.cuh"
#include "grasp_task.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace grasp {
constexpr int worlds = 4096, rollout = 32;

struct CheckpointInfo {
    unsigned magic = 0, version = 0, iteration = 0;
    unsigned obs_dim = 0, act_dim = 0, width = 0, params = 0;
    float step_lr[2]{};
    double count = 0;
    std::uintmax_t file_size = 0;
};

inline CheckpointInfo read_checkpoint_info(const std::string &path) {
    CheckpointInfo info{};
    info.file_size = std::filesystem::file_size(path);
    std::ifstream f(path, std::ios::binary);
    openarm::require(bool(f), "checkpoint open");
    unsigned header[7]{};
    f.read(reinterpret_cast<char *>(header), sizeof(header));
    f.read(reinterpret_cast<char *>(info.step_lr), sizeof(info.step_lr));
    f.read(reinterpret_cast<char *>(&info.count), sizeof(info.count));
    openarm::require(bool(f), "checkpoint header");
    info.magic = header[0];
    info.version = header[1];
    info.iteration = header[2];
    info.obs_dim = header[3];
    info.act_dim = header[4];
    info.width = header[5];
    info.params = header[6];
    openarm::require(info.magic == 0x474c3435u && info.version == 1, "unsupported GL45 checkpoint");
    openarm::require(info.obs_dim > 0 && info.act_dim > 0 && info.width > 0 && info.params > 0,
                     "invalid checkpoint header");
    openarm::require(std::isfinite(info.step_lr[0]) && std::isfinite(info.step_lr[1]) &&
                         std::isfinite(info.count),
                     "nonfinite checkpoint header");
    return info;
}

inline CheckpointInfo load_checkpoint(const std::string &path, openarm::Net &net) {
    auto info = read_checkpoint_info(path);
    openarm::require(info.obs_dim == unsigned(obs_dim) && info.act_dim == unsigned(act_dim) &&
                         info.width == 128u,
                     "checkpoint architecture mismatch");
    openarm::State state(net);
    openarm::require(state.p.size() == std::size_t(info.params), "checkpoint parameter count mismatch");
    const std::uintmax_t expected =
        44 + (3 * state.p.size() + state.norm.size()) * sizeof(float);
    openarm::require(info.file_size == expected, "checkpoint size mismatch");
    std::ifstream f(path, std::ios::binary);
    openarm::require(bool(f), "checkpoint open");
    f.seekg(7 * sizeof(unsigned), std::ios::beg); // skip the 7-word header; step_lr and count follow
    f.read(reinterpret_cast<char *>(state.step_lr), sizeof(state.step_lr));
    f.read(reinterpret_cast<char *>(&state.count), sizeof(state.count));
    f.read(reinterpret_cast<char *>(state.p.data()), state.p.size() * sizeof(float));
    f.read(reinterpret_cast<char *>(state.m.data()), state.m.size() * sizeof(float));
    f.read(reinterpret_cast<char *>(state.v.data()), state.v.size() * sizeof(float));
    f.read(reinterpret_cast<char *>(state.norm.data()), state.norm.size() * sizeof(float));
    openarm::require(bool(f) && f.peek() == EOF, "checkpoint payload");
    for (auto *v : {&state.p, &state.m, &state.v, &state.norm})
        openarm::require(std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }),
                         "nonfinite checkpoint");
    openarm::require(std::isfinite(state.count) && std::isfinite(state.step_lr[0]) &&
                         std::isfinite(state.step_lr[1]),
                     "nonfinite optimizer");
    state.restore(net);
    return info;
}

struct Runner {
    Batch b{};
    std::unique_ptr<void, decltype(&openarm_destroy)> sim{nullptr, openarm_destroy};
    cudaStream_t stream{};
    cudaGraphExec_t graph{};
    std::unique_ptr<openarm::Net> net;
    std::vector<void *> allocations;
    unsigned seed;

    template <class T> void allocate(T *&ptr, std::size_t count) {
        openarm::check(cudaMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        openarm::check(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream));
    }

    Runner(const std::string &path, int rows, bool eval, unsigned seed) : seed(seed) {
        openarm::require(rows > 0, "reset rows");
        b.rows = rows;
        b.eval = eval;
        b.n = eval ? ((rows + 63) / 64) * 64 : worlds;
        sim.reset(openarm_create(b.n, .002f));
        openarm::require(bool(sim), "FastSim creation failed");
        stream = static_cast<cudaStream_t>(openarm_stream(sim.get()));
#define BIND(name, width) \
        b.sim.name = static_cast<float *>(openarm_ptr(sim.get(), #name)); \
        openarm::require(b.sim.name && openarm_width(#name) == width, "FastSim ABI " #name);
        OPENARM_FIELDS(BIND)
#undef BIND
        b.stride = mmp_ppo_buffer_dims(obs_dim, 0, act_dim).act_row;
        allocate(b.bank, rows);
        allocate(b.trials, b.n);
        allocate(b.stats, 2);
        allocate(b.obs, b.n * obs_dim);
        allocate(b.act, b.n * b.stride);
        allocate(b.done, b.n);
        allocate(b.timeout, b.n);
        allocate(b.reward, b.n);
        std::vector<Row> data(rows);
        std::ifstream input(path, std::ios::binary);
        openarm::require(input.read(reinterpret_cast<char *>(data.data()), rows * sizeof(Row)) &&
                             input.peek() == EOF,
                         "invalid reset file");
        for (auto &r : data) openarm::require(r.substage == 0 || r.substage == 1, "invalid reset substage");
        openarm::check(
            cudaMemcpyAsync(b.bank, data.data(), rows * sizeof(Row), cudaMemcpyHostToDevice, stream));
        start();
        openarm::check(cudaStreamSynchronize(stream));
        auto cfg = openarm::config(b.n, eval ? 1 : rollout, 128, "bf16", obs_dim, act_dim);
        cfg.entropy_coef = .0001f;
        cfg.learning_rate = .0001f;
        cfg.std_min = .01f;
        net = std::make_unique<openarm::Net>(cfg, seed, b.obs, b.reward, b.done, b.timeout, b.act);
        openarm::Layout layout(*net, cfg);
        if (eval) {
            net->set_mode(true, false);
        } else {
            auto p = layout.initial(net->num_params(), seed);
            // Initialize near a stationary arm with a gentle closing bias. All
            // eight actions remain trainable and use the same sparse reward.
            std::fill_n(p.begin() + layout.w(2), layout.rows(2) * layout.cols(2), 0.f);
            std::fill_n(p.begin() + layout.b(2), 7, 0.f);
            p[layout.b(2) + 7] = -.25f;
            std::fill_n(p.begin() + layout.b(2) + act_dim, 7, .08f);
            p[layout.b(2) + act_dim + 7] = .35f;
            net->set_params(p);
        }
    }

    ~Runner() {
        if (graph) cudaGraphExecDestroy(graph);
        net.reset();
        for (auto ptr : allocations) cudaFree(ptr);
    }

    int blocks() const { return (b.n + 127) / 128; }

    void start() {
        openarm::check(cudaMemsetAsync(b.stats, 0, 2 * sizeof(Totals), stream));
        initialize<<<blocks(), 128, 0, stream>>>(b, seed);
        openarm::check(cudaGetLastError());
    }

    void iteration() {
        if (!b.eval) net->begin_iter(stream);
        for (int t = 0; t < (b.eval ? 1 : rollout); ++t) {
            net->act(t, stream);
            control<<<blocks(), 128, 0, stream>>>(b);
            for (int k = 0; k < repeat; ++k) {
                openarm::check(cudaError_t(openarm_step(sim.get(), openarm::STAGE_2, openarm::MIT, 1)));
                measure<<<blocks(), 128, 0, stream>>>(b);
            }
            finish<<<blocks(), 128, 0, stream>>>(b);
            if (!b.eval) net->process(t, stream);
        }
        if (!b.eval) {
            net->returns(stream);
            net->update(stream);
        }
        openarm::check(cudaGetLastError());
    }

    void run() {
        if (graph) {
            openarm::check(cudaGraphLaunch(graph, stream));
        } else {
            iteration();
            openarm::check(cudaStreamSynchronize(stream));
            graph = capture(stream, [&] { iteration(); });
        }
    }

    unsigned report(const char *group) {
        Totals m[2];
        openarm::check(cudaMemcpyAsync(m, b.stats, sizeof(m), cudaMemcpyDeviceToHost, stream));
        openarm::check(cudaStreamSynchronize(stream));
        openarm::check(cudaMemsetAsync(b.stats, 0, sizeof(m), stream));
        if (b.eval) openarm::require(m[0].episodes + m[1].episodes == unsigned(b.rows), "incomplete validation");
        for (int j = 0; j < 2; ++j) {
            const auto &a = m[j];
            std::string prefix = std::string(",\"") + group + (j ? "_enveloping/" : "_approach/");
            std::cout << prefix << "episodes\":" << a.episodes;
            if (!a.episodes) continue;
            float n = a.episodes;
            std::cout << prefix << "success_rate\":" << a.success / n
                      << prefix << "successes\":" << a.success
                      << prefix << "unsafe_rate\":" << a.unsafe / n
                      << prefix << "timeout_rate\":" << a.timeout / n
                      << prefix << "bilateral_rate\":" << a.contact / n
                      << prefix << "mean_best_hold_ms\":" << 2 * a.longest / n
                      << prefix << "max_hold_ms\":" << 2 * a.max_hold
                      << prefix << "mean_peak_N\":" << a.peak_force / n
                      << prefix << "mean_depth_mm\":" << 1000 * a.depth / n
                      << prefix << "mean_length\":" << a.length / n
                      << prefix << "smoothness_cost\":" << a.cost / n
                      << prefix << "return\":" << (a.success - a.cost) / n;
        }
        unsigned hits = m[0].success + m[1].success;
        if (m[0].episodes && m[1].episodes)
            std::cout << ",\"" << group << "/balanced_success\":"
                      << .5 * (double(m[0].success) / m[0].episodes + double(m[1].success) / m[1].episodes);
        return hits;
    }
};

inline void save(const openarm::State &s, const std::string &path, unsigned iter) {
    std::ofstream f(path + ".part", std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    unsigned header[] = {0x474c3435u, 1, iter, obs_dim, act_dim, 128, unsigned(s.p.size())};
    f.write(reinterpret_cast<const char *>(header), sizeof(header));
    f.write(reinterpret_cast<const char *>(s.step_lr), sizeof(s.step_lr));
    f.write(reinterpret_cast<const char *>(&s.count), sizeof(s.count));
    for (auto v : {&s.p, &s.m, &s.v, &s.norm}) {
        openarm::require(std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }),
                         "nonfinite learner");
        f.write(reinterpret_cast<const char *>(v->data()), v->size() * sizeof(float));
    }
    f.close();
    std::filesystem::rename(path + ".part", path);
}
} // namespace grasp
