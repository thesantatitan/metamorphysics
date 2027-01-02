// Single-stream mmp_ppo rollout + update. See train_grasp.py for the bank format and logging.
#include "graph_capture.cuh"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include "grasp_task.cuh"

namespace grasp {
constexpr int worlds = 4096, rollout = 32;
struct Runner {
    Batch b{};
    std::unique_ptr<void, decltype(&openarm_destroy)> sim{nullptr, openarm_destroy};
    cudaStream_t stream;
    cudaGraphExec_t graph{};
    std::unique_ptr<Net> net;
    std::vector<void *> allocations;
    unsigned seed;

    template<class T> void allocate(T *&ptr, size_t count) {
        check(cudaMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        check(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream));
    }
    Runner(const std::string &path, int rows, bool eval, unsigned seed) : seed(seed) {
        b.rows = rows;
        b.eval = eval;
        b.n = eval ? ((rows + 63) / 64) * 64 : worlds;
        sim.reset(openarm_create(b.n, .002f));
        require(bool(sim), "FastSim creation failed");
        stream = static_cast<cudaStream_t>(openarm_stream(sim.get()));
#define BIND(name, width) \
        b.sim.name = static_cast<float *>(openarm_ptr(sim.get(), #name)); \
        require(b.sim.name && openarm_width(#name) == width, "FastSim ABI " #name);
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
        require(input.read(reinterpret_cast<char *>(data.data()), rows * sizeof(Row)) && input.peek() == EOF,
                "invalid reset file");
        for (auto &r : data) require(r.substage == 0 || r.substage == 1, "invalid reset substage");
        check(cudaMemcpyAsync(b.bank, data.data(), rows * sizeof(Row), cudaMemcpyHostToDevice, stream));
        start();
        check(cudaStreamSynchronize(stream));
        auto cfg = config(b.n, eval ? 1 : rollout, 128, "bf16", obs_dim, act_dim);
        cfg.entropy_coef = .0001f;
        cfg.learning_rate = .0001f;
        cfg.std_min = .01f;
        net = std::make_unique<Net>(cfg, seed, b.obs, b.reward, b.done, b.timeout, b.act);
        Layout layout(*net, cfg);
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
        check(cudaMemsetAsync(b.stats, 0, 2 * sizeof(Totals), stream));
        initialize<<<blocks(), 128, 0, stream>>>(b, seed);
        check(cudaGetLastError());
    }
    void iteration() {
        if (!b.eval) net->begin_iter(stream);
        for (int t = 0; t < (b.eval ? 1 : rollout); ++t) {
            net->act(t, stream);
            control<<<blocks(), 128, 0, stream>>>(b);
            for (int k = 0; k < repeat; ++k) {
                check(cudaError_t(openarm_step(sim.get(), STAGE_2, MIT, 1)));
                measure<<<blocks(), 128, 0, stream>>>(b);
            }
            finish<<<blocks(), 128, 0, stream>>>(b);
            if (!b.eval) net->process(t, stream);
        }
        if (!b.eval) {
            net->returns(stream);
            net->update(stream);
        }
        check(cudaGetLastError());
    }
    void run() {
        if (graph) {
            check(cudaGraphLaunch(graph, stream));
        } else {
            iteration();
            check(cudaStreamSynchronize(stream));
            graph = capture(stream, [&] { iteration(); });
        }
    }
    unsigned report(const char *group) {
        Totals m[2];
        check(cudaMemcpyAsync(m, b.stats, sizeof(m), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaMemsetAsync(b.stats, 0, sizeof(m), stream));
        if (b.eval) require(m[0].episodes + m[1].episodes == unsigned(b.rows), "incomplete validation");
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
void save(const State &s, const std::string &path, unsigned iter) {
    std::ofstream f(path + ".part", std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    unsigned header[] = {0x474c3435u, 1, iter, obs_dim, act_dim, 128, unsigned(s.p.size())};
    f.write(reinterpret_cast<const char *>(header), sizeof(header));
    f.write(reinterpret_cast<const char *>(s.step_lr), sizeof(s.step_lr));
    f.write(reinterpret_cast<const char *>(&s.count), sizeof(s.count));
    for (auto v : {&s.p, &s.m, &s.v, &s.norm}) {
        require(std::all_of(v->begin(), v->end(), [](float x){return std::isfinite(x);}), "nonfinite learner");
        f.write(reinterpret_cast<const char *>(v->data()), v->size() * sizeof(float));
    }
    f.close();
    std::filesystem::rename(path + ".part", path);
}
} // namespace grasp

int main(int argc, char **argv) try {
    using namespace grasp;
    require(argc == 4, "grasp_ppo OUTPUT_DIR ITERATIONS SEED");
    const std::string dir = std::string(argv[1]) + "/";
    int iterations = std::stoi(argv[2]);
    unsigned seed = std::stoul(argv[3]);
    Runner train(dir + "train.bin", 3276, false, seed), val(dir + "val.bin", 410, true, seed);
    int best = -1;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    int last = 0;
    for (int i = 1; i <= iterations; ++i) {
        train.run();
        if (i != 1 && i % 10 && i != iterations) continue;
        float stats[16], ep[4];
        train.net->read(stats, ep);
        double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::cout << "{\"iteration\":" << i << ",\"decisions\":" << 1LL * i * worlds * rollout
                  << ",\"train/decisions_per_s\":" << double(i - last) * worlds * rollout / elapsed
                  << ",\"ppo/learning_rate\":" << stats[0] << ",\"ppo/policy_loss\":" << stats[1]/8
                  << ",\"ppo/value_loss\":" << stats[2]/8 << ",\"ppo/entropy\":" << stats[3]/8
                  << ",\"ppo/adam_step\":" << stats[4] << ",\"ppo/std\":" << stats[6]/8
                  << ",\"ppo/kl\":" << stats[7]/8;
        train.report("train");
        if (i % 50 == 0 || i == iterations) {
            State state(*train.net);
            save(state, dir + "latest.gl45", i);
            state.restore(*val.net);
            val.start();
            for (int k = 0; k < horizon; ++k) val.run();
            int hits = val.report("val");
            require(State(*val.net) == state, "validation mutated learner");
            if (hits > best) {
                best = hits;
                save(state, dir + "best.gl45", i);
            }
            std::cout << ",\"val/best_success\":" << double(best)/val.b.rows;
        }
        std::cout << "}" << std::endl;
        last = i;
        start = Clock::now();
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
