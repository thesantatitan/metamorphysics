#include "learner.cuh"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#ifdef OPENARM_WITH_SIM
#include "sim_backend.cuh"
#endif

using namespace openarm;
namespace {
struct Options {
    int n = 4096, t = 8, horizon = -1, bucket = -2, seed = 17;
    std::string precision = "fp32", load, save, trace;
    bool eager = false, sim = false, eval = false;
    std::vector<std::pair<int, int>> stages;
    Options(int argc, char **argv) {
        std::map<std::string, int *> ints = {{"--worlds", &n},
                                             {"--steps", &t},
                                             {"--horizon", &horizon},
                                             {"--seed", &seed},
                                             {"--bucket", &bucket}};
        std::map<std::string, std::string *> strings = {
            {"--precision", &precision}, {"--load", &load}, {"--save", &save}, {"--trace", &trace}};
        for (int i = 1; i < argc; i++) {
            std::string opt = argv[i];
            if (opt == "--eval") {
                eval = true;
                continue;
            }
            if (opt == "--sim") {
                sim = true;
                continue;
            }
            if (opt == "--eager") {
                eager = true;
                continue;
            }
            require(++i < argc, "missing value");
            if (ints.count(opt))
                *ints[opt] = std::stoi(argv[i]);
            else if (strings.count(opt))
                *strings[opt] = argv[i];
            else if (opt == "--stage") {
                int id, it;
                char delimiter;
                std::istringstream input(argv[i]);
                require((input >> id >> delimiter >> it) && delimiter == ',' && input.eof() && id >= 0 &&
                            id <= 2 && it > 0 && (stages.empty() || id == stages.back().first + 1),
                        "expected sequential stage,iterations");
                stages.emplace_back(id, it);
            } else
                throw std::invalid_argument(opt);
        }
        if (horizon == -1)
            horizon = sim ? 4096 : 128;
        if (bucket == -2)
            bucket = sim ? 0 : -1;
        require(n >= 32 && n <= 65536 && t >= 1 && t <= 256 && (n * t) % 4 == 0 && horizon > 0,
                "worlds/steps/horizon");
        if (eval) {
            require(!load.empty(), "--eval requires --load");
            if (stages.empty())
                stages.emplace_back(2, 1 + (horizon - 1) / t);
            require(stages.size() == 1 && stages[0].first == 2, "evaluation requires stage 2");
        } else if (stages.empty())
            stages.emplace_back(0, 11);
    }
};

// OAP1 files encode the architecture as the original curriculum index.
// Preserve that encoding across physics changes, including old checkpoints.
constexpr int widths[] = {64, 96, 128};
int checkpoint_arch(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    uint32_t header[2];
    require(f.read(reinterpret_cast<char *>(header), sizeof header) &&
                header[0] == 0x4f415031u && header[1] < std::size(widths), "checkpoint header");
    return header[1];
}
void checkpoint(State &state, int arch, std::string path, bool save) {
    // Fixed-size learner checkpoint. Live physics is retained on handoff but
    // deliberately reset on a separate training invocation.
    std::string file = save ? path + ".part" : path;
    std::fstream f(file, std::ios::binary | (save ? std::ios::out | std::ios::trunc : std::ios::in));
    f.exceptions(std::ios::badbit | std::ios::failbit);
    auto io = [&](void *p, size_t bytes) {
        if (save)
            f.write((char *)p, bytes);
        else
            f.read((char *)p, bytes);
    };
    uint32_t header[] = {0x4f415031u, unsigned(arch), unsigned(state.p.size()), OBS};
    io(header, sizeof header);
    require(header[0] == 0x4f415031u && header[1] == arch && header[2] == state.p.size() &&
                header[3] == OBS,
            "checkpoint mismatch");
    io(state.step_lr, sizeof(state.step_lr));
    io(&state.count, sizeof(state.count));
    for (auto v : {&state.p, &state.m, &state.v, &state.norm}) {
        io(v->data(), v->size() * sizeof(float));
        require(std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }),
                "nonfinite learner");
    }
    require(std::isfinite(state.count) && state.count >= 0 && state.step_lr[0] >= 0 &&
                std::isfinite(state.step_lr[0]) && state.step_lr[1] > 0 && std::isfinite(state.step_lr[1]),
            "invalid optimizer");
    f.close();
    if (save)
        std::filesystem::rename(file, path);
}
template <typename Fn> cudaGraphExec_t capture(cudaStream_t s, Fn iteration) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    iteration();
    check(cudaStreamEndCapture(s, &graph));
    size_t count;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        require(type != cudaGraphNodeTypeHost, "host callback inside graph");
        if (type == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms p;
            check(cudaGraphMemcpyNodeGetParams(node, &p));
            require(p.kind == cudaMemcpyDeviceToDevice, "host transfer inside graph");
        }
    }
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    return exec;
}
void write_trace(const std::string &path, OpenArmEnvBuffers b) {
    std::ofstream out(path, std::ios::binary);
    auto dump = [&](auto *p, int count) {
        std::vector<char> data(sizeof(*p) * count);
        check(cudaMemcpy(data.data(), p, data.size(), cudaMemcpyDeviceToHost));
        out.write(data.data(), data.size());
    };
    dump(b.d_obs, b.n * OBS);
    dump(b.q, b.n * 18);
    dump(b.target, b.n * 16);
    dump(b.d_rewards, b.n);
    dump(b.d_dones, b.n);
    dump(b.d_timeouts, b.n);
    dump(b.d_eval_metrics, 4);
    require(bool(out), "trace write");
}
} // namespace

int main(int argc, char **argv) try {
    Options opts(argc, argv);
    std::cout << std::setprecision(12);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Environment env(opts.n, opts.horizon);
    auto &b = env.b;
    Backend backend = adapter();
#ifdef OPENARM_WITH_SIM
    SimBackend solver;
    if (opts.sim) {
        require(opts.bucket == 0, "Task 2 currently supplies only the home reset");
        backend = solver.attach(b, s);
    }
#else
    require(!opts.sim, "build with Task 2 first");
#endif
    b.stage = opts.stages.front().first;
    b.evaluation = opts.eval;
    int arch = opts.load.empty() ? b.stage : checkpoint_arch(opts.load);
    initialize(b, backend, opts.seed, opts.bucket, s);
    check(cudaStreamSynchronize(s));
    std::unique_ptr<State> previous;
    std::unique_ptr<Layout> source;
    for (auto [stage, iterations] : opts.stages) {
        b.stage = stage;
        if (previous)
            arch = std::max(arch, stage);
        int width = widths[arch];
        auto cfg = config(b.n, opts.t, width, opts.precision);
        Net net(cfg, opts.seed + stage, b.d_obs, b.d_rewards, b.d_dones, b.d_timeouts, b.d_actions);
        Layout layout(net, cfg);
        if (previous) {
            if (source->width < width)
                previous->widen(*source, layout, net.num_params(), opts.seed + stage);
            previous->restore(net);
            State back(net);
            require(back == *previous, "handoff state mismatch");
        } else if (!opts.load.empty()) {
            previous = std::make_unique<State>(net);
            checkpoint(*previous, arch, opts.load, false);
            previous->restore(net);
        } else
            net.set_params(layout.initial(net.num_params(), opts.seed));
        if (opts.eval)
            net.set_mode(true, false);
        check(cudaMemsetAsync(b.d_eval_metrics, 0, 4 * sizeof(Metrics), s));
        auto iteration = [&] {
            if (!opts.eval)
                net.begin_iter(s);
            for (int t = 0; t < opts.t; t++) {
                net.act(t, s);
                step_env_kernel(b, backend, s);
                if (!opts.eval)
                    net.process(t, s);
            }
            if (!opts.eval) {
                net.returns(s);
                net.update(s);
            }
        };
        iteration(); // one real rollout per stage, counted but untimed
        check(cudaStreamSynchronize(s));
        cudaGraphExec_t exec = opts.eager ? nullptr : capture(s, iteration);
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start, s));
        for (int i = 1; i < iterations; i++) {
            if (exec)
                check(cudaGraphLaunch(exec, s));
            else
                iteration();
        }
        check(cudaEventRecord(end, s));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        if (exec)
            check(cudaGraphExecDestroy(exec));
        auto result = std::make_unique<State>(net);
        if (opts.eval)
            require(*result == *previous, "evaluation changed learner state");
        previous = std::move(result);
        source = std::make_unique<Layout>(layout);
        Metrics metrics[4];
        check(cudaMemcpy(metrics, b.d_eval_metrics, sizeof(metrics), cudaMemcpyDeviceToHost));
        require(
            std::all_of(previous->p.begin(), previous->p.end(), [](float x) { return std::isfinite(x); }),
            "nonfinite policy");
        std::cout << "{\"backend\":\"" << (opts.sim ? "openarm" : "fixture") << "\",\"stage\":" << stage
                  << ",\"mode\":\"" << (opts.eval ? "eval" : "train") << "\",\"seed\":" << opts.seed
                  << ",\"width\":" << width << ",\"precision\":\"" << opts.precision
                  << "\",\"graph\":" << !opts.eager << ",\"worlds\":" << b.n
                  << ",\"iterations\":" << iterations << ",\"adam_step\":" << previous->step_lr[0]
                  << ",\"norm_count\":" << previous->count << ",\"steps_per_s\":"
                  << (iterations > 1 ? double(b.n) * opts.t * (iterations - 1) * 1000 / ms : 0)
                  << ",\"buckets\":{";
        const char *names[] = {"from_home", "pre_grasped_seated", "partially_unscrewed",
                               "initially_detached"};
        for (int j = 0; j < 4; j++) {
            auto m = metrics[j];
            std::cout << (j ? "," : "") << "\"" << names[j] << "\":{\"episodes\":" << m.episodes
                      << ",\"successes\":" << m.successes << ",\"failures\":" << m.failures
                      << ",\"timeouts\":" << m.timeouts << ",\"force_stops\":" << m.force_stops
                      << ",\"penetrations\":" << m.penetrations << "}";
        }
        std::cout << "}}" << std::endl;
    }
    if (!opts.save.empty())
        checkpoint(*previous, arch, opts.save, true);
    if (!opts.trace.empty())
        write_trace(opts.trace, b);
    if (!opts.sim)
        check(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
