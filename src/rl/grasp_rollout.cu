// Deterministic native replay for GL45 grasp PPO snapshots. One invocation runs a
// selected batch of reset rows in parallel and writes time-linked state traces.
#include "grasp_runner.cuh"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace grasp {
constexpr int TRACE_FLOATS = 128;
enum TraceOffset : int {
    T_STEP = 0,
    T_TIME_MS = 1,
    T_DONE = 2,
    T_SUCCESS = 3,
    T_UNSAFE = 4,
    T_TIMEOUT = 5,
    T_BILATERAL = 6,
    T_HOLD_TICKS = 7,
    T_LONGEST_TICKS = 8,
    T_HOLD_MS = 9,
    T_LONGEST_MS = 10,
    T_HOLD_PROGRESS = 11,
    T_PEAK_FORCE = 12,
    T_DEPTH_MM = 13,
    T_TILT_DEG = 14,
    T_STAGE = 15,
    T_ACTION = 16,
    T_Q16 = 24,
    T_TARGET16 = 40,
    T_BOTTLE = 56,
    T_CAP = 63,
    T_FORCES = 70,
    T_PAD_VEC = 78,
    T_DIAG = 90,
    T_THREAD = 96,
    T_Q18 = 99,
    T_PAD_MAG = 117,
    T_TABLE_Z = 121,
    T_CUR_PEAK = 122,
    T_CUR_DEPTH_MM = 123,
    T_COUNT = 124,
};

D void record_trace(Batch b, int i, int slot, float *trace, int stride,
                    bool done, bool success, bool unsafe, bool timeout) {
    auto w = b.world(i);
    const auto &e = b.trials[i];
    float *dst = trace +
                 (static_cast<unsigned long long>(i) * static_cast<unsigned long long>(horizon + 1) +
                  static_cast<unsigned long long>(slot)) *
                     static_cast<unsigned long long>(stride);
    for (int j = 0; j < stride; ++j) dst[j] = 0.f;

    dst[T_STEP] = float(e.age);
    dst[T_TIME_MS] = 10.f * float(e.age);
    dst[T_DONE] = done ? 1.f : 0.f;
    dst[T_SUCCESS] = success ? 1.f : 0.f;
    dst[T_UNSAFE] = unsafe ? 1.f : 0.f;
    dst[T_TIMEOUT] = timeout ? 1.f : 0.f;
    dst[T_BILATERAL] = e.bilateral ? 1.f : 0.f;
    dst[T_HOLD_TICKS] = float(e.hold);
    dst[T_LONGEST_TICKS] = float(e.longest);
    dst[T_HOLD_MS] = 2.f * float(e.hold);
    dst[T_LONGEST_MS] = 2.f * float(e.longest);
    dst[T_HOLD_PROGRESS] = float(e.hold) / float(dwell);
    dst[T_PEAK_FORCE] = e.peak_force;
    dst[T_DEPTH_MM] = 1000.f * e.depth;
    dst[T_STAGE] = float(e.stage);

    const float *bp = w.bottle_pose;
    float cos_tilt = 1.f - 2.f * (bp[3] * bp[3] + bp[4] * bp[4]);
    cos_tilt = fminf(1.f, fmaxf(-1.f, cos_tilt));
    dst[T_TILT_DEG] = acosf(cos_tilt) * 57.29577951f;

    for (int j = 0; j < 8; ++j) dst[T_ACTION + j] = e.prev[j];
    for (int j = 0; j < 8; ++j) dst[T_Q16 + j] = w.q[j];
    for (int j = 0; j < 8; ++j) dst[T_Q16 + 8 + j] = w.q[9 + j];
    for (int j = 0; j < 16; ++j) dst[T_TARGET16 + j] = w.target[j];
    for (int j = 0; j < 7; ++j) dst[T_BOTTLE + j] = w.bottle_pose[j];
    for (int j = 0; j < 7; ++j) dst[T_CAP + j] = w.cap_pose[j];
    for (int j = 0; j < 8; ++j) dst[T_FORCES + j] = w.forces[j];
    for (int j = 0; j < 12; ++j) dst[T_PAD_VEC + j] = w.step_pad_vectors[j];
    for (int j = 0; j < 6; ++j) dst[T_DIAG + j] = w.diagnostics[j];
    for (int j = 0; j < 3; ++j) dst[T_THREAD + j] = w.thread[j];
    for (int j = 0; j < 18; ++j) dst[T_Q18 + j] = w.q[j];
    for (int g = 0; g < 4; ++g) {
        const float *v = w.step_pad_vectors + 3 * g;
        dst[T_PAD_MAG + g] = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    dst[T_TABLE_Z] = w.params[openarm::TABLE_Z];
    dst[T_CUR_PEAK] = w.diagnostics[1];
    dst[T_CUR_DEPTH_MM] = 1000.f * w.diagnostics[0];
}

__global__ void record_initial(Batch b, float *trace, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.rows) return;
    record_trace(b, i, 0, trace, stride, false, false, false, false);
}

// Mirrors grasp_task.cuh::finish exactly, but snapshots the state BEFORE the
// autoreset so terminal states and metrics are retained for replay.
__global__ void finish_record(Batch b, float *trace, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n) return;
    auto &e = b.trials[i];
    auto w = b.world(i);
    bool success = !e.unsafe && e.longest >= dwell;
    bool timeout = ++e.age >= horizon && !success && !e.unsafe;
    bool done = success || timeout || e.unsafe;
    b.done[i] = done;
    b.timeout[i] = timeout;
    b.reward[i] += float(success);
    bool first = !e.counted && i < b.rows;
    if (first) record_trace(b, i, e.age, trace, stride, done, success, e.unsafe, timeout);
    if (done) {
        if (!b.eval || first) {
            auto &m = b.stats[e.stage];
            atomicAdd(&m.episodes, 1u);
            atomicAdd(&m.success, unsigned(success));
            atomicAdd(&m.unsafe, unsigned(e.unsafe));
            atomicAdd(&m.timeout, unsigned(timeout));
            atomicAdd(&m.contact, unsigned(e.bilateral));
            atomicAdd(&m.longest, unsigned(e.longest));
            atomicMax(&m.max_hold, unsigned(e.longest));
            atomicAdd(&m.length, unsigned(e.age));
            atomicAdd(&m.cost, e.cost);
            atomicAdd(&m.peak_force, e.peak_force);
            atomicAdd(&m.depth, e.depth);
        }
        reset(b, i, w, e.rng);
        b.trials[i].counted = b.eval;
    }
    observe(b, i, w);
}

struct Options {
    std::string bank, checkpoint, out;
    unsigned seed = 17;
    int max_steps = horizon;
};

Options parse_options(int argc, char **argv) {
    Options o;
    auto need = [&](int &i) -> std::string {
        openarm::require(++i < argc, "missing option value");
        return argv[i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bank") o.bank = need(i);
        else if (a == "--checkpoint") o.checkpoint = need(i);
        else if (a == "--out") o.out = need(i);
        else if (a == "--seed") o.seed = unsigned(std::stoul(need(i)));
        else if (a == "--max-steps") o.max_steps = std::stoi(need(i));
        else throw std::invalid_argument("unknown option " + a);
    }
    openarm::require(!o.bank.empty() && !o.checkpoint.empty() && !o.out.empty(),
                     "usage: grasp_rollout --bank BANK.bin --checkpoint CKPT.gl45 --out RESULT.json");
    openarm::require(o.max_steps >= 1 && o.max_steps <= horizon, "max-steps out of range");
    return o;
}

void write_json_string(std::ostream &os, const std::string &s) {
    os << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\b': os << "\\b"; break;
            case '\f': os << "\\f"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default:
                if (c < 0x20) {
                    const char *hex = "0123456789abcdef";
                    os << "\\u00" << hex[c >> 4] << hex[c & 15];
                } else os << char(c);
        }
    }
    os << '"';
}

void write_number(std::ostream &os, float v) {
    if (std::isfinite(v)) os << v;
    else os << "null";
}

void write_number(std::ostream &os, double v) {
    if (std::isfinite(v)) os << v;
    else os << "null";
}

void write_bool(std::ostream &os, bool v) { os << (v ? "true" : "false"); }

void write_array(std::ostream &os, const float *p, int n) {
    os << '[';
    for (int i = 0; i < n; ++i) {
        if (i) os << ',';
        write_number(os, p[i]);
    }
    os << ']';
}

const char *result_name(const float *f) {
    if (f[T_DONE] > .5f) {
        if (f[T_SUCCESS] > .5f) return "success";
        if (f[T_UNSAFE] > .5f) return "unsafe";
        if (f[T_TIMEOUT] > .5f) return "timeout";
    }
    return "incomplete";
}

void write_frame(std::ostream &os, const float *f) {
    const char *phase = f[T_DONE] > .5f ? "terminal" : (f[T_STEP] < .5f ? "initial" : "step");
    os << "{\"step\":" << int(std::lround(f[T_STEP]))
       << ",\"t_ms\":"; write_number(os, f[T_TIME_MS]);
    os << ",\"phase\":\"" << phase << '"';
    os << ",\"done\":"; write_bool(os, f[T_DONE] > .5f);
    os << ",\"success\":"; write_bool(os, f[T_SUCCESS] > .5f);
    os << ",\"unsafe\":"; write_bool(os, f[T_UNSAFE] > .5f);
    os << ",\"timeout\":"; write_bool(os, f[T_TIMEOUT] > .5f);
    os << ",\"bilateral\":"; write_bool(os, f[T_BILATERAL] > .5f);
    os << ",\"hold_ticks\":"; write_number(os, f[T_HOLD_TICKS]);
    os << ",\"hold_ms\":"; write_number(os, f[T_HOLD_MS]);
    os << ",\"longest_hold_ms\":"; write_number(os, f[T_LONGEST_MS]);
    os << ",\"hold_progress\":"; write_number(os, f[T_HOLD_PROGRESS]);
    os << ",\"peak_force_n\":"; write_number(os, f[T_PEAK_FORCE]);
    os << ",\"depth_mm\":"; write_number(os, f[T_DEPTH_MM]);
    os << ",\"tilt_deg\":"; write_number(os, f[T_TILT_DEG]);
    os << ",\"stage\":" << int(std::lround(f[T_STAGE]));
    os << ",\"action\":"; write_array(os, f + T_ACTION, 8);
    os << ",\"q16\":"; write_array(os, f + T_Q16, 16);
    os << ",\"target16\":"; write_array(os, f + T_TARGET16, 16);
    os << ",\"bottle_pose\":"; write_array(os, f + T_BOTTLE, 7);
    os << ",\"cap_pose\":"; write_array(os, f + T_CAP, 7);
    os << ",\"forces\":"; write_array(os, f + T_FORCES, 8);
    os << ",\"pad_vectors\":"; write_array(os, f + T_PAD_VEC, 12);
    os << ",\"pad_force_n\":"; write_array(os, f + T_PAD_MAG, 4);
    os << ",\"diagnostics\":"; write_array(os, f + T_DIAG, 6);
    os << ",\"thread\":"; write_array(os, f + T_THREAD, 3);
    os << ",\"q18\":"; write_array(os, f + T_Q18, 18);
    os << ",\"table_z\":"; write_number(os, f[T_TABLE_Z]);
    os << ",\"current_peak_force_n\":"; write_number(os, f[T_CUR_PEAK]);
    os << ",\"current_depth_mm\":"; write_number(os, f[T_CUR_DEPTH_MM]);
    os << '}';
}

struct Aggregate {
    unsigned episodes = 0, success = 0, unsafe = 0, timeout = 0, incomplete = 0;
    unsigned ep[2]{}, ok[2]{}, bad[2]{}, late[2]{};
    double hold = 0, peak = 0, depth = 0;
};

void write_stage_aggregate(std::ostream &os, const Aggregate &a, int j) {
    const unsigned n = a.ep[j];
    os << "{\"episodes\":" << n << ",\"successes\":" << a.ok[j] << ",\"unsafe\":" << a.bad[j]
       << ",\"timeouts\":" << a.late[j] << ",\"success_rate\":";
    write_number(os, n ? double(a.ok[j]) / n : 0.0);
    os << ",\"unsafe_rate\":";
    write_number(os, n ? double(a.bad[j]) / n : 0.0);
    os << ",\"timeout_rate\":";
    write_number(os, n ? double(a.late[j]) / n : 0.0);
    os << '}';
}

int run(const Options &opts) {
    const std::uintmax_t bytes = std::filesystem::file_size(opts.bank);
    openarm::require(bytes > 0 && bytes % sizeof(Row) == 0, "invalid reset bank size");
    const int rows = int(bytes / sizeof(Row));
    openarm::require(rows >= 1 && rows <= 1024, "reset bank rows out of range");

    Runner runner(opts.bank, rows, true, opts.seed);
    CheckpointInfo ckpt = load_checkpoint(opts.checkpoint, *runner.net);
    // Mirror the trainer's validation path: refresh the worlds/observations after
    // restoring the frozen policy and normalizer.
    runner.start();
    openarm::check(cudaStreamSynchronize(runner.stream));

    const int trace_steps = horizon + 1;
    const std::size_t trace_count =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(trace_steps) * TRACE_FLOATS;
    float *trace = nullptr;
    runner.allocate(trace, trace_count);
    record_initial<<<runner.blocks(), 128, 0, runner.stream>>>(runner.b, trace, TRACE_FLOATS);
    openarm::check(cudaGetLastError());

    int steps_run = 0;
    for (int step = 1; step <= opts.max_steps; ++step) {
        runner.net->act(0, runner.stream);
        control<<<runner.blocks(), 128, 0, runner.stream>>>(runner.b);
        for (int k = 0; k < repeat; ++k) {
            openarm::check(cudaError_t(openarm_step(runner.sim.get(), openarm::STAGE_2, openarm::MIT, 1)));
            measure<<<runner.blocks(), 128, 0, runner.stream>>>(runner.b);
        }
        finish_record<<<runner.blocks(), 128, 0, runner.stream>>>(runner.b, trace, TRACE_FLOATS);
        openarm::check(cudaGetLastError());
        steps_run = step;
        Totals totals[2];
        openarm::check(cudaMemcpyAsync(totals, runner.b.stats, sizeof(totals),
                                       cudaMemcpyDeviceToHost, runner.stream));
        openarm::check(cudaStreamSynchronize(runner.stream));
        if (totals[0].episodes + totals[1].episodes >= unsigned(rows)) break;
    }
    openarm::check(cudaStreamSynchronize(runner.stream));

    std::vector<float> host_trace(trace_count);
    openarm::check(cudaMemcpy(host_trace.data(), trace, trace_count * sizeof(float),
                              cudaMemcpyDeviceToHost));
    auto frame = [&](int row, int slot) -> const float * {
        return host_trace.data() +
               (static_cast<std::size_t>(row) * trace_steps + static_cast<std::size_t>(slot)) *
                   TRACE_FLOATS;
    };

    std::ofstream out(opts.out, std::ios::binary);
    openarm::require(bool(out), "cannot open output file");
    out << std::setprecision(9);
    out << "{\"schema\":\"grasp-rollout/v1\",\"checkpoint\":{\"path\":";
    write_json_string(out, opts.checkpoint);
    out << ",\"magic\":" << ckpt.magic << ",\"version\":" << ckpt.version
        << ",\"iteration\":" << ckpt.iteration << ",\"obs_dim\":" << ckpt.obs_dim
        << ",\"act_dim\":" << ckpt.act_dim << ",\"width\":" << ckpt.width
        << ",\"params\":" << ckpt.params << ",\"step_lr\":[";
    write_number(out, ckpt.step_lr[0]);
    out << ',';
    write_number(out, ckpt.step_lr[1]);
    out << "],\"normalizer_count\":";
    write_number(out, ckpt.count);
    out << "},\"run\":{\"bank\":";
    write_json_string(out, opts.bank);
    out << ",\"rows\":" << rows << ",\"seed\":" << opts.seed << ",\"max_steps\":" << opts.max_steps
        << ",\"horizon_steps\":" << horizon << ",\"horizon_ms\":" << horizon * repeat * 2
        << ",\"dt_ms\":2,\"ticks_per_step\":" << repeat
        << ",\"precision\":\"bf16\",\"deterministic\":true,\"normalizer_frozen\":true,"
           "\"action_mode\":\"mean\",\"stage\":2,\"mode\":\"MIT\"},\"rollouts\":[";

    Aggregate agg{};
    for (int row = 0; row < rows; ++row) {
        int last = 0;
        for (int s = 1; s <= steps_run; ++s) {
            last = s;
            if (frame(row, s)[T_DONE] > .5f) break;
        }
        const float *f = frame(row, last);
        const bool done = f[T_DONE] > .5f;
        const bool success = f[T_SUCCESS] > .5f;
        const bool unsafe = f[T_UNSAFE] > .5f;
        const bool timeout = f[T_TIMEOUT] > .5f;
        const int stage = int(std::lround(f[T_STAGE]));
        const char *result = result_name(f);
        agg.episodes++;
        agg.hold += f[T_HOLD_MS];
        agg.peak += f[T_PEAK_FORCE];
        agg.depth += f[T_DEPTH_MM];
        if (stage == 0 || stage == 1) {
            agg.ep[stage]++;
            if (success) agg.ok[stage]++;
            if (unsafe) agg.bad[stage]++;
            if (timeout) agg.late[stage]++;
        }
        if (success) agg.success++;
        else if (unsafe) agg.unsafe++;
        else if (timeout) agg.timeout++;
        else agg.incomplete++;

        if (row) out << ',';
        out << "{\"index\":" << row << ",\"result\":\"" << result << "\",\"success\":";
        write_bool(out, success);
        out << ",\"unsafe\":"; write_bool(out, unsafe);
        out << ",\"timeout\":"; write_bool(out, timeout);
        out << ",\"done\":"; write_bool(out, done);
        out << ",\"steps\":" << int(std::lround(f[T_STEP])) << ",\"time_ms\":";
        write_number(out, f[T_TIME_MS]);
        out << ",\"peak_force_n\":"; write_number(out, f[T_PEAK_FORCE]);
        out << ",\"peak_depth_mm\":"; write_number(out, f[T_DEPTH_MM]);
        out << ",\"final_hold_ms\":"; write_number(out, f[T_HOLD_MS]);
        out << ",\"longest_hold_ms\":"; write_number(out, f[T_LONGEST_MS]);
        out << ",\"final_hold_progress\":"; write_number(out, f[T_HOLD_PROGRESS]);
        out << ",\"final_tilt_deg\":"; write_number(out, f[T_TILT_DEG]);
        out << ",\"bilateral\":"; write_bool(out, f[T_BILATERAL] > .5f);
        out << ",\"substage\":" << stage << ",\"frame_count\":" << (last + 1) << ",\"frames\":[";
        for (int s = 0; s <= last; ++s) {
            if (s) out << ',';
            write_frame(out, frame(row, s));
        }
        out << "]}";
    }
    out << "],\"aggregate\":{\"episodes\":" << agg.episodes << ",\"successes\":" << agg.success
        << ",\"unsafe\":" << agg.unsafe << ",\"timeouts\":" << agg.timeout
        << ",\"incomplete\":" << agg.incomplete << ",\"success_rate\":";
    write_number(out, agg.episodes ? double(agg.success) / agg.episodes : 0.0);
    out << ",\"unsafe_rate\":";
    write_number(out, agg.episodes ? double(agg.unsafe) / agg.episodes : 0.0);
    out << ",\"timeout_rate\":";
    write_number(out, agg.episodes ? double(agg.timeout) / agg.episodes : 0.0);
    out << ",\"mean_final_hold_ms\":";
    write_number(out, agg.episodes ? agg.hold / agg.episodes : 0.0);
    out << ",\"mean_peak_force_n\":";
    write_number(out, agg.episodes ? agg.peak / agg.episodes : 0.0);
    out << ",\"mean_peak_depth_mm\":";
    write_number(out, agg.episodes ? agg.depth / agg.episodes : 0.0);
    out << ",\"by_substage\":{\"approach\":";
    write_stage_aggregate(out, agg, 0);
    out << ",\"enveloping\":";
    write_stage_aggregate(out, agg, 1);
    out << "}}}" << std::endl;
    out.close();
    openarm::require(bool(out), "output write failed");

    std::cout << "{\"schema\":\"grasp-rollout/v1\",\"out\":";
    write_json_string(std::cout, opts.out);
    std::cout << ",\"rollouts\":" << agg.episodes << ",\"successes\":" << agg.success
              << ",\"unsafe\":" << agg.unsafe << ",\"timeouts\":" << agg.timeout
              << ",\"incomplete\":" << agg.incomplete << "}" << std::endl;
    return 0;
}
} // namespace grasp

int main(int argc, char **argv) try {
    using namespace grasp;
    return run(parse_options(argc, argv));
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
