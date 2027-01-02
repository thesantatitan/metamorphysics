// Single-stream mmp_ppo rollout + update. See train_grasp.py for the bank format and logging.
#include "grasp_runner.cuh"
#include <chrono>
#include <iostream>

int main(int argc, char **argv) try {
    using namespace grasp;
    using namespace openarm;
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
