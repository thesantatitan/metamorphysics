#pragma once
#include "mmp_ppo.h"
#include "openarm_task_mdp.cuh"
#include <algorithm>
#include <array>
#include <fstream>
#include <random>

namespace openarm {
using Net = mmp::Ppo;
using Vec = std::vector<float>;
inline void require(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

inline MmpPpoConfig config(int n, int t, int width, std::string precision,
                           int obs = OBS, int actions = ACTIONS) {
    auto c = mmp_ppo_config_default();
    c.num_envs = n;
    c.num_steps_per_env = t;
    c.obs_actor_dim = obs;
    c.obs_critic_dim = 0;
    c.act_dim = actions;
    auto dims = mmp_ppo_buffer_dims(obs, 0, actions);
    require(dims.obs_row == obs && (actions != ACTIONS || dims.act_row == ACTION_ROW), "mmp_ppo buffer ABI");
    c.num_actor_hidden = c.num_critic_hidden = 2;
    for (int j = 0; j < 2; j++)
        c.actor_hidden[j] = c.critic_hidden[j] = width;
    require(precision == "fp32" || precision == "tf32" || precision == "bf16", "precision");
    c.tf32 = precision != "fp32";
    c.bf16 = c.epi = precision == "bf16";
    c.streams = 1;
    c.gemm_api = 1;
    c.epochs = 2;
    c.minibatches = 4;
    c.learning_rate = 3e-4f;
    c.adaptive_lr = 0;
    c.obs_clip = 10;
    c.std_min = .05f;
    c.std_max = 2.f;
    return c;
}

// Native layout has padded tensors and input-major weights. The second half
// of the actor bias is the state-independent standard deviation.
struct Layout {
    long long offsets[12];
    int width, obs, actions;
    Layout(Net &net, const MmpPpoConfig &cfg) : width(cfg.actor_hidden[0]),
        obs(cfg.obs_actor_dim), actions(cfg.act_dim) {
        int d[16];
        mmp_ppo_dims(net.handle(), d);
        require(d[1] == obs && d[7] == cfg.bf16 && d[9] == 2 * actions && d[3] == actions &&
                    mmp_ppo_layout(net.handle(), offsets) == 12,
                "unexpected learner layout/precision");
    }
    int rows(int l) const { return l % 3 == 0 ? obs : width; }
    int cols(int l) const { return l == 2 ? 2 * actions : l == 5 ? 1 : width; }
    int w(int l) const { return offsets[2 * l]; }
    int b(int l) const { return offsets[2 * l + 1]; }
    Vec initial(int size, unsigned seed) const {
        Vec p(size, 0);
        std::mt19937 gen(seed);
        for (int l = 0; l < 6; l++) {
            float scale = 1.f / sqrtf(rows(l));
            std::uniform_real_distribution<float> draw(-scale, scale);
            for (int j = 0; j < (l == 2 ? actions : cols(l)); j++) {
                for (int k = 0; k < rows(l); k++)
                    p[w(l) + k * cols(l) + j] = draw(gen);
                p[b(l) + j] = draw(gen);
            }
        }
        std::fill_n(p.begin() + b(2) + actions, actions, .7f);
        return p;
    }
};
struct State {
    Vec p, m, v, norm;
    float step_lr[2]{};
    double count = 0;
    bool operator==(const State &other) const {
        return p == other.p && m == other.m && v == other.v && norm == other.norm && count == other.count &&
               step_lr[0] == other.step_lr[0] && step_lr[1] == other.step_lr[1];
    }
    explicit State(Net &net) : p(net.get_params()), m(p.size()), v(p.size()), norm() {
        int dims[16];
        mmp_ppo_dims(net.handle(), dims);
        norm.resize(3 * dims[0]);
        require(mmp_ppo_get_optim(net.handle(), m.data(), v.data(), step_lr) &&
                    mmp_ppo_get_norm(net.handle(), norm.data(), &count),
                "learner export");
    }
    void restore(Net &net) const {
        int dims[16];
        mmp_ppo_dims(net.handle(), dims);
        require(norm.size() == size_t(3 * dims[0]) && p.size() == size_t(net.num_params()), "state size");
        net.set_params(p);
        require(mmp_ppo_set_optim(net.handle(), m.data(), v.data(), step_lr) &&
                    mmp_ppo_set_norm(net.handle(), norm.data(), &count),
                "learner restore");
    }
    void widen(const Layout &src, const Layout &dest, int size, unsigned seed) {
        require(src.obs == dest.obs && src.actions == dest.actions && src.width < dest.width, "invalid growth");
        Vec enlarged = dest.initial(size, seed);
        auto transfer = [&](Vec &old, Vec new_data) {
            for (int l = 0; l < 6; l++) {
                // New units have random incoming weights and zero connections
                // into the existing function. Optimizer slots start at zero.
                for (int j = 0; j < src.cols(l); j++) {
                    new_data[dest.b(l) + j] = old[src.b(l) + j];
                    for (int k = 0; k < dest.rows(l); k++)
                        new_data[dest.w(l) + k * dest.cols(l) + j] =
                            k < src.rows(l) ? old[src.w(l) + k * src.cols(l) + j] : 0;
                }
            }
            old.swap(new_data);
        };
        transfer(p, std::move(enlarged));
        transfer(m, Vec(size));
        transfer(v, Vec(size));
    }
};
} // namespace openarm
