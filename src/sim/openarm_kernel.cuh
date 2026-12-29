#pragma once
#include <cuda_runtime.h>
#include "openarm_c_api.h"
#include "openarm_model.h"

namespace openarm {
enum Stage { STAGE_0, STAGE_1, STAGE_2 };
enum Mode { IMPLICIT_PD, MIT };
enum Parameter {
    BREAKAWAY,
    RUNNING,
    SEAL_ANGLE,
    DAMPING,
    THREAD_MU,
    PAD_MU,
    TABLE_MU,
    CAP_MASS,
    TABLE_Z,
    GRAVITY,
    PARAM_COUNT
};
#define OPENARM_FIELDS(X)                                                                              \
    X(q, 18)                                                                                           \
    X(qd, 18) X(filtered_qd, 18) X(qdd, 18) X(fk, 126) X(target, 16) X(target_qd, 16) X(kp, 16)        \
        X(kd, 16) X(effort, 16) X(tau, 16) X(bottle_pose, 7) X(cap_pose, 7) X(bottle_vel, 6)           \
            X(cap_vel, 6) X(thread, 3) X(forces, 8) X(params, 10) X(diagnostics, 6)                    \
                X(contact_normals, 24) X(step_pad_vectors, 12)
struct Buffers {
    // Nonzero only for a launch with raw MCAP motor commands (including gravity).
    float wire_jaw_m_per_rad{};
#define FIELD(name, width) float *name;
    OPENARM_FIELDS(FIELD)
#undef FIELD
};
cudaError_t launch(Buffers b, int n, float dt, int stage, int mode, int steps, cudaStream_t stream);
cudaError_t initialize(Buffers b, int n, cudaStream_t stream);
} // namespace openarm
