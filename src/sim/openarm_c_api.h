#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// All fields are row-major [world, width], float32. Pointers live until destroy.
// Stage and mode are graph-capture parameters. step/reset enqueue on the owned stream.
void *openarm_create(int worlds, float dt);
int openarm_reset(void *sim);
void *openarm_ptr(void *sim, const char *name);
int openarm_width(const char *name);
void *openarm_stream(void *sim);
int openarm_step(void *sim, int stage, int mode, int steps);
// Stage 2 MIT from raw motor-radian commands held for steps * dt seconds.
int openarm_replay_step(void *sim, float dt, int steps, float jaw_m_per_rad);
int openarm_sync(void *sim);
int openarm_copy(void *sim, const char *name, float *host, int upload);
void openarm_destroy(void *sim);
#ifdef __cplusplus
}
#endif
