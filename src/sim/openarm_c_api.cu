#include "openarm_kernel.cuh"
#include <cstring>
#include <new>
using namespace openarm;
namespace {
struct Sim {
    int n;
    float dt;
    cudaStream_t stream{};
    Buffers b{};
    float *storage{};
};
constexpr int stride = 0
#define SIZE(name, width) +width
    OPENARM_FIELDS(SIZE)
#undef SIZE
    ;
} // namespace
extern "C" void *openarm_create(int n, float dt) {
    if (n < 1 || n > 10000000 || !(dt > 0 && dt <= .01f))
        return nullptr;
    auto s = new (std::nothrow) Sim{n, dt};
    if (!s)
        return nullptr;
    if (cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&s->storage, sizeof(float) * size_t(n) * stride) != cudaSuccess) {
        openarm_destroy(s);
        return nullptr;
    }
    float *p = s->storage;
#define ASSIGN(name, width)                                                                            \
    s->b.name = p;                                                                                     \
    p += size_t(n) * width;
    OPENARM_FIELDS(ASSIGN)
#undef ASSIGN
    if (openarm_reset(s) != 0 || openarm_sync(s) != 0) {
        openarm_destroy(s);
        return nullptr;
    }
    return s;
}
extern "C" int openarm_reset(void *ptr) {
    auto s = static_cast<Sim *>(ptr);
    if (!s)
        return cudaErrorInvalidValue;
    cudaError_t e = cudaMemsetAsync(s->storage, 0, sizeof(float) * size_t(s->n) * stride, s->stream);
    return e == cudaSuccess ? initialize(s->b, s->n, s->stream) : e;
}
extern "C" int openarm_width(const char *key) {
    if (!key)
        return 0;
#define WIDTH(name, width)                                                                             \
    if (!strcmp(key, #name))                                                                           \
        return width;
    OPENARM_FIELDS(WIDTH)
#undef WIDTH
    return 0;
}
extern "C" void *openarm_ptr(void *ptr, const char *key) {
    if (!ptr || !key)
        return nullptr;
    auto s = static_cast<Sim *>(ptr);
#define PTR(name, width)                                                                               \
    if (!strcmp(key, #name))                                                                           \
        return s->b.name;
    OPENARM_FIELDS(PTR)
#undef PTR
    return nullptr;
}
extern "C" void *openarm_stream(void *ptr) {
    return ptr ? static_cast<Sim *>(ptr)->stream : nullptr;
}
extern "C" int openarm_step(void *ptr, int stage, int mode, int steps) {
    auto s = static_cast<Sim *>(ptr);
    if (!s || stage < 0 || stage > 2 || mode < 0 || mode > 1 || steps < 1)
        return cudaErrorInvalidValue;
    return launch(s->b, s->n, s->dt, stage, mode, steps, s->stream);
}
extern "C" int openarm_replay_step(void *ptr, float dt, int steps, float jaw_m_per_rad) {
    auto s = static_cast<Sim *>(ptr);
    if (!s || !(dt > 0 && dt <= .01f) || steps < 1 || !isfinite(jaw_m_per_rad) || jaw_m_per_rad == 0)
        return cudaErrorInvalidValue;
    auto b = s->b;
    b.wire_jaw_m_per_rad = jaw_m_per_rad;
    return launch(b, s->n, dt, STAGE_2, MIT, steps, s->stream);
}
extern "C" int openarm_sync(void *ptr) {
    return ptr ? cudaStreamSynchronize(static_cast<Sim *>(ptr)->stream) : cudaErrorInvalidValue;
}
extern "C" int openarm_copy(void *ptr, const char *key, float *host, int upload) {
    auto s = static_cast<Sim *>(ptr);
    void *p = openarm_ptr(ptr, key);
    if (!p || !host)
        return cudaErrorInvalidValue;
    auto e = cudaMemcpyAsync(upload ? p : host, upload ? host : p,
                             sizeof(float) * size_t(s->n) * openarm_width(key),
                             upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, s->stream);
    return e == cudaSuccess ? openarm_sync(ptr) : e;
}
extern "C" void openarm_destroy(void *ptr) {
    auto s = static_cast<Sim *>(ptr);
    if (s) {
        if (s->stream)
            cudaStreamSynchronize(s->stream);
        if (s->storage)
            cudaFree(s->storage);
        if (s->stream)
            cudaStreamDestroy(s->stream);
        delete s;
    }
}
