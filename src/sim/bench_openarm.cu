#include "fixture.h"
#include <algorithm>
#include <numeric>
using namespace fixture;
int main(int argc, char **argv) {
    const int ticks = argc > 1 ? std::atoi(argv[1]) : 10;
    const int runs = argc > 2 ? std::atoi(argv[2]) : 7;
    const int only = argc > 3 ? std::atoi(argv[3]) : 0;
    if (ticks < 1 || runs < 1)
        return 2;
    printf("stage,worlds,ticks,median_ms,world_ticks_s,loaded_worlds,checksum\n");
    for (int stage = 0; stage <= 2; stage++)
        for (int n : {64, 1024, 4096, 16384, 65536}) {
            if (only && n != only)
                continue;
            Batch b(n);
            auto stream = static_cast<cudaStream_t>(openarm_stream(b.s));
            cudaEvent_t begin, end;
            check(cudaEventCreate(&begin));
            check(cudaEventCreate(&end));
            b.grasp();
            b.step(stage, 0, ticks);
            check(openarm_sync(b.s));
            std::vector<float> times;
            for (int i = 0; i < runs; i++) {
                check(openarm_reset(b.s));
                b.grasp();
                check(cudaEventRecord(begin, stream));
                b.step(stage, 0, ticks);
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, begin, end));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            float ms = times[runs / 2];
            double checksum = 0;
            for (auto name : {"q", "qd", "cap_pose", "bottle_pose", "thread", "forces"}) {
                auto a = b.get(name);
                checksum = std::accumulate(a.begin(), a.end(), checksum);
            }
            auto f = b.get("forces");
            int loaded = 0;
            for (int i = 0; i < n; i++) {
                float *p = f.data() + 8 * i;
                loaded += (p[1] > 0 && p[3] > 0 && p[4] > 0 && p[6] > 0);
            }
            printf("%d,%d,%d,%.6f,%.0f,%d,%.9g\n", stage, n, ticks, ms, n * 1000. * ticks / ms, loaded,
                   checksum);
            fflush(stdout);
            check(cudaEventDestroy(begin));
            check(cudaEventDestroy(end));
        }
}
