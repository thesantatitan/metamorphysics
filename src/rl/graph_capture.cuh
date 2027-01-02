#pragma once
#include "learner.cuh"

namespace openarm {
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
} // namespace openarm
