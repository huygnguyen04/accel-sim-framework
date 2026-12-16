// CUDA port of Vortex tests/regression/bfs (level-synchronous, host-side frontier).
// One kernel launch per BFS level; each thread expands one frontier node.
// Integer + irregular memory only: every FP unit, the SFU and tensor cores stay
// idle, and node degree (0..5 edges) makes warps diverge. The frontier is small
// in the first and last levels, so most of the GPU idles between launches.
// Vortex default is 1024 nodes. NODES=1M here, the size of Rodinia's graph1MW input.
// (The first runs used 65536.)
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#ifndef NODES
#define NODES (1 << 20)
#endif
constexpr int MAX_EDGES = 5;  // per node, as in the Vortex test
constexpr int BS = 128;

struct Node {
    int starting;
    int no_of_edges;
};

__global__ void bfs_level(const Node *nodes, const int32_t *edges, const uint8_t *visit,
                          uint8_t *nextmask, const uint32_t *frontier, int32_t *cost,
                          uint32_t frontier_size) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= frontier_size) return;
    uint32_t v = frontier[tid];
    uint32_t end = nodes[v].starting + nodes[v].no_of_edges;
    int32_t cv = cost[v] + 1;
    for (uint32_t i = nodes[v].starting; i < end; ++i) {
        uint32_t nid = edges[i];
        if (!visit[nid]) {
            nextmask[nid] = 1;
            cost[nid] = cv;
        }
    }
}

int main() {
    // Random graph, generated exactly like the Vortex test (seed 50).
    srand(50);
    std::vector<Node> hnodes(NODES);
    std::vector<int32_t> hedges;
    for (int i = 0; i < NODES; ++i) {
        hnodes[i].starting = (int)hedges.size();
        int ne = rand() % (MAX_EDGES + 1);
        hnodes[i].no_of_edges = ne;
        for (int e = 0; e < ne; ++e) hedges.push_back((rand() % 100) % NODES);
    }
    // The Vortex generator draws destinations from rand() % 100, so only nodes
    // 0..99 are ever reached. Redraw over the whole graph for a real traversal.
    srand(51);
    for (auto &d : hedges) d = rand() % NODES;

    Node *nodes;
    int32_t *edges, *cost;
    uint8_t *visit, *nextmask;
    uint32_t *frontier;
    const size_t ne = hedges.size();
    CHECK(cudaMalloc(&nodes, NODES * sizeof(Node)));
    CHECK(cudaMalloc(&edges, ne * sizeof(int32_t)));
    CHECK(cudaMalloc(&cost, NODES * sizeof(int32_t)));
    CHECK(cudaMalloc(&visit, NODES));
    CHECK(cudaMalloc(&nextmask, NODES));
    CHECK(cudaMalloc(&frontier, NODES * sizeof(uint32_t)));

    std::vector<uint8_t> hvisit(NODES, 0), hnext(NODES);
    std::vector<int32_t> hcost(NODES, -1);
    std::vector<uint32_t> hfront{0};
    hvisit[0] = 1;
    hcost[0] = 0;
    CHECK(cudaMemcpy(nodes, hnodes.data(), NODES * sizeof(Node), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(edges, hedges.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(cost, hcost.data(), NODES * sizeof(int32_t), cudaMemcpyHostToDevice));

    int levels = 0;
    while (!hfront.empty()) {
        uint32_t fs = (uint32_t)hfront.size();
        CHECK(cudaMemcpy(frontier, hfront.data(), fs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(visit, hvisit.data(), NODES, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(nextmask, 0, NODES));
        bfs_level<<<(fs + BS - 1) / BS, BS>>>(nodes, edges, visit, nextmask, frontier, cost, fs);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(hnext.data(), nextmask, NODES, cudaMemcpyDeviceToHost));
        hfront.clear();
        for (uint32_t v = 0; v < NODES; ++v)
            if (hnext[v] && !hvisit[v]) {
                hvisit[v] = 1;
                hfront.push_back(v);
            }
        ++levels;
    }
    CHECK(cudaMemcpy(hcost.data(), cost, NODES * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // CPU reference BFS
    std::vector<int> ref(NODES, -1), q;
    ref[0] = 0;
    q.push_back(0);
    for (size_t h = 0; h < q.size(); ++h) {
        int u = q[h];
        for (int i = hnodes[u].starting; i < hnodes[u].starting + hnodes[u].no_of_edges; ++i)
            if (ref[hedges[i]] == -1) {
                ref[hedges[i]] = ref[u] + 1;
                q.push_back(hedges[i]);
            }
    }
    int errors = 0, reached = 0;
    for (int i = 0; i < NODES; ++i) {
        errors += hcost[i] != ref[i];
        reached += ref[i] >= 0;
    }
    if (errors) {
        printf("FAIL: %d cost mismatches\n", errors);
        return 1;
    }
    printf("PASS: bfs %d nodes, %zu edges, %d levels (kernel launches), %d reached\n",
           NODES, ne, levels, reached);
    CHECK(cudaFree(nodes));
    CHECK(cudaFree(edges));
    CHECK(cudaFree(cost));
    CHECK(cudaFree(visit));
    CHECK(cudaFree(nextmask));
    CHECK(cudaFree(frontier));
}
