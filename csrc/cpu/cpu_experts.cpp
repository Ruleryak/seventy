/*
 * Routed experts in host memory, computed on the CPU (decode steps of latent MoE layers).
 *
 * Each NUMA node holds one half of every expert, split along the expert's hidden dimension: up rows
 * [half * node, half * (node + 1)) and the same columns of down. Node n computes h_n = act(W1[rows of n] l) and its
 * partial y_n = W2[:, columns of n] h_n; the sum over the nodes is the expert output. The weights stay in their GGUF
 * blocks. The dot products are ggml's CPU kernels (llama.cpp, MIT, github.com/ggml-org/llama.cpp,
 * ggml/src/ggml-cpu), used through ggml's public CPU type traits (ggml_get_type_traits_cpu) of a libggml-cpu that
 * the caller names: activations are quantized to the kernel's vec_dot_type, as llama.cpp's CPU backend does.
 *
 * Threads: one worker per given CPU, pinned, in two node groups. Work items (expert row chunks) are taken from
 * atomic counters per node and phase, so that a slow thread delays only its own item.
 */
#include <dlfcn.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

typedef void (*FromFloat)(const float *x, void *y, int64_t k);
typedef void (*VecDot)(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc);

struct TypeTraitsCpu {
    FromFloat from_float;
    VecDot vec_dot;
    int vec_dot_type;
    int64_t nrows;
};

typedef const TypeTraitsCpu *(*GetTraits)(int type);
typedef size_t (*RowSize)(int type, int64_t ne);
typedef void (*CpuInit)(void);

constexpr int kNodes = 2;
constexpr int kUpChunk = 64;
constexpr int kDownChunk = 32;
constexpr int kMaxTokens = 64;
constexpr long kMpolBind = 2;

struct Kernels {
    GetTraits traits = nullptr;
    RowSize row_size = nullptr;
};

Kernels g_kernels;

struct Layer {
    int up_type = 0, down_type = 0, experts = 0, latent = 0, hidden = 0, half = 0;
    size_t up_row = 0, down_row_half = 0, up_expert = 0, down_expert = 0;
    float clamp = 0.0f;
    char *up[kNodes] = {nullptr, nullptr};
    char *down[kNodes] = {nullptr, nullptr};
    std::vector<uint8_t> present;
};

std::vector<Layer *> g_layers;

struct Group {
    int expert;
    int count;
    int tokens[kMaxTokens];
    float weights[kMaxTokens];
};

struct Job {
    Layer *layer = nullptr;
    int tokens = 0;
    int groups = 0;
    std::vector<Group> group;
    std::vector<char> qlat;
    size_t qlat_row = 0;
    std::vector<float> h[kNodes];
    std::vector<char> qh[kNodes];
    size_t qh_row = 0;
    std::vector<float> y[kNodes];
};

Job g_job;

struct alignas(64) NodeState {
    std::atomic<int> up_next{0};
    std::atomic<int> up_done{0};
    std::atomic<int> q_next{0};
    std::atomic<int> q_done{0};
    std::atomic<int> down_next{0};
    std::atomic<int> down_done{0};
};

NodeState g_node[kNodes];
std::atomic<int> g_generation{0};
std::atomic<int> g_finished{0};
std::atomic<bool> g_stop{false};
int g_workers[kNodes] = {0, 0};

void pin_to(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

char *alloc_on_node(size_t bytes, int node) {
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    unsigned long mask = 1UL << node;
    if (node >= 0 && syscall(SYS_mbind, p, bytes, kMpolBind, &mask, 64, 0) != 0) {
        munmap(p, bytes);
        return nullptr;
    }
    return static_cast<char *>(p);
}

float activation(float v, float clamp) {
    if (clamp > 0.0f) v = clamp * std::tanh(v / clamp);
    return v > 0.0f ? v * v : 0.0f;
}

void wait_count(std::atomic<int> &counter, int target) {
    while (counter.load(std::memory_order_acquire) < target) _mm_pause();
}

void run_node_part(int node) {
    Job &job = g_job;
    Layer &L = *job.layer;
    NodeState &st = g_node[node];
    const TypeTraitsCpu *tu = g_kernels.traits(L.up_type);
    const TypeTraitsCpu *td = g_kernels.traits(L.down_type);
    const TypeTraitsCpu *tq = g_kernels.traits(td->vec_dot_type);
    int up_chunks = L.half / kUpChunk;
    int up_items = job.groups * up_chunks;
    for (int item = st.up_next.fetch_add(1); item < up_items; item = st.up_next.fetch_add(1)) {
        const Group &g = job.group[item / up_chunks];
        int r0 = (item % up_chunks) * kUpChunk;
        const char *base = L.up[node] + static_cast<size_t>(g.expert) * L.up_expert;
        float *h = job.h[node].data() + static_cast<size_t>(item / up_chunks) * kMaxTokens * L.half;
        for (int r = r0; r < r0 + kUpChunk; r++) {
            const char *row = base + static_cast<size_t>(r) * L.up_row;
            for (int t = 0; t < g.count; t++) {
                float s;
                tu->vec_dot(L.latent, &s, 0, row, 0, job.qlat.data() + g.tokens[t] * job.qlat_row, 0, 1);
                h[static_cast<size_t>(t) * L.half + r] = activation(s, L.clamp);
            }
        }
        st.up_done.fetch_add(1, std::memory_order_release);
    }
    wait_count(st.up_done, up_items);
    int pairs = 0;
    for (int gi = 0; gi < job.groups; gi++) pairs += job.group[gi].count;
    std::vector<std::pair<int, int>> order;
    order.reserve(pairs);
    for (int gi = 0; gi < job.groups; gi++)
        for (int t = 0; t < job.group[gi].count; t++) order.emplace_back(gi, t);
    for (int item = st.q_next.fetch_add(1); item < pairs; item = st.q_next.fetch_add(1)) {
        int gi = order[item].first, t = order[item].second;
        const float *h = job.h[node].data() + (static_cast<size_t>(gi) * kMaxTokens + t) * L.half;
        char *q = job.qh[node].data() + (static_cast<size_t>(gi) * kMaxTokens + t) * job.qh_row;
        tq->from_float(h, q, L.half);
        st.q_done.fetch_add(1, std::memory_order_release);
    }
    wait_count(st.q_done, pairs);
    int down_items = (L.latent + kDownChunk - 1) / kDownChunk;
    float *y = job.y[node].data();
    for (int item = st.down_next.fetch_add(1); item < down_items; item = st.down_next.fetch_add(1)) {
        int r0 = item * kDownChunk, r1 = r0 + kDownChunk < L.latent ? r0 + kDownChunk : L.latent;
        for (int gi = 0; gi < job.groups; gi++) {
            const Group &g = job.group[gi];
            const char *base = L.down[node] + static_cast<size_t>(g.expert) * L.down_expert;
            for (int r = r0; r < r1; r++) {
                const char *row = base + static_cast<size_t>(r) * L.down_row_half;
                for (int t = 0; t < g.count; t++) {
                    float s;
                    const char *q = job.qh[node].data() + (static_cast<size_t>(gi) * kMaxTokens + t) * job.qh_row;
                    td->vec_dot(L.half, &s, 0, row, 0, q, 0, 1);
                    y[static_cast<size_t>(g.tokens[t]) * L.latent + r] += g.weights[t] * s;
                }
            }
        }
        st.down_done.fetch_add(1, std::memory_order_release);
    }
}

void worker_main(int node, int cpu) {
    pin_to(cpu);
    int seen = 0;
    int idle_spins = 0;
    while (!g_stop.load(std::memory_order_relaxed)) {
        int gen = g_generation.load(std::memory_order_acquire);
        if (gen == seen) {
            if (++idle_spins > (1 << 20)) {
                struct timespec ts = {0, 50000};
                nanosleep(&ts, nullptr);
            } else {
                _mm_pause();
            }
            continue;
        }
        idle_spins = 0;
        seen = gen;
        run_node_part(node);
        g_finished.fetch_add(1, std::memory_order_acq_rel);
    }
}

float half_to_float(uint16_t h) { return _cvtsh_ss(h); }

double now_seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct Stats {
    bool on = getenv("SEVENTY_CPU_EXPERTS_STATS") != nullptr;
    long calls = 0, picks = 0;
    double busy = 0.0, gaps = 0.0, last_end = 0.0;
};

Stats g_stats;

}  // namespace

extern "C" {

/* Load ggml's CPU kernels from the libggml-cpu at ggml_cpu_path and start the workers: cpus0 (count n0) on NUMA
   node 0 and cpus1 (count n1) on node 1. Returns 0, or -1 if the library or its symbols are missing. */
__attribute__((visibility("default"))) int seventy_cpu_experts_init(const char *ggml_cpu_path, const int *cpus0,
                                                                     int n0, const int *cpus1, int n1) {
    if (g_kernels.traits) return 0;
    void *lib = dlopen(ggml_cpu_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "seventy cpu experts: %s\n", dlerror());
        return -1;
    }
    auto init = reinterpret_cast<CpuInit>(dlsym(lib, "ggml_cpu_init"));
    g_kernels.traits = reinterpret_cast<GetTraits>(dlsym(lib, "ggml_get_type_traits_cpu"));
    g_kernels.row_size = reinterpret_cast<RowSize>(dlsym(lib, "ggml_row_size"));
    if (!init || !g_kernels.traits || !g_kernels.row_size) {
        fprintf(stderr, "seventy cpu experts: ggml symbols missing in %s\n", ggml_cpu_path);
        g_kernels = Kernels();
        return -1;
    }
    init();
    g_workers[0] = n0;
    g_workers[1] = n1;
    for (int i = 0; i < n0; i++) std::thread(worker_main, 0, cpus0[i]).detach();
    for (int i = 0; i < n1; i++) std::thread(worker_main, 1, cpus1[i]).detach();
    return 0;
}

/* Add a layer of `experts` experts (up: hidden x latent of GGUF type up_type, down: latent x hidden of down_type)
   with the activation clamp (0: plain squared ReLU). Returns the layer id, or -1 if the sizes do not split in two
   halves of whole blocks or the memory is not available. */
__attribute__((visibility("default"))) int seventy_cpu_experts_add_layer(int up_type, int down_type, int experts,
                                                                          int latent, int hidden, float clamp) {
    auto *L = new Layer();
    L->up_type = up_type;
    L->down_type = down_type;
    L->experts = experts;
    L->latent = latent;
    L->hidden = hidden;
    L->half = hidden / 2;
    L->clamp = clamp;
    L->up_row = g_kernels.row_size(up_type, latent);
    L->down_row_half = g_kernels.row_size(down_type, L->half);
    if (2 * L->down_row_half != g_kernels.row_size(down_type, hidden) || L->half % kUpChunk) {
        delete L;
        return -1;
    }
    L->up_expert = L->up_row * L->half;
    L->down_expert = L->down_row_half * latent;
    L->present.assign(experts, 0);
    for (int n = 0; n < kNodes; n++) {
        L->up[n] = alloc_on_node(L->up_expert * experts, n);
        L->down[n] = alloc_on_node(L->down_expert * experts, n);
        if (!L->up[n] || !L->down[n]) {
            delete L;
            return -1;
        }
    }
    g_layers.push_back(L);
    return static_cast<int>(g_layers.size()) - 1;
}

/* Copy expert e of a layer from its GGUF rows: up (hidden rows of the up type over latent values) and down
   (latent rows of the down type over hidden values), each contiguous. Returns 0. */
__attribute__((visibility("default"))) int seventy_cpu_experts_load(int layer, int e, const void *up,
                                                                     const void *down) {
    Layer &L = *g_layers[layer];
    const char *u = static_cast<const char *>(up);
    const char *d = static_cast<const char *>(down);
    size_t down_row = 2 * L.down_row_half;
    for (int n = 0; n < kNodes; n++) {
        memcpy(L.up[n] + static_cast<size_t>(e) * L.up_expert, u + n * L.up_expert, L.up_expert);
        char *dst = L.down[n] + static_cast<size_t>(e) * L.down_expert;
        for (int r = 0; r < L.latent; r++)
            memcpy(dst + r * L.down_row_half, d + r * down_row + n * L.down_row_half, L.down_row_half);
    }
    L.present[e] = 1;
    return 0;
}

static int seventy_cpu_experts_compute(int layer, int tokens, int k, const uint16_t *latent, const int32_t *ids,
                                        const float *weights, float *y);

/* The routed experts in host memory for `tokens` tokens: latent FP16 [tokens, latent], ids int32 and weights FP32
   [tokens, k]. Picks of experts that the layer does not hold are skipped. Writes y FP32 [tokens, latent] (the
   weighted sum of the host experts' outputs). Returns the number of host picks. */
__attribute__((visibility("default"))) int seventy_cpu_experts_run(int layer, int tokens, int k,
                                                                    const uint16_t *latent, const int32_t *ids,
                                                                    const float *weights, float *y) {
    double started = g_stats.on ? now_seconds() : 0.0;
    int done = seventy_cpu_experts_compute(layer, tokens, k, latent, ids, weights, y);
    if (g_stats.on) {
        double ended = now_seconds();
        if (g_stats.last_end > 0.0 && started - g_stats.last_end < 0.5) g_stats.gaps += started - g_stats.last_end;
        g_stats.last_end = ended;
        g_stats.busy += ended - started;
        g_stats.calls++;
        g_stats.picks += done;
        if (g_stats.calls % 2800 == 0) {
            fprintf(stderr, "seventy cpu experts: %ld calls, %.1f picks per call, %.0f us in the CPU and %.0f us between "
                    "calls per call\n", g_stats.calls, double(g_stats.picks) / g_stats.calls,
                    1e6 * g_stats.busy / g_stats.calls, 1e6 * g_stats.gaps / g_stats.calls);
            g_stats = Stats();
        }
    }
    return done;
}

static int seventy_cpu_experts_compute(int layer, int tokens, int k, const uint16_t *latent, const int32_t *ids,
                                        const float *weights, float *y) {
    Layer &L = *g_layers[layer];
    Job &job = g_job;
    job.layer = &L;
    job.tokens = tokens;
    job.groups = 0;
    if (static_cast<int>(job.group.size()) < tokens * k) job.group.resize(tokens * k);
    std::vector<int> slot(L.experts, -1);
    int picks = 0;
    for (int t = 0; t < tokens; t++)
        for (int j = 0; j < k; j++) {
            int e = ids[t * k + j];
            if (e < 0 || e >= L.experts || !L.present[e]) continue;
            if (slot[e] < 0) {
                slot[e] = job.groups;
                job.group[job.groups].expert = e;
                job.group[job.groups].count = 0;
                job.groups++;
            }
            Group &g = job.group[slot[e]];
            g.tokens[g.count] = t;
            g.weights[g.count] = weights[t * k + j];
            g.count++;
            picks++;
        }
    memset(y, 0, sizeof(float) * tokens * L.latent);
    if (!picks) return 0;
    const TypeTraitsCpu *tu = g_kernels.traits(L.up_type);
    const TypeTraitsCpu *tq = g_kernels.traits(tu->vec_dot_type);
    job.qlat_row = g_kernels.row_size(tu->vec_dot_type, L.latent);
    job.qlat.resize(job.qlat_row * tokens);
    std::vector<float> row(L.latent);
    for (int t = 0; t < tokens; t++) {
        for (int i = 0; i < L.latent; i++) row[i] = half_to_float(latent[t * L.latent + i]);
        tq->from_float(row.data(), job.qlat.data() + t * job.qlat_row, L.latent);
    }
    const TypeTraitsCpu *td = g_kernels.traits(L.down_type);
    job.qh_row = g_kernels.row_size(td->vec_dot_type, L.half);
    for (int n = 0; n < kNodes; n++) {
        job.h[n].resize(static_cast<size_t>(job.groups) * kMaxTokens * L.half);
        job.qh[n].resize(static_cast<size_t>(job.groups) * kMaxTokens * job.qh_row);
        job.y[n].assign(static_cast<size_t>(tokens) * L.latent, 0.0f);
        g_node[n].up_next.store(0);
        g_node[n].up_done.store(0);
        g_node[n].q_next.store(0);
        g_node[n].q_done.store(0);
        g_node[n].down_next.store(0);
        g_node[n].down_done.store(0);
    }
    g_finished.store(0);
    g_generation.fetch_add(1, std::memory_order_acq_rel);
    wait_count(g_finished, g_workers[0] + g_workers[1]);
    for (size_t i = 0; i < static_cast<size_t>(tokens) * L.latent; i++) y[i] = job.y[0][i] + job.y[1][i];
    return picks;
}

/* The CUDA host-function form of seventy_cpu_experts_run (cudaLaunchHostFunc): args points to
   {int layer, int tokens, int k, const uint16_t *latent, const int32_t *ids, const float *weights, float *y}. */
struct HostJob {
    int layer, tokens, k;
    const uint16_t *latent;
    const int32_t *ids;
    const float *weights;
    float *y;
};

__attribute__((visibility("default"))) void seventy_cpu_experts_host_fn(void *args) {
    auto *a = static_cast<HostJob *>(args);
    seventy_cpu_experts_run(a->layer, a->tokens, a->k, a->latent, a->ids, a->weights, a->y);
}

/* Stop the workers (they leave their loop; the threads are detached). */
__attribute__((visibility("default"))) void seventy_cpu_experts_shutdown(void) { g_stop.store(true); }

}
