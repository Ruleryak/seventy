/*
 * Routed experts in host memory, computed on the CPU (decode steps of latent MoE layers). Built twice from this
 * source: libseventy_cpu.so (AVX-512) and libseventy_cpu_avx2.so (AVX2, FMA, F16C, BMI2).
 *
 * The experts are in their GGUF rows, one expert after the other ([slots][rows][row bytes] per projection), so that
 * the GPU kernels can read them too (page-locked, through pointer tables). Each NUMA node holds one half of the rows
 * of every expert: up rows [hidden / 2 * n, hidden / 2 * (n + 1)) and down rows [latent / 2 * n, latent / 2 * (n + 1))
 * on node n (first touch by a thread of the node with the MPOL_BIND policy of that node, so that the kernel frees
 * page cache there instead of placing the page on the other node; after loading, the regions get the MPOL_BIND policy
 * of both nodes, which keeps automatic NUMA balancing away from them and moves no page). Node n computes its half of
 * the hidden values h = act(W1 l); after both nodes are done, it computes its half of the output rows y = W2 h. On a
 * host with one NUMA node with CPUs, its CPUs make both node groups and the memory gets no policy. The decoders are
 * in csrc/cpu/cpu_quants.h.
 *
 * Numerics follow the exact GPU kernels: the FP16 activations become FP32 without rounding, each run of 32 weights is
 * decoded to the dequantized FP32 weights s q - m, and the products add up in FP32 (only the order of the sums
 * differs from the GPU). The hidden values are rounded to FP16 as on the GPU: mode 0 (the GGUF kernels) rounds the up
 * product, applies the clamped squared ReLU in FP32 and rounds again; mode 1 (the NVFP4 kernels) applies it to the
 * FP32 product and rounds once. The clamped squared ReLU uses the GPU's formula (tanh_fast in csrc/common.cuh) with
 * the exact expf and division of the host.
 *
 * Rows do not depend on the step: the dot products of a row do not depend on the other rows of the call, and the
 * output of a row is the sum of its weighted pick products in the order of its own picks (the order of the GPU's
 * latent sum). Thus a token gets the same bits in a step of one row per sequence and in a speculative verify step of
 * several rows, and the step choice of the engine does not change the tokens.
 *
 * Threads: one worker per given CPU, pinned, in two node groups. Work items (expert row chunks) are taken from atomic
 * counters per node and phase, so that a slow thread delays only its own item.
 */
#include "cpu_quants.h"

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

using namespace seventy_cpu;

constexpr int kNodes = 2;
constexpr int kUpChunk = 64;
constexpr int kDownChunk = 16;
constexpr int kMaxTokens = 64;
constexpr long kMpolBind = 2;

typedef void (*DotFn)(const uint8_t *row, int k, const float *const *x, int tokens, float *out);

template <class T, int N>
void dot_n(const uint8_t *row, int k, const float *const *x, float *out) {
    V16 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = v16_zero();
    const int blocks = k / T::kValues;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t *blk = row + static_cast<size_t>(b) * T::kBytes;
        for (int r = 0; r < T::kValues / 32; ++r) {
            const int off = b * T::kValues + 32 * r;
            if constexpr (T::kOneScale) {
                Run run;
                T::decode(blk, r, run);
                const V16 q0 = v16_from_i8(_mm256_castsi256_si128(run.q));
                const V16 q1 = v16_from_i8(_mm256_extracti128_si256(run.q, 1));
                const V16 s = v16_set1(run.s[0]);
                for (int t = 0; t < N; ++t) {
                    const V16 sum = v16_fmadd(q1, v16_load(x[t] + off + 16), v16_mul(q0, v16_load(x[t] + off)));
                    acc[t] = v16_fmadd(s, sum, acc[t]);
                }
            } else {
                V16 w0, w1;
                Weights<T>::get(blk, r, w0, w1);
                for (int t = 0; t < N; ++t) {
                    acc[t] = v16_fmadd(w0, v16_load(x[t] + off), acc[t]);
                    acc[t] = v16_fmadd(w1, v16_load(x[t] + off + 16), acc[t]);
                }
            }
        }
    }
    for (int t = 0; t < N; ++t) out[t] = v16_sum(acc[t]);
}

template <class T>
void dot_rows(const uint8_t *row, int k, const float *const *x, int tokens, float *out) {
    int t = 0;
    for (; t + 4 <= tokens; t += 4) dot_n<T, 4>(row, k, x + t, out + t);
    switch (tokens - t) {
        case 3: dot_n<T, 3>(row, k, x + t, out + t); break;
        case 2: dot_n<T, 2>(row, k, x + t, out + t); break;
        case 1: dot_n<T, 1>(row, k, x + t, out + t); break;
        default: break;
    }
}

struct TypeInfo {
    int id;
    int values;
    int bytes;
    DotFn dot;
};

template <class T>
constexpr TypeInfo info(int id) {
    return {id, T::kValues, T::kBytes, &dot_rows<T>};
}

const TypeInfo kTypes[] = {
    info<Q8_0>(8),     info<Q2_K>(10),    info<Q3_K>(11),   info<Q4_K>(12),   info<Q5_K>(13),
    info<Q6_K>(14),    info<IQ2_XXS>(16), info<IQ2_XS>(17), info<IQ3_XXS>(18), info<IQ1_S>(19),
    info<IQ4_NL>(20),  info<IQ3_S>(21),   info<IQ2_S>(22),  info<IQ4_XS>(23), info<IQ1_M>(29),
    info<MXFP4>(39),
};

const TypeInfo *find_type(int id) {
    for (const TypeInfo &t : kTypes)
        if (t.id == id) return &t;
    return nullptr;
}

struct Layer {
    const TypeInfo *up_type = nullptr, *down_type = nullptr;
    int experts = 0, slots = 0, held = 0, latent = 0, hidden = 0, half = 0, mode = 0;
    size_t up_row = 0, down_row = 0, up_expert = 0, down_expert = 0;
    float clamp = 0.0f, inv_clamp = 0.0f;
    char *up = nullptr;
    char *down = nullptr;
    std::vector<int> slot_of;
};

std::vector<Layer *> g_layers;

struct Group {
    int slot;
    int count;
    int offset;
    int tokens[kMaxTokens];
    float weights[kMaxTokens];
};

/* A layer call. pick [tokens, k]: the pick index (group offset + place in the group) of each pick, or -1 for a pick
   of an expert that the layer does not hold. d: the weighted down products of the picks, one block of picks x
   kDownChunk values per down item (written and summed by that item only). */
struct Job {
    Layer *layer = nullptr;
    int tokens = 0;
    int k = 0;
    int picks = 0;
    int groups = 0;
    std::vector<Group> group;
    std::vector<int> pick;
    std::vector<float> x;
    std::vector<float> h;
    std::vector<float> d;
};

Job g_job;

struct alignas(64) NodeState {
    std::atomic<int> up_next{0};
    std::atomic<int> up_done{0};
    std::atomic<int> down_next{0};
};

NodeState g_node[kNodes];
std::atomic<int> g_generation{0};
std::atomic<int> g_finished{0};
std::atomic<bool> g_stop{false};
int g_workers[kNodes] = {0, 0};
int g_numa[kNodes] = {-1, -1};
std::vector<int> g_cpus[kNodes];
bool g_started = false;
float *g_y = nullptr;

/* Pin the calling thread to one CPU: sched_setaffinity with pid 0 (glibc 2.3.4). Built on glibc 2.34 or later,
   pthread_setaffinity_np would need glibc 2.34, more than the wheel tag manylinux_2_28 allows. */
void pin_to(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

char *alloc_region(size_t bytes) {
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<char *>(p);
}

/* The NUMA node mask of the node groups that have a NUMA node (g_numa), or 0. */
unsigned long numa_mask() {
    unsigned long mask = 0;
    for (int n = 0; n < kNodes; n++)
        if (g_numa[n] >= 0) mask |= 1UL << g_numa[n];
    return mask;
}

void bind_both_nodes(void *p, size_t bytes) {
    unsigned long mask = numa_mask();
    if (mask) syscall(SYS_mbind, p, bytes, kMpolBind, &mask, 64, 0);
}

float tanh_gpu_formula(float u) {
    const float a = fabsf(u);
    const float u2 = u * u;
    const float small = u * fmaf(u2, fmaf(u2, fmaf(u2, -0.053968254f, 0.133333333f), -0.333333333f), 1.0f);
    const float big = 1.0f - 2.0f / (expf(2.0f * a) + 1.0f);
    return a < 0.25f ? small : copysignf(big, u);
}

float round_half(float v) { return _cvtsh_ss(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT)); }

float hidden_value(float v, const Layer &L) {
    if (L.mode == 0) v = round_half(v);
    const float c = L.clamp > 0.0f ? L.clamp * tanh_gpu_formula(v * L.inv_clamp) : v;
    const float r = fmaxf(c, 0.0f);
    return round_half(r * r);
}

void wait_count(std::atomic<int> &counter, int target) {
    while (counter.load(std::memory_order_acquire) < target) _mm_pause();
}

void up_item(const Job &job, const Layer &L, int node, int item, const float **xs, float *out) {
    const int up_chunks = L.half / kUpChunk;
    const int gi = item / up_chunks;
    const Group &g = job.group[gi];
    const int r0 = L.half * node + (item % up_chunks) * kUpChunk;
    const char *base = L.up + static_cast<size_t>(g.slot) * L.up_expert;
    float *h = const_cast<float *>(job.h.data()) + static_cast<size_t>(g.offset) * L.hidden;
    for (int t = 0; t < g.count; t++) xs[t] = job.x.data() + static_cast<size_t>(g.tokens[t]) * L.latent;
    for (int r = r0; r < r0 + kUpChunk; r++) {
        const uint8_t *row = reinterpret_cast<const uint8_t *>(base + static_cast<size_t>(r) * L.up_row);
        L.up_type->dot(row, L.latent, xs, g.count, out);
        for (int t = 0; t < g.count; t++) h[static_cast<size_t>(t) * L.hidden + r] = hidden_value(out[t], L);
    }
}

/* The down items of one node: chunks of kDownChunk output rows of the node's half. */
int down_items(const Layer &L) { return (L.latent / kNodes + kDownChunk - 1) / kDownChunk; }

/* Output rows [r0, r1) of every token: first the weighted down products of all picks (job.d, the item's block), then
   each token's sum over its own picks in their order (job.pick), so that a token's sum does not depend on the order
   in which the other tokens of the call bring up the experts. */
void down_item(const Job &job, const Layer &L, int node, int item, const float **xs, float *out) {
    const int rows = L.latent / kNodes;
    const int r0 = rows * node + item * kDownChunk;
    const int r1 = r0 + kDownChunk < rows * (node + 1) ? r0 + kDownChunk : rows * (node + 1);
    const size_t block = static_cast<size_t>(node * down_items(L) + item) * job.picks * kDownChunk;
    float *d = const_cast<float *>(job.d.data()) + block;
    for (int gi = 0; gi < job.groups; gi++) {
        const Group &g = job.group[gi];
        const char *base = L.down + static_cast<size_t>(g.slot) * L.down_expert;
        const float *h = job.h.data() + static_cast<size_t>(g.offset) * L.hidden;
        for (int t = 0; t < g.count; t++) xs[t] = h + static_cast<size_t>(t) * L.hidden;
        for (int r = r0; r < r1; r++) {
            const uint8_t *row = reinterpret_cast<const uint8_t *>(base + static_cast<size_t>(r) * L.down_row);
            L.down_type->dot(row, L.hidden, xs, g.count, out);
            for (int t = 0; t < g.count; t++)
                d[static_cast<size_t>(g.offset + t) * kDownChunk + (r - r0)] = g.weights[t] * out[t];
        }
    }
    const int n = r1 - r0;
    for (int t = 0; t < job.tokens; t++) {
        float sum[kDownChunk] = {};
        const int *picks = job.pick.data() + static_cast<size_t>(t) * job.k;
        for (int j = 0; j < job.k; j++) {
            if (picks[j] < 0) continue;
            const float *p = d + static_cast<size_t>(picks[j]) * kDownChunk;
            for (int i = 0; i < n; i++) sum[i] += p[i];
        }
        float *y = g_y + static_cast<size_t>(t) * L.latent + r0;
        for (int i = 0; i < n; i++) y[i] = sum[i];
    }
}

/* A worker's part of a layer call: the up items of its node, then those left on the other node (taken from its
   counter: a node whose workers lag, for example preempted by other processes, does not hold up the call), then,
   after both nodes' up items, the down items in the same order. Each item is taken once (atomic counters). */
void run_node_part(int node) {
    Job &job = g_job;
    Layer &L = *job.layer;
    const int up_items = job.groups * (L.half / kUpChunk);
    const int downs = down_items(L);
    const float *xs[kMaxTokens];
    float out[kMaxTokens];
    for (int k = 0; k < kNodes; k++) {
        const int n = (node + k) % kNodes;
        NodeState &st = g_node[n];
        for (int item = st.up_next.fetch_add(1); item < up_items; item = st.up_next.fetch_add(1)) {
            up_item(job, L, n, item, xs, out);
            st.up_done.fetch_add(1, std::memory_order_release);
        }
    }
    for (int n = 0; n < kNodes; n++) wait_count(g_node[n].up_done, up_items);
    for (int k = 0; k < kNodes; k++) {
        const int n = (node + k) % kNodes;
        NodeState &st = g_node[n];
        for (int item = st.down_next.fetch_add(1); item < downs; item = st.down_next.fetch_add(1))
            down_item(job, L, n, item, xs, out);
    }
}

/* A worker: spins while layer calls come (about 40 ms after the last one), then sleeps between checks, 50 us at
   first and twice as long each time up to 2 ms, so that an idle engine keeps the cores free. */
void worker_main(int node, int cpu) {
    pin_to(cpu);
    int seen = 0;
    int idle_spins = 0;
    long sleep_ns = 50000;
    while (!g_stop.load(std::memory_order_relaxed)) {
        int gen = g_generation.load(std::memory_order_acquire);
        if (gen == seen) {
            if (++idle_spins > (1 << 20)) {
                struct timespec ts = {0, sleep_ns};
                nanosleep(&ts, nullptr);
                sleep_ns = sleep_ns < 2000000 ? 2 * sleep_ns : 2000000;
            } else {
                _mm_pause();
            }
            continue;
        }
        idle_spins = 0;
        sleep_ns = 50000;
        seen = gen;
        run_node_part(node);
        g_finished.fetch_add(1, std::memory_order_acq_rel);
    }
}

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

/* A layer call on the workers. The picks of held experts make one group per expert (in the order in which the
   tokens bring up the experts), each with its tokens in token order; job.pick keeps the place of each pick, so that
   down_item sums each token's picks in their own order. */
int compute(int layer, int tokens, int k, const uint16_t *latent, const int32_t *ids, const float *weights, float *y) {
    Layer &L = *g_layers[layer];
    Job &job = g_job;
    job.layer = &L;
    job.tokens = tokens;
    job.k = k;
    job.groups = 0;
    if (static_cast<int>(job.group.size()) < tokens * k) job.group.resize(tokens * k);
    job.pick.assign(static_cast<size_t>(tokens) * k, -1);
    std::vector<int> slot(L.experts, -1);
    int picks = 0;
    for (int i = 0; i < tokens * k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= L.experts || L.slot_of[e] < 0) continue;
        if (slot[e] < 0) {
            slot[e] = job.groups;
            job.group[job.groups].slot = L.slot_of[e];
            job.group[job.groups].count = 0;
            job.groups++;
        }
        job.group[slot[e]].count++;
        picks++;
    }
    memset(y, 0, sizeof(float) * tokens * L.latent);
    if (!picks) return 0;
    for (int gi = 0, offset = 0; gi < job.groups; gi++) {
        job.group[gi].offset = offset;
        offset += job.group[gi].count;
        job.group[gi].count = 0;
    }
    for (int i = 0; i < tokens * k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= L.experts || L.slot_of[e] < 0) continue;
        Group &g = job.group[slot[e]];
        job.pick[i] = g.offset + g.count;
        g.tokens[g.count] = i / k;
        g.weights[g.count] = weights[i];
        g.count++;
    }
    job.picks = picks;
    job.x.resize(static_cast<size_t>(tokens) * L.latent);
    for (size_t i = 0; i < job.x.size(); i++) job.x[i] = _cvtsh_ss(latent[i]);
    job.h.resize(static_cast<size_t>(picks) * L.hidden);
    job.d.resize(static_cast<size_t>(kNodes) * down_items(L) * picks * kDownChunk);
    g_y = y;
    for (int n = 0; n < kNodes; n++) {
        g_node[n].up_next.store(0);
        g_node[n].up_done.store(0);
        g_node[n].down_next.store(0);
    }
    g_finished.store(0);
    g_generation.fetch_add(1, std::memory_order_acq_rel);
    wait_count(g_finished, g_workers[0] + g_workers[1]);
    return picks;
}

}  // namespace

extern "C" {

/* Start the workers of the two node groups: cpus0 (count n0) and cpus1 (count n1). numa0 and numa1: the NUMA node
   (0 to 63) of each group, whose half of every expert goes to that node's memory, or -1 (no memory policy: a host
   with one NUMA node with CPUs, whose CPUs make both groups). Returns 0, or -1 without workers (n0 + n1 < 1) or
   with a NUMA node out of range. */
__attribute__((visibility("default"))) int seventy_cpu_experts_init(const int *cpus0, int n0, int numa0,
                                                                     const int *cpus1, int n1, int numa1) {
    if (n0 < 0 || n1 < 0 || n0 + n1 < 1 || numa0 < -1 || numa0 > 63 || numa1 < -1 || numa1 > 63) return -1;
    if (g_started) return 0;
    g_workers[0] = n0;
    g_workers[1] = n1;
    g_numa[0] = numa0;
    g_numa[1] = numa1;
    g_cpus[0].assign(cpus0, cpus0 + n0);
    g_cpus[1].assign(cpus1, cpus1 + n1);
    for (int i = 0; i < n0; i++) std::thread(worker_main, 0, cpus0[i]).detach();
    for (int i = 0; i < n1; i++) std::thread(worker_main, 1, cpus1[i]).detach();
    g_started = true;
    return 0;
}

/* Whether the CPU kernels have GGUF type type_id. */
__attribute__((visibility("default"))) int seventy_cpu_experts_has_type(int type_id) {
    return find_type(type_id) != nullptr;
}

/* Add a layer of `experts` experts (up: hidden x latent of GGUF type up_type, down: latent x hidden of down_type)
   with room for `slots` of them in host memory, the activation clamp (0: plain squared ReLU) and the rounding mode
   (0: GGUF kernels, 1: NVFP4 kernels). Returns the layer id, or -1 if a type is missing, the sizes do not split in
   two halves of whole blocks or the memory is not available. */
__attribute__((visibility("default"))) int seventy_cpu_experts_add_layer(int up_type, int down_type, int experts,
                                                                          int slots, int latent, int hidden,
                                                                          float clamp, int mode) {
    const TypeInfo *tu = find_type(up_type), *td = find_type(down_type);
    if (!tu || !td || hidden % 2 || latent % 2 || latent % tu->values || hidden % td->values || (hidden / 2) % kUpChunk)
        return -1;
    auto *L = new Layer();
    L->up_type = tu;
    L->down_type = td;
    L->experts = experts;
    L->slots = slots;
    L->latent = latent;
    L->hidden = hidden;
    L->half = hidden / 2;
    L->mode = mode;
    L->clamp = clamp;
    L->inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
    L->up_row = static_cast<size_t>(latent / tu->values) * tu->bytes;
    L->down_row = static_cast<size_t>(hidden / td->values) * td->bytes;
    L->up_expert = L->up_row * hidden;
    L->down_expert = L->down_row * latent;
    L->slot_of.assign(experts, -1);
    L->up = alloc_region(L->up_expert * slots);
    L->down = alloc_region(L->down_expert * slots);
    if (!L->up || !L->down) {
        delete L;
        return -1;
    }
    g_layers.push_back(L);
    return static_cast<int>(g_layers.size()) - 1;
}

void copy_halves(Layer *L, int node, int count, const int *slots, const char *up, size_t up_stride, const char *down,
                 size_t down_stride) {
    if (!g_cpus[node].empty()) pin_to(g_cpus[node][0]);
    if (g_numa[node] >= 0) {
        unsigned long mask = 1UL << g_numa[node];
        syscall(SYS_set_mempolicy, kMpolBind, &mask, 64);
    }
    const size_t up_half = L->up_row * L->half, down_half = L->down_row * (L->latent / kNodes);
    for (int i = 0; i < count; i++) {
        memcpy(L->up + slots[i] * L->up_expert + node * up_half, up + i * up_stride + node * up_half, up_half);
        memcpy(L->down + slots[i] * L->down_expert + node * down_half, down + i * down_stride + node * down_half,
               down_half);
    }
}

/* Copy `count` experts of a layer (ids experts[i]) from their GGUF rows into free slots: expert i's up rows (hidden
   rows over latent values) at up + i * up_stride, its down rows (latent rows over hidden values) at down + i *
   down_stride. A thread on each NUMA node copies that node's halves (first touch). Returns the first slot, or -1 when
   the layer has too few free slots or an expert is out of range or held. */
__attribute__((visibility("default"))) int seventy_cpu_experts_load(int layer, int count, const int *experts,
                                                                     const void *up, size_t up_stride,
                                                                     const void *down, size_t down_stride) {
    Layer &L = *g_layers[layer];
    if (L.held + count > L.slots) return -1;
    for (int i = 0; i < count; i++)
        if (experts[i] < 0 || experts[i] >= L.experts || L.slot_of[experts[i]] >= 0) return -1;
    std::vector<int> slots(count);
    const int first = L.held;
    for (int i = 0; i < count; i++) {
        slots[i] = L.held++;
        L.slot_of[experts[i]] = slots[i];
    }
    std::thread copies[kNodes];
    for (int n = 0; n < kNodes; n++)
        copies[n] = std::thread(copy_halves, &L, n, count, slots.data(), static_cast<const char *>(up), up_stride,
                                static_cast<const char *>(down), down_stride);
    for (int n = 0; n < kNodes; n++) copies[n].join();
    return first;
}

/* After the last load: give the layer's host memory the MPOL_BIND policy of both nodes (keeps automatic NUMA
   balancing from scanning it; the pages stay where they are). */
__attribute__((visibility("default"))) void seventy_cpu_experts_seal(int layer) {
    Layer &L = *g_layers[layer];
    bind_both_nodes(L.up, L.up_expert * L.slots);
    bind_both_nodes(L.down, L.down_expert * L.slots);
}

/* The host memory of a layer's experts: proj 0 = up ([slots][hidden rows][row bytes]), 1 = down ([slots][latent
   rows][row bytes]). Writes the address and the size in bytes. */
__attribute__((visibility("default"))) void seventy_cpu_experts_region(int layer, int proj, void **ptr,
                                                                        size_t *bytes) {
    Layer &L = *g_layers[layer];
    *ptr = proj == 0 ? L.up : L.down;
    *bytes = (proj == 0 ? L.up_expert : L.down_expert) * L.slots;
}

/* The routed experts in host memory for `tokens` tokens: latent FP16 [tokens, latent], ids int32 and weights FP32
   [tokens, k]. Picks of experts that the layer does not hold are skipped. Writes y FP32 [tokens, latent] (the
   weighted sum of the host experts' outputs). Returns the number of host picks. */
__attribute__((visibility("default"))) int seventy_cpu_experts_run(int layer, int tokens, int k,
                                                                    const uint16_t *latent, const int32_t *ids,
                                                                    const float *weights, float *y) {
    double started = g_stats.on ? now_seconds() : 0.0;
    int done = compute(layer, tokens, k, latent, ids, weights, y);
    if (g_stats.on) {
        double ended = now_seconds();
        if (g_stats.last_end > 0.0 && started - g_stats.last_end < 0.5) g_stats.gaps += started - g_stats.last_end;
        g_stats.last_end = ended;
        g_stats.busy += ended - started;
        g_stats.calls++;
        g_stats.picks += done;
        if (g_stats.calls % 2800 == 0) {
            fprintf(stderr,
                    "seventy cpu experts: %ld calls, %.1f picks per call, %.0f us in the CPU and %.0f us between "
                    "calls per call\n", g_stats.calls, double(g_stats.picks) / g_stats.calls,
                    1e6 * g_stats.busy / g_stats.calls, 1e6 * g_stats.gaps / g_stats.calls);
            g_stats = Stats();
        }
    }
    return done;
}

/* The products of `rows` rows of GGUF type type_id (k values each, rows of row_bytes) with `tokens` FP32 vectors
   x [tokens, k]: out FP32 [rows, tokens]. One thread; for tests. Returns -1 for a type without kernel. */
__attribute__((visibility("default"))) int seventy_cpu_dot(int type_id, const void *rows_data, int rows,
                                                            size_t row_bytes, int k, const float *x, int tokens,
                                                            float *out) {
    const TypeInfo *t = find_type(type_id);
    if (!t || tokens > kMaxTokens || k % t->values) return -1;
    const float *xs[kMaxTokens];
    for (int i = 0; i < tokens; i++) xs[i] = x + static_cast<size_t>(i) * k;
    for (int r = 0; r < rows; r++)
        t->dot(static_cast<const uint8_t *>(rows_data) + r * row_bytes, k, xs, tokens,
               out + static_cast<size_t>(r) * tokens);
    return 0;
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
