/*
 * Routed experts in host memory, computed on the CPU (decode steps of MoE layers). Built twice from this source:
 * libseventy_cpu.so (AVX-512) and libseventy_cpu_avx2.so (AVX2, FMA, F16C, BMI2).
 *
 * An expert maps the model-side vector x (dim values) to h = act(W1 x) (width values) and returns y = W2 h (dim
 * values). The activations: the clamped squared ReLU of the latent MoE (Nano: W1 = up rows), and the gated forms of
 * the other families, where W1 holds gate rows and up rows: SwiGLU silu(g) u (Qwen, MiniCPM5) and SiTU-GLU
 * gate_cap tanh(g / gate_cap) sigmoid(g) * up_cap tanh(u / up_cap) (Inkling 2).
 *
 * Store: the experts stay in the form of the GPU kernels, one expert after the other in up to five regions
 * ([slots][rows][row bytes]): region 0 holds W1 (Nano: the up rows; gated forms from one tensor: the gate rows, then
 * the up rows, or alternating rows; else the gate rows), region 1 the down rows (W2), region 2 the up rows of gated
 * forms from two tensors, regions 3 and 4 the scales of NVFP4 GEMM tiles of W1 and W2. The GPU kernels read the same
 * copy (page-locked, through pointer tables). The rows are GGUF rows, or the GPU's planar rows, 32-row tiles and NVFP4
 * GEMM tiles (csrc/cpu/cpu_quants.h); a work item reads them 32 rows at a time, block by block (the block of the 32
 * rows gathered as GGUF bytes in a buffer of its thread). Each NUMA node holds one half of the rows of every expert:
 * W1 rows [width / 2 * n, width / 2 * (n + 1)) of the gate and of the up rows and down rows [dim / 2 * n, dim / 2 * (n
 * + 1)) on node n (first touch by a thread of the node with the MPOL_BIND policy of that node, so that the kernel
 * frees page cache there instead of placing the page on the other node; after loading, the regions get the MPOL_BIND
 * policy of both nodes, which keeps automatic NUMA balancing away from them and moves no page). Node n computes its
 * half of h; after both nodes are done, it computes its half of the output rows. On a host with one NUMA node with
 * CPUs, its CPUs make both node groups and the memory gets no policy. The decoders are in csrc/cpu/cpu_quants.h.
 *
 * Numerics follow the exact GPU kernels: the FP16 activations become FP32 without rounding, each run of 32 weights is
 * decoded to the dequantized FP32 weights s q - m, and the products add up in FP32 (only the order of the sums
 * differs from the GPU). The hidden values are rounded to FP16 as on the GPU. Squared ReLU: mode 0 (the GGUF kernels)
 * rounds the up product, applies the clamped squared ReLU in FP32 and rounds again; mode 1 (the NVFP4 kernels)
 * applies it to the FP32 product and rounds once; the clamp uses the GPU's formula (tanh_fast in csrc/common.cuh)
 * with the exp and IEEE division of csrc/cpu/act_math.h (relu2_clamp), which the GPU expert pool compiles too.
 * Gated forms: the gate and up products (times the expert's scale factor, if any) are rounded to FP16, the
 * activation runs in FP32 in the GPU's order of operations with the exp and tanh of csrc/cpu/act_math.h (the GPU
 * expert pool computes the same bits) and its result is rounded to FP16.
 *
 * Output: the weighted sum of each token's host picks (y [tokens][dim]), or each host pick's weighted output in the
 * row of its pair (y [tokens * k][dim], row t k + j for pick j of token t), so that the GPU adds them in the order of
 * its own pairs.
 *
 * Rows do not depend on the step: the dot products of a row do not depend on the other rows of the call, and the sum
 * of a row is the sum of its weighted pick products in the order of its own picks (the order of the GPU's sum). Thus
 * a token gets the same bits in a step of one row per sequence and in a speculative verify step of several rows, and
 * the step choice of the engine does not change the tokens.
 *
 * Threads: one worker per given CPU, pinned, in two node groups. Work items (expert row chunks) are taken from atomic
 * counters per node and phase, so that a slow thread delays only its own item.
 */
#include "act_math.h"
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
#include <map>
#include <thread>
#include <vector>

namespace {

using namespace seventy_cpu;

constexpr int kNodes = 2;
constexpr int kUpChunk = 32;
constexpr int kDownChunk = 16;
constexpr int kTileRows = 32;
constexpr int kMaxTokens = 64;
constexpr long kMpolBind = 2;
constexpr int kActRelu2 = 0, kActSwiglu = 1, kActSitu = 2;
constexpr int kLayoutRows = 0, kLayoutPlanar = 1, kLayoutTiled = 2;
constexpr int kRegions = 5;
constexpr int kFusedRows = 1, kInterleaved = 2;

typedef void (*DotFn)(const uint8_t *row, int k, const float *const *x, int tokens, float *out);
typedef void (*UnpackFn)(const uint8_t *src, int rows, int blocks, size_t stored_row, size_t row_bytes,
                         uint8_t *dst);
typedef void (*GatherFn)(const uint8_t *rows, size_t stored_row, const uint8_t *scales, size_t scale_row, int blocks,
                         int b, uint8_t *dst);
typedef void (*Dot32Fn)(const uint8_t *rows, size_t stored_row, const uint8_t *scales, size_t scale_row, int k,
                        const float *const *x, int tokens, float *out, uint8_t *buf);

/* Block b of a row (blk: its GGUF bytes) times N activation vectors, added to the FP32 lanes acc. */
template <class T, int N>
inline void block_fma(const uint8_t *blk, int b, const float *const *x, V16 *acc) {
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

/* The row kernel: one row times N activation vectors. It is one function per type and N with the whole decoding
   inlined (flatten). GCC otherwise inlines the decoders by its own limits, which change with the number of kernels
   in the library: the decoders of IQ2_XXS, IQ1_S, IQ3_XXS and IQ3_S then stayed calls, and their rows took 1.5 to
   1.8 times as long. */
template <class T, int N>
__attribute__((flatten, noinline)) void dot_n(const uint8_t *row, int k, const float *const *x, float *out) {
    V16 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = v16_zero();
    const int blocks = k / T::kValues;
    for (int b = 0; b < blocks; ++b) block_fma<T, N>(row + static_cast<size_t>(b) * T::kBytes, b, x, acc);
    for (int t = 0; t < N; ++t) out[t] = v16_sum(acc[t]);
}

/* 32 rows of a GPU form (tiles or planar rows) times N activation vectors: block by block, the block of the 32 rows
   gathered to GGUF bytes in buf (L1), each row's lanes added in the order of dot_n (the same bits). out [32][ld]. */
template <class T, int N, GatherFn G>
void dot32_n(const uint8_t *rows, size_t stored_row, const uint8_t *scales, size_t scale_row, int k,
             const float *const *x, float *out, int ld, uint8_t *buf) {
    V16 acc[32][N];
    for (int r = 0; r < 32; ++r)
        for (int t = 0; t < N; ++t) acc[r][t] = v16_zero();
    const int blocks = k / T::kValues;
    for (int b = 0; b < blocks; ++b) {
        G(rows, stored_row, scales, scale_row, blocks, b, buf);
        for (int r = 0; r < 32; ++r) block_fma<T, N>(buf + r * T::kBytes, b, x, acc[r]);
    }
    for (int r = 0; r < 32; ++r)
        for (int t = 0; t < N; ++t) out[r * ld + t] = v16_sum(acc[r][t]);
}

/* 32 GGUF rows (stride stored_row) times N activation vectors, block by block as dot32_n (the same bits as dot_n):
   the 32 rows' blocks of one step are read together. out [32][ld]. */
template <class T, int N>
void dot32_rows_n(const uint8_t *rows, size_t stored_row, int k, const float *const *x, float *out, int ld) {
    V16 acc[32][N];
    for (int r = 0; r < 32; ++r)
        for (int t = 0; t < N; ++t) acc[r][t] = v16_zero();
    const int blocks = k / T::kValues;
    for (int b = 0; b < blocks; ++b)
        for (int r = 0; r < 32; ++r)
            block_fma<T, N>(rows + r * stored_row + static_cast<size_t>(b) * T::kBytes, b, x, acc[r]);
    for (int r = 0; r < 32; ++r)
        for (int t = 0; t < N; ++t) out[r * ld + t] = v16_sum(acc[r][t]);
}

template <class T>
void dot32_rows(const uint8_t *rows, size_t stored_row, const uint8_t *, size_t, int k, const float *const *x,
                int tokens, float *out, uint8_t *) {
    int t = 0;
    for (; t + 4 <= tokens; t += 4) dot32_rows_n<T, 4>(rows, stored_row, k, x + t, out + t, tokens);
    switch (tokens - t) {
        case 3: dot32_rows_n<T, 3>(rows, stored_row, k, x + t, out + t, tokens); break;
        case 2: dot32_rows_n<T, 2>(rows, stored_row, k, x + t, out + t, tokens); break;
        case 1: dot32_rows_n<T, 1>(rows, stored_row, k, x + t, out + t, tokens); break;
        default: break;
    }
}

template <class T, GatherFn G>
void dot32(const uint8_t *rows, size_t stored_row, const uint8_t *scales, size_t scale_row, int k,
           const float *const *x, int tokens, float *out, uint8_t *buf) {
    int t = 0;
    for (; t + 4 <= tokens; t += 4)
        dot32_n<T, 4, G>(rows, stored_row, scales, scale_row, k, x + t, out + t, tokens, buf);
    switch (tokens - t) {
        case 3: dot32_n<T, 3, G>(rows, stored_row, scales, scale_row, k, x + t, out + t, tokens, buf); break;
        case 2: dot32_n<T, 2, G>(rows, stored_row, scales, scale_row, k, x + t, out + t, tokens, buf); break;
        case 1: dot32_n<T, 1, G>(rows, stored_row, scales, scale_row, k, x + t, out + t, tokens, buf); break;
        default: break;
    }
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

template <void (*F)(const uint8_t *, int, uint8_t *)>
void planar_rows(const uint8_t *src, int rows, int blocks, size_t stored_row, size_t row_bytes, uint8_t *dst) {
    for (int r = 0; r < rows; ++r) F(src + r * stored_row, blocks, dst + r * row_bytes);
}

template <void (*F)(const uint8_t *, int, size_t, uint8_t *)>
void tiled_rows(const uint8_t *src, int rows, int blocks, size_t stored_row, size_t row_bytes, uint8_t *dst) {
    for (int r = 0; r < rows; r += kTileRows) F(src + r * stored_row, blocks, row_bytes, dst + r * row_bytes);
}

struct TypeInfo {
    int id;
    int values;
    int bytes;
    DotFn dot;
    int layout;
    UnpackFn unpack;
    Dot32Fn dot32;
    int scale_values;
};

/* A GGUF type whose rows the experts read one row at a time (the grid types and MXFP4: their decoding is the limit,
   and reading 32 rows together was 2 to 4 % slower for Nano's IQ2 layers). */
template <class T>
constexpr TypeInfo info(int id) {
    return {id, T::kValues, T::kBytes, &dot_rows<T>, kLayoutRows, nullptr, nullptr, 0};
}

/* A GGUF type whose rows the experts read 32 rows together, block by block (dot32_rows: memory bound types with a
   short decoding; Qwen4's Q4_K/Q6_K layers 0.54-0.65 ms instead of 0.63-0.76 ms per call of one token). */
template <class T>
constexpr TypeInfo info32(int id) {
    return {id, T::kValues, T::kBytes, &dot_rows<T>, kLayoutRows, nullptr, &dot32_rows<T>, 0};
}

template <class T, GatherFn G>
constexpr TypeInfo repacked(int id, int layout, UnpackFn unpack, int scale_values = 0) {
    return {id, T::kValues, T::kBytes, &dot_rows<T>, layout, unpack, &dot32<T, G>, scale_values};
}

const TypeInfo kTypes[] = {
    info32<Q4_0>(2),   info32<Q4_1>(3),   info32<Q5_0>(6),   info32<Q5_1>(7),   info32<Q8_0>(8),
    info32<Q2_K>(10),  info32<Q3_K>(11),  info32<Q4_K>(12),  info32<Q5_K>(13),  info32<Q6_K>(14),
    info<IQ2_XXS>(16), info<IQ2_XS>(17),  info<IQ3_XXS>(18), info<IQ1_S>(19),   info32<IQ4_NL>(20),
    info<IQ3_S>(21),   info<IQ2_S>(22),   info32<IQ4_XS>(23), info<IQ1_M>(29),  info<MXFP4>(39),
    info32<Q2_0>(42),
    repacked<Q8_0, gather_planar_head2<32>>(108, kLayoutPlanar, &planar_rows<unplanar_head2<32>>),
    repacked<Q2_0, gather_planar_head2<16>>(142, kLayoutPlanar, &planar_rows<unplanar_head2<16>>),
    repacked<Q6_K, gather_planar_q6_k>(114, kLayoutPlanar, &planar_rows<unplanar_q6_k>),
    repacked<IQ4_NL, gather_planar_head2<16>>(120, kLayoutPlanar, &planar_rows<unplanar_head2<16>>),
    repacked<Q4_K, gather_tile_k<9>>(212, kLayoutTiled, &tiled_rows<untile_k<9>>),
    repacked<Q5_K, gather_tile_k<11>>(213, kLayoutTiled, &tiled_rows<untile_k<11>>),
    repacked<Q6_K, gather_tile_q6_k>(214, kLayoutTiled, &tiled_rows<untile_q6_k>),
    repacked<NVFP4X, gather_nvfp4g>(250, kLayoutTiled, nullptr, 16),
    repacked<NVFP4X, gather_nvfp4g32>(251, kLayoutTiled, nullptr, 32),
};

const TypeInfo *find_type(int id) {
    for (const TypeInfo &t : kTypes)
        if (t.id == id) return &t;
    return nullptr;
}

/* Bytes of a stored row of k values: GGUF rows and tiles k / values * bytes, planar rows padded to 16 bytes, the
   codes of NVFP4 GEMM tiles k / 2 (their scales: k / 16 in a region of their own). */
size_t stored_row_bytes(const TypeInfo *t, int k) {
    if (t->scale_values) return static_cast<size_t>(k / 2);
    const size_t gguf = static_cast<size_t>(k / t->values) * t->bytes;
    return t->layout == kLayoutPlanar ? (gguf + 15) / 16 * 16 : gguf;
}

/* One projection of an expert: its type, values per row, stored and GGUF bytes per row, its region and the offset of
   its first row from the expert's start there, and its rows per NUMA node. */
struct Proj {
    const TypeInfo *type = nullptr;
    int k = 0;
    size_t row = 0;
    size_t gguf_row = 0;
    int region = 0;
    size_t offset = 0;
    int node_rows = 0;
    int rows = 0;
    int scale_region = -1;
    size_t scale_row = 0;
    size_t scale_offset = 0;
    std::vector<float> alpha;
};

struct Layer {
    int act = kActRelu2, mode = 0, pairs = 0, interleaved = 0;
    Proj gate, up, down;
    int experts = 0, slots = 0, held = 0, dim = 0, width = 0, half = 0, down_chunk = kDownChunk;
    float clamp = 0.0f, inv_clamp = 0.0f, gate_cap = 1.0f, up_cap = 1.0f;
    char *region[kRegions] = {nullptr, nullptr, nullptr};
    size_t region_expert[kRegions] = {0, 0, 0};
    std::vector<int> slot_of;
    bool external = false;
    const uint16_t *relu2_table = nullptr;

    bool gated() const { return act != kActRelu2; }
    bool has_gate() const { return gated() && !interleaved; }
};

std::vector<Layer *> g_layers;

struct Group {
    int slot;
    int count;
    int offset;
    int tokens[kMaxTokens];
    int pairs[kMaxTokens];
    float weights[kMaxTokens];
    float scales[kMaxTokens];
};

/* A layer call. pick [tokens, k]: the pick index (group offset + place in the group) of each pick, or -1 for a pick
   of an expert that the layer does not hold. d (sums per token): the weighted down products of the picks, one block
   of picks x down_chunk values per down item (written and summed by that item only). */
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

float round_half(float v) { return _cvtsh_ss(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT)); }

float hidden_value(float v, const Layer &L) {
    if (L.mode == 0) v = round_half(v);
    return round_half(seventy_act::relu2_clamp(v, L.clamp, L.inv_clamp));
}

/* The hidden values of the clamped squared ReLU in mode 0 for clamp: the FP16 bits of hidden_value for every FP16
   up product (bits b = 0 .. 65535). Mode 0 rounds the up product to FP16 first, so that one load from the table gives
   the bits of hidden_value without its exp and division. One table per clamp value, shared by the layers (made when
   a layer is added, on the thread that adds the layers). */
const uint16_t *relu2_table(float clamp) {
    static std::map<float, std::vector<uint16_t>> tables;
    std::vector<uint16_t> &table = tables[clamp];
    if (table.empty()) {
        Layer L;
        L.clamp = clamp;
        L.inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
        table.resize(65536);
        for (int b = 0; b < 65536; b++)
            table[b] = _cvtss_sh(hidden_value(_cvtsh_ss(static_cast<uint16_t>(b)), L), _MM_FROUND_TO_NEAREST_INT);
    }
    return table.data();
}

/* The FP16-rounded hidden value of a gated form from the gate and up products g and u (each times scale first),
   rounded to FP16 first (mode 0: the GGUF kernels and the NVFP4 products of separate gate and up rows) or not (mode
   1: the SiTU epilogue of the NVFP4 kernel with interleaved rows). */
float gated_value(float g, float u, float scale, const Layer &L) {
    const float gs = seventy_act::mul(g, scale), us = seventy_act::mul(u, scale);
    const float g16 = L.mode ? gs : round_half(gs), u16 = L.mode ? us : round_half(us);
    if (L.act == kActSwiglu) return round_half(seventy_act::swiglu(g16, u16));
    return round_half(seventy_act::situ(g16, u16, L.gate_cap, L.up_cap));
}

void wait_count(std::atomic<int> &counter, int target) {
    while (counter.load(std::memory_order_acquire) < target) _mm_pause();
}

/* The products of rows [r0, r0 + n) of projection P of the expert in slot with the activation vectors xs: out
   [n][tokens]. GPU forms (n = 32) on dot32 with buf, GGUF rows one row at a time. */
void proj_rows(const Layer &L, const Proj &P, int slot, int r0, int n, const float *const *xs, int tokens, float *out,
               std::vector<uint8_t> &buf) {
    const uint8_t *src = reinterpret_cast<const uint8_t *>(L.region[P.region] + slot * L.region_expert[P.region] +
                                                           P.offset + r0 * P.row);
    if (P.type->dot32 && n == kTileRows) {
        const size_t need = static_cast<size_t>(kTileRows) * P.type->bytes;
        if (buf.size() < need) buf.resize(need);
        const uint8_t *scales = P.scale_region < 0 ? nullptr : reinterpret_cast<const uint8_t *>(
            L.region[P.scale_region] + slot * L.region_expert[P.scale_region] + P.scale_offset + r0 * P.scale_row);
        P.type->dot32(src, P.row, scales, P.scale_row, P.k, xs, tokens, out, buf.data());
    } else {
        for (int r = 0; r < n; r++) P.type->dot(src + r * P.row, P.k, xs, tokens, out + r * tokens);
    }
    if (P.alpha.empty()) return;
    const float *alpha = P.alpha.data() + static_cast<size_t>(slot) * P.rows + r0;
    for (int r = 0; r < n; r++)
        for (int t = 0; t < tokens; t++) out[r * tokens + t] *= alpha[r];
}

void up_item(const Job &job, const Layer &L, int node, int item, const float **xs, float *out,
             std::vector<uint8_t> &buf) {
    const int up_chunks = L.half / kUpChunk;
    const Group &g = job.group[item / up_chunks];
    const int r0 = L.half * node + (item % up_chunks) * kUpChunk;
    float *h = const_cast<float *>(job.h.data()) + static_cast<size_t>(g.offset) * L.width;
    for (int t = 0; t < g.count; t++) xs[t] = job.x.data() + static_cast<size_t>(g.tokens[t]) * L.dim;
    float gv[2 * kTileRows * kMaxTokens];
    if (L.interleaved) {
        for (int a = r0; a < r0 + kUpChunk; a += kTileRows) {
            proj_rows(L, L.up, g.slot, 2 * a, kTileRows, xs, g.count, gv, buf);
            proj_rows(L, L.up, g.slot, 2 * a + kTileRows, kTileRows, xs, g.count, gv + kTileRows * g.count, buf);
            for (int r = 0; r < kTileRows; r++)
                for (int t = 0; t < g.count; t++)
                    h[static_cast<size_t>(t) * L.width + a + r] =
                        gated_value(gv[2 * r * g.count + t], gv[(2 * r + 1) * g.count + t], g.scales[t], L);
        }
        return;
    }
    for (int a = r0; a < r0 + kUpChunk; a += kTileRows) {
        proj_rows(L, L.up, g.slot, a, kTileRows, xs, g.count, out, buf);
        if (L.relu2_table) {
            for (int r = 0; r < kTileRows; r++)
                for (int t = 0; t < g.count; t++)
                    h[static_cast<size_t>(t) * L.width + a + r] =
                        _cvtsh_ss(L.relu2_table[_cvtss_sh(out[r * g.count + t], _MM_FROUND_TO_NEAREST_INT)]);
            continue;
        }
        if (!L.gated()) {
            for (int r = 0; r < kTileRows; r++)
                for (int t = 0; t < g.count; t++)
                    h[static_cast<size_t>(t) * L.width + a + r] = hidden_value(out[r * g.count + t], L);
            continue;
        }
        proj_rows(L, L.gate, g.slot, a, kTileRows, xs, g.count, gv, buf);
        for (int r = 0; r < kTileRows; r++)
            for (int t = 0; t < g.count; t++)
                h[static_cast<size_t>(t) * L.width + a + r] =
                    gated_value(gv[r * g.count + t], out[r * g.count + t], g.scales[t], L);
    }
}

/* The down items of one node: chunks of down_chunk output rows of the node's half. */
int down_items(const Layer &L) { return (L.dim / kNodes + L.down_chunk - 1) / L.down_chunk; }

/* Output rows [r0, r1) of every pick: in pairs mode each pick's weighted product in the row of its pair; else first
   the weighted products of all picks (job.d, the item's block), then each token's sum over its own picks in their
   order (job.pick), so that a token's sum does not depend on the order in which the other tokens of the call bring
   up the experts. */
void down_item(const Job &job, const Layer &L, int node, int item, const float **xs, float *out,
               std::vector<uint8_t> &buf) {
    const int rows = L.dim / kNodes;
    const int r0 = rows * node + item * L.down_chunk;
    const int r1 = r0 + L.down_chunk < rows * (node + 1) ? r0 + L.down_chunk : rows * (node + 1);
    const int n = r1 - r0;
    float *y = g_y;
    const size_t block = static_cast<size_t>(node * down_items(L) + item) * job.picks * L.down_chunk;
    float *d = L.pairs ? nullptr : const_cast<float *>(job.d.data()) + block;
    for (int gi = 0; gi < job.groups; gi++) {
        const Group &g = job.group[gi];
        const float *h = job.h.data() + static_cast<size_t>(g.offset) * L.width;
        for (int t = 0; t < g.count; t++) xs[t] = h + static_cast<size_t>(t) * L.width;
        proj_rows(L, L.down, g.slot, r0, n, xs, g.count, out, buf);
        for (int r = r0; r < r1; r++) {
            const float *o = out + (r - r0) * g.count;
            if (L.pairs) {
                for (int t = 0; t < g.count; t++) y[static_cast<size_t>(g.pairs[t]) * L.dim + r] = o[t] * g.weights[t];
            } else {
                for (int t = 0; t < g.count; t++)
                    d[static_cast<size_t>(g.offset + t) * L.down_chunk + (r - r0)] = g.weights[t] * o[t];
            }
        }
    }
    if (L.pairs) return;
    for (int t = 0; t < job.tokens; t++) {
        float sum[kTileRows] = {};
        const int *picks = job.pick.data() + static_cast<size_t>(t) * job.k;
        for (int j = 0; j < job.k; j++) {
            if (picks[j] < 0) continue;
            const float *p = d + static_cast<size_t>(picks[j]) * L.down_chunk;
            for (int i = 0; i < n; i++) sum[i] += p[i];
        }
        float *yt = y + static_cast<size_t>(t) * L.dim + r0;
        for (int i = 0; i < n; i++) yt[i] = sum[i];
    }
}

/* A worker's part of a layer call: the up items of its node, then those left on the other node (taken from its
   counter: a node whose workers lag, for example preempted by other processes, does not hold up the call), then,
   after both nodes' up items, the down items in the same order. Each item is taken once (atomic counters). */
void run_node_part(int node) {
    static thread_local std::vector<uint8_t> buf;
    static thread_local std::vector<float> out(kTileRows * kMaxTokens);
    Job &job = g_job;
    Layer &L = *job.layer;
    const int up_items = job.groups * (L.half / kUpChunk);
    const int downs = down_items(L);
    const float *xs[kMaxTokens];
    for (int k = 0; k < kNodes; k++) {
        const int n = (node + k) % kNodes;
        NodeState &st = g_node[n];
        for (int item = st.up_next.fetch_add(1); item < up_items; item = st.up_next.fetch_add(1)) {
            up_item(job, L, n, item, xs, out.data(), buf);
            st.up_done.fetch_add(1, std::memory_order_release);
        }
    }
    for (int n = 0; n < kNodes; n++) wait_count(g_node[n].up_done, up_items);
    for (int k = 0; k < kNodes; k++) {
        const int n = (node + k) % kNodes;
        NodeState &st = g_node[n];
        for (int item = st.down_next.fetch_add(1); item < downs; item = st.down_next.fetch_add(1))
            down_item(job, L, n, item, xs, out.data(), buf);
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
int compute(int layer, int tokens, int k, const uint16_t *x, const int32_t *ids, const float *weights,
            const float *scales, float *y) {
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
    if (!L.pairs) memset(y, 0, sizeof(float) * tokens * L.dim);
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
        g.pairs[g.count] = i;
        g.weights[g.count] = weights[i];
        g.scales[g.count] = scales ? scales[i] : 1.0f;
        g.count++;
    }
    job.picks = picks;
    job.x.resize(static_cast<size_t>(tokens) * L.dim);
    for (size_t i = 0; i < job.x.size(); i++) job.x[i] = _cvtsh_ss(x[i]);
    job.h.resize(static_cast<size_t>(picks) * L.width);
    if (!L.pairs) job.d.resize(static_cast<size_t>(kNodes) * down_items(L) * picks * L.down_chunk);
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

bool set_proj(Proj &P, int type_id, int k, int rows) {
    P.type = find_type(type_id);
    if (!P.type || k % P.type->values) return false;
    P.k = k;
    P.rows = rows;
    P.row = stored_row_bytes(P.type, k);
    P.gguf_row = static_cast<size_t>(k / P.type->values) * P.type->bytes;
    P.scale_row = P.type->scale_values ? static_cast<size_t>(k / P.type->scale_values) : 0;
    P.node_rows = rows / kNodes;
    return P.type->layout == kLayoutRows || P.node_rows % kTileRows == 0;
}

void copy_halves(Layer *L, int node, int count, const int *slots, const char *const *src, const size_t *strides) {
    if (!g_cpus[node].empty()) pin_to(g_cpus[node][0]);
    if (g_numa[node] >= 0) {
        unsigned long mask = 1UL << g_numa[node];
        syscall(SYS_set_mempolicy, kMpolBind, &mask, 64);
    }
    const Proj *projs[3] = {L->has_gate() ? &L->gate : nullptr, &L->up, &L->down};
    for (int i = 0; i < count; i++)
        for (const Proj *P : projs) {
            if (!P) continue;
            const size_t bytes = P->row * P->node_rows, at = P->offset + node * bytes;
            memcpy(L->region[P->region] + slots[i] * L->region_expert[P->region] + at,
                   src[P->region] + i * strides[P->region] + at, bytes);
            if (P->scale_region < 0) continue;
            const size_t sbytes = P->scale_row * P->node_rows, sat = P->scale_offset + node * sbytes;
            memcpy(L->region[P->scale_region] + slots[i] * L->region_expert[P->scale_region] + sat,
                   src[P->scale_region] + i * strides[P->scale_region] + sat, sbytes);
        }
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

/* Whether the CPU kernels have type type_id: a GGUF type, or a GPU form of one (planar 108, 114, 120; tiles 212,
   213, 214: seventy/ops/kernels.py GGUF_TYPE_IDS). */
__attribute__((visibility("default"))) int seventy_cpu_experts_has_type(int type_id) {
    return find_type(type_id) != nullptr;
}

/* Add a layer of `experts` experts with room for `slots` of them in host memory. act: 0 clamped squared ReLU (W1 =
   up rows of up_type; gate_type unused), 1 SwiGLU, 2 SiTU-GLU (W1 = gate rows of gate_type and up rows of up_type:
   fused 1, one region with the gate rows, then the up rows, of one type; fused 0, two regions; fused 2, one region of
   up_type whose rows alternate gate, up, as the NVFP4 GEMM tiles of Inkling 2). Type 250: NVFP4 GEMM tiles (codes
   in the region, scales in region 3 or 4, row factors by seventy_cpu_experts_set_alpha). W1 rows have dim
   values, the down rows (down_type, dim of them) width values. params: {clamp (0: plain squared ReLU), gate_cap,
   up_cap}. mode: rounding of the squared ReLU (0: GGUF kernels, 1: NVFP4 kernels). pairs: 1 writes each pick's
   output to the row of its pair, 0 the sum per token. Returns the layer id, or -1 if a type is missing, the sizes do
   not split in two halves of whole blocks, chunks and tiles, or the memory is not available. */
__attribute__((visibility("default"))) int seventy_cpu_experts_add_layer2(int act, int gate_type, int up_type,
                                                                           int down_type, int fused, int experts,
                                                                           int slots, int dim, int width,
                                                                           const float *params, int mode, int pairs) {
    if (act < kActRelu2 || act > kActSitu || dim % 2 || width % 2 || (width / 2) % kUpChunk) return -1;
    auto *L = new Layer();
    L->act = act;
    L->mode = mode;
    L->pairs = pairs;
    L->interleaved = act != kActRelu2 && fused == kInterleaved;
    bool ok = set_proj(L->up, up_type, dim, L->interleaved ? 2 * width : width) && set_proj(L->down, down_type, width,
                                                                                            dim);
    if (L->has_gate())
        ok = ok && set_proj(L->gate, gate_type, dim, width) && (fused != kFusedRows || gate_type == up_type) &&
             (fused == kFusedRows || !L->up.type->scale_values);
    if (!ok) {
        delete L;
        return -1;
    }
    L->experts = experts;
    L->slots = slots;
    L->dim = dim;
    L->width = width;
    L->half = width / 2;
    L->clamp = params[0];
    L->inv_clamp = params[0] > 0.0f ? 1.0f / params[0] : 0.0f;
    if (act == kActRelu2 && mode == 0) L->relu2_table = relu2_table(L->clamp);
    L->gate_cap = params[1];
    L->up_cap = params[2];
    L->down_chunk = L->down.type->layout != kLayoutRows || L->down.node_rows % kTileRows == 0 ? kTileRows : kDownChunk;
    L->down.region = 1;
    L->region_expert[1] = L->down.row * dim;
    if (L->down.scale_row) {
        L->down.scale_region = 4;
        L->region_expert[4] = L->down.scale_row * dim;
    }
    if (!L->has_gate()) {
        L->region_expert[0] = L->up.row * L->up.rows;
        if (L->up.scale_row) {
            L->up.scale_region = 3;
            L->region_expert[3] = L->up.scale_row * L->up.rows;
        }
    } else if (fused == kFusedRows) {
        L->up.offset = L->gate.row * width;
        L->region_expert[0] = (L->gate.row + L->up.row) * width;
        if (L->up.scale_row) {
            L->gate.scale_region = L->up.scale_region = 3;
            L->up.scale_offset = L->gate.scale_row * width;
            L->region_expert[3] = (L->gate.scale_row + L->up.scale_row) * width;
        }
    } else {
        L->up.region = 2;
        L->region_expert[0] = L->gate.row * width;
        L->region_expert[2] = L->up.row * width;
    }
    L->slot_of.assign(experts, -1);
    for (int r = 0; r < kRegions; r++) {
        if (!L->region_expert[r]) continue;
        L->region[r] = alloc_region(L->region_expert[r] * slots);
        if (!L->region[r]) {
            delete L;
            return -1;
        }
    }
    g_layers.push_back(L);
    return static_cast<int>(g_layers.size()) - 1;
}

/* The layer of the latent MoE (Nano): seventy_cpu_experts_add_layer2 with the clamped squared ReLU, W1 = up rows of
   up_type over `latent` values and `hidden` of them, sums per token. */
__attribute__((visibility("default"))) int seventy_cpu_experts_add_layer(int up_type, int down_type, int experts,
                                                                          int slots, int latent, int hidden,
                                                                          float clamp, int mode) {
    const float params[3] = {clamp, 1.0f, 1.0f};
    return seventy_cpu_experts_add_layer2(kActRelu2, -1, up_type, down_type, 0, experts, slots, latent, hidden, params,
                                          mode, 0);
}

/* Set the FP32 factor of each output row of projection proj (0 W1: the up rows, or the gate then the up rows, as
   in region 0; 1 down) for `count` held experts (ids experts[i]): alpha [count][rows], the GPU's per-row alpha of
   NVFP4 GEMM tiles without its factor 2^7. Returns 0, or -1 for an expert not held. */
__attribute__((visibility("default"))) int seventy_cpu_experts_set_alpha(int layer, int proj, int count,
                                                                          const int *experts, const float *alpha) {
    Layer &L = *g_layers[layer];
    if (proj == 0 && L.has_gate()) {
        const int w = L.width;
        for (Proj *P : {&L.gate, &L.up})
            if (P->alpha.empty()) P->alpha.assign(static_cast<size_t>(L.slots) * w, 0.0f);
        for (int i = 0; i < count; i++) {
            const int slot = experts[i] >= 0 && experts[i] < L.experts ? L.slot_of[experts[i]] : -1;
            if (slot < 0) return -1;
            memcpy(L.gate.alpha.data() + static_cast<size_t>(slot) * w, alpha + static_cast<size_t>(i) * 2 * w,
                   w * sizeof(float));
            memcpy(L.up.alpha.data() + static_cast<size_t>(slot) * w, alpha + static_cast<size_t>(i) * 2 * w + w,
                   w * sizeof(float));
        }
        return 0;
    }
    Proj &P = proj == 0 ? L.up : L.down;
    if (P.alpha.empty()) P.alpha.assign(static_cast<size_t>(L.slots) * P.rows, 0.0f);
    for (int i = 0; i < count; i++) {
        const int slot = experts[i] >= 0 && experts[i] < L.experts ? L.slot_of[experts[i]] : -1;
        if (slot < 0) return -1;
        memcpy(P.alpha.data() + static_cast<size_t>(slot) * P.rows, alpha + static_cast<size_t>(i) * P.rows,
               P.rows * sizeof(float));
    }
    return 0;
}

/* Copy `count` experts of a layer (ids experts[i]) in the store's form into free slots: expert i's rows of region r
   (seventy_cpu_experts_add_layer2; 3 and 4: the scales of NVFP4 GEMM tiles of W1 and down) at src[r] + i *
   strides[r]. A thread on each NUMA node copies that node's halves
   (first touch). Returns the first slot, or -1 when the layer has too few free slots or an expert is out of range or
   held. */
__attribute__((visibility("default"))) int seventy_cpu_experts_load2(int layer, int count, const int *experts,
                                                                      const void *const *src, const size_t *strides) {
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
    const char *const *s = reinterpret_cast<const char *const *>(src);
    std::thread copies[kNodes];
    for (int n = 0; n < kNodes; n++) copies[n] = std::thread(copy_halves, &L, n, count, slots.data(), s, strides);
    for (int n = 0; n < kNodes; n++) copies[n].join();
    return first;
}

/* seventy_cpu_experts_load2 of a latent MoE layer: up rows at up + i * up_stride, down rows at down + i *
   down_stride. */
__attribute__((visibility("default"))) int seventy_cpu_experts_load(int layer, int count, const int *experts,
                                                                     const void *up, size_t up_stride,
                                                                     const void *down, size_t down_stride) {
    const void *src[kRegions] = {up, down, nullptr, nullptr, nullptr};
    const size_t strides[kRegions] = {up_stride, down_stride, 0, 0, 0};
    return seventy_cpu_experts_load2(layer, count, experts, src, strides);
}

/* After the last load: give the layer's host memory the MPOL_BIND policy of both nodes (keeps automatic NUMA
   balancing from scanning it; the pages stay where they are). */
__attribute__((visibility("default"))) void seventy_cpu_experts_seal(int layer) {
    Layer &L = *g_layers[layer];
    if (L.external) return;
    for (int r = 0; r < kRegions; r++)
        if (L.region[r]) bind_both_nodes(L.region[r], L.region_expert[r] * L.slots);
}

/* Give a layer host memory that another part of the engine owns instead of its own (the staging bank of the expert
   disk tier, which holds the experts of one step at a time): regions[r] holds `count` experts of bytes[r] bytes each
   in the layer's form of region r (nullptr and 0 for an unused region), expert experts[i] at index i. The layer then
   holds exactly these experts in these slots; its own memory is unmapped, and seal leaves the given memory as it is.
   Returns 0, or -1 when a used region has no memory or another size per expert, an unused region has memory, an
   expert is out of range or twice in the list, or the layer has loaded experts already. */
__attribute__((visibility("default"))) int seventy_cpu_experts_attach(int layer, void *const *regions,
                                                                       const size_t *bytes, int count,
                                                                       const int *experts) {
    Layer &L = *g_layers[layer];
    if (L.held || L.external || count < 0) return -1;
    for (int r = 0; r < kRegions; r++) {
        if (L.region_expert[r] && (regions[r] == nullptr || bytes[r] != L.region_expert[r])) return -1;
        if (!L.region_expert[r] && regions[r] != nullptr) return -1;
    }
    std::vector<int> slot_of(L.experts, -1);
    for (int i = 0; i < count; i++) {
        if (experts[i] < 0 || experts[i] >= L.experts || slot_of[experts[i]] >= 0) return -1;
        slot_of[experts[i]] = i;
    }
    for (int r = 0; r < kRegions; r++) {
        if (L.region[r]) munmap(L.region[r], L.region_expert[r] * L.slots);
        L.region[r] = static_cast<char *>(regions[r]);
    }
    L.external = true;
    L.slots = L.held = count;
    L.slot_of = slot_of;
    return 0;
}

/* The host memory of a layer's region r (seventy_cpu_experts_add_layer2: 0 W1, 1 down, 2 the up rows of two-tensor
   gated forms, 3 and 4 the scales of NVFP4 GEMM tiles of W1 and down; [slots][rows][row bytes]). Writes the
   address and the size in bytes (0 for an unused region). */
__attribute__((visibility("default"))) void seventy_cpu_experts_region(int layer, int region, void **ptr,
                                                                        size_t *bytes) {
    Layer &L = *g_layers[layer];
    *ptr = L.region[region];
    *bytes = L.region_expert[region] * L.slots;
}

/* The routed experts in host memory for `tokens` tokens: x FP16 [tokens, dim], ids int32, weights FP32 and scales
   FP32 (each pick's expert scale factor on the gate and up products of gated forms; nullptr: 1) [tokens, k]. Picks
   of experts that the layer does not hold are skipped. Writes y FP32: [tokens, dim] (sums per token) or [tokens * k,
   dim] (rows of the host picks only). Returns the number of host picks. */
__attribute__((visibility("default"))) int seventy_cpu_experts_run2(int layer, int tokens, int k, const uint16_t *x,
                                                                     const int32_t *ids, const float *weights,
                                                                     const float *scales, float *y) {
    double started = g_stats.on ? now_seconds() : 0.0;
    int done = compute(layer, tokens, k, x, ids, weights, scales, y);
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

/* seventy_cpu_experts_run2 without scale factors (latent MoE layers). */
__attribute__((visibility("default"))) int seventy_cpu_experts_run(int layer, int tokens, int k,
                                                                    const uint16_t *latent, const int32_t *ids,
                                                                    const float *weights, float *y) {
    return seventy_cpu_experts_run2(layer, tokens, k, latent, ids, weights, nullptr, y);
}

/* The FP16 bits of the hidden values of a gated layer (act, mode, gate_cap, up_cap) for n gate and up products g, u
   with their scale factors: gated_value, as the CPU kernels compute them (the GPU expert pool computes the same bits;
   tests compare both). */
__attribute__((visibility("default"))) void seventy_cpu_experts_gated_values(int act, int mode, float gate_cap,
                                                                             float up_cap, const float *g,
                                                                             const float *u, const float *scale,
                                                                             int n, uint16_t *out) {
    Layer L;
    L.act = act;
    L.mode = mode;
    L.gate_cap = gate_cap;
    L.up_cap = up_cap;
    for (int i = 0; i < n; i++) out[i] = _cvtss_sh(gated_value(g[i], u[i], scale[i], L), _MM_FROUND_TO_NEAREST_INT);
}

/* The FP16 bits of the hidden values of the latent MoE (hidden_value: clamp, mode) of n FP32 up products v (tests;
   the GPU expert pool computes the same bits). */
__attribute__((visibility("default"))) void seventy_cpu_experts_hidden_values(float clamp, int mode, const float *v,
                                                                              int n, uint16_t *out) {
    Layer L;
    L.mode = mode;
    L.clamp = clamp;
    L.inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
    for (int i = 0; i < n; i++) out[i] = _cvtss_sh(hidden_value(v[i], L), _MM_FROUND_TO_NEAREST_INT);
}

/* The hidden values of the latent MoE layers for every FP16 value v (bits b = 0 .. 65535): out[b] = the FP16 bits of
   the clamped squared ReLU of v as the up products of rounding mode `mode` give it (hidden_value), for the GPU expert
   pool (csrc/expert_pool.cu), whose kernels compute the CPU's numerics. */
__attribute__((visibility("default"))) void seventy_cpu_experts_hidden_table(float clamp, int mode, uint16_t *out) {
    Layer L;
    L.mode = mode;
    L.clamp = clamp;
    L.inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
    for (int b = 0; b < 65536; b++)
        out[b] = _cvtss_sh(hidden_value(_cvtsh_ss(static_cast<uint16_t>(b)), L), _MM_FROUND_TO_NEAREST_INT);
}

/* The products of `rows` GGUF rows of type type_id (k values each, rows of row_bytes) with `tokens` FP32 vectors
   x [tokens, k]: out FP32 [rows, tokens]. One thread; for tests. Returns -1 for a type without kernel or a GPU
   form (seventy_cpu_unpack first). */
__attribute__((visibility("default"))) int seventy_cpu_dot(int type_id, const void *rows_data, int rows,
                                                            size_t row_bytes, int k, const float *x, int tokens,
                                                            float *out) {
    const TypeInfo *t = find_type(type_id);
    if (!t || t->layout != kLayoutRows || tokens > kMaxTokens || k % t->values) return -1;
    const float *xs[kMaxTokens];
    for (int i = 0; i < tokens; i++) xs[i] = x + static_cast<size_t>(i) * k;
    for (int r = 0; r < rows; r++)
        t->dot(static_cast<const uint8_t *>(rows_data) + r * row_bytes, k, xs, tokens,
               out + static_cast<size_t>(r) * tokens);
    return 0;
}

/* The products of 32 rows of a GPU form type_id (tiles, planar rows, or NVFP4 GEMM tiles with their scales: rows of
   stored_row bytes, scales of scale_row bytes) with `tokens` FP32 vectors x [tokens, k]: out FP32 [32, tokens],
   without row factors. One thread; for tests. Returns -1 for other types. */
__attribute__((visibility("default"))) int seventy_cpu_dot32(int type_id, const void *rows, size_t stored_row,
                                                              const void *scales, size_t scale_row, int k,
                                                              const float *x, int tokens, float *out) {
    const TypeInfo *t = find_type(type_id);
    if (!t || !t->dot32 || tokens > kMaxTokens || k % t->values) return -1;
    const float *xs[kMaxTokens];
    for (int i = 0; i < tokens; i++) xs[i] = x + static_cast<size_t>(i) * k;
    std::vector<uint8_t> buf(static_cast<size_t>(kTileRows) * t->bytes);
    t->dot32(static_cast<const uint8_t *>(rows), stored_row, static_cast<const uint8_t *>(scales), scale_row, k, xs,
             tokens, out, buf.data());
    return 0;
}

/* `rows` rows of k values of a GPU form type_id (planar or tiles; rows a multiple of 32 for tiles) as GGUF rows:
   dst [rows][k / values * block bytes]. For tests. Returns -1 for other types. */
__attribute__((visibility("default"))) int seventy_cpu_unpack(int type_id, const void *src, int rows, int k,
                                                               void *dst) {
    const TypeInfo *t = find_type(type_id);
    if (!t || !t->unpack || k % t->values || (t->layout == kLayoutTiled && rows % kTileRows)) return -1;
    const size_t gguf = static_cast<size_t>(k / t->values) * t->bytes;
    t->unpack(static_cast<const uint8_t *>(src), rows, k / t->values, stored_row_bytes(t, k), gguf,
              static_cast<uint8_t *>(dst));
    return 0;
}

/* The CUDA host-function form of seventy_cpu_experts_run2 (cudaLaunchHostFunc): args points to {int layer, int
   tokens, int k, const uint16_t *x, const int32_t *ids, const float *weights, float *y, const float *scales}. */
struct HostJob {
    int layer, tokens, k;
    const uint16_t *x;
    const int32_t *ids;
    const float *weights;
    float *y;
    const float *scales;
};

__attribute__((visibility("default"))) void seventy_cpu_experts_host_fn(void *args) {
    auto *a = static_cast<HostJob *>(args);
    seventy_cpu_experts_run2(a->layer, a->tokens, a->k, a->x, a->ids, a->weights, a->scales, a->y);
}

/* Stop the workers (they leave their loop; the threads are detached). */
__attribute__((visibility("default"))) void seventy_cpu_experts_shutdown(void) { g_stop.store(true); }

}
