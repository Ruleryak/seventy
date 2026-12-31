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
 *
 * LoRA adapters (seventy_cpu_experts_lora_slot, seventy_cpu_experts_run3): each of the 64 mix slots of a layer holds
 * the parts of one adapter stack (FP16 A [experts][rank][k] and B transposed [experts][rank][n], the GPU's values),
 * and a call gets the step table of its rows (the mix slot of each row). A call with adapter rows has two more
 * phases: before the up items, u = x A of each pick's W1 parts; between the up and the down items, u = h A of its
 * down parts. The sums are FP32 in one order on the host and on the GPU expert pool (csrc/lora_pool.cu): 16 lanes,
 * lane l adds x_i a_i for i = l mod 16 in the order of i with fused multiply-adds, then the lanes in the order of
 * seventy_act::lane_sum16; each output adds dot = fma(u_j, b_j, dot) over j in order, and the parts of the slot in
 * table order: d = fma(scale, dot, d). The W1 terms join the products before the activation (mode 0: the FP16
 * product plus d, rounded to FP16 again; mode 1: the FP32 product plus d), the down terms join each pick's weighted
 * product: fma(w, d, product * pick weight), with w the routing weight of the pick. A call without adapter rows runs
 * no LoRA phase. A whole copy of routed experts is a part of rank 0 (after the LoRA parts of the slot): its table
 * gives each expert's D (the copy less the layer's weight, FP16 [n][k]), and its term of an output is
 * d = fma(scale, dot, d) with dot = x D_c in the order of the shrink (x: the pick's input row, or its hidden values).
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
constexpr int kLoraSlots = 64;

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

/* A LoRA part of a mix slot of a layer (Python: seventy/ops/cpu_experts.py LORA_PART). down 0: a W1 part on the
   W1 columns [col, col + n) (gated forms: the gate rows 0 .. width - 1, then the up rows width .. 2 width - 1; the
   squared ReLU: the up rows); down 1: a down part on the output rows [col, col + n). a: FP16 [experts][rank][k] (k:
   dim for W1, width for down), bt: FP16 [experts][rank][n] (B transposed); scale: the part's factor times the
   adapter's weight in the stack; u_col: the part's first column of u among the parts of its target. Rank 0 with a
   set: a whole copy of the experts; a is then a table of the address of each expert's D (FP16 [n][k]: the copy less
   the layer's weight on the outputs col .. col + n - 1; 0: the expert has no copy), bt is unused and scale is the
   adapter's weight. */
struct LoraPart {
    const uint16_t *a;
    const uint16_t *bt;
    float scale;
    int down;
    int col;
    int n;
    int rank;
    int u_col;
};

/* The LoRA inputs of a layer call: the step table of the call's rows (entries int32 [n][4] of (slot, first, end, 0),
   rows int32: the token rows of each entry from first to end) and each pick's weight of its down term (FP32 [tokens *
   k], or nullptr: the pick weights of the call). */
struct LoraStep {
    const int32_t *entries;
    const int32_t *rows;
    const float *weights;
    int n;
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
    std::vector<LoraPart> lora[kLoraSlots];
    int lora_cols[kLoraSlots][2] = {};

    bool gated() const { return act != kActRelu2; }
    bool has_gate() const { return gated() && !interleaved; }
};

std::vector<Layer *> g_layers;

struct Group {
    int slot;
    int expert;
    int count;
    int offset;
    int mixed;
    int tokens[kMaxTokens];
    int pairs[kMaxTokens];
    float weights[kMaxTokens];
    float scales[kMaxTokens];
    int mixes[kMaxTokens];
    float term_weights[kMaxTokens];
};

/* A LoRA shrink item: the pick (group offset + place) and the index of the part in its mix slot. */
struct LoraItem {
    int pick;
    int part;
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
    bool lora = false;
    std::vector<int> pick_mix, pick_expert, pick_token, token_mix, group_of;
    std::vector<LoraItem> lora_items[2];
    std::vector<float> u;
    int u_ld = 0, u_down = 0;
};

Job g_job;

struct alignas(64) NodeState {
    std::atomic<int> up_next{0};
    std::atomic<int> up_done{0};
    std::atomic<int> down_next{0};
};

NodeState g_node[kNodes];
std::atomic<int> g_lora_next[2];
std::atomic<int> g_lora_done[2];
std::atomic<int> g_generation{0};
std::atomic<int> g_finished{0};
std::atomic<bool> g_stop{false};
int g_workers[kNodes] = {0, 0};
int g_numa[kNodes] = {-1, -1};
std::vector<int> g_cpus[kNodes];
bool g_started = false;
std::atomic<int> g_running{0};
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

/* gated_value with the LoRA terms dg and du of the gate and the up product, where a part covers them (cg, cu): the
   FP16 product (mode 0) or the FP32 product (mode 1) plus the term, rounded to FP16 again in mode 0. */
float gated_value_lora(float g, float u, float scale, float dg, float du, bool cg, bool cu, const Layer &L) {
    float gs = seventy_act::mul(g, scale), us = seventy_act::mul(u, scale);
    if (!L.mode) {
        gs = round_half(gs);
        us = round_half(us);
    }
    if (cg) gs = L.mode ? seventy_act::add(gs, dg) : round_half(seventy_act::add(gs, dg));
    if (cu) us = L.mode ? seventy_act::add(us, du) : round_half(seventy_act::add(us, du));
    if (L.act == kActSwiglu) return round_half(seventy_act::swiglu(gs, us));
    return round_half(seventy_act::situ(gs, us, L.gate_cap, L.up_cap));
}

/* hidden_value with the LoRA term d of the up product where a part covers it (covered), as gated_value_lora. */
float hidden_value_lora(float v, float d, bool covered, const Layer &L) {
    if (L.mode == 0) v = round_half(v);
    if (covered) v = L.mode ? seventy_act::add(v, d) : round_half(seventy_act::add(v, d));
    return round_half(seventy_act::relu2_clamp(v, L.clamp, L.inv_clamp));
}

/* x a over k values (a FP16, x FP32) in the LoRA order: 16 lanes, lane l adds x_i a_i for i = l mod 16 with fused
   multiply-adds in the order of i, then seventy_act::lane_sum16. */
float lora_dot(const uint16_t *a, const float *x, int k) {
    V16 acc = v16_zero();
    int i = 0;
    for (; i + 16 <= k; i += 16) acc = v16_fmadd(v16_half(a + i), v16_load(x + i), acc);
    float lanes[16];
    v16_store(lanes, acc);
    for (; i < k; i++) lanes[i & 15] = seventy_act::fma(_cvtsh_ss(a[i]), x[i], lanes[i & 15]);
    return seventy_act::lane_sum16(lanes);
}

/* The LoRA terms d [n] (n <= 32) of outputs c0 .. c0 + n - 1 of target `down` (0: W1 columns, 1: down rows) of a
   pick, from its u (the parts of its mix slot in table order: d = fma(scale, dot, d), dot = fma(u_j, b_j, dot) over j
   in order). Returns the bits of the outputs that a part covers (bit i: output c0 + i). */
uint32_t lora_terms(const Job &job, const Layer &L, int pick, int down, int c0, int n, float *d) {
    uint32_t cover = 0;
    for (int i = 0; i < n; i++) d[i] = 0.0f;
    const int e = job.pick_expert[pick];
    const float *u = job.u.data() + static_cast<size_t>(pick) * job.u_ld + (down ? job.u_down : 0);
    for (const LoraPart &P : L.lora[job.pick_mix[pick]]) {
        const int lo = c0 > P.col ? c0 : P.col, hi = c0 + n < P.col + P.n ? c0 + n : P.col + P.n;
        if (P.down != down || lo >= hi) continue;
        if (P.rank == 0 && P.a != nullptr) {
            const uint16_t *D = static_cast<const uint16_t *const *>(static_cast<const void *>(P.a))[e];
            if (D == nullptr) continue;
            const int k = down ? L.width : L.dim;
            const float *x = down ? job.h.data() + static_cast<size_t>(pick) * L.width
                                  : job.x.data() + static_cast<size_t>(job.pick_token[pick]) * L.dim;
            for (int c = lo; c < hi; c++) {
                const float dot = lora_dot(D + static_cast<size_t>(c - P.col) * k, x, k);
                d[c - c0] = seventy_act::fma(P.scale, dot, d[c - c0]);
                cover |= 1u << (c - c0);
            }
            continue;
        }
        if (P.rank <= 0) continue;
        const uint16_t *bt = P.bt + static_cast<size_t>(e) * P.rank * P.n;
        const float *up = u + P.u_col;
        int c = lo;
        for (; c + 16 <= hi; c += 16) {
            V16 dot = v16_zero();
            for (int j = 0; j < P.rank; j++)
                dot = v16_fmadd(v16_set1(up[j]), v16_half(bt + static_cast<size_t>(j) * P.n + (c - P.col)), dot);
            float lanes[16];
            v16_store(lanes, dot);
            for (int i = 0; i < 16; i++) d[c - c0 + i] = seventy_act::fma(P.scale, lanes[i], d[c - c0 + i]);
        }
        for (; c < hi; c++) {
            float dot = 0.0f;
            for (int j = 0; j < P.rank; j++)
                dot = seventy_act::fma(up[j], _cvtsh_ss(bt[static_cast<size_t>(j) * P.n + (c - P.col)]), dot);
            d[c - c0] = seventy_act::fma(P.scale, dot, d[c - c0]);
        }
        for (c = lo; c < hi; c++) cover |= 1u << (c - c0);
    }
    return cover;
}

/* A LoRA shrink item of phase 0 (u of a W1 part from the pick's input row) or 1 (u of a down part from the pick's
   hidden values). */
void lora_shrink_item(Job &job, const Layer &L, int phase, LoraItem item) {
    const LoraPart &P = L.lora[job.pick_mix[item.pick]][item.part];
    const int k = phase ? L.width : L.dim;
    const float *x = phase ? job.h.data() + static_cast<size_t>(item.pick) * L.width
                           : job.x.data() + static_cast<size_t>(job.pick_token[item.pick]) * L.dim;
    const uint16_t *a = P.a + static_cast<size_t>(job.pick_expert[item.pick]) * P.rank * k;
    float *u = job.u.data() + static_cast<size_t>(item.pick) * job.u_ld + (phase ? job.u_down : 0) + P.u_col;
    for (int j = 0; j < P.rank; j++) u[j] = lora_dot(a + static_cast<size_t>(j) * k, x, k);
}

/* The LoRA shrink items of phase 0 or 1 of a call, taken from one counter by every worker, then a wait for all of
   them. */
void lora_phase(Job &job, const Layer &L, int phase) {
    const int count = static_cast<int>(job.lora_items[phase].size());
    for (int item = g_lora_next[phase].fetch_add(1); item < count; item = g_lora_next[phase].fetch_add(1)) {
        lora_shrink_item(job, L, phase, job.lora_items[phase][item]);
        g_lora_done[phase].fetch_add(1, std::memory_order_release);
    }
    wait_count(g_lora_done[phase], count);
}

/* The products of rows [r0, r0 + n) of projection P of expert `expert` in slot with the activation vectors xs: out
   [n][tokens], times the expert's row factors (alpha, NVFP4) if any. GPU forms (n = 32) on dot32 with buf, GGUF rows
   one row at a time. */
void proj_rows(const Layer &L, const Proj &P, int slot, int expert, int r0, int n, const float *const *xs, int tokens,
               float *out, std::vector<uint8_t> &buf) {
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
    const float *alpha = P.alpha.data() + static_cast<size_t>(expert) * P.rows + r0;
    for (int r = 0; r < n; r++)
        for (int t = 0; t < tokens; t++) out[r * tokens + t] *= alpha[r];
}

/* up_item of a group with adapter rows: the products of the 32-row tiles, then each pick's LoRA terms of those W1
   columns before the activation (gated_value_lora, hidden_value_lora). */
void up_item_lora(const Job &job, const Layer &L, const Group &g, int r0, const float *const *xs, float *out,
                  float *gv, float *h, std::vector<uint8_t> &buf) {
    float dg[kTileRows] = {}, du[kTileRows] = {};
    for (int a = r0; a < r0 + kUpChunk; a += kTileRows) {
        if (L.interleaved) {
            proj_rows(L, L.up, g.slot, g.expert, 2 * a, kTileRows, xs, g.count, gv, buf);
            proj_rows(L, L.up, g.slot, g.expert, 2 * a + kTileRows, kTileRows, xs, g.count, gv + kTileRows * g.count, buf);
        } else {
            proj_rows(L, L.up, g.slot, g.expert, a, kTileRows, xs, g.count, out, buf);
            if (L.gated()) proj_rows(L, L.gate, g.slot, g.expert, a, kTileRows, xs, g.count, gv, buf);
        }
        for (int t = 0; t < g.count; t++) {
            uint32_t cg = 0, cu = 0;
            if (g.mixes[t] >= 0) {
                const int pick = g.offset + t;
                if (L.gated()) {
                    cg = lora_terms(job, L, pick, 0, a, kTileRows, dg);
                    cu = lora_terms(job, L, pick, 0, L.width + a, kTileRows, du);
                } else {
                    cu = lora_terms(job, L, pick, 0, a, kTileRows, du);
                }
            }
            float *ht = h + static_cast<size_t>(t) * L.width + a;
            for (int r = 0; r < kTileRows; r++) {
                const bool bg = (cg >> r) & 1u, bu = (cu >> r) & 1u;
                if (!L.gated()) {
                    ht[r] = hidden_value_lora(out[r * g.count + t], du[r], bu, L);
                } else if (L.interleaved) {
                    ht[r] = gated_value_lora(gv[2 * r * g.count + t], gv[(2 * r + 1) * g.count + t], g.scales[t],
                                             dg[r], du[r], bg, bu, L);
                } else {
                    ht[r] = gated_value_lora(gv[r * g.count + t], out[r * g.count + t], g.scales[t], dg[r], du[r], bg,
                                             bu, L);
                }
            }
        }
    }
}

void up_item(const Job &job, const Layer &L, int node, int item, const float **xs, float *out,
             std::vector<uint8_t> &buf) {
    const int up_chunks = L.half / kUpChunk;
    const Group &g = job.group[item / up_chunks];
    const int r0 = L.half * node + (item % up_chunks) * kUpChunk;
    float *h = const_cast<float *>(job.h.data()) + static_cast<size_t>(g.offset) * L.width;
    for (int t = 0; t < g.count; t++) xs[t] = job.x.data() + static_cast<size_t>(g.tokens[t]) * L.dim;
    float gv[2 * kTileRows * kMaxTokens];
    if (g.mixed) {
        up_item_lora(job, L, g, r0, xs, out, gv, h, buf);
        return;
    }
    if (L.interleaved) {
        for (int a = r0; a < r0 + kUpChunk; a += kTileRows) {
            proj_rows(L, L.up, g.slot, g.expert, 2 * a, kTileRows, xs, g.count, gv, buf);
            proj_rows(L, L.up, g.slot, g.expert, 2 * a + kTileRows, kTileRows, xs, g.count, gv + kTileRows * g.count, buf);
            for (int r = 0; r < kTileRows; r++)
                for (int t = 0; t < g.count; t++)
                    h[static_cast<size_t>(t) * L.width + a + r] =
                        gated_value(gv[2 * r * g.count + t], gv[(2 * r + 1) * g.count + t], g.scales[t], L);
        }
        return;
    }
    for (int a = r0; a < r0 + kUpChunk; a += kTileRows) {
        proj_rows(L, L.up, g.slot, g.expert, a, kTileRows, xs, g.count, out, buf);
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
        proj_rows(L, L.gate, g.slot, g.expert, a, kTileRows, xs, g.count, gv, buf);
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
    float terms[kMaxTokens][kTileRows];
    uint32_t cover[kMaxTokens];
    for (int gi = 0; gi < job.groups; gi++) {
        const Group &g = job.group[gi];
        const float *h = job.h.data() + static_cast<size_t>(g.offset) * L.width;
        for (int t = 0; t < g.count; t++) xs[t] = h + static_cast<size_t>(t) * L.width;
        proj_rows(L, L.down, g.slot, g.expert, r0, n, xs, g.count, out, buf);
        if (g.mixed) {
            for (int t = 0; t < g.count; t++)
                cover[t] = g.mixes[t] >= 0 ? lora_terms(job, L, g.offset + t, 1, r0, n, terms[t]) : 0u;
            for (int r = r0; r < r1; r++) {
                const float *o = out + (r - r0) * g.count;
                for (int t = 0; t < g.count; t++) {
                    float v = seventy_act::mul(o[t], g.weights[t]);
                    if ((cover[t] >> (r - r0)) & 1u) v = seventy_act::fma(g.term_weights[t], terms[t][r - r0], v);
                    if (L.pairs)
                        y[static_cast<size_t>(g.pairs[t]) * L.dim + r] = v;
                    else
                        d[static_cast<size_t>(g.offset + t) * L.down_chunk + (r - r0)] = v;
                }
            }
            continue;
        }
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
    if (job.lora) lora_phase(job, L, 0);
    for (int k = 0; k < kNodes; k++) {
        const int n = (node + k) % kNodes;
        NodeState &st = g_node[n];
        for (int item = st.up_next.fetch_add(1); item < up_items; item = st.up_next.fetch_add(1)) {
            up_item(job, L, n, item, xs, out.data(), buf);
            st.up_done.fetch_add(1, std::memory_order_release);
        }
    }
    for (int n = 0; n < kNodes; n++) wait_count(g_node[n].up_done, up_items);
    if (job.lora) lora_phase(job, L, 1);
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
    g_running.fetch_sub(1, std::memory_order_acq_rel);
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

/* The LoRA part of a call's job (job.lora: whether a pick has adapter terms): the mix slot of each token from the
   step table, each pick's mix, expert, token and down-term weight, the shrink items of both phases and u. */
void lora_job(Job &job, const Layer &L, const LoraStep *lora, const int32_t *ids, const float *weights) {
    job.lora = false;
    for (int gi = 0; gi < job.groups; gi++) job.group[gi].mixed = 0;
    if (lora == nullptr || lora->entries == nullptr || lora->rows == nullptr) return;
    job.token_mix.assign(job.tokens, -1);
    for (int s = 0; s < lora->n; s++) {
        const int32_t *ent = lora->entries + 4 * s;
        if (ent[0] < 0 || ent[0] >= kLoraSlots || L.lora[ent[0]].empty()) continue;
        for (int i = ent[1]; i < ent[2]; i++)
            if (lora->rows[i] >= 0 && lora->rows[i] < job.tokens) job.token_mix[lora->rows[i]] = ent[0];
    }
    job.pick_mix.assign(job.picks, -1);
    job.pick_expert.assign(job.picks, 0);
    job.pick_token.assign(job.picks, 0);
    job.lora_items[0].clear();
    job.lora_items[1].clear();
    job.group_of.assign(L.experts, -1);
    for (int gi = 0; gi < job.groups; gi++) job.group_of[job.group[gi].expert] = gi;
    int cols[2] = {0, 0};
    for (int i = 0; i < job.tokens * job.k; i++) {
        const int at = job.pick[i];
        if (at < 0) continue;
        const int mix = job.token_mix[i / job.k];
        Group *g = &job.group[job.group_of[ids[i]]];
        const int place = at - g->offset;
        g->mixes[place] = mix;
        g->term_weights[place] = lora->weights ? lora->weights[i] : weights[i];
        job.pick_expert[at] = ids[i];
        job.pick_token[at] = i / job.k;
        if (mix < 0) continue;
        g->mixed = 1;
        job.lora = true;
        job.pick_mix[at] = mix;
        const std::vector<LoraPart> &parts = L.lora[mix];
        for (int q = 0; q < static_cast<int>(parts.size()); q++)
            if (parts[q].rank > 0) job.lora_items[parts[q].down].push_back({at, q});
        for (int t = 0; t < 2; t++) cols[t] = cols[t] > L.lora_cols[mix][t] ? cols[t] : L.lora_cols[mix][t];
    }
    if (!job.lora) return;
    job.u_down = cols[0];
    job.u_ld = cols[0] + cols[1];
    job.u.resize(static_cast<size_t>(job.picks) * job.u_ld);
    for (int p = 0; p < 2; p++) {
        g_lora_next[p].store(0);
        g_lora_done[p].store(0);
    }
}

/* A layer call on the workers. The picks of held experts make one group per expert (in the order in which the
   tokens bring up the experts), each with its tokens in token order; job.pick keeps the place of each pick, so that
   down_item sums each token's picks in their own order. lora: the call's LoRA inputs, or nullptr. */
int compute(int layer, int tokens, int k, const uint16_t *x, const int32_t *ids, const float *weights,
            const float *scales, float *y, const LoraStep *lora = nullptr) {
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
        if (e < 0 || e >= L.experts || slot[e] == -2) continue;
        if (slot[e] < 0) {
            const int held = __atomic_load_n(&L.slot_of[e], __ATOMIC_ACQUIRE);
            if (held < 0) {
                slot[e] = -2;
                continue;
            }
            slot[e] = job.groups;
            job.group[job.groups].slot = held;
            job.group[job.groups].expert = e;
            job.group[job.groups].count = 0;
            job.groups++;
        }
        job.group[slot[e]].count++;
        picks++;
    }
    if (!L.pairs) memset(y, 0, sizeof(float) * tokens * L.dim);
    job.lora = false;
    if (!picks) return 0;
    for (int gi = 0, offset = 0; gi < job.groups; gi++) {
        job.group[gi].offset = offset;
        offset += job.group[gi].count;
        job.group[gi].count = 0;
    }
    for (int i = 0; i < tokens * k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= L.experts || slot[e] < 0) continue;
        Group &g = job.group[slot[e]];
        job.pick[i] = g.offset + g.count;
        g.tokens[g.count] = i / k;
        g.pairs[g.count] = i;
        g.weights[g.count] = weights[i];
        g.scales[g.count] = scales ? scales[i] : 1.0f;
        g.count++;
    }
    job.picks = picks;
    lora_job(job, L, lora, ids, weights);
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
    g_running.store(n0 + n1);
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

/* Set the FP32 factor of each output row of projection proj (0 W1: the up rows, or the gate then the up rows, as
   in region 0; 1 down) for `count` experts of the layer (ids experts[i], held or not: an expert that the GPU expert
   pool holds can come back to the store, seventy_cpu_experts_slot_table): alpha [count][rows], the GPU's per-row
   alpha of NVFP4 GEMM tiles without its factor 2^7. The factors are kept per expert, not per slot. Returns 0, or -1
   for an expert out of range. */
__attribute__((visibility("default"))) int seventy_cpu_experts_set_alpha(int layer, int proj, int count,
                                                                          const int *experts, const float *alpha) {
    Layer &L = *g_layers[layer];
    for (int i = 0; i < count; i++)
        if (experts[i] < 0 || experts[i] >= L.experts) return -1;
    if (proj == 0 && L.has_gate()) {
        const int w = L.width;
        for (Proj *P : {&L.gate, &L.up})
            if (P->alpha.empty()) P->alpha.assign(static_cast<size_t>(L.experts) * w, 0.0f);
        for (int i = 0; i < count; i++) {
            const size_t e = static_cast<size_t>(experts[i]);
            memcpy(L.gate.alpha.data() + e * w, alpha + static_cast<size_t>(i) * 2 * w, w * sizeof(float));
            memcpy(L.up.alpha.data() + e * w, alpha + static_cast<size_t>(i) * 2 * w + w, w * sizeof(float));
        }
        return 0;
    }
    Proj &P = proj == 0 ? L.up : L.down;
    if (P.alpha.empty()) P.alpha.assign(static_cast<size_t>(L.experts) * P.rows, 0.0f);
    for (int i = 0; i < count; i++)
        memcpy(P.alpha.data() + static_cast<size_t>(experts[i]) * P.rows, alpha + static_cast<size_t>(i) * P.rows,
               P.rows * sizeof(float));
    return 0;
}

/* The store slot of each expert of a layer (int [experts], -1: not in the store): the table that each layer call
   reads once per expert (acquire). The GPU expert pool's filler moves experts between the store and its GPU slots
   with it (release stores) when the pool keeps a single host copy. */
__attribute__((visibility("default"))) int *seventy_cpu_experts_slot_table(int layer) {
    return g_layers[layer]->slot_of.data();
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

/* Set the LoRA parts of mix slot `slot` of a layer: count parts (LoraPart, in table order; 0 clears the slot). The
   parts' A and B stay where the caller keeps them. Call it only when no layer call runs or is queued. Returns 0, or
   -1 for a slot out of range or a part outside the layer's sizes. */
__attribute__((visibility("default"))) int seventy_cpu_experts_lora_slot(int layer, int slot, int count,
                                                                          const LoraPart *parts) {
    Layer &L = *g_layers[layer];
    if (slot < 0 || slot >= kLoraSlots || count < 0) return -1;
    const int w1 = L.gated() ? 2 * L.width : L.width;
    int cols[2] = {0, 0};
    for (int i = 0; i < count; i++) {
        const LoraPart &P = parts[i];
        const int limit = P.down ? L.dim : w1;
        if (P.down < 0 || P.down > 1 || P.rank < 0 || P.col < 0 || P.n < 1 || P.col + P.n > limit || P.u_col < 0 ||
            (P.rank > 0 && (P.a == nullptr || P.bt == nullptr)))
            return -1;
        cols[P.down] = cols[P.down] > P.u_col + P.rank ? cols[P.down] : P.u_col + P.rank;
    }
    L.lora[slot].assign(parts, parts + count);
    L.lora_cols[slot][0] = cols[0];
    L.lora_cols[slot][1] = cols[1];
    return 0;
}

/* The routed experts in host memory for `tokens` tokens: x FP16 [tokens, dim], ids int32, weights FP32 and scales
   FP32 (each pick's expert scale factor on the gate and up products of gated forms; nullptr: 1) [tokens, k]. Picks
   of experts that the layer does not hold are skipped. Writes y FP32: [tokens, dim] (sums per token) or [tokens * k,
   dim] (rows of the host picks only). lora: the LoRA inputs of the call (the step table of its rows), or nullptr.
   Returns the number of host picks. */
__attribute__((visibility("default"))) int seventy_cpu_experts_run3(int layer, int tokens, int k, const uint16_t *x,
                                                                     const int32_t *ids, const float *weights,
                                                                     const float *scales, float *y,
                                                                     const LoraStep *lora) {
    double started = g_stats.on ? now_seconds() : 0.0;
    int done = compute(layer, tokens, k, x, ids, weights, scales, y, lora);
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

/* seventy_cpu_experts_run3 without LoRA inputs. */
__attribute__((visibility("default"))) int seventy_cpu_experts_run2(int layer, int tokens, int k, const uint16_t *x,
                                                                     const int32_t *ids, const float *weights,
                                                                     const float *scales, float *y) {
    return seventy_cpu_experts_run3(layer, tokens, k, x, ids, weights, scales, y, nullptr);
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

/* The CUDA host-function form of seventy_cpu_experts_run3 (cudaLaunchHostFunc): args points to {int layer, int
   tokens, int k, const uint16_t *x, const int32_t *ids, const float *weights, float *y, const float *scales, const
   LoraStep *lora}. */
struct HostJob {
    int layer, tokens, k;
    const uint16_t *x;
    const int32_t *ids;
    const float *weights;
    float *y;
    const float *scales;
    const LoraStep *lora;
};

__attribute__((visibility("default"))) void seventy_cpu_experts_host_fn(void *args) {
    auto *a = static_cast<HostJob *>(args);
    seventy_cpu_experts_run3(a->layer, a->tokens, a->k, a->x, a->ids, a->weights, a->scales, a->y, a->lora);
}

/* Stop the workers and wait until they have left their loop (they are detached, so that a process that ends
   without this call does not wait for them), and free every layer (the memory of its regions, except attached ones):
   seventy_cpu_experts_init then starts new workers, and the layer indices start at 0 again. Call it only when no
   layer call runs or is queued (the caller synchronizes its streams first). */
__attribute__((visibility("default"))) void seventy_cpu_experts_shutdown(void) {
    g_stop.store(true);
    while (g_running.load(std::memory_order_acquire) > 0) {
        struct timespec ts = {0, 100000};
        nanosleep(&ts, nullptr);
    }
    g_stop.store(false);
    g_started = false;
    g_generation.store(0);
    g_finished.store(0);
    for (NodeState &n : g_node) {
        n.up_next.store(0);
        n.up_done.store(0);
        n.down_next.store(0);
    }
    for (Layer *L : g_layers) {
        for (int r = 0; r < kRegions; r++)
            if (L->region[r] && !L->external) munmap(L->region[r], L->region_expert[r] * L->slots);
        delete L;
    }
    g_layers.clear();
    g_job = Job();
    g_y = nullptr;
}

}
