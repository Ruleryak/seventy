#include "common.cuh"

#include <cfloat>
#include <cstdlib>
#include <cstring>

/*
 * Tensor-parallel all-reduce for small batches over peer-to-peer GPU memory (NVLink), fused with the residual add
 * and RMS norm that follow it in the model.
 *
 * Every rank allocates one buffer and shares it with CUDA IPC. Buffer layout: kMaxBlocks x kMaxRanks uint32 signal
 * flags, then two data areas (alternating between calls) of world slots of slot_bytes each. Block b of a call:
 *   1. takes epoch = ++counter[b] (the same on every rank, because every rank makes the same calls in order),
 *   2. writes its rows of the local partial sums into slot `rank` of every rank's data area (epoch parity),
 *   3. sets signal[b][rank] = epoch in every rank's buffer with a system-scope release store (after the block's
 *      barrier, so it orders the whole block's pushes) and waits with system-scope acquire loads until its own
 *      signal[b][p] == epoch for every p (cheaper than a full system fence on each side),
 *   4. adds the world slots of its rows in FP32 (rounded once to FP16), adds the residual, and writes the residual
 *      and the RMS-normed row. One block of 1024 threads per row; each thread holds 16-byte slices of the row in
 *      registers from the push to the norm (rows of up to 16384 values).
 * Rows map to blocks the same way on every rank, so a block only waits for the same block of the other ranks.
 * Two data areas are enough: a rank can only start call e + 2 after every peer passed call e + 1's barrier, which
 * every peer reaches only after it has read call e's data.
 */

namespace seventy {
namespace {

constexpr int kMaxRanks = 8;
constexpr int kMaxBlocks = 64;
constexpr int kThreads = 1024;
constexpr int kVecs = 2;
constexpr int kOneShotRows = 8;
constexpr int64_t kSignalBytes = 2 * static_cast<int64_t>(kMaxBlocks) * kMaxRanks * sizeof(uint32_t);

struct ArContext {
  char *buffers[kMaxRanks];
  uint32_t *counters;
  uint32_t *push_epochs;
  int64_t slot_bytes;
  int rank;
  int world;
};

/*
 * Bounded waits. Every wait loop gives up when its data or flag has not arrived after the guard's time limit (for
 * example on a host that reports peer access but drops peer writes), or when another rank gave up already. The
 * first rank that gives up writes site << 8 | (rank + 1) into the guard's abort word, in host memory that all ranks
 * map (seventy_ar_guard), and the host reads it after each step. A wait reads the clock and the guard only after
 * every 1024 polls, so a wait whose data is already there costs nothing more. The guard sits in device memory after
 * the counters, so the kernel parameters keep their size. Time counts in units of 1024 ns (32 bits: 73 minutes).
 */
struct Guard {
  volatile uint32_t *abort;
  uint32_t timeout_units;
  uint32_t pad;
};

constexpr uint32_t kDefaultTimeoutUnits = static_cast<uint32_t>(30ull * 1000 * 1000 * 1000 >> 10);
constexpr int64_t kCounterBytes = 2 * static_cast<int64_t>(kMaxBlocks) * sizeof(uint32_t);

__device__ __forceinline__ uint32_t clock_units() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return static_cast<uint32_t>(t >> 10);
}

struct Spin {
  uint32_t polls = 0;
  uint32_t start = 0;

  __device__ __forceinline__ bool more(const ArContext &ctx, uint32_t site) {
    if ((++polls & 1023u) != 0) return true;
    const Guard *g = reinterpret_cast<const Guard *>(ctx.counters + 2 * kMaxBlocks);
    volatile uint32_t *abort = g->abort;
    if (abort != nullptr && *abort != 0) return false;
    const uint32_t now = clock_units();
    if (start == 0) {
      start = now;
      return true;
    }
    if (now - start < g->timeout_units) return true;
    if (abort != nullptr) *abort = (site << 8) | static_cast<uint32_t>(ctx.rank + 1);
    return false;
  }
};

/*
 * Push protocol (ar_norm_push_kernel). The data is its own flag: an empty slot holds the FP16 NaN 0x7f7f in every
 * half, a sender writes its 16-byte packs straight into the receiver's slot, and the receiver spins on its own
 * slots until no half is 0x7f7f, then writes 0x7f7f back. A payload half equal to 0x7f7f is sent as the NaN 0x7e00.
 * There is no separate flag store and no fence, so a call costs one NVLink write latency per phase. This is the
 * protocol of 1Cat-vLLM's sm70_cross_device_reduce_1stage_push (Apache-2.0), as the lab kernel for the fused
 * all-reduce and Gemma RMS norm used it. FP32 data (ar_sum_push_kernel) uses whole 32-bit words: empty is
 * 0x7f7f7f7f and a payload word equal to it is sent as 0x7f7f7f7e. The push slots have their own region of the
 * buffer (after the flag-protocol data areas), filled with 0x7f by seventy_ar_alloc, and every row block has its own
 * epoch bit (push_epochs, local), so the two halves of the region alternate per row from call to call. Row b of a
 * slot always takes the bytes [b * dim * 4, (b + 1) * dim * 4), for FP16 and FP32 data alike, so no call can write
 * into another row's bytes.
 */
__host__ __device__ inline int64_t push_slot_bytes(int64_t slot_bytes) { return slot_bytes; }

__host__ __device__ inline int64_t push_p1_offset(int world, int64_t slot_bytes) {
  return kSignalBytes + 2 * static_cast<int64_t>(world) * slot_bytes;
}

__host__ __device__ inline int64_t push_p2_offset(int world, int64_t slot_bytes) {
  return push_p1_offset(world, slot_bytes) + 2 * static_cast<int64_t>(world) * push_slot_bytes(slot_bytes);
}

__host__ __device__ inline int64_t push_end(int world, int64_t slot_bytes) {
  return push_p2_offset(world, slot_bytes) + 4 * push_slot_bytes(slot_bytes);
}

constexpr uint32_t kEmpty = 0x7f7f7f7fu;

__device__ __forceinline__ void st_vol(void *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w),
               "l"(p));
}

__device__ __forceinline__ uint4 ld_vol(const void *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ bool is_empty(const uint4 &v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  bool e = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) e |= ((w[i] & 0xffffu) == 0x7f7fu) | ((w[i] >> 16) == 0x7f7fu);
  return e;
}

__device__ __forceinline__ uint4 escape(uint4 v) {
  uint32_t *w = reinterpret_cast<uint32_t *>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((w[i] & 0xffffu) == 0x7f7fu) w[i] = (w[i] & 0xffff0000u) | 0x7e00u;
    if ((w[i] >> 16) == 0x7f7fu) w[i] = (w[i] & 0x0000ffffu) | 0x7e000000u;
  }
  return v;
}

__device__ __forceinline__ uint4 wait_full(const void *p, const ArContext &ctx) {
  uint4 v;
  Spin spin;
  do {
    v = ld_vol(p);
  } while (is_empty(v) && spin.more(ctx, 1));
  return v;
}

__device__ __forceinline__ bool is_empty32(const uint4 &v) {
  return v.x == kEmpty || v.y == kEmpty || v.z == kEmpty || v.w == kEmpty;
}

__device__ __forceinline__ uint4 escape32(uint4 v) {
  v.x = v.x == kEmpty ? kEmpty - 1 : v.x;
  v.y = v.y == kEmpty ? kEmpty - 1 : v.y;
  v.z = v.z == kEmpty ? kEmpty - 1 : v.z;
  v.w = v.w == kEmpty ? kEmpty - 1 : v.w;
  return v;
}

__device__ __forceinline__ uint4 wait_full32(const void *p, const ArContext &ctx) {
  uint4 v;
  Spin spin;
  do {
    v = ld_vol(p);
  } while (is_empty32(v) && spin.more(ctx, 2));
  return v;
}

__device__ __forceinline__ void store_release(uint32_t *p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t load_acquire(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void unpack8(uint4 v, float (&f)[8]) {
  const half2 *h = reinterpret_cast<const half2 *>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 t = __half22float2(h[k]);
    f[2 * k] = t.x;
    f[2 * k + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint4 out;
  half2 *h = reinterpret_cast<half2 *>(&out);
#pragma unroll
  for (int k = 0; k < 4; ++k) h[k] = __floats2half2_rn(f[2 * k], f[2 * k + 1]);
  return out;
}

__global__ void __launch_bounds__(kThreads) ar_norm_kernel(ArContext ctx, half *out, half *residual, const half *x,
                                                           const float *weight, int rows, int dim, float eps) {
  __shared__ float scratch[32];
  __shared__ uint32_t epoch_s;
  const int b = blockIdx.x;
  if (threadIdx.x == 0) {
    epoch_s = ctx.counters[b] + 1;
    ctx.counters[b] = epoch_s;
  }
  __syncthreads();
  const uint32_t epoch = epoch_s;
  const int64_t signal_bytes = kSignalBytes;
  const int64_t area = static_cast<int64_t>(ctx.world) * ctx.slot_bytes;
  const int64_t data_off = signal_bytes + (epoch & 1) * area;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ctx.slot_bytes / static_cast<int64_t>(sizeof(uint4));

  for (int row = b; row < rows; row += gridDim.x) {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + static_cast<int64_t>(row) * vec_per_row;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      const uint4 v = src[i];
      for (int p = 0; p < ctx.world; ++p) {
        uint4 *dst = reinterpret_cast<uint4 *>(ctx.buffers[p] + data_off) + ctx.rank * slot_vecs +
                     static_cast<int64_t>(row) * vec_per_row;
        dst[i] = v;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < ctx.world) {
    uint32_t *flag = reinterpret_cast<uint32_t *>(ctx.buffers[threadIdx.x]) + b * kMaxRanks + ctx.rank;
    store_release(flag, epoch);
    const uint32_t *mine = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank]) + b * kMaxRanks + threadIdx.x;
    Spin spin;
    while (load_acquire(mine) != epoch && spin.more(ctx, 3)) {
    }
  }
  __syncthreads();

  const uint4 *local = reinterpret_cast<const uint4 *>(ctx.buffers[ctx.rank] + data_off);
  for (int row = b; row < rows; row += gridDim.x) {
    uint4 *res = residual != nullptr ? reinterpret_cast<uint4 *>(residual) + static_cast<int64_t>(row) * vec_per_row
                                     : nullptr;
    uint4 *dst = reinterpret_cast<uint4 *>(out) + static_cast<int64_t>(row) * vec_per_row;
    float r[kVecs][8];
    float sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int p = 0; p < ctx.world; ++p) {
        float f[8];
        unpack8(local[p * slot_vecs + static_cast<int64_t>(row) * vec_per_row + i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f[k];
      }
      uint4 sum16 = pack8(acc);
      unpack8(sum16, r[j]);
      if (res != nullptr) {
        float old[8];
        unpack8(res[i], old);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[j][k] += old[k];
        sum16 = pack8(r[j]);
        unpack8(sum16, r[j]);
        if (weight != nullptr) res[i] = sum16;
      }
      if (weight == nullptr) {
        dst[i] = sum16;
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sumsq += r[j][k] * r[j][k];
      }
    }
    if (weight == nullptr) continue;
    const float total = block_sum(sumsq, scratch);
    const float inv = 1.0f / sqrtf(total / dim + eps);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
      const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = r[j][k] * inv * w[k];
      dst[i] = pack8(o);
    }
    __syncthreads();
  }
}

/*
 * Two-shot variant (ar_norm_2shot_kernel), one block per row b. Rows are split into world contiguous shards; the
 * home rank q of row b is b / ceil(rows / world).
 *   1. Every rank writes its partial row b into slot `rank` of the home rank's data area, then sets its
 *      signal[b][rank] = epoch (release); the home rank waits for all of them (acquire).
 *   2. The home rank adds the world slots in FP32 (rounded once to FP16), adds its residual row, writes the residual
 *      and the RMS-normed row, and writes the normed row (and, with gather_residual, the residual row) into slot q
 *      (and slot (q + 1) % world) of every other rank's data area, then sets their signal2[b][q] = epoch.
 *   3. Every other rank waits for signal2[b][q] and copies the row(s) to its out (and residual).
 * Half the NVLink traffic of ar_norm_kernel, but the residual is only correct on the home rank of each row unless
 * gather_residual is set: the model keeps the residual stream sharded between these calls (every call of a forward
 * takes the same path) and gathers it where it reads it. Slot reuse within a call: on another rank, row b of
 * slots q and (q + 1) % world is not written in step 1 (step 1 only writes to home ranks). Across calls the two data
 * areas alternate as in ar_norm_kernel; every barrier of a call depends on every rank having finished step 1 of
 * that call, so call e + 2 cannot write an area that call e still reads.
 */
__global__ void __launch_bounds__(kThreads) ar_norm_2shot_kernel(ArContext ctx, half *out, half *residual,
                                                                 const half *x, const float *weight, int rows,
                                                                 int dim, float eps, int gather_residual) {
  __shared__ float scratch[32];
  __shared__ uint32_t epoch_s;
  const int b = blockIdx.x;
  if (threadIdx.x == 0) {
    epoch_s = ctx.counters[b] + 1;
    ctx.counters[b] = epoch_s;
  }
  __syncthreads();
  const uint32_t epoch = epoch_s;
  const int64_t area = static_cast<int64_t>(ctx.world) * ctx.slot_bytes;
  const int64_t data_off = kSignalBytes + (epoch & 1) * area;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ctx.slot_bytes / static_cast<int64_t>(sizeof(uint4));
  const int per = (rows + ctx.world - 1) / ctx.world;
  const int home = b / per;
  const bool mine = home == ctx.rank;
  const int64_t row_off = static_cast<int64_t>(b) * vec_per_row;

  {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
    uint4 *dst = reinterpret_cast<uint4 *>(ctx.buffers[home] + data_off) + ctx.rank * slot_vecs + row_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i < vec_per_row) dst[i] = src[i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    store_release(reinterpret_cast<uint32_t *>(ctx.buffers[home]) + b * kMaxRanks + ctx.rank, epoch);
  if (mine && threadIdx.x < ctx.world) {
    const uint32_t *flag = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank]) + b * kMaxRanks + threadIdx.x;
    Spin spin;
    while (load_acquire(flag) != epoch && spin.more(ctx, 4)) {
    }
  }
  __syncthreads();

  const int64_t signal2 = static_cast<int64_t>(kMaxBlocks) * kMaxRanks;
  uint4 *res = residual != nullptr ? reinterpret_cast<uint4 *>(residual) + row_off : nullptr;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + row_off;
  if (mine) {
    const uint4 *local = reinterpret_cast<const uint4 *>(ctx.buffers[ctx.rank] + data_off) + row_off;
    float r[kVecs][8];
    uint4 rnew[kVecs];
    float sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int p = 0; p < ctx.world; ++p) {
        float f[8];
        unpack8(local[p * slot_vecs + i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f[k];
      }
      uint4 sum16 = pack8(acc);
      unpack8(sum16, r[j]);
      if (res != nullptr) {
        float old[8];
        unpack8(res[i], old);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[j][k] += old[k];
        sum16 = pack8(r[j]);
        unpack8(sum16, r[j]);
      }
      rnew[j] = sum16;
#pragma unroll
      for (int k = 0; k < 8; ++k) sumsq += r[j][k] * r[j][k];
    }
    const float total = block_sum(sumsq, scratch);
    const float inv = 1.0f / sqrtf(total / dim + eps);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
      const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = r[j][k] * inv * w[k];
      const uint4 o16 = pack8(o);
      dst[i] = o16;
      if (res != nullptr) res[i] = rnew[j];
      for (int p = 0; p < ctx.world; ++p) {
        if (p == ctx.rank) continue;
        uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[p] + data_off) + row_off;
        g[home * slot_vecs + i] = o16;
        if (gather_residual) g[((home + 1) % ctx.world) * slot_vecs + i] = rnew[j];
      }
    }
    __syncthreads();
    if (threadIdx.x < ctx.world && threadIdx.x != ctx.rank)
      store_release(reinterpret_cast<uint32_t *>(ctx.buffers[threadIdx.x]) + signal2 + b * kMaxRanks + ctx.rank,
                    epoch);
    return;
  }
  if (threadIdx.x == 0) {
    const uint32_t *flag = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank]) + signal2 + b * kMaxRanks + home;
    Spin spin;
    while (load_acquire(flag) != epoch && spin.more(ctx, 5)) {
    }
  }
  __syncthreads();
  const uint4 *g = reinterpret_cast<const uint4 *>(ctx.buffers[ctx.rank] + data_off) + row_off;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i >= vec_per_row) break;
    dst[i] = g[home * slot_vecs + i];
    if (gather_residual && res != nullptr) res[i] = g[((home + 1) % ctx.world) * slot_vecs + i];
  }
}

/*
 * ar_norm_push_kernel: the two-shot all-reduce and norm of ar_norm_2shot_kernel (same rows per home rank, same
 * rounding, same sharded residual) on the push protocol above. One block per row b; thread i handles 16-byte packs
 * i and i + 1024 of the row.
 *   1. Every rank writes its partial row b into slot `rank` of the home rank's phase-1 area.
 *   2. The home rank waits for its world slots, adds them in FP32 in rank order (rounded once to FP16), adds its
 *      residual row, writes the residual and the RMS-normed row, empties its slots, and writes the normed row (and,
 *      with gather_residual, the residual row) into every other rank's phase-2 area.
 *   3. Every other rank waits for the row(s) in its phase-2 area, copies them and empties the slots.
 */
__global__ void __launch_bounds__(kThreads) ar_norm_push_kernel(ArContext ctx, half *out, half *residual,
                                                                const half *x, const float *weight, int rows,
                                                                int dim, float eps, int gather_residual) {
  __shared__ float scratch[32];
  const int b = blockIdx.x;
  const uint32_t parity = ctx.push_epochs[b] & 1u;
  const int64_t ps = push_slot_bytes(ctx.slot_bytes);
  const int64_t p1 = push_p1_offset(ctx.world, ctx.slot_bytes) + parity * ctx.world * ps;
  const int64_t p2 = push_p2_offset(ctx.world, ctx.slot_bytes) + parity * 2 * ps;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ps / static_cast<int64_t>(sizeof(uint4));
  const int per = (rows + ctx.world - 1) / ctx.world;
  const int home = b / per;
  const bool mine = home == ctx.rank;
  const int64_t row_off = static_cast<int64_t>(b) * vec_per_row;
  const int64_t slot_off = static_cast<int64_t>(b) * (dim / 4);
  const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);

  {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
    uint4 *dst = reinterpret_cast<uint4 *>(ctx.buffers[home] + p1) + ctx.rank * slot_vecs + slot_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i < vec_per_row) st_vol(dst + i, escape(src[i]));
    }
  }
  uint4 *res = residual != nullptr ? reinterpret_cast<uint4 *>(residual) + row_off : nullptr;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + row_off;
  if (mine) {
    uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + slot_off;
    float r[kVecs][8];
    uint4 rnew[kVecs];
    float sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int p = 0; p < ctx.world; ++p) {
        float f[8];
        unpack8(wait_full(local + p * slot_vecs + i, ctx), f);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f[k];
      }
      for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
      uint4 sum16 = pack8(acc);
      unpack8(sum16, r[j]);
      if (res != nullptr) {
        float old[8];
        unpack8(res[i], old);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[j][k] += old[k];
        sum16 = pack8(r[j]);
        unpack8(sum16, r[j]);
      }
      rnew[j] = sum16;
#pragma unroll
      for (int k = 0; k < 8; ++k) sumsq += r[j][k] * r[j][k];
    }
    const float total = block_sum(sumsq, scratch);
    const float inv = 1.0f / sqrtf(total / dim + eps);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
      const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = r[j][k] * inv * w[k];
      const uint4 o16 = pack8(o);
      dst[i] = o16;
      if (res != nullptr) res[i] = rnew[j];
      const uint4 o_esc = escape(o16), r_esc = escape(rnew[j]);
      for (int p = 0; p < ctx.world; ++p) {
        if (p == ctx.rank) continue;
        uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[p] + p2) + slot_off;
        st_vol(g + i, o_esc);
        if (gather_residual) st_vol(g + slot_vecs + i, r_esc);
      }
    }
  } else {
    uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p2) + slot_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i >= vec_per_row) break;
      dst[i] = wait_full(g + i, ctx);
      st_vol(g + i, empty);
      if (gather_residual) {
        const uint4 rv = wait_full(g + slot_vecs + i, ctx);
        st_vol(g + slot_vecs + i, empty);
        if (res != nullptr) res[i] = rv;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
}

/*
 * ar_norm_push_all_kernel: the two-shot all-reduce and norm with the structure of the lab kernel for the fused
 * all-reduce and norm (the critical path holds only the sum): the home rank of row b waits for its world slots,
 * adds them in FP32 in rank order, rounds once to FP16 and writes the sum into every other rank's phase-2 area at
 * once; then every rank adds the sum to its residual row, takes the RMS norm and writes both. Same rounding as
 * ar_norm_push_kernel (bitwise the same output), with the residual complete on every rank. Without weight, out is
 * the sum (plus the residual, which is then not written). Packs i and i + blockDim.x of the row per thread.
 */
__global__ void __launch_bounds__(kThreads) ar_norm_push_all_kernel(ArContext ctx, half *out, half *residual,
                                                                    const half *x, const float *weight, int rows,
                                                                    int dim, float eps) {
  __shared__ float scratch[32];
  const int b = blockIdx.x;
  const int nt = blockDim.x;
  const uint32_t parity = ctx.push_epochs[b] & 1u;
  const int64_t ps = push_slot_bytes(ctx.slot_bytes);
  const int64_t p1 = push_p1_offset(ctx.world, ctx.slot_bytes) + parity * ctx.world * ps;
  const int64_t p2 = push_p2_offset(ctx.world, ctx.slot_bytes) + parity * 2 * ps;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ps / static_cast<int64_t>(sizeof(uint4));
  const int per = (rows + ctx.world - 1) / ctx.world;
  const int home = b / per;
  const int64_t row_off = static_cast<int64_t>(b) * vec_per_row;
  const int64_t slot_off = static_cast<int64_t>(b) * (dim / 4);
  const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);

  {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
    uint4 *dst = reinterpret_cast<uint4 *>(ctx.buffers[home] + p1) + ctx.rank * slot_vecs + slot_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i < vec_per_row) st_vol(dst + i, escape(src[i]));
    }
  }
  float r[kVecs][8];
  if (home == ctx.rank) {
    uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + slot_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i >= vec_per_row) break;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int p = 0; p < ctx.world; ++p) {
        float f[8];
        unpack8(wait_full(local + p * slot_vecs + i, ctx), f);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f[k];
      }
      const uint4 sum16 = pack8(acc);
      const uint4 s_esc = escape(sum16);
      for (int p = 0; p < ctx.world; ++p) {
        if (p == ctx.rank) continue;
        st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p2) + slot_off + i, s_esc);
      }
      for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
      unpack8(sum16, r[j]);
    }
  } else {
    uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p2) + slot_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i >= vec_per_row) break;
      unpack8(wait_full(g + i, ctx), r[j]);
      st_vol(g + i, empty);
    }
  }
  uint4 *res = residual != nullptr ? reinterpret_cast<uint4 *>(residual) + row_off : nullptr;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + row_off;
  uint4 rnew[kVecs];
  float sumsq = 0.0f;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    if (res != nullptr) {
      float old[8];
      unpack8(res[i], old);
#pragma unroll
      for (int k = 0; k < 8; ++k) r[j][k] += old[k];
    }
    rnew[j] = pack8(r[j]);
    unpack8(rnew[j], r[j]);
#pragma unroll
    for (int k = 0; k < 8; ++k) sumsq += r[j][k] * r[j][k];
  }
  if (weight == nullptr) {
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i < vec_per_row) dst[i] = rnew[j];
    }
    __syncthreads();
    if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
    return;
  }
  const float total = block_sum(sumsq, scratch);
  const float inv = 1.0f / sqrtf(total / dim + eps);
  const float4 *w4 = reinterpret_cast<const float4 *>(weight);
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
    const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    float o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = r[j][k] * inv * w[k];
    dst[i] = pack8(o);
    if (res != nullptr) res[i] = rnew[j];
  }
  __syncthreads();
  if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
}

/*
 * ar_norm_push_one_kernel: the one-shot form of ar_norm_push_all_kernel for up to kOneShotRows rows (faster for few
 * rows, slower for many): every rank writes its row b
 * into slot `rank` of every rank's phase-1 area at once, waits for all world slots of its own area, adds them in
 * FP32 in rank order, rounds once to FP16 and goes on as ar_norm_push_all_kernel. The sum is the same as the home
 * rank's there (bitwise the same output), with one NVLink write per call instead of two; each rank clears its own
 * slots, and the slots alternate per row with the epoch bit as in the two-shot forms, so the forms can follow each
 * other from call to call.
 */
__global__ void __launch_bounds__(kThreads) ar_norm_push_one_kernel(ArContext ctx, half *out, half *residual,
                                                                    const half *x, const float *weight, int rows,
                                                                    int dim, float eps) {
  __shared__ float scratch[32];
  const int b = blockIdx.x;
  const int nt = blockDim.x;
  const uint32_t parity = ctx.push_epochs[b] & 1u;
  const int64_t ps = push_slot_bytes(ctx.slot_bytes);
  const int64_t p1 = push_p1_offset(ctx.world, ctx.slot_bytes) + parity * ctx.world * ps;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ps / static_cast<int64_t>(sizeof(uint4));
  const int64_t row_off = static_cast<int64_t>(b) * vec_per_row;
  const int64_t slot_off = static_cast<int64_t>(b) * (dim / 4);
  const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
  {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i >= vec_per_row) break;
      const uint4 v = escape(src[i]);
      for (int p = 0; p < ctx.world; ++p)
        st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p1) + ctx.rank * slot_vecs + slot_off + i, v);
    }
  }
  float r[kVecs][8];
  uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + slot_off;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = 0; p < ctx.world; ++p) {
      float f[8];
      unpack8(wait_full(local + p * slot_vecs + i, ctx), f);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += f[k];
    }
    for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
    unpack8(pack8(acc), r[j]);
  }
  uint4 *res = residual != nullptr ? reinterpret_cast<uint4 *>(residual) + row_off : nullptr;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + row_off;
  uint4 rnew[kVecs];
  float sumsq = 0.0f;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    if (res != nullptr) {
      float old[8];
      unpack8(res[i], old);
#pragma unroll
      for (int k = 0; k < 8; ++k) r[j][k] += old[k];
    }
    rnew[j] = pack8(r[j]);
    unpack8(rnew[j], r[j]);
#pragma unroll
    for (int k = 0; k < 8; ++k) sumsq += r[j][k] * r[j][k];
  }
  if (weight == nullptr) {
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i < vec_per_row) dst[i] = rnew[j];
    }
    __syncthreads();
    if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
    return;
  }
  const float total = block_sum(sumsq, scratch);
  const float inv = 1.0f / sqrtf(total / dim + eps);
  const float4 *w4 = reinterpret_cast<const float4 *>(weight);
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
    const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    float o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = r[j][k] * inv * w[k];
    dst[i] = pack8(o);
    if (res != nullptr) res[i] = rnew[j];
  }
  __syncthreads();
  if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
}

/*
 * ar_sum_push_kernel: two-shot FP32 all-reduce of [rows, dim] on the push protocol (FP32 words), one block per row
 * b, same home ranks as ar_norm_push_kernel. The home rank adds the world partial rows in rank order, as
 * ar_sum_f32_kernel does, so the result is bitwise the same, and sends the sum to every other rank.
 */
__global__ void __launch_bounds__(kThreads) ar_sum_push_kernel(ArContext ctx, float *out, const float *x, int rows,
                                                               int dim) {
  const int b = blockIdx.x;
  const uint32_t parity = ctx.push_epochs[b] & 1u;
  const int64_t ps = push_slot_bytes(ctx.slot_bytes);
  const int64_t p1 = push_p1_offset(ctx.world, ctx.slot_bytes) + parity * ctx.world * ps;
  const int64_t p2 = push_p2_offset(ctx.world, ctx.slot_bytes) + parity * 2 * ps;
  const int vecs = dim / 4;
  const int64_t slot_vecs = ps / static_cast<int64_t>(sizeof(uint4));
  const int per = (rows + ctx.world - 1) / ctx.world;
  const int home = b / per;
  const int64_t off = static_cast<int64_t>(b) * vecs;
  const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
  const uint4 *src = reinterpret_cast<const uint4 *>(x) + off;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + off;
  {
    uint4 *slot = reinterpret_cast<uint4 *>(ctx.buffers[home] + p1) + ctx.rank * slot_vecs + off;
    for (int i = threadIdx.x; i < vecs; i += kThreads) st_vol(slot + i, escape32(src[i]));
  }
  if (home == ctx.rank) {
    uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + off;
    for (int i = threadIdx.x; i < vecs; i += kThreads) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int p = 0; p < ctx.world; ++p) {
        const uint4 v = wait_full32(local + p * slot_vecs + i, ctx);
        acc.x += __uint_as_float(v.x);
        acc.y += __uint_as_float(v.y);
        acc.z += __uint_as_float(v.z);
        acc.w += __uint_as_float(v.w);
      }
      for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
      const uint4 sum = make_uint4(__float_as_uint(acc.x), __float_as_uint(acc.y), __float_as_uint(acc.z),
                                   __float_as_uint(acc.w));
      dst[i] = sum;
      const uint4 sum_esc = escape32(sum);
      for (int p = 0; p < ctx.world; ++p)
        if (p != ctx.rank) st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p2) + off + i, sum_esc);
    }
  } else {
    uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p2) + off;
    for (int i = threadIdx.x; i < vecs; i += kThreads) {
      dst[i] = wait_full32(g + i, ctx);
      st_vol(g + i, empty);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
}

/*
 * Plain FP32 all-reduce of [rows, dim] (the drafter's partial sums), with the same buffers, epochs and barrier as
 * ar_norm_kernel. Each rank's FP32 slice fits the slot because the slot is sized for max_rows FP32 rows.
 */
__global__ void __launch_bounds__(kThreads) ar_sum_f32_kernel(ArContext ctx, float *out, const float *x, int rows,
                                                              int dim) {
  __shared__ uint32_t epoch_s;
  const int b = blockIdx.x;
  if (threadIdx.x == 0) {
    epoch_s = ctx.counters[b] + 1;
    ctx.counters[b] = epoch_s;
  }
  __syncthreads();
  const uint32_t epoch = epoch_s;
  const int64_t signal_bytes = kSignalBytes;
  const int64_t area = static_cast<int64_t>(ctx.world) * ctx.slot_bytes;
  const int64_t data_off = signal_bytes + (epoch & 1) * area;
  const int vec_per_row = dim / 4;
  const int64_t slot_vecs = ctx.slot_bytes / static_cast<int64_t>(sizeof(float4));
  for (int row = b; row < rows; row += gridDim.x) {
    const float4 *src = reinterpret_cast<const float4 *>(x) + static_cast<int64_t>(row) * vec_per_row;
    for (int i = threadIdx.x; i < vec_per_row; i += kThreads) {
      const float4 v = src[i];
      for (int p = 0; p < ctx.world; ++p)
        reinterpret_cast<float4 *>(ctx.buffers[p] + data_off)[ctx.rank * slot_vecs + static_cast<int64_t>(row) *
                                                                   vec_per_row + i] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < ctx.world) {
    uint32_t *flag = reinterpret_cast<uint32_t *>(ctx.buffers[threadIdx.x]) + b * kMaxRanks + ctx.rank;
    store_release(flag, epoch);
    const uint32_t *mine = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank]) + b * kMaxRanks + threadIdx.x;
    Spin spin;
    while (load_acquire(mine) != epoch && spin.more(ctx, 6)) {
    }
  }
  __syncthreads();
  const float4 *local = reinterpret_cast<const float4 *>(ctx.buffers[ctx.rank] + data_off);
  for (int row = b; row < rows; row += gridDim.x) {
    float4 *dst = reinterpret_cast<float4 *>(out) + static_cast<int64_t>(row) * vec_per_row;
    for (int i = threadIdx.x; i < vec_per_row; i += kThreads) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int p = 0; p < ctx.world; ++p) {
        const float4 v = local[p * slot_vecs + static_cast<int64_t>(row) * vec_per_row + i];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      dst[i] = acc;
    }
  }
}

/*
 * Split attention merge over peer-to-peer memory (seventy_ar_attn_merge). The two ranks that share a KV head (KV
 * cache split 2, seventy_attn_prep_split) each attended over their share of its tokens for all its query heads (the
 * workspace of seventy_qsa_attention). One block of kPairDim threads per unit (row, own head j):
 *   1. merges the splits of the peer's own head j into one part (the output sums relative to the part's maximum,
 *      the maximum and the sum of the exponentials: kPairWords FP32 words) and writes it straight into the peer's
 *      pair area at the unit;
 *   2. merges the splits of its own head j, waits for the peer's part of that head in its own pair area (every word
 *      is its own flag, as in ar_sum_push_kernel), merges the two parts, rounds and multiplies by sigmoid(gate) as
 *      seventy_attention_combine does, and empties its area.
 * The pair area (two halves after the push areas) and one epoch per unit (after the guard) are separate from the
 * all-reduce's: a pair call only waits for the peer, so it must not use slots that a call with other ranks could
 * still read. A sender writes half e % 2 of a unit in call e only after it read the peer's part of call e - 1, which
 * the peer wrote after it had emptied the unit in call e - 2. Calls with more than kPairUnits units go in parts of
 * whole rows.
 */
constexpr int kPairDim = 256;
constexpr int kPairWords = kPairDim + 4;
constexpr int kPairUnits = 512;
constexpr int64_t kPairBytes = 2 * static_cast<int64_t>(kPairUnits) * kPairWords * sizeof(float);

__host__ __device__ inline int64_t pair_offset(int world, int64_t slot_bytes) { return push_end(world, slot_bytes); }

__device__ __forceinline__ void st_vol32(uint32_t *p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(v), "l"(p));
}

__device__ __forceinline__ uint32_t ld_vol32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t send_word(float v) {
  const uint32_t u = __float_as_uint(v);
  return u == kEmpty ? kEmpty - 1 : u;
}

__device__ __forceinline__ float wait_word(const uint32_t *p, const ArContext &ctx) {
  uint32_t v;
  Spin spin;
  do {
    v = ld_vol32(p);
  } while (v == kEmpty && spin.more(ctx, 7));
  return __uint_as_float(v);
}

__device__ __forceinline__ void merge_splits(const float *po, const float *pml, int64_t base, int splits, int d,
                                             float &m, float &l, float &o) {
  m = -FLT_MAX;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, pml[(base + s) * 2]);
  l = 0.0f;
  o = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float ms = pml[(base + s) * 2];
    if (ms == -FLT_MAX) continue;
    const float w = expf(ms - m);
    l += pml[(base + s) * 2 + 1] * w;
    o += po[(base + s) * kPairDim + d] * w;
  }
}

__global__ void __launch_bounds__(kPairDim) ar_attn_merge_kernel(ArContext ctx, half *out, const float *po,
                                                                 const float *pml, const half *qkv, int ld, int row0,
                                                                 int hq, int splits, int own0, int own, int peer,
                                                                 int peer_own0) {
  const int lt = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
  const int t = row0 + lt;
  const int unit = lt * own + j;
  uint32_t *epochs = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(ctx.counters) + kCounterBytes +
                                                  sizeof(Guard));
  const uint32_t parity = epochs[unit] & 1u;
  const int64_t off = pair_offset(ctx.world, ctx.slot_bytes) +
                      (static_cast<int64_t>(parity) * kPairUnits + unit) * kPairWords * sizeof(float);
  float m, l, o;
  merge_splits(po, pml, (static_cast<int64_t>(t) * hq + peer_own0 + j) * splits, splits, d, m, l, o);
  uint32_t *dst = reinterpret_cast<uint32_t *>(ctx.buffers[peer] + off);
  st_vol32(dst + d, send_word(o));
  if (d == 0) {
    st_vol32(dst + kPairDim, send_word(m));
    st_vol32(dst + kPairDim + 1, send_word(l));
  }
  merge_splits(po, pml, (static_cast<int64_t>(t) * hq + own0 + j) * splits, splits, d, m, l, o);
  uint32_t *mine = reinterpret_cast<uint32_t *>(ctx.buffers[ctx.rank] + off);
  const float o1 = wait_word(mine + d, ctx);
  const float m1 = wait_word(mine + kPairDim, ctx);
  const float l1 = wait_word(mine + kPairDim + 1, ctx);
  st_vol32(mine + d, kEmpty);
  const float mx = fmaxf(m, m1);
  const float w0 = m == -FLT_MAX ? 0.0f : expf(m - mx);
  const float w1 = m1 == -FLT_MAX ? 0.0f : expf(m1 - mx);
  const float a = __half2float(__float2half_rn((o * w0 + o1 * w1) / (l * w0 + l1 * w1)));
  const float g = __half2float(qkv[static_cast<int64_t>(t) * ld + (own0 + j) * 2 * kPairDim + kPairDim + d]);
  out[(static_cast<int64_t>(t) * own + j) * kPairDim + d] = __float2half_rn(a / (1.0f + expf(-g)));
  __syncthreads();
  if (d == 0) {
    st_vol32(mine + kPairDim, kEmpty);
    st_vol32(mine + kPairDim + 1, kEmpty);
    epochs[unit] += 1;
  }
}

/*
 * ar_nano_streams_kernel: the all-reduce of a branch output of Mistral 5 Nano (FP16 partial sums [rows, dim]) on the
 * push protocol, one-shot (kOneShot, as ar_norm_push_one_kernel) or two-shot (as ar_norm_push_all_kernel), with the
 * same FP32 sum in rank order rounded once to FP16; then, in the same block, the work of seventy_nano_streams
 * (csrc/nano_streams.cu) on the row: the write of the sum into the 3 FP32 streams [rows, 3, dim] and up to two normed
 * reads, in the arithmetic of that kernel. A block boundary of the model then takes one launch instead of two.
 * kV vectors of 8 values per thread and at most kMaxThreads threads: rows of up to 4096 values take kV 1 with 512
 * threads, so the epilogue's values fit in registers. With kLatent, the row also carries the FP32 latent sums of the
 * routed experts (lat [rows, lw], lw <= dim / 2, after the FP16 values in the row's slot, FP32 words): they are
 * summed in rank order without rounding and leave as rms_norm(sum) * lat_w in FP16 (lat_out), the arithmetic of
 * moe_latent_norm_kernel (csrc/latent_moe.cu).
 */
template <bool kOneShot, int kV, int kMaxThreads, bool kLatent>
__global__ void __launch_bounds__(kMaxThreads) ar_nano_streams_kernel(
    ArContext ctx, const half *x, int rows, int dim, float *streams, const float *retention, const float *write,
    const float *read1, const float *norm1, half *out1, const float *read2, const float *norm2, half *out2,
    float eps, const float *lat, int lw, const float *lat_w, half *lat_out, float lat_eps) {
  constexpr int kCount = 3;
  __shared__ float scratch[32];
  const int b = blockIdx.x;
  const int nt = blockDim.x;
  const uint32_t parity = ctx.push_epochs[b] & 1u;
  const int64_t ps = push_slot_bytes(ctx.slot_bytes);
  const int64_t p1 = push_p1_offset(ctx.world, ctx.slot_bytes) + parity * ctx.world * ps;
  const int vec_per_row = dim / 8;
  const int64_t slot_vecs = ps / static_cast<int64_t>(sizeof(uint4));
  const int64_t row_off = static_cast<int64_t>(b) * vec_per_row;
  const int64_t slot_off = static_cast<int64_t>(b) * (dim / 4);
  const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
  const int lvecs = kLatent ? lw / 4 : 0;
  const bool lat_thread = kLatent && static_cast<int>(threadIdx.x) < lvecs;
  float r[kV][8];
  float4 ls = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (kOneShot) {
    const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
#pragma unroll
    for (int j = 0; j < kV; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i >= vec_per_row) break;
      const uint4 v = escape(src[i]);
      for (int p = 0; p < ctx.world; ++p)
        st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p1) + ctx.rank * slot_vecs + slot_off + i, v);
    }
    if (lat_thread) {
      const uint4 v = escape32(reinterpret_cast<const uint4 *>(lat + static_cast<int64_t>(b) * lw)[threadIdx.x]);
      for (int p = 0; p < ctx.world; ++p)
        st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p1) + ctx.rank * slot_vecs + slot_off + vec_per_row +
                   threadIdx.x,
               v);
    }
    uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + slot_off;
#pragma unroll
    for (int j = 0; j < kV; ++j) {
      const int i = threadIdx.x + j * nt;
      if (i >= vec_per_row) break;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int p = 0; p < ctx.world; ++p) {
        float f[8];
        unpack8(wait_full(local + p * slot_vecs + i, ctx), f);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f[k];
      }
      for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
      unpack8(pack8(acc), r[j]);
    }
    if (lat_thread) {
      for (int p = 0; p < ctx.world; ++p) {
        const uint4 w = wait_full32(local + p * slot_vecs + vec_per_row + threadIdx.x, ctx);
        ls.x += __uint_as_float(w.x);
        ls.y += __uint_as_float(w.y);
        ls.z += __uint_as_float(w.z);
        ls.w += __uint_as_float(w.w);
      }
      for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + vec_per_row + threadIdx.x, empty);
    }
  } else {
    const int64_t p2 = push_p2_offset(ctx.world, ctx.slot_bytes) + parity * 2 * ps;
    const int per = (rows + ctx.world - 1) / ctx.world;
    const int home = b / per;
    {
      const uint4 *src = reinterpret_cast<const uint4 *>(x) + row_off;
      uint4 *dst = reinterpret_cast<uint4 *>(ctx.buffers[home] + p1) + ctx.rank * slot_vecs + slot_off;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        const int i = threadIdx.x + j * nt;
        if (i < vec_per_row) st_vol(dst + i, escape(src[i]));
      }
      if (lat_thread)
        st_vol(dst + vec_per_row + threadIdx.x,
               escape32(reinterpret_cast<const uint4 *>(lat + static_cast<int64_t>(b) * lw)[threadIdx.x]));
    }
    if (home == ctx.rank) {
      uint4 *local = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p1) + slot_off;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        const int i = threadIdx.x + j * nt;
        if (i >= vec_per_row) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int p = 0; p < ctx.world; ++p) {
          float f[8];
          unpack8(wait_full(local + p * slot_vecs + i, ctx), f);
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[k] += f[k];
        }
        const uint4 sum16 = pack8(acc);
        const uint4 s_esc = escape(sum16);
        for (int p = 0; p < ctx.world; ++p) {
          if (p == ctx.rank) continue;
          st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p2) + slot_off + i, s_esc);
        }
        for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + i, empty);
        unpack8(sum16, r[j]);
      }
      if (lat_thread) {
        for (int p = 0; p < ctx.world; ++p) {
          const uint4 w = wait_full32(local + p * slot_vecs + vec_per_row + threadIdx.x, ctx);
          ls.x += __uint_as_float(w.x);
          ls.y += __uint_as_float(w.y);
          ls.z += __uint_as_float(w.z);
          ls.w += __uint_as_float(w.w);
        }
        const uint4 s_esc = escape32(make_uint4(__float_as_uint(ls.x), __float_as_uint(ls.y), __float_as_uint(ls.z),
                                                __float_as_uint(ls.w)));
        for (int p = 0; p < ctx.world; ++p) {
          if (p == ctx.rank) continue;
          st_vol(reinterpret_cast<uint4 *>(ctx.buffers[p] + p2) + slot_off + vec_per_row + threadIdx.x, s_esc);
        }
        for (int p = 0; p < ctx.world; ++p) st_vol(local + p * slot_vecs + vec_per_row + threadIdx.x, empty);
      }
    } else {
      uint4 *g = reinterpret_cast<uint4 *>(ctx.buffers[ctx.rank] + p2) + slot_off;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        const int i = threadIdx.x + j * nt;
        if (i >= vec_per_row) break;
        unpack8(wait_full(g + i, ctx), r[j]);
        st_vol(g + i, empty);
      }
      if (lat_thread) {
        const uint4 w = wait_full32(g + vec_per_row + threadIdx.x, ctx);
        ls = make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
        st_vol(g + vec_per_row + threadIdx.x, empty);
      }
    }
  }
  float ret[kCount], wr[kCount], f1[kCount], f2[kCount];
#pragma unroll
  for (int s = 0; s < kCount; ++s) {
    ret[s] = retention[s];
    wr[s] = write[s];
    f1[s] = read1[s];
    f2[s] = read2 != nullptr ? read2[s] : 0.0f;
  }
  float *base = streams + static_cast<int64_t>(b) * kCount * dim;
  float m1[kV][8], m2[kV][8];
  float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
  for (int j = 0; j < kV; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    float xs[kCount][8];
#pragma unroll
    for (int s = 0; s < kCount; ++s) {
      const float4 *q = reinterpret_cast<const float4 *>(base + static_cast<int64_t>(s) * dim) + 2 * i;
      const float4 a = q[0], c = q[1];
      xs[s][0] = a.x; xs[s][1] = a.y; xs[s][2] = a.z; xs[s][3] = a.w;
      xs[s][4] = c.x; xs[s][5] = c.y; xs[s][6] = c.z; xs[s][7] = c.w;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m1[j][k] = 0.0f;
      m2[j][k] = 0.0f;
#pragma unroll
      for (int s = 0; s < kCount; ++s) {
        const float v = fmaf(wr[s], r[j][k], xs[s][k] * ret[s]);
        xs[s][k] = v;
        m1[j][k] = fmaf(f1[s], v, m1[j][k]);
        m2[j][k] = fmaf(f2[s], v, m2[j][k]);
      }
      ss1 = fmaf(m1[j][k], m1[j][k], ss1);
      ss2 = fmaf(m2[j][k], m2[j][k], ss2);
    }
#pragma unroll
    for (int s = 0; s < kCount; ++s) {
      float4 *q = reinterpret_cast<float4 *>(base + static_cast<int64_t>(s) * dim) + 2 * i;
      q[0] = make_float4(xs[s][0], xs[s][1], xs[s][2], xs[s][3]);
      q[1] = make_float4(xs[s][4], xs[s][5], xs[s][6], xs[s][7]);
    }
  }
  const float inv1 = rsqrtf(block_sum(ss1, scratch) / dim + eps);
  const float inv2 = read2 != nullptr ? rsqrtf(block_sum(ss2, scratch) / dim + eps) : 0.0f;
  if (kLatent) {
    const float sq = lat_thread ? ls.x * ls.x + ls.y * ls.y + ls.z * ls.z + ls.w * ls.w : 0.0f;
    const float inv_rms = 1.0f / sqrtf(block_sum(sq, scratch) / static_cast<float>(lw) + lat_eps);
    if (lat_thread) {
      const float4 w = reinterpret_cast<const float4 *>(lat_w)[threadIdx.x];
      __half2 *dst = reinterpret_cast<__half2 *>(lat_out + static_cast<int64_t>(b) * lw) + 2 * threadIdx.x;
      dst[0] = __floats2half2_rn(ls.x * inv_rms * w.x, ls.y * inv_rms * w.y);
      dst[1] = __floats2half2_rn(ls.z * inv_rms * w.z, ls.w * inv_rms * w.w);
    }
  }
#pragma unroll
  for (int j = 0; j < kV; ++j) {
    const int i = threadIdx.x + j * nt;
    if (i >= vec_per_row) break;
    float o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = m1[j][k] * inv1 * norm1[i * 8 + k];
    reinterpret_cast<uint4 *>(out1)[row_off + i] = pack8(o);
    if (read2 != nullptr) {
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = m2[j][k] * inv2 * norm2[i * 8 + k];
      reinterpret_cast<uint4 *>(out2)[row_off + i] = pack8(o);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) ctx.push_epochs[b] += 1;
}

/*
 * ar_gather_kernel: the all-gather of a small tensor (seventy_ar_gather), any bits, on the flag protocol. Block b
 * moves the bytes [b * kGatherChunk, (b + 1) * kGatherChunk) of each rank's input. The gather area (after the pair
 * area) holds kGatherBlocks x kMaxRanks flags, then two data areas (epoch parity) of world slots of kGatherSlot
 * bytes. Block b takes epoch = gather_epochs[b] + 1 (local, the same on every rank), writes its words into slot
 * `rank` of every peer's data area and into the output, sets flag[b][rank] = epoch in every peer's buffer (release,
 * after the block barrier) and waits for its own flag[b][p] == epoch of every peer (acquire). Then it copies the
 * peers' slots into the output. Two data areas are enough: a rank writes epoch e + 2 only after every peer set its
 * flag of e + 1, which a peer does only after its block of call e has read its data. The input is rows of row_words
 * words; row r of rank p goes to words [(r * world + p) * row_words, + row_words) of the output (row_words = words:
 * the ranks' inputs one after the other; less: a gather along the last dimension).
 */
constexpr int kGatherBlocks = 16;
constexpr int kGatherThreads = 256;
constexpr int64_t kGatherChunk = 4096;
constexpr int64_t kGatherSlot = kGatherBlocks * kGatherChunk;
constexpr int64_t kGatherFlagBytes = static_cast<int64_t>(kGatherBlocks) * kMaxRanks * sizeof(uint32_t);
constexpr int64_t kGatherEpochOffset =
    kCounterBytes + sizeof(Guard) + kPairUnits * static_cast<int64_t>(sizeof(uint32_t));

__host__ __device__ inline int64_t gather_offset(int world, int64_t slot_bytes) {
  return pair_offset(world, slot_bytes) + kPairBytes;
}

__host__ __device__ inline int64_t gather_bytes(int world) { return kGatherFlagBytes + 2 * world * kGatherSlot; }

__device__ __forceinline__ int64_t gather_index(int64_t i, int64_t row_words, int world, int p) {
  const int64_t r = i / row_words;
  return (r * world + p) * row_words + (i - r * row_words);
}

__global__ void __launch_bounds__(kGatherThreads) ar_gather_kernel(ArContext ctx, uint32_t *out, const uint32_t *x,
                                                                   int64_t words, int64_t row_words) {
  const int b = blockIdx.x;
  uint32_t *epochs = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(ctx.counters) + kGatherEpochOffset);
  const uint32_t epoch = epochs[b] + 1;
  const int64_t chunk_words = kGatherChunk / static_cast<int64_t>(sizeof(uint32_t));
  const int64_t w0 = b * chunk_words;
  const int64_t n = words - w0 < chunk_words ? words - w0 : chunk_words;
  const int64_t goff = gather_offset(ctx.world, ctx.slot_bytes);
  const int64_t area = goff + kGatherFlagBytes + static_cast<int64_t>(epoch & 1u) * ctx.world * kGatherSlot;
  const int64_t slot_words = kGatherSlot / static_cast<int64_t>(sizeof(uint32_t));
  for (int64_t i = threadIdx.x; i < n; i += kGatherThreads) {
    const uint32_t v = x[w0 + i];
    out[gather_index(w0 + i, row_words, ctx.world, ctx.rank)] = v;
    for (int p = 0; p < ctx.world; ++p)
      if (p != ctx.rank)
        st_vol32(reinterpret_cast<uint32_t *>(ctx.buffers[p] + area) + ctx.rank * slot_words + w0 + i, v);
  }
  __syncthreads();
  const int p = threadIdx.x;
  if (p < ctx.world && p != ctx.rank) {
    store_release(reinterpret_cast<uint32_t *>(ctx.buffers[p] + goff) + b * kMaxRanks + ctx.rank, epoch);
    const uint32_t *flag = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank] + goff) + b * kMaxRanks + p;
    Spin spin;
    while (load_acquire(flag) != epoch && spin.more(ctx, 8)) {
    }
  }
  __syncthreads();
  const uint32_t *mine = reinterpret_cast<const uint32_t *>(ctx.buffers[ctx.rank] + area);
  for (int q = 0; q < ctx.world; ++q) {
    if (q == ctx.rank) continue;
    for (int64_t i = threadIdx.x; i < n; i += kGatherThreads)
      out[gather_index(w0 + i, row_words, ctx.world, q)] = ld_vol32(mine + q * slot_words + w0 + i);
  }
  if (threadIdx.x == 0) epochs[b] = epoch;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_ar_buffer_bytes(int world, int64_t slot_bytes) {
  using namespace seventy;
  return gather_offset(world, slot_bytes) + gather_bytes(world);
}

SEVENTY_API int seventy_ar_alloc(int world, int64_t slot_bytes, void **ptr, void *handle) {
  using namespace seventy;
  if (world < 2 || world > kMaxRanks || slot_bytes <= 0 || slot_bytes % 32) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t bytes = gather_offset(world, slot_bytes) + gather_bytes(world);
  cudaError_t e = cudaMalloc(ptr, bytes);
  if (e != cudaSuccess) return static_cast<int>(e);
  const int64_t p1 = push_p1_offset(world, slot_bytes);
  e = cudaMemset(*ptr, 0, p1);
  if (e == cudaSuccess) e = cudaMemset(static_cast<char *>(*ptr) + p1, 0x7f, gather_offset(world, slot_bytes) - p1);
  if (e == cudaSuccess)
    e = cudaMemset(static_cast<char *>(*ptr) + gather_offset(world, slot_bytes), 0, gather_bytes(world));
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) return static_cast<int>(e);
  e = cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t *>(handle), *ptr);
  return static_cast<int>(e);
}

SEVENTY_API int seventy_ar_open(const void *handle, void **ptr) {
  cudaIpcMemHandle_t h;
  memcpy(&h, handle, sizeof(h));
  return static_cast<int>(cudaIpcOpenMemHandle(ptr, h, cudaIpcMemLazyEnablePeerAccess));
}

SEVENTY_API int seventy_ar_context(int rank, int world, void *const *buffers, int64_t slot_bytes, void **ctx_out) {
  using namespace seventy;
  if (world < 2 || world > kMaxRanks || rank < 0 || rank >= world || slot_bytes <= 0 || slot_bytes % 16)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  auto *ctx = new ArContext();
  for (int p = 0; p < world; ++p) ctx->buffers[p] = static_cast<char *>(buffers[p]);
  ctx->rank = rank;
  ctx->world = world;
  ctx->slot_bytes = slot_bytes;
  const int64_t pair_epochs = kPairUnits * static_cast<int64_t>(sizeof(uint32_t));
  const int64_t gather_epochs = kGatherBlocks * static_cast<int64_t>(sizeof(uint32_t));
  cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&ctx->counters),
                             kCounterBytes + sizeof(Guard) + pair_epochs + gather_epochs);
  if (e == cudaSuccess) e = cudaMemset(ctx->counters, 0, kCounterBytes);
  if (e == cudaSuccess)
    e = cudaMemset(reinterpret_cast<char *>(ctx->counters) + kCounterBytes + sizeof(Guard), 0,
                   pair_epochs + gather_epochs);
  const Guard guard{nullptr, kDefaultTimeoutUnits, 0};
  if (e == cudaSuccess)
    e = cudaMemcpy(reinterpret_cast<char *>(ctx->counters) + kCounterBytes, &guard, sizeof(guard),
                   cudaMemcpyHostToDevice);
  ctx->push_epochs = ctx->counters + kMaxBlocks;
  if (e != cudaSuccess) {
    delete ctx;
    return static_cast<int>(e);
  }
  *ctx_out = ctx;
  return SEVENTY_OK;
}

SEVENTY_API int seventy_ar_guard(void *ctx_ptr, void *host_page, int64_t timeout_ns) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  const int64_t units = timeout_ns >> 10;
  if (ctx == nullptr || units <= 0 || units > 0x7fffffff || reinterpret_cast<uintptr_t>(host_page) % 4096)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  char *at = reinterpret_cast<char *>(ctx->counters) + kCounterBytes;
  Guard guard;
  cudaError_t e = cudaMemcpy(&guard, at, sizeof(guard), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) return static_cast<int>(e);
  if (host_page != nullptr) {
    e = cudaHostRegister(host_page, 4096, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e == cudaErrorHostMemoryAlreadyRegistered) {
      cudaGetLastError();
      e = cudaSuccess;
    }
    void *dev = nullptr;
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(&dev, host_page, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    guard.abort = static_cast<volatile uint32_t *>(dev);
  }
  guard.timeout_units = static_cast<uint32_t>(units);
  return static_cast<int>(cudaMemcpy(at, &guard, sizeof(guard), cudaMemcpyHostToDevice));
}

SEVENTY_API int seventy_ar_norm(void *ctx_ptr, void *out, void *residual, const void *x, const float *weight, int rows,
                                int dim, float eps, cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || out == nullptr || x == nullptr || rows <= 0 || dim <= 0 || dim % 8 ||
      dim / 8 > kThreads * kVecs)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(half)) > ctx->slot_bytes)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(out, 16) || (residual != nullptr && !aligned(residual, 16)) ||
      (weight != nullptr && !aligned(weight, 16)))
    return SEVENTY_ERR_MISALIGNED;
  const int blocks = rows < kMaxBlocks ? rows : kMaxBlocks;
  ar_norm_kernel<<<blocks, kThreads, 0, stream>>>(*ctx, static_cast<half *>(out), static_cast<half *>(residual),
                                                  static_cast<const half *>(x), weight, rows, dim, eps);
  return launch_status();
}

SEVENTY_API int seventy_ar_sum_f32(void *ctx_ptr, float *out, const float *x, int rows, int dim, cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || out == nullptr || x == nullptr || rows <= 0 || dim <= 0 || dim % 4)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(float)) > ctx->slot_bytes)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(out, 16)) return SEVENTY_ERR_MISALIGNED;
  static const bool flags = [] {
    const char *v = getenv("SEVENTY_AR");
    return v != nullptr && strcmp(v, "flags") == 0;
  }();
  if (!flags && rows <= kMaxBlocks)
    ar_sum_push_kernel<<<rows, kThreads, 0, stream>>>(*ctx, out, x, rows, dim);
  else
    ar_sum_f32_kernel<<<rows < kMaxBlocks ? rows : kMaxBlocks, kThreads, 0, stream>>>(*ctx, out, x, rows, dim);
  return launch_status();
}

SEVENTY_API int seventy_ar_norm_2shot(void *ctx_ptr, void *out, void *residual, const void *x, const float *weight,
                                      int rows, int dim, float eps, int gather_residual, cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || out == nullptr || x == nullptr || rows <= 0 || rows > kMaxBlocks || dim <= 0 || dim % 8 ||
      dim / 8 > kThreads * kVecs || ctx->world < 2)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(half)) > ctx->slot_bytes)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(out, 16) || (residual != nullptr && !aligned(residual, 16)) ||
      (weight != nullptr && !aligned(weight, 16)))
    return SEVENTY_ERR_MISALIGNED;
  static const bool flags = [] {
    const char *v = getenv("SEVENTY_AR");
    return v != nullptr && strcmp(v, "flags") == 0;
  }();
  static const bool home_norm = [] {
    const char *v = getenv("SEVENTY_AR");
    return v != nullptr && strcmp(v, "home") == 0;
  }();
  const bool push = !flags && static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(float)) <=
                                  push_slot_bytes(ctx->slot_bytes);
  if (weight == nullptr && (!push || home_norm)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!push)
    ar_norm_2shot_kernel<<<rows, kThreads, 0, stream>>>(*ctx, static_cast<half *>(out),
                                                        static_cast<half *>(residual), static_cast<const half *>(x),
                                                        weight, rows, dim, eps, gather_residual);
  else if (home_norm)
    ar_norm_push_kernel<<<rows, kThreads, 0, stream>>>(*ctx, static_cast<half *>(out),
                                                       static_cast<half *>(residual), static_cast<const half *>(x),
                                                       weight, rows, dim, eps, gather_residual);
  else {
    int threads = (dim / 8 + 31) / 32 * 32;
    if (threads > kThreads) threads = kThreads;
    if (threads * kVecs < dim / 8) threads = kThreads;
    if (rows <= kOneShotRows)
      ar_norm_push_one_kernel<<<rows, threads, 0, stream>>>(*ctx, static_cast<half *>(out),
                                                            static_cast<half *>(residual),
                                                            static_cast<const half *>(x), weight, rows, dim, eps);
    else
      ar_norm_push_all_kernel<<<rows, threads, 0, stream>>>(*ctx, static_cast<half *>(out),
                                                            static_cast<half *>(residual),
                                                            static_cast<const half *>(x), weight, rows, dim, eps);
  }
  return launch_status();
}

SEVENTY_API int seventy_ar_attn_merge(void *ctx_ptr, void *out, const float *workspace, const void *qkv, int ld,
                                      int tokens, int hq, int splits, int own0, int own, int peer, int peer_own0,
                                      cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || out == nullptr || workspace == nullptr || qkv == nullptr || tokens < 0 || hq < 1 ||
      splits < 1 || own < 1 || own > kPairUnits || own0 < 0 || own0 + own > hq || peer_own0 < 0 ||
      peer_own0 + own > hq || peer < 0 || peer >= ctx->world || peer == ctx->rank)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const float *po = workspace;
  const float *pml = po + static_cast<int64_t>(tokens) * hq * splits * kPairDim;
  const int per = kPairUnits / own;
  for (int r0 = 0; r0 < tokens; r0 += per) {
    const int rows = tokens - r0 < per ? tokens - r0 : per;
    ar_attn_merge_kernel<<<dim3(rows, own), kPairDim, 0, stream>>>(*ctx, static_cast<half *>(out), po, pml,
                                                                   static_cast<const half *>(qkv), ld, r0, hq, splits,
                                                                   own0, own, peer, peer_own0);
  }
  return launch_status();
}

namespace seventy {
namespace {

template <bool kLatent>
int launch_ar_nano_streams(ArContext *ctx, const half *x, int rows, int dim, float *streams, const float *retention,
                           const float *write, const float *read1, const float *norm1, half *out1, const float *read2,
                           const float *norm2, half *out2, float eps, const float *lat, int lw, const float *lat_w,
                           half *lat_out, float lat_eps, cudaStream_t stream) {
  int threads = (dim / 8 + 31) / 32 * 32;
  if (threads > kThreads) threads = kThreads;
  if (threads * kVecs < dim / 8) threads = kThreads;
  if (kLatent && lw / 4 > threads) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (dim / 8 <= 512) {
    if (rows <= kOneShotRows)
      ar_nano_streams_kernel<true, 1, 512, kLatent><<<rows, threads, 0, stream>>>(
          *ctx, x, rows, dim, streams, retention, write, read1, norm1, out1, read2, norm2, out2, eps, lat, lw, lat_w,
          lat_out, lat_eps);
    else
      ar_nano_streams_kernel<false, 1, 512, kLatent><<<rows, threads, 0, stream>>>(
          *ctx, x, rows, dim, streams, retention, write, read1, norm1, out1, read2, norm2, out2, eps, lat, lw, lat_w,
          lat_out, lat_eps);
  } else if (rows <= kOneShotRows) {
    ar_nano_streams_kernel<true, kVecs, kThreads, kLatent><<<rows, threads, 0, stream>>>(
        *ctx, x, rows, dim, streams, retention, write, read1, norm1, out1, read2, norm2, out2, eps, lat, lw, lat_w,
        lat_out, lat_eps);
  } else {
    ar_nano_streams_kernel<false, kVecs, kThreads, kLatent><<<rows, threads, 0, stream>>>(
        *ctx, x, rows, dim, streams, retention, write, read1, norm1, out1, read2, norm2, out2, eps, lat, lw, lat_w,
        lat_out, lat_eps);
  }
  return launch_status();
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_ar_nano_streams(void *ctx_ptr, const void *x, int rows, int dim, float *streams, int count,
                                        const float *retention, const float *write, const float *read1,
                                        const float *norm1, void *out1, const float *read2, const float *norm2,
                                        void *out2, float eps, cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || x == nullptr || streams == nullptr || retention == nullptr || write == nullptr ||
      read1 == nullptr || norm1 == nullptr || out1 == nullptr || count != 3 || rows <= 0 || rows > kMaxBlocks ||
      dim <= 0 || dim % 8 || dim / 8 > kThreads * kVecs || ctx->world < 2 ||
      (read2 != nullptr && (norm2 == nullptr || out2 == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(float)) > push_slot_bytes(ctx->slot_bytes))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(streams, 16) || !aligned(out1, 16) || (out2 != nullptr && !aligned(out2, 16)))
    return SEVENTY_ERR_MISALIGNED;
  return launch_ar_nano_streams<false>(ctx, static_cast<const half *>(x), rows, dim, streams, retention, write, read1,
                                       norm1, static_cast<half *>(out1), read2, norm2, static_cast<half *>(out2), eps,
                                       nullptr, 0, nullptr, nullptr, 0.0f, stream);
}

SEVENTY_API int seventy_ar_nano_streams_latent(void *ctx_ptr, const void *x, int rows, int dim, float *streams,
                                               int count, const float *retention, const float *write,
                                               const float *read1, const float *norm1, void *out1, const float *lat,
                                               int lw, const float *lat_w, void *lat_out, float lat_eps, float eps,
                                               cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || x == nullptr || streams == nullptr || retention == nullptr || write == nullptr ||
      read1 == nullptr || norm1 == nullptr || out1 == nullptr || lat == nullptr || lat_w == nullptr ||
      lat_out == nullptr || count != 3 || rows <= 0 || rows > kMaxBlocks || dim <= 0 || dim % 8 ||
      dim / 8 > kThreads * kVecs || ctx->world < 2 || lw <= 0 || lw % 8 || lw > dim / 2)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (static_cast<int64_t>(rows) * dim * static_cast<int64_t>(sizeof(float)) > push_slot_bytes(ctx->slot_bytes))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(streams, 16) || !aligned(out1, 16) || !aligned(lat, 16) || !aligned(lat_w, 16) ||
      !aligned(lat_out, 8))
    return SEVENTY_ERR_MISALIGNED;
  return launch_ar_nano_streams<true>(ctx, static_cast<const half *>(x), rows, dim, streams, retention, write, read1,
                                      norm1, static_cast<half *>(out1), nullptr, nullptr, nullptr, eps, lat, lw, lat_w,
                                      static_cast<half *>(lat_out), lat_eps, stream);
}

SEVENTY_API int seventy_ar_gather(void *ctx_ptr, void *out, const void *x, int64_t bytes, int64_t row_bytes,
                                  cudaStream_t stream) {
  using namespace seventy;
  auto *ctx = static_cast<ArContext *>(ctx_ptr);
  if (ctx == nullptr || out == nullptr || x == nullptr || bytes <= 0 || bytes % 4 || bytes > kGatherSlot ||
      row_bytes <= 0 || row_bytes % 4 || bytes % row_bytes)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 4) || !aligned(out, 4)) return SEVENTY_ERR_MISALIGNED;
  const int blocks = static_cast<int>((bytes + kGatherChunk - 1) / kGatherChunk);
  ar_gather_kernel<<<blocks, kGatherThreads, 0, stream>>>(*ctx, static_cast<uint32_t *>(out),
                                                          static_cast<const uint32_t *>(x), bytes / 4, row_bytes / 4);
  return launch_status();
}

SEVENTY_API int64_t seventy_ar_gather_max_bytes(void) { return seventy::kGatherSlot; }
