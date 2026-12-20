#include <cfloat>

#include "common.cuh"

/*
 * Dense attention for vision encoders: queries, keys and values FP16 [heads, n, D] (D = 64 or 128), every token of a
 * sequence attends to every token of the same sequence (no causal mask); sequences are consecutive token ranges
 * (starts[i] .. starts[i + 1]), so a batch of images is block-diagonal. Output FP16 [heads, n, D].
 *
 * One block of 8 warps per (tile of 128 query rows of one sequence, head); warp w owns rows 16 w .. 16 w + 15. The
 * block walks the sequence's keys in tiles of K = 64 keys (heads of 128) or 128 keys (heads of 64): the tile's K and
 * V go to shared memory (loaded into registers one tile ahead, 16 bytes per thread at a time), then each warp
 *   - computes S = Q K^T (16 x K) on mma.m8n8k4 (row.col): quad-pair p takes keys K / 4 * p .. K / 4 * (p + 1) - 1
 *     (n-tiles of 8), A rows i and i + 8 of the warp's Q, the B column of thread i in n-tile m is key K / 4 * p +
 *     8 m + i;
 *   - runs the online softmax in base 2 on the accumulators (row maxima of the raw scores over the 8 lanes of a row;
 *     p = 2^(s * c - m * c), c = scale * log2 e; only the sequence's last tile masks keys) and stores P as FP16 to
 *     its own shared memory; the outputs are rescaled only when a row maximum moved;
 *   - computes O += P V on mma.m8n8k4 (row.row): quad-pair p owns output values D / 4 * p .. D / 4 * (p + 1) - 1;
 *     the B fragment of thread i is the 16-byte pieces of V row 4 s + i % 4 that hold its n-tiles: n-tile u,
 *     column c of quad-pair p is value D / 4 * p + D / 8 * (c / 4) + 4 u + c % 4.
 * The 16-byte pieces of the rows of Q, K and V are XOR-swizzled by the row so that the fragment loads of a
 * quarter-warp hit distinct banks. The epilogue divides by the row sums and rounds to FP16.
 * Precision: FP16 operands (P rounded to FP16), FP32 accumulation and softmax statistics.
 */

namespace seventy {
namespace {

constexpr int kDaRows = 128;
constexpr int kDaWarps = 8;
constexpr int kDaThreads = kDaWarps * 32;
constexpr float kDaLog2e = 1.4426950408889634f;

template <int D, int Keys>
struct DaSmem {
  alignas(16) half q[kDaRows * D];
  alignas(16) half k[Keys * D];
  alignas(16) half v[Keys * D];
  alignas(16) half p[kDaWarps][16 * (Keys + 8)];
};

__device__ __forceinline__ void da_mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float da_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ int da_qswz(int r) { return r & 3; }

template <int Keys>
__device__ __forceinline__ int da_kswz(int r) {
  return (r & 3) | (((r / (Keys / 4)) & 1) << 2);
}

template <int D>
__device__ __forceinline__ int da_vswz(int r) {
  return D == 128 ? (r & 3) : ((r & 1) | ((r & 2) << 1));
}

template <int D>
__device__ __forceinline__ const uint4 *da_piece(const half *base, int row, int piece, int swz) {
  return reinterpret_cast<const uint4 *>(base + row * D) + (piece ^ swz);
}

template <int D, int Keys>
__global__ void __launch_bounds__(kDaThreads, 1) dense_attention_kernel(half *out, const half *q, const half *k,
                                                                       const half *v, const int *starts, int seqs,
                                                                       int n, float scale) {
  constexpr int kPieces = D / 8;
  constexpr int kLoads = Keys * kPieces / kDaThreads;
  constexpr int kNt = D / 32;
  constexpr int kNn = Keys / 32;
  constexpr int kPLd = Keys + 8;
  extern __shared__ __align__(16) unsigned char da_smem[];
  DaSmem<D, Keys> &s = *reinterpret_cast<DaSmem<D, Keys> *>(da_smem);
  const int head = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);

  int s0 = 0, s1 = n, tile = blockIdx.x;
  if (starts != nullptr) {
    for (int i = 0; i < seqs; ++i) {
      const int a = starts[i], b = starts[i + 1];
      const int tiles = (b - a + kDaRows - 1) / kDaRows;
      if (tile < tiles) {
        s0 = a;
        s1 = b;
        break;
      }
      tile -= tiles;
    }
  }
  const int q0 = s0 + tile * kDaRows;
  const int64_t head_base = static_cast<int64_t>(head) * n * D;
  const half *qh = q + head_base, *kh = k + head_base, *vh = v + head_base;

  for (int e = tid; e < kDaRows * kPieces; e += kDaThreads) {
    const int r = e / kPieces, c = e % kPieces;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (q0 + r < s1) val = *reinterpret_cast<const uint4 *>(qh + static_cast<int64_t>(q0 + r) * D + c * 8);
    *reinterpret_cast<uint4 *>(s.q + r * D + 8 * (c ^ da_qswz(r))) = val;
  }

  uint4 kr[kLoads], vr[kLoads];
  auto load_tile = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int e = tid + i * kDaThreads;
      const int key = k0 + e / kPieces, c = e % kPieces;
      kr[i] = make_uint4(0, 0, 0, 0);
      vr[i] = make_uint4(0, 0, 0, 0);
      if (key < s1) {
        kr[i] = *reinterpret_cast<const uint4 *>(kh + static_cast<int64_t>(key) * D + c * 8);
        vr[i] = *reinterpret_cast<const uint4 *>(vh + static_cast<int64_t>(key) * D + c * 8);
      }
    }
  };
  load_tile(s0);

  float o[2][kNt][8];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int u = 0; u < kNt; ++u)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[t][u][j] = 0.f;
  float run_max[2][2], run_sum[2][2];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      run_max[t][h] = -INFINITY;
      run_sum[t][h] = 0.f;
    }
  const float sfac = scale * kDaLog2e;
  half *pw = s.p[warp];
  const int qrow0 = 16 * warp + idx;
  const int vk = lane & 3;
  const int vpiece = (D / 4 * quad + D / 8 * (idx >> 2)) / 8;
  const int kc = 2 * ((idx >> 1) & 1);

#pragma unroll 1
  for (int k0 = s0; k0 < s1; k0 += Keys) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int e = tid + i * kDaThreads;
      const int r = e / kPieces, c = e % kPieces;
      *reinterpret_cast<uint4 *>(s.k + r * D + 8 * (c ^ da_kswz<Keys>(r))) = kr[i];
      *reinterpret_cast<uint4 *>(s.v + r * D + 8 * (c ^ da_vswz<D>(r))) = vr[i];
    }
    __syncthreads();
    if (k0 + Keys < s1) load_tile(k0 + Keys);

    float sc[2][kNn][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int nn = 0; nn < kNn; ++nn)
#pragma unroll
        for (int j = 0; j < 8; ++j) sc[t][nn][j] = 0.f;
#pragma unroll 4
    for (int c = 0; c < kPieces; ++c) {
      uint4 a[2], b[kNn];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int r = qrow0 + 8 * t;
        a[t] = *da_piece<D>(s.q, r, c, da_qswz(r));
      }
#pragma unroll
      for (int nn = 0; nn < kNn; ++nn) {
        const int r = Keys / 4 * quad + 8 * nn + idx;
        b[nn] = *da_piece<D>(s.k, r, c, da_kswz<Keys>(r));
      }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn) mma_m8n8k4(sc[t][nn], a[t].x, a[t].y, b[nn].x, b[nn].y);
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn) mma_m8n8k4(sc[t][nn], a[t].z, a[t].w, b[nn].z, b[nn].w);
    }

    const int kleft = s1 - k0;
    if (kleft < Keys) {
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn)
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int key = Keys / 4 * quad + 8 * nn + kc + (j & 1) + 4 * (j >> 2);
            if (key >= kleft) sc[t][nn][j] = -INFINITY;
          }
    }
    float alpha[2][2];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn)
#pragma unroll
          for (int e = 0; e < 4; ++e) mx = fmaxf(mx, sc[t][nn][2 * h + (e & 1) + 4 * (e >> 1)]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float nm = fmaxf(run_max[t][h], mx);
        alpha[t][h] = run_max[t][h] == -INFINITY ? 0.f : da_exp2((run_max[t][h] - nm) * sfac);
        run_max[t][h] = nm;
        const float sub = nm == -INFINITY ? 0.f : nm * sfac;
        const int row = (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
        float sum = 0.f;
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn) {
          float p[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = da_exp2(fmaf(sc[t][nn][2 * h + (e & 1) + 4 * (e >> 1)], sfac, -sub));
          sum += (p[0] + p[1]) + (p[2] + p[3]);
          const int key = Keys / 4 * quad + 8 * nn + kc;
          *reinterpret_cast<__half2 *>(pw + row * kPLd + key) = __floats2half2_rn(p[0], p[1]);
          *reinterpret_cast<__half2 *>(pw + row * kPLd + key + 4) = __floats2half2_rn(p[2], p[3]);
        }
        run_sum[t][h] = run_sum[t][h] * alpha[t][h] + sum;
      }
    bool rescale = false;
#pragma unroll
    for (int t = 0; t < 2; ++t) rescale |= alpha[t][0] != 1.f || alpha[t][1] != 1.f;
    if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int u = 0; u < kNt; ++u)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[t][u][j] *= alpha[t][(j >> 1) & 1];
    }
    __syncwarp();

#pragma unroll 4
    for (int st = 0; st < Keys / 4; ++st) {
      const int vrow = 4 * st + vk;
      uint4 vb[kNt / 2];
#pragma unroll
      for (int i = 0; i < kNt / 2; ++i) vb[i] = *da_piece<D>(s.v, vrow, vpiece + i, da_vswz<D>(vrow));
      uint2 pa[2];
#pragma unroll
      for (int t = 0; t < 2; ++t) pa[t] = *reinterpret_cast<const uint2 *>(pw + (8 * t + idx) * kPLd + 4 * st);
#pragma unroll
      for (int u = 0; u < kNt; ++u) {
        const uint4 &w = vb[u >> 1];
        const uint32_t b0 = (u & 1) ? w.z : w.x, b1 = (u & 1) ? w.w : w.y;
#pragma unroll
        for (int t = 0; t < 2; ++t) da_mma_rr(o[t][u], pa[t].x, pa[t].y, b0, b1);
      }
    }
    __syncwarp();
  }

  half *oh = out + head_base;
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float l = run_sum[t][h];
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      const float inv = l > 0.f ? 1.f / l : 0.f;
      const int row = q0 + 16 * warp + (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
      if (row >= s1) continue;
#pragma unroll
      for (int u = 0; u < kNt; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + 4 * jj;
          const int col = D / 4 * quad + D / 8 * jj + 4 * u + kc;
          *reinterpret_cast<__half2 *>(oh + static_cast<int64_t>(row) * D + col) =
              __floats2half2_rn(o[t][u][j] * inv, o[t][u][j + 1] * inv);
        }
    }
}

template <int D, int Keys>
int dense_attention_launch(half *out, const half *q, const half *k, const half *v, const int *starts, int seqs,
                           int tiles, int heads, int n, float scale, cudaStream_t stream) {
  constexpr int smem = static_cast<int>(sizeof(DaSmem<D, Keys>));
  static const cudaError_t attr =
      cudaFuncSetAttribute(dense_attention_kernel<D, Keys>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  dense_attention_kernel<D, Keys><<<dim3(tiles, heads), kDaThreads, smem, stream>>>(out, q, k, v, starts, seqs, n,
                                                                                     scale);
  return launch_status();
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_dense_attention(void *out, const void *q, const void *k, const void *v, const int *starts,
                                        int seqs, int tiles, int heads, int n, int head_dim, float scale,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k == nullptr || v == nullptr || heads < 0 || n < 0 || tiles < 0 ||
      (starts != nullptr && seqs < 1))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(q, 16) || !aligned(k, 16) || !aligned(v, 16)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tiles == 0 || heads == 0 || n == 0) return SEVENTY_OK;
  const auto *qh = static_cast<const half *>(q);
  const auto *kh = static_cast<const half *>(k);
  const auto *vh = static_cast<const half *>(v);
  auto *oh = static_cast<half *>(out);
  if (head_dim == 128)
    return dense_attention_launch<128, 64>(oh, qh, kh, vh, starts, seqs, tiles, heads, n, scale, stream);
  if (head_dim == 64)
    return dense_attention_launch<64, 128>(oh, qh, kh, vh, starts, seqs, tiles, heads, n, scale, stream);
  return SEVENTY_ERR_INVALID_ARGUMENT;
}
