#include "common.cuh"

/*
 * Products of 1 to 8 FP16 rows with a row-major FP16 weight (csrc/dense_rows.cu, seventy_dense_rows): out[r, c] =
 * x[r, :] . w[c, :] with FP32 sums, written as FP16. The order of the sums of an output follows k alone, so a row gets
 * the same bits in a launch of any number of rows (a decode step of one row and a speculative verify step of eight
 * rows give a row the same product):
 * - k is cut into chunks of 256 values; warp w of a block takes the chunks w, w + W, w + 2W, ... (W warps per block,
 *   from k alone), so the W warps of a block read W x 512 contiguous bytes of a weight row at a time;
 * - lane l adds the 8 products of its 16 bytes of each chunk to its FP32 sum in the order of k (fused multiply-adds);
 * - the 32 lanes add their sums by an XOR butterfly (warp_sum), then the block adds the W warp sums in warp order.
 * A block computes C columns for all rows (the weight is read once per launch); the row count and C change only which
 * sums a thread keeps, never the order of a sum.
 */

namespace seventy {
namespace {

constexpr int kRowsChunk = 256;
constexpr int kRowsMaxWarps = 8;
constexpr int kRowsMax = 8;
#ifndef ROWS_WARP_CHUNKS
constexpr int kRowsWarpChunks = 4;
#else
constexpr int kRowsWarpChunks = ROWS_WARP_CHUNKS;
#endif

__device__ __forceinline__ void rows_unpack8(float (&f)[8], const uint4 &v) {
  const half2 *h = reinterpret_cast<const half2 *>(&v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a = __half22float2(h[j]);
    f[2 * j] = a.x;
    f[2 * j + 1] = a.y;
  }
}

/*
 * The sum over the 32 lanes of each of the P values v (P a power of 2, at most 32) with the XOR butterfly's order
 * (offsets 16, 8, 4, 2, 1, each step own + partner, as warp_sum): the first log2(P) steps also halve the values that a
 * lane keeps, so lane l ends with the sum of value l / (32 / P), and the steps after them add that one value.
 */
template <int H, int P>
__device__ __forceinline__ void rows_lane_halve(float (&v)[P], int lane) {
  if constexpr (H >= 1) {
    constexpr int off = 16 * 2 * H / P;
    const bool up = (lane & off) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const float send = up ? v[i] : v[H + i];
      const float keep = up ? v[H + i] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
    }
    rows_lane_halve<H / 2, P>(v, lane);
  }
}

template <int P>
__device__ __forceinline__ float rows_lane_sums(float (&v)[P], int lane) {
  rows_lane_halve<P / 2, P>(v, lane);
  float s = v[0];
#pragma unroll
  for (int off = 16 / P; off > 0; off /= 2) s += __shfl_xor_sync(0xffffffffu, s, off);
  return s;
}

constexpr int rows_pow2(int v) { return v <= 1 ? 1 : 2 * rows_pow2((v + 1) / 2); }

template <int M, int C, int B>
__global__ void __launch_bounds__(kRowsMaxWarps * 32, B)
    dense_rows_kernel(half *__restrict__ out, int64_t ldo, const half *__restrict__ x, int64_t ldx,
                      const half *__restrict__ w, int n, int k) {
  __shared__ float red[kRowsMaxWarps][M][C];
  const int warps = blockDim.x >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col0 = blockIdx.x * C;
  const int chunks = (k + kRowsChunk - 1) / kRowsChunk;
  float acc[M][C];
#pragma unroll
  for (int r = 0; r < M; ++r)
#pragma unroll
    for (int c = 0; c < C; ++c) acc[r][c] = 0.0f;
  for (int t = warp; t < chunks; t += warps) {
    const int kk = t * kRowsChunk + lane * 8;
    if (kk < k) {
      float wf[C][8];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const int col = min(col0 + c, n - 1);
        rows_unpack8(wf[c], __ldg(reinterpret_cast<const uint4 *>(w + static_cast<int64_t>(col) * k + kk)));
      }
#pragma unroll
      for (int r = 0; r < M; ++r) {
        float xf[8];
        rows_unpack8(xf, __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(r) * ldx + kk)));
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[r][c] = fmaf(xf[j], wf[c][j], acc[r][c]);
      }
    }
  }
  constexpr int P = rows_pow2(M * C);
  float v[P];
#pragma unroll
  for (int i = 0; i < P; ++i) v[i] = i < M * C ? acc[i / C][i % C] : 0.0f;
  const float s = rows_lane_sums<P>(v, lane);
  const int idx = lane / (32 / P);
  if (lane % (32 / P) == 0 && idx < M * C) red[warp][idx / C][idx % C] = s;
  __syncthreads();
  for (int i = threadIdx.x; i < M * C; i += blockDim.x) {
    const int r = i / C, c = i % C;
    if (col0 + c >= n) continue;
    float s = red[0][r][c];
    for (int v = 1; v < warps; ++v) s += red[v][r][c];
    out[static_cast<int64_t>(r) * ldo + col0 + c] = __float2half_rn(s);
  }
}

template <int M>
int dense_rows_launch(half *out, int64_t ldo, const half *x, int64_t ldx, const half *w, int n, int k, int warps,
                      cudaStream_t stream) {
#ifndef ROWS_WIDE
  constexpr int C = M <= 4 ? 8 : 4;
  constexpr int B = 2;
#else
  constexpr int C = 8;
  constexpr int B = M <= 4 ? 2 : 1;
#endif
  const int blocks = (n + C - 1) / C;
  dense_rows_kernel<M, C, B><<<blocks, warps * 32, 0, stream>>>(out, ldo, x, ldx, w, n, k);
  return launch_status();
}

int dense_rows_warps(int k) {
  const int chunks = (k + kRowsChunk - 1) / kRowsChunk;
  const int warps = (chunks + kRowsWarpChunks - 1) / kRowsWarpChunks;
  return warps < kRowsMaxWarps ? warps : kRowsMaxWarps;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_dense_rows(void *out, int64_t ldo, const void *x, int64_t ldx, const void *w, int m, int n,
                                   int k, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || w == nullptr || m < 0 || m > kRowsMax || n <= 0 || k <= 0 || k % 8 ||
      ldx < k || ldx % 8 || ldo < n)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(w, 16)) return SEVENTY_ERR_MISALIGNED;
  if (m == 0) return SEVENTY_OK;
  const int warps = dense_rows_warps(k);
  half *o = static_cast<half *>(out);
  const half *xp = static_cast<const half *>(x);
  const half *wp = static_cast<const half *>(w);
  switch (m) {
    case 1: return dense_rows_launch<1>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 2: return dense_rows_launch<2>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 3: return dense_rows_launch<3>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 4: return dense_rows_launch<4>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 5: return dense_rows_launch<5>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 6: return dense_rows_launch<6>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    case 7: return dense_rows_launch<7>(o, ldo, xp, ldx, wp, n, k, warps, stream);
    default: return dense_rows_launch<8>(o, ldo, xp, ldx, wp, n, k, warps, stream);
  }
}
