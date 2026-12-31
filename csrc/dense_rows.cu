#include "common.cuh"

/*
 * Products of 1 to 16 FP16 rows x with a row-major weight w (FP16, or FP32 for the FP32 routers of MoE layers)
 * (csrc/dense_rows.cu, seventy_dense_rows): out[r, c] = x[r, :] . w[c, :] with FP32 sums, written as FP16 (FP16
 * weights) or FP32 (FP32 weights). The order of the sums of an output follows k alone, so a row gets the same bits in a
 * launch of any number of rows (a decode step of one row and a speculative verify step of eight rows give a row the
 * same product; 9 to 16 rows take the kernel of 16 rows, 2 columns per block, with the rows past m reading row
 * m - 1 and not written):
 * - k is cut into chunks of 256 values; a block has W = min(8, ceil(chunks / 4)) warps (from k alone), and warp w takes
 *   the chunks w, w + W, w + 2W, ..., so the warps of a block read W x 256 contiguous values of a weight row at a time;
 * - lane l adds the 8 products of its 8 values of each chunk to its FP32 sum in the order of k (fused multiply-adds);
 * - the 32 lanes add their sums in the order of an XOR butterfly (offsets 16, 8, 4, 2, 1; rows_lane_sums also halves
 *   the values that a lane keeps at each step), then the block adds the W warp sums in warp order.
 * A block computes C columns for all rows (the weight is read once per launch); the row count and C change only which
 * sums a thread keeps, never the order of a sum.
 */

namespace seventy {
namespace {

constexpr int kRowsChunk = 256;
constexpr int kRowsMaxWarps = 8;
constexpr int kRowsMax = 16;
constexpr int kRowsWarpChunks = 4;

__device__ __forceinline__ void rows_unpack8(float (&f)[8], const uint4 &v) {
  const half2 *h = reinterpret_cast<const half2 *>(&v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a = __half22float2(h[j]);
    f[2 * j] = a.x;
    f[2 * j + 1] = a.y;
  }
}

/* The 8 weight values of a lane at w[kk .. kk + 7] as FP32: 16 bytes of FP16 or 32 bytes of FP32. */
__device__ __forceinline__ void rows_load8(float (&f)[8], const half *w) {
  rows_unpack8(f, __ldg(reinterpret_cast<const uint4 *>(w)));
}

__device__ __forceinline__ void rows_load8(float (&f)[8], const float *w) {
  const float4 a = __ldg(reinterpret_cast<const float4 *>(w));
  const float4 b = __ldg(reinterpret_cast<const float4 *>(w) + 1);
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}

__device__ __forceinline__ void rows_store(half *out, float s) { *out = __float2half_rn(s); }

__device__ __forceinline__ void rows_store(float *out, float s) { *out = s; }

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

template <int M, int C, typename T>
__global__ void __launch_bounds__(kRowsMaxWarps * 32, 2)
    dense_rows_kernel(T *__restrict__ out, int64_t ldo, const half *__restrict__ x, int64_t ldx,
                      const T *__restrict__ w, int m, int n, int k) {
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
        rows_load8(wf[c], w + static_cast<int64_t>(col) * k + kk);
      }
#pragma unroll
      for (int r = 0; r < M; ++r) {
        float xf[8];
        const int row = (M <= 8 || r < m) ? r : m - 1;
        rows_unpack8(xf, __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(row) * ldx + kk)));
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[r][c] = fmaf(xf[j], wf[c][j], acc[r][c]);
      }
    }
  }
  constexpr int P = rows_pow2(M * C);
  static_assert(P <= 32, "rows_lane_sums keeps at most one value per lane");
  float v[P];
#pragma unroll
  for (int i = 0; i < P; ++i) v[i] = i < M * C ? acc[i / C][i % C] : 0.0f;
  const float s = rows_lane_sums<P>(v, lane);
  const int idx = lane / (32 / P);
  if (lane % (32 / P) == 0 && idx < M * C) red[warp][idx / C][idx % C] = s;
  __syncthreads();
  for (int i = threadIdx.x; i < M * C; i += blockDim.x) {
    const int r = i / C, c = i % C;
    if (col0 + c >= n || (M > 8 && r >= m)) continue;
    float s = red[0][r][c];
    for (int v = 1; v < warps; ++v) s += red[v][r][c];
    rows_store(out + static_cast<int64_t>(r) * ldo + col0 + c, s);
  }
}

template <int M, typename T>
int dense_rows_launch(T *out, int64_t ldo, const half *x, int64_t ldx, const T *w, int m, int n, int k, int warps,
                      cudaStream_t stream) {
  constexpr int C = M <= 4 ? 8 : M <= 8 ? 4 : 2;
  const int blocks = (n + C - 1) / C;
  dense_rows_kernel<M, C, T><<<blocks, warps * 32, 0, stream>>>(out, ldo, x, ldx, w, m, n, k);
  return launch_status();
}

template <typename T>
int dense_rows_any(T *out, int64_t ldo, const half *x, int64_t ldx, const T *w, int m, int n, int k, int warps,
                   cudaStream_t stream) {
  switch (m) {
    case 1: return dense_rows_launch<1>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 2: return dense_rows_launch<2>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 3: return dense_rows_launch<3>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 4: return dense_rows_launch<4>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 5: return dense_rows_launch<5>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 6: return dense_rows_launch<6>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 7: return dense_rows_launch<7>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    case 8: return dense_rows_launch<8>(out, ldo, x, ldx, w, m, n, k, warps, stream);
    default: return dense_rows_launch<16>(out, ldo, x, ldx, w, m, n, k, warps, stream);
  }
}

int dense_rows_warps(int k) {
  const int chunks = (k + kRowsChunk - 1) / kRowsChunk;
  const int warps = (chunks + kRowsWarpChunks - 1) / kRowsWarpChunks;
  return warps < kRowsMaxWarps ? warps : kRowsMaxWarps;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_dense_rows(void *out, int64_t ldo, const void *x, int64_t ldx, const void *w, int fp32, int m,
                                   int n, int k, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || w == nullptr || m < 0 || m > kRowsMax || n <= 0 || k <= 0 || k % 8 ||
      ldx < k || ldx % 8 || ldo < n)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(w, 16)) return SEVENTY_ERR_MISALIGNED;
  if (m == 0) return SEVENTY_OK;
  const int warps = dense_rows_warps(k);
  const half *xp = static_cast<const half *>(x);
  if (fp32)
    return dense_rows_any(static_cast<float *>(out), ldo, xp, ldx, static_cast<const float *>(w), m, n, k, warps,
                          stream);
  return dense_rows_any(static_cast<half *>(out), ldo, xp, ldx, static_cast<const half *>(w), m, n, k, warps, stream);
}
