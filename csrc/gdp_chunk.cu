#include "common.cuh"

/*
 * Gated DeltaProduct (GDP) prefill in chunks of 16 tokens (48 delta-rule steps: 3 Householder steps per token). The
 * definition is seventy/ops/gdp_reference.py; csrc/gdn_prepare.cu and csrc/gdn_chunk.cu hold the same algebra for
 * one step per token. The steps of a chunk are s = 3 t + j (token t, Householder step j). Step s has the key k_s,
 * the value v_s, the write strength beta_s, and the cumulative log decay G_s = G[t] (sum of g over the tokens
 * 0 .. t of the chunk: the decay of a token acts before its first step). With the state S [Dk = 128, Dv = 64] at
 * the chunk start (S is the transpose of the cached state [Dv, Dk]):
 *
 *   A[s, s'] = beta_s exp(G_s - G_s') k_s . k_s' (s' < s);  T = (I + A)^-1
 *   U' = T (beta V), W = T (beta exp(G) K);  U = U' - W S
 *   O[t] = exp(G[t]) q_t S + sum_{s' <= 3 t + 2} exp(G[t] - G_s') (q_t . k_s') U_s'  (the output after the token)
 *   S = exp(G_last) S + sum_s exp(G_last - G_s) k_s U_s^T
 *
 * gdp_prepare_kernel: one block of 512 threads per (chunk, head), two blocks per SM. It reads the head's q, k and v
 *   columns of the chunk's rows of y and of the 3 rows before (or the cached convolution inputs at a sequence start),
 *   runs the convolution with SiLU (rounded to FP16; the decode kernel sums the taps in the same order), the L2 norms
 *   and the gates. k . k' and q . k' run on the tensor cores (mma.m8n8k4, FP16 inputs, FP32 sums). T is the inverse
 *   of a unit lower triangular 48 x 48 matrix: its three 16 x 16 diagonal blocks by forward substitution, the blocks
 *   below from products of 16 x 16 blocks (FP32). U' and W are products on the tensor cores of T, its columns scaled
 *   (FP32, split in two FP16 parts, high and low, as the fragments load, so that the product keeps about 22 bits of
 *   T), and the FP16 values and keys. It writes (FP16 unless noted) a1 = [W; exp(G) Q] [H, chunks, 64 x 128],
 *   u [H, chunks, 48, 64], pt = P [H, chunks, 16 x 48], a2 = klt = (K exp(G_last - G))^T [H, chunks, 128 x 48] (a1,
 *   pt and a2 in the tiled layouts of a1_index, pt_index and a2_index), eg = exp(G_last) FP32 [H, chunks].
 * gdp_scan_out_kernel: one block of 4 warps per (sequence, head, 16 value columns), two blocks per SM, walks the
 *   chunks of the sequence in order with S in FP32 registers (mma accumulator layout), as gdn_state_scan_kernel
 *   does, and also computes the chunk's outputs O = (Gamma Q) S + P U for its 16 columns (FP16 S and U on the
 *   tensor cores, as in csrc/gdn_chunk.cu). It writes o rounded to FP16. Each quad pair of an mma.m8n8k4 takes its
 *   own 8 rows of A and the same 8 columns of B, so the A operands load from global memory without repeats.
 * gdp_finish_kernel: the gated RMS norm of each token and head (rms_norm(o * silu(z)) * w over the head's 64
 *   values), in place, a warp per (token, head); and the new convolution history of each sequence (the last 3
 *   inputs), after the prepare kernel has read the old one.
 *
 * The chunked form follows flash-linear-attention's chunked gated delta rule (FLA, MIT license), as csrc/gdn_chunk.cu
 * does.
 */

namespace seventy {
namespace {

constexpr int kCL = 16;
constexpr int kNH = 3;
constexpr int kM = kCL * kNH;
constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kCh = kK + kNH * kK + kNH * kV;
constexpr int kRP = kCh + 8;
constexpr int kLdM = kM + 4;
constexpr int kBlk = 16;
constexpr int kPrepThreads = 512;
constexpr int kScanWarps = 4;
constexpr int kCols = 16;
constexpr int kSplits = kV / kCols;

__device__ __forceinline__ float chunk_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float chunk_silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

__device__ __forceinline__ void mma_tile(float (&c)[8], uint2 a, uint2 b) { mma_m8n8k4(c, a.x, a.y, b.x, b.y); }

__device__ __forceinline__ int tile_idx() {
  const int lane = threadIdx.x & 31;
  return (lane & 3) + ((lane >> 4) << 2);
}

__device__ __forceinline__ int tile_row(int j) {
  const int idx = tile_idx();
  return (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
}

__device__ __forceinline__ int tile_col(int j) {
  const int idx = tile_idx();
  return 8 * (((threadIdx.x & 31) >> 2) & 3) + (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
}

/*
 * acc[t][n] += A[r0 + 8 t .. + 8, 0..K) * B[0..K, c0 + 32 n .. + 32), with A row-major (lda) and B given as B^T
 * row-major (ldb), both FP16 in shared memory (the product of csrc/gdn_chunk.cu).
 */
template <int MT, int NT>
__device__ __forceinline__ void tile_mma(float (&acc)[MT][NT][8], const half *A, int lda, int r0, const half *BT,
                                         int ldb, int c0, int K) {
  const int quad = ((threadIdx.x & 31) >> 2) & 3;
  const int idx = tile_idx();
#pragma unroll 4
  for (int k = 0; k < K; k += 4) {
    uint2 a[MT], b[NT];
#pragma unroll
    for (int t = 0; t < MT; ++t) a[t] = *reinterpret_cast<const uint2 *>(A + (r0 + 8 * t + idx) * lda + k);
#pragma unroll
    for (int n = 0; n < NT; ++n) b[n] = *reinterpret_cast<const uint2 *>(BT + (c0 + 32 * n + 8 * quad + idx) * ldb + k);
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int n = 0; n < NT; ++n) mma_tile(acc[t][n], a[t], b[n]);
  }
}

__device__ __forceinline__ int head_column(int ch, int h, int heads) {
  if (ch < kK) return h * kK + ch;
  if (ch < kK + kNH * kK) return heads * kK + h * kNH * kK + (ch - kK);
  return heads * (kK + kNH * kK) + h * kNH * kV + (ch - kK - kNH * kK);
}

__device__ __forceinline__ int key_offset(int s) { return (s / kNH) * kRP + kK + (s % kNH) * kK; }

constexpr int kA1 = (kM + kCL) * kK;
constexpr int kA2 = kK * kM;
constexpr int kPt = kCL * kM;

/*
 * The tiled layouts of the scan's tensor-core A operands: rows in groups of 32, then 8 values of k; a warp reads
 * the 8 values of k of the 32 rows of a group as one 512-byte line. a1: [W (48 rows); Gamma Q (16 rows)] x 128,
 * a2: klt 128 x 48, pt: P 16 x 48 (groups of 16 rows).
 */
__device__ __forceinline__ int a1_index(int r, int k) {
  return ((r >> 5) * (kK / 8) + (k >> 3)) * 256 + (r & 31) * 8 + (k & 7);
}

__device__ __forceinline__ int a2_index(int r, int k) {
  return ((r >> 5) * (kM / 8) + (k >> 3)) * 256 + (r & 31) * 8 + (k & 7);
}

__device__ __forceinline__ int pt_index(int r, int k) { return (k >> 3) * 128 + r * 8 + (k & 7); }

constexpr int kRegionR = 19 * kRP * 2;
constexpr int kPrepSmem = kRegionR + kK * kLdM * 2 + kV * kLdM * 2 + kK * 2 + (kCL * 2 + kM * 5 + kCL) * 4;

/*
 * The A fragment (rows r0 + idx, k .. k + 3) of T times the column factors f, split in a high and a low FP16 part:
 * x = T[r][k + i] f[k + i] for k + i <= r, else 0 (the blocks above the diagonal of T are not written).
 */
__device__ __forceinline__ void t_fragment(uint2 &hi, uint2 &lo, const float *T, const float *f, int r, int k) {
  const float4 t = *reinterpret_cast<const float4 *>(T + r * kLdM + k);
  const float4 g = *reinterpret_cast<const float4 *>(f + k);
  const float x0 = k <= r ? t.x * g.x : 0.0f, x1 = k + 1 <= r ? t.y * g.y : 0.0f;
  const float x2 = k + 2 <= r ? t.z * g.z : 0.0f, x3 = k + 3 <= r ? t.w * g.w : 0.0f;
  const half2 h01 = __floats2half2_rn(x0, x1), h23 = __floats2half2_rn(x2, x3);
  const float2 b01 = __half22float2(h01), b23 = __half22float2(h23);
  const half2 l01 = __floats2half2_rn(x0 - b01.x, x1 - b01.y), l23 = __floats2half2_rn(x2 - b23.x, x3 - b23.y);
  hi = make_uint2(*reinterpret_cast<const uint32_t *>(&h01), *reinterpret_cast<const uint32_t *>(&h23));
  lo = make_uint2(*reinterpret_cast<const uint32_t *>(&l01), *reinterpret_cast<const uint32_t *>(&l23));
}

/*
 * Shared memory (48 KB or less, two blocks per SM): the region R holds the chunk's rows (raw) until the copies of the
 * keys and values are done, then A (FP32 [48, 52]; the X products of the block inverse in its blocks above the
 * diagonal) and T (FP32 [48, 52]); kT and vT (K^T and V^T, FP16) and the small vectors follow.
 */
template <int kTaps>
__global__ void __launch_bounds__(kPrepThreads, 2) gdp_prepare_kernel(
    half *w_out, half *u_out, half *p_out, half *klt_out, float *eg_out, const half *y, int ld,
    const float *conv_w, const half *conv_state, const float *a_log, const float *dt_bias, float decay_min,
    const int *chunk_row, const int *chunk_len, const int *chunk_seq, const int *query_start, const int *context_lens,
    const int *state_slots, int chunks, int heads, int vec) {
  constexpr int kT1 = kTaps - 1;
  constexpr int kRows = kCL + kT1;
  constexpr int kRowVectors = kRows * (kCh / 8);
  constexpr int kLoadsPer = (kRowVectors + kPrepThreads - 1) / kPrepThreads;
  constexpr int kWarps = kPrepThreads / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half *raw = reinterpret_cast<half *>(smem);
  float *A = reinterpret_cast<float *>(smem);
  float *T = A + kM * kLdM;
  half *kT = reinterpret_cast<half *>(smem + kRegionR);
  half *vT = kT + kK * kLdM;
  half *zrow = vT + kV * kLdM;
  float *G = reinterpret_cast<float *>(zrow + kK);
  float *eG = G + kCL;
  float *beta = eG + kCL;
  float *kn = beta + kM;
  float *eL = kn + kM;
  float *rw = eL + kM;
  float *bv = rw + kM;
  float *qn = bv + kM;

  const int c = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = chunk_row[c];
  const int len = chunk_len[c];
  const int b = chunk_seq[c];
  const int s0 = query_start[b];
  const bool fresh = context_lens[b] == 0;
  const int slot = state_slots[b];
  const int conv_dim = heads * kCh;
  const int b_off = conv_dim + heads * kV;
  const int a_off = b_off + heads * kNH;
  const int64_t slab = static_cast<int64_t>(h) * chunks + c;
  const half *hist = conv_state + static_cast<int64_t>(slot) * conv_dim * kT1;

  float gate_in = 0.0f;
  if (warp == 0 && lane < len) gate_in = __half2float(y[static_cast<int64_t>(row0 + lane) * ld + a_off + h]);
  if (warp == 1 || warp == 2) {
    const int s = lane + 32 * (warp - 1);
    if (s < kM && s / kNH < len)
      gate_in = __half2float(y[static_cast<int64_t>(row0 + s / kNH) * ld + b_off + h * kNH + s % kNH]);
  }
  if (tid < kK / 2) reinterpret_cast<half2 *>(zrow)[tid] = __float2half2_rn(0.0f);

  if (vec) {
    uint4 v[kLoadsPer];
#pragma unroll
    for (int q = 0; q < kLoadsPer; ++q) {
      const int e = tid + q * kPrepThreads;
      const int i = e / (kCh / 8), ch = 8 * (e % (kCh / 8));
      const int r = row0 - kT1 + i;
      v[q] = make_uint4(0u, 0u, 0u, 0u);
      if (e < kRowVectors && i < kT1 + len) {
        const int col = head_column(ch, h, heads);
        if (r >= s0) {
          v[q] = *reinterpret_cast<const uint4 *>(y + static_cast<int64_t>(r) * ld + col);
        } else if (!fresh) {
          half *hv = reinterpret_cast<half *>(&v[q]);
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = hist[static_cast<int64_t>(col + k) * kT1 + kT1 - (s0 - r)];
        }
      }
    }
#pragma unroll
    for (int q = 0; q < kLoadsPer; ++q) {
      const int e = tid + q * kPrepThreads;
      if (e < kRowVectors) *reinterpret_cast<uint4 *>(raw + (e / (kCh / 8)) * kRP + 8 * (e % (kCh / 8))) = v[q];
    }
  } else {
    for (int e = tid; e < kRows * kCh; e += kPrepThreads) {
      const int i = e / kCh, ch = e % kCh;
      const int r = row0 - kT1 + i;
      half v = __float2half(0.0f);
      if (i < kT1 + len) {
        const int col = head_column(ch, h, heads);
        if (r >= s0) v = y[static_cast<int64_t>(r) * ld + col];
        else if (!fresh) v = hist[static_cast<int64_t>(col) * kT1 + kT1 - (s0 - r)];
      }
      raw[i * kRP + ch] = v;
    }
  }
  __syncthreads();

  for (int ch = tid; ch < kCh; ch += kPrepThreads) {
    const float *wp = conv_w + static_cast<int64_t>(head_column(ch, h, heads)) * kTaps;
    float w[kTaps];
#pragma unroll
    for (int j = 0; j < kTaps; ++j) w[j] = wp[j];
    float win[kT1];
#pragma unroll
    for (int j = 0; j < kT1; ++j) win[j] = __half2float(raw[j * kRP + ch]);
#pragma unroll 4
    for (int t = 0; t < kCL; ++t) {
      half o = __float2half(0.0f);
      if (t < len) {
        const float x = __half2float(raw[(t + kT1) * kRP + ch]);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < kT1; ++j) acc += w[j] * win[j];
        acc += w[kT1] * x;
#pragma unroll
        for (int j = 0; j < kT1 - 1; ++j) win[j] = win[j + 1];
        win[kT1 - 1] = x;
        o = __float2half_rn(chunk_silu(acc));
      }
      raw[t * kRP + ch] = o;
    }
  }
  if (warp == 0) {
    float g = 0.0f;
    if (lane < len) g = fmaxf(-expf(a_log[h]) * chunk_softplus(gate_in + dt_bias[h]), decay_min);
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float o = __shfl_up_sync(0xffffffffu, g, off);
      if (lane >= off) g += o;
    }
    if (lane < kCL) {
      G[lane] = g;
      eG[lane] = expf(g);
    }
  } else if (warp == 1 || warp == 2) {
    const int s = lane + 32 * (warp - 1);
    if (s < kM) beta[s] = s / kNH < len ? 1.0f / (1.0f + expf(-gate_in)) : 0.0f;
  }
  __syncthreads();

  {
    constexpr int kPerWarp = (kCL + kM) / kWarps;
    float ss[kPerWarp];
#pragma unroll
    for (int i = 0; i < kPerWarp; ++i) {
      const int r = kPerWarp * warp + i;
      const half *src = r < kCL ? raw + r * kRP : raw + key_offset(r - kCL);
      const float2 x0 = __half22float2(reinterpret_cast<const half2 *>(src)[lane]);
      const float2 x1 = __half22float2(reinterpret_cast<const half2 *>(src)[lane + 32]);
      ss[i] = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
      for (int i = 0; i < kPerWarp; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], off);
    if (lane < kPerWarp) {
      float v = ss[0];
#pragma unroll
      for (int i = 1; i < kPerWarp; ++i) v = lane == i ? ss[i] : v;
      const int r = kPerWarp * warp + lane;
      if (r < kCL) qn[r] = rsqrtf(v + 1e-6f) * rsqrtf(static_cast<float>(kK));
      else kn[r - kCL] = rsqrtf(v + 1e-6f);
    }
  }
  __syncthreads();
  const float last = G[kCL - 1];
  if (tid < kM) {
    eL[tid] = expf(last - G[tid / kNH]);
    rw[tid] = beta[tid] * eG[tid / kNH] * kn[tid];
    bv[tid] = beta[tid];
  }
  if (tid == 0) eg_out[slab] = expf(last);
  __syncthreads();

  const bool mma_warp = warp < kM / 8 + kCL / 8;
  const bool keys = warp < kM / 8;
  const int r0 = keys ? 8 * warp : 8 * (warp - kM / 8);
  float acc[2][8];
  if (mma_warp) {
    const int quad = (lane >> 2) & 3;
    const int idx = tile_idx();
    const half *arow = keys ? raw + key_offset(r0 + idx) : raw + (r0 + idx) * kRP;
    const half *brow[2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int s = 32 * n + 8 * quad + idx;
      brow[n] = s < kM ? raw + key_offset(s) : zrow;
    }
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) acc[n][jj] = 0.0f;
#pragma unroll 4
    for (int k = 0; k < kK; k += 4) {
      const uint2 a = *reinterpret_cast<const uint2 *>(arow + k);
#pragma unroll
      for (int n = 0; n < 2; ++n) mma_tile(acc[n], a, *reinterpret_cast<const uint2 *>(brow[n] + k));
    }
  } else {
    const int t2 = tid - (kM / 8 + kCL / 8) * 32;
    constexpr int kCopyThreads = kPrepThreads - (kM / 8 + kCL / 8) * 32;
    for (int e = t2; e < (kK + kV) * (kM / 8); e += kCopyThreads) {
      const bool key = e < kK * (kM / 8);
      const int d = (key ? e : e - kK * (kM / 8)) % (key ? kK : kV);
      const int sb = 8 * ((key ? e : e - kK * (kM / 8)) / (key ? kK : kV));
      uint4 v;
      half *hv = reinterpret_cast<half *>(&v);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int s = sb + q;
        hv[q] = raw[key ? key_offset(s) + d : (s / kNH) * kRP + kK + kNH * kK + (s % kNH) * kV + d];
      }
      half *dst = (key ? kT : vT) + d * kLdM + sb;
      *reinterpret_cast<uint2 *>(dst) = make_uint2(v.x, v.y);
      *reinterpret_cast<uint2 *>(dst + 4) = make_uint2(v.z, v.w);
    }
    for (int e = t2; e < kCL * kK / 8; e += kCopyThreads) {
      const int t = e / (kK / 8), d0 = 8 * (e % (kK / 8));
      const float f = eG[t] * qn[t];
      const uint4 x = *reinterpret_cast<const uint4 *>(raw + t * kRP + d0);
      const half2 *xh = reinterpret_cast<const half2 *>(&x);
      uint4 v;
      half2 *vh = reinterpret_cast<half2 *>(&v);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 g = __half22float2(xh[q]);
        vh[q] = __floats2half2_rn(f * g.x, f * g.y);
      }
      *reinterpret_cast<uint4 *>(w_out + slab * kA1 + a1_index(kM + t, d0)) = v;
    }
  }
  __syncthreads();

  if (mma_warp) {
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int r = r0 + tile_row(jj);
        const int j = 32 * n + tile_col(jj);
        if (j >= kM) continue;
        if (keys) {
          A[r * kLdM + j] =
              j < r ? beta[r] * __expf(G[r / kNH] - G[j / kNH]) * (kn[r] * kn[j] * acc[n][jj]) : 0.0f;
        } else {
          const float pv = j < kNH * (r + 1) ? __expf(G[r] - G[j / kNH]) * (qn[r] * kn[j] * acc[n][jj]) : 0.0f;
          p_out[slab * kPt + pt_index(r, j)] = __float2half_rn(pv);
        }
      }
  } else {
    for (int e = tid - (kM / 8 + kCL / 8) * 32; e < kK * kM / 8; e += kPrepThreads - (kM / 8 + kCL / 8) * 32) {
      const int d = e / (kM / 8), sb = 8 * (e % (kM / 8));
      uint4 v;
      half *hv = reinterpret_cast<half *>(&v);
#pragma unroll
      for (int q = 0; q < 8; ++q)
        hv[q] = __float2half_rn(kn[sb + q] * __half2float(kT[d * kLdM + sb + q]) * eL[sb + q]);
      *reinterpret_cast<uint4 *>(klt_out + slab * kA2 + a2_index(d, sb)) = v;
    }
  }
  __syncthreads();

  if (tid < kM) {
    const int blk = tid / kBlk, col = tid % kBlk, base = blk * kBlk;
    float x[kBlk];
#pragma unroll
    for (int r = 0; r < kBlk; ++r) {
      float v = r == col ? 1.0f : 0.0f;
      if (r > col) {
#pragma unroll
        for (int q = 0; q < r; ++q)
          if (q >= col) v = fmaf(-A[(base + r) * kLdM + base + q], x[q], v);
      }
      x[r] = v;
      T[(base + r) * kLdM + base + col] = v;
    }
  }
  __syncthreads();
  for (int e = tid; e < 3 * kBlk * kBlk; e += kPrepThreads) {
    const int which = e / (kBlk * kBlk), r = (e / kBlk) % kBlk, col = e % kBlk;
    const int rb = which == 0 ? 1 : 2, cb = which == 1 ? 1 : 0;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kBlk; ++q)
      v = fmaf(A[(rb * kBlk + r) * kLdM + cb * kBlk + q], T[(cb * kBlk + q) * kLdM + cb * kBlk + col], v);
    T[(cb * kBlk + r) * kLdM + rb * kBlk + col] = v;
  }
  __syncthreads();
  if (tid < 2 * kBlk * kBlk) {
    const int which = tid / (kBlk * kBlk), r = (tid / kBlk) % kBlk, col = tid % kBlk;
    const int rb = which == 0 ? 1 : 2, cb = which == 0 ? 0 : 1;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kBlk; ++q)
      v = fmaf(T[(rb * kBlk + r) * kLdM + rb * kBlk + q], T[(cb * kBlk + q) * kLdM + rb * kBlk + col], v);
    T[(rb * kBlk + r) * kLdM + cb * kBlk + col] = -v;
  }
  __syncthreads();
  if (tid < kBlk * kBlk) {
    const int r = tid / kBlk, col = tid % kBlk;
    float v = T[r * kLdM + 2 * kBlk + col];
#pragma unroll
    for (int q = 0; q < kBlk; ++q) v = fmaf(A[(2 * kBlk + r) * kLdM + kBlk + q], T[(kBlk + q) * kLdM + col], v);
    T[r * kLdM + 2 * kBlk + col] = v;
  }
  __syncthreads();
  if (tid < kBlk * kBlk) {
    const int r = tid / kBlk, col = tid % kBlk;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kBlk; ++q)
      v = fmaf(T[(2 * kBlk + r) * kLdM + 2 * kBlk + q], T[q * kLdM + 2 * kBlk + col], v);
    T[(2 * kBlk + r) * kLdM + col] = -v;
  }
  __syncthreads();

  for (int job = warp; job < (kM / 8) * (kV / 64 + kK / 64); job += kWarps) {
    const bool is_u = job < (kM / 8) * (kV / 64);
    const int jj = is_u ? job : job - (kM / 8) * (kV / 64);
    const int groups = is_u ? kV / 64 : kK / 64;
    const int rt = jj / groups, c0 = 64 * (jj % groups);
    const int ar = 8 * rt + tile_idx();
    const float *scale = is_u ? bv : rw;
    const half *bt = (is_u ? vT : kT) + (c0 + 8 * ((lane >> 2) & 3) + tile_idx()) * kLdM;
    float out_acc[2][8];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 8; ++q) out_acc[n][q] = 0.0f;
#pragma unroll
    for (int k = 0; k < kM; k += 4) {
      uint2 xh, xl;
      t_fragment(xh, xl, T, scale, ar, k);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const uint2 bf = *reinterpret_cast<const uint2 *>(bt + 32 * n * kLdM + k);
        mma_tile(out_acc[n], xh, bf);
        mma_tile(out_acc[n], xl, bf);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 8; q += 2) {
        const int r = 8 * rt + tile_row(q), col = c0 + 32 * n + tile_col(q);
        half *dst = is_u ? u_out + slab * kM * kV + r * kV + col : w_out + slab * kA1 + a1_index(r, col);
        *reinterpret_cast<half2 *>(dst) = __floats2half2_rn(out_acc[n][q], out_acc[n][q + 1]);
      }
  }
}

__device__ __forceinline__ uint2 lo_half(uint4 v) { return make_uint2(v.x, v.y); }

__device__ __forceinline__ uint2 hi_half(uint4 v) { return make_uint2(v.z, v.w); }

__device__ __forceinline__ int lane_col(int j) { return (j & 1) + 2 * ((tile_idx() >> 1) & 1) + 4 * (j >> 2); }

/*
 * acc += A x B for one 32 x 8 output block: quad pair q multiplies its own 8 rows of A (a[i]: 8 values of k from
 * 8 i of row 8 q + idx, registers) by the 8 columns of B whose B^T rows start at brow (shared memory; the same
 * address for the four quad pairs). The output of c[j] is row 8 q + tile_row(j), column lane_col(j). The products
 * go into kAcc independent accumulators (summed at the end), so that the tensor cores do not wait for each other.
 */
template <int KV, int kAcc>
__device__ __forceinline__ void rows_mma(float (&acc)[8], const uint4 (&a)[KV], const half *brow) {
  float part[kAcc][8];
#pragma unroll
  for (int p = 0; p < kAcc; ++p)
#pragma unroll
    for (int j = 0; j < 8; ++j) part[p][j] = p == 0 ? acc[j] : 0.0f;
#pragma unroll
  for (int i = 0; i < KV; ++i) {
    const uint4 b = *reinterpret_cast<const uint4 *>(brow + 8 * i);
    mma_tile(part[(2 * i) % kAcc], lo_half(a[i]), lo_half(b));
    mma_tile(part[(2 * i + 1) % kAcc], hi_half(a[i]), hi_half(b));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = part[0][j];
#pragma unroll
    for (int p = 1; p < kAcc; ++p) v += part[p][j];
    acc[j] = v;
  }
}

constexpr int kStPitch = kK + 8;
constexpr int kUtPitch = kM + 8;
constexpr int kScanSmem = (kCols * kStPitch + kCols * kUtPitch) * static_cast<int>(sizeof(half));

/*
 * The scan. The tensor-core A operands come from global memory in the tiled layouts (a1, a2, pt) with coalesced
 * 16-byte loads into registers, one phase ahead of their use; only S^T and U^T pass through shared memory. Per chunk:
 *   phase 1: warp w computes rows 32 (w / 2) .. + 32 of [W; Gamma Q] S for the 8 columns 8 (w % 2) ..; rows below
 *     48 give U = U' - W S (written as U^T, FP16), rows 48 to 63 the first part of the output.
 *   phase 2: warp w updates rows 32 w .. + 32 of S for the block's 16 columns (S = exp(G_last) S + klt U); warps 2
 *     and 3 add P U to the output and write it.
 */
__global__ void __launch_bounds__(kScanWarps * 32, 2) gdp_scan_out_kernel(
    half *out, float *state, const half *a1_g, const half *u_g, const half *pt_g, const half *a2_g,
    const float *eg_g, const int *chunk_start, const int *query_start, const int *context_lens,
    const int *state_slots, int heads, int64_t total_chunks) {
  extern __shared__ __align__(16) unsigned char scan_smem[];
  half *st = reinterpret_cast<half *>(scan_smem);
  half *ut = st + kCols * kStPitch;
  const int b = blockIdx.x;
  const int h = blockIdx.y / kSplits;
  const int col0 = (blockIdx.y % kSplits) * kCols;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int idx = tile_idx();
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int nchunks = (tokens + kCL - 1) / kCL;
  if (nchunks == 0) return;
  const bool fresh = context_lens[b] == 0;
  float *sp = state + (static_cast<int64_t>(state_slots[b]) * heads + h) * kV * kK;
  const int g1 = warp >> 1, cb1 = warp & 1;
  const int g2 = warp, ch2 = 0;
  const int r1 = 32 * g1 + 8 * quad;
  const bool has_u = r1 < kM;
  const bool has_p = g1 == 1 && quad >= 2;

  float S[2][8];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = 32 * g2 + 8 * quad + tile_row(j);
      const int col = 16 * ch2 + 8 * i + lane_col(j);
      S[i][j] = fresh ? 0.0f : sp[(col0 + col) * kK + row];
      st[col * kStPitch + row] = __float2half_rn(S[i][j]);
    }

  const int64_t base = static_cast<int64_t>(h) * total_chunks + chunk_start[b];
  const int a1_lane = (g1 * (kK / 8) * 32 + 8 * quad + idx) * 8;
  const int a2_lane = (g2 * (kM / 8) * 32 + 8 * quad + idx) * 8;
  const int pt_lane = (8 * (quad & 1) + idx) * 8;
  uint4 af[kK / 8];
  half2 uv[4];
#pragma unroll
  for (int i = 0; i < kK / 8; ++i) af[i] = *reinterpret_cast<const uint4 *>(a1_g + base * kA1 + a1_lane + i * 256);
#pragma unroll
  for (int j = 0; j < 8; j += 2)
    uv[j / 2] = has_u ? *reinterpret_cast<const half2 *>(u_g + base * kM * kV + (r1 + tile_row(j)) * kV + col0 +
                                                          8 * cb1 + lane_col(j))
                      : __float2half2_rn(0.0f);
  float decay_next = eg_g[base];
  uint4 kf[kM / 8], pf[kM / 8];
#pragma unroll
  for (int i = 0; i < kM / 8; ++i) {
    kf[i] = *reinterpret_cast<const uint4 *>(a2_g + base * kA2 + a2_lane + i * 256);
    pf[i] = has_p ? *reinterpret_cast<const uint4 *>(pt_g + base * kPt + pt_lane + i * 128)
                  : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  for (int c = 0; c < nchunks; ++c) {
    const int64_t ci = base + c;
    const float decay = decay_next;
    if (c + 1 < nchunks) decay_next = eg_g[ci + 1];

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    rows_mma<kK / 8, 2>(acc, af, st + (8 * cb1 + idx) * kStPitch);
    if (c + 1 < nchunks) {
#pragma unroll
      for (int i = 0; i < kK / 8; ++i)
        af[i] = *reinterpret_cast<const uint4 *>(a1_g + (ci + 1) * kA1 + a1_lane + i * 256);
    }
    if (has_u) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 u2 = __half22float2(uv[j / 2]);
        ut[(8 * cb1 + lane_col(j)) * kUtPitch + r1 + tile_row(j)] = __float2half_rn(((j & 1) ? u2.y : u2.x) - acc[j]);
      }
      if (c + 1 < nchunks) {
#pragma unroll
        for (int j = 0; j < 8; j += 2)
          uv[j / 2] = *reinterpret_cast<const half2 *>(u_g + (ci + 1) * kM * kV + (r1 + tile_row(j)) * kV + col0 +
                                                       8 * cb1 + lane_col(j));
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) S[i][j] *= decay;
    {
      const half *b0 = ut + (16 * ch2 + idx) * kUtPitch;
      const half *b1 = b0 + 8 * kUtPitch;
      const half *bp = ut + (8 * cb1 + idx) * kUtPitch;
#pragma unroll
      for (int o = 0; o < kM / 8; ++o) {
        const uint4 x0 = *reinterpret_cast<const uint4 *>(b0 + 8 * o);
        const uint4 x1 = *reinterpret_cast<const uint4 *>(b1 + 8 * o);
        mma_tile(S[0], lo_half(kf[o]), lo_half(x0));
        mma_tile(S[1], lo_half(kf[o]), lo_half(x1));
        if (g1 == 1) {
          const uint4 xp = *reinterpret_cast<const uint4 *>(bp + 8 * o);
          mma_tile(acc, lo_half(pf[o]), lo_half(xp));
          mma_tile(S[0], hi_half(kf[o]), hi_half(x0));
          mma_tile(S[1], hi_half(kf[o]), hi_half(x1));
          mma_tile(acc, hi_half(pf[o]), hi_half(xp));
        } else {
          mma_tile(S[0], hi_half(kf[o]), hi_half(x0));
          mma_tile(S[1], hi_half(kf[o]), hi_half(x1));
        }
      }
    }
    if (g1 == 1) {
      const int valid = min(kCL, tokens - c * kCL);
      if (has_p) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          const int row = 8 * (quad - 2) + tile_row(j);
          if (row < valid)
            *reinterpret_cast<half2 *>(out + (static_cast<int64_t>(t0 + c * kCL + row) * heads + h) * kV + col0 +
                                       8 * cb1 + lane_col(j)) = __floats2half2_rn(acc[j], acc[j + 1]);
        }
      }
    }
    if (c + 1 < nchunks) {
#pragma unroll
      for (int i = 0; i < kM / 8; ++i) {
        kf[i] = *reinterpret_cast<const uint4 *>(a2_g + (ci + 1) * kA2 + a2_lane + i * 256);
        if (has_p) pf[i] = *reinterpret_cast<const uint4 *>(pt_g + (ci + 1) * kPt + pt_lane + i * 128);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        st[(16 * ch2 + 8 * i + lane_col(j)) * kStPitch + 32 * g2 + 8 * quad + tile_row(j)] = __float2half_rn(S[i][j]);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sp[(col0 + 16 * ch2 + 8 * i + lane_col(j)) * kK + 32 * g2 + 8 * quad + tile_row(j)] = S[i][j];
}

template <int kTaps>
__global__ void __launch_bounds__(256) gdp_finish_kernel(half *out, half *conv_state, const half *y, int ld,
                                                         const float *norm_w, float eps, const int *query_start,
                                                         const int *context_lens, const int *state_slots,
                                                         int num_seqs, int tokens, int heads) {
  constexpr int kT1 = kTaps - 1;
  const int lane = threadIdx.x & 31;
  if (blockIdx.y == 0) {
    const int64_t task = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (task >= static_cast<int64_t>(tokens) * heads) return;
    const int t = static_cast<int>(task / heads), h = static_cast<int>(task % heads);
    half *o = out + task * kV;
    const half *z = y + static_cast<int64_t>(t) * ld + heads * kCh + h * kV;
    float x[2], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      x[i] = __half2float(o[lane + 32 * i]) * chunk_silu(__half2float(z[lane + 32 * i]));
      ss += x[i] * x[i];
    }
    const float r = rsqrtf(warp_sum(ss) / kV + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) o[lane + 32 * i] = __float2half_rn(x[i] * r * norm_w[h * kV + lane + 32 * i]);
    return;
  }
  const int b = blockIdx.y - 1;
  const int conv_dim = heads * kCh;
  const int ch = blockIdx.x * 256 + threadIdx.x;
  if (ch >= conv_dim) return;
  const int s = query_start[b], n = query_start[b + 1] - s;
  if (n <= 0) return;
  const bool fresh = context_lens[b] == 0;
  half *hist = conv_state + (static_cast<int64_t>(state_slots[b]) * conv_dim + ch) * kT1;
  half next[kT1];
#pragma unroll
  for (int j = 0; j < kT1; ++j) {
    const int p = n - kT1 + j;
    next[j] = p >= 0 ? y[static_cast<int64_t>(s + p) * ld + ch] : (fresh ? __float2half(0.0f) : hist[kT1 + p]);
  }
#pragma unroll
  for (int j = 0; j < kT1; ++j) hist[j] = next[j];
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_gdp_prepare(void *a1, void *u, void *pt, void *a2, float *eg, const void *y, int ld,
                                    const float *conv_w, const void *conv_state, const float *a_log,
                                    const float *dt_bias, float decay_min, const int *chunk_meta,
                                    const int *query_start, const int *context_lens, const int *state_slots,
                                    int chunks, int heads, int dk, int dv, int nh, int taps, cudaStream_t stream) {
  using namespace seventy;
  if (a1 == nullptr || u == nullptr || pt == nullptr || a2 == nullptr || eg == nullptr || y == nullptr ||
      conv_w == nullptr || conv_state == nullptr || a_log == nullptr || dt_bias == nullptr || chunk_meta == nullptr ||
      query_start == nullptr || context_lens == nullptr || state_slots == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (dk != kK || dv != kV || nh != kNH || heads <= 0 || chunks < 0 || taps < 2 || taps > 4 ||
      ld < heads * (kCh + kV + kNH + 1))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(a1, 16) || !aligned(a2, 16) || !aligned(pt, 16)) return SEVENTY_ERR_MISALIGNED;
  if (chunks == 0) return SEVENTY_OK;
  const int vec = aligned(y, 16) && ld % 8 == 0;
  const auto kernel = taps == 2 ? gdp_prepare_kernel<2> : taps == 3 ? gdp_prepare_kernel<3> : gdp_prepare_kernel<4>;
  const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPrepSmem);
  if (e != cudaSuccess) return static_cast<int>(e);
  kernel<<<dim3(chunks, heads), kPrepThreads, kPrepSmem, stream>>>(
      static_cast<half *>(a1), static_cast<half *>(u), static_cast<half *>(pt), static_cast<half *>(a2), eg,
      static_cast<const half *>(y), ld, conv_w, static_cast<const half *>(conv_state), a_log, dt_bias, decay_min,
      chunk_meta, chunk_meta + chunks, chunk_meta + 2 * chunks, query_start, context_lens, state_slots, chunks, heads,
      vec);
  return launch_status();
}

SEVENTY_API int seventy_gdp_chunk_scan(void *out, float *state, const void *a1, const void *u, const void *pt,
                                       const void *a2, const float *eg, const int *chunk_start,
                                       const int *query_start, const int *context_lens, const int *state_slots,
                                       int num_seqs, int heads, int64_t total_chunks, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || state == nullptr || a1 == nullptr || u == nullptr || pt == nullptr || a2 == nullptr ||
      eg == nullptr || chunk_start == nullptr || query_start == nullptr || context_lens == nullptr ||
      state_slots == nullptr || heads <= 0 || num_seqs < 0 || total_chunks < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(a1, 16) || !aligned(a2, 16) || !aligned(pt, 16)) return SEVENTY_ERR_MISALIGNED;
  if (num_seqs == 0 || total_chunks == 0) return SEVENTY_OK;
  const cudaError_t e =
      cudaFuncSetAttribute(gdp_scan_out_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kScanSmem);
  if (e != cudaSuccess) return static_cast<int>(e);
  gdp_scan_out_kernel<<<dim3(num_seqs, heads * kSplits), kScanWarps * 32, kScanSmem, stream>>>(
      static_cast<half *>(out), state, static_cast<const half *>(a1), static_cast<const half *>(u),
      static_cast<const half *>(pt), static_cast<const half *>(a2), eg, chunk_start, query_start, context_lens,
      state_slots, heads, total_chunks);
  return launch_status();
}

SEVENTY_API int seventy_gdp_finish(void *out, void *conv_state, const void *y, int ld, const float *norm_w, float eps,
                                   const int *query_start, const int *context_lens, const int *state_slots,
                                   int num_seqs, int tokens, int heads, int taps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || conv_state == nullptr || y == nullptr || norm_w == nullptr || query_start == nullptr ||
      context_lens == nullptr || state_slots == nullptr || num_seqs < 0 || num_seqs > 65534 || tokens < 0 ||
      heads <= 0 || taps < 2 || taps > 4)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const int conv_dim = heads * kCh;
  const unsigned bx = static_cast<unsigned>(max((static_cast<int64_t>(tokens) * heads + 7) / 8,
                                                static_cast<int64_t>((conv_dim + 255) / 256)));
  const auto kernel = taps == 2 ? gdp_finish_kernel<2> : taps == 3 ? gdp_finish_kernel<3> : gdp_finish_kernel<4>;
  kernel<<<dim3(bx, num_seqs + 1), 256, 0, stream>>>(static_cast<half *>(out), static_cast<half *>(conv_state),
                                                    static_cast<const half *>(y), ld, norm_w, eps, query_start,
                                                    context_lens, state_slots, num_seqs, tokens, heads);
  return launch_status();
}
