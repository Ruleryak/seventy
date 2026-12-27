#include "common.cuh"
#include "disk_workers.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

/*
 * Expert disk tier (seventy.model.expert_disk, --expert-disk): offloaded experts that are not in host memory stay in
 * the model files and are read as the router picks them, in the manner of a memory-mapped model.
 *
 * The products and the expert cache of the GPU (csrc/moe.cu) read the offloaded experts of a layer from its host
 * banks: 4 arrays (gate_up wpk and wsc, down wpk and wsc; GGUF: gate, up, down and a 16-byte pad), one row of each per
 * offloaded expert at a fixed index (host_index). With the disk tier these banks are one pinned STAGING bank that all
 * layers share. Before the expert cache plan or the prompt-step copy of a layer, a host function writes the rows of
 * the experts that the step needs into the staging bank:
 *   - from the HOST CACHE of the layer (plain host memory, `slots` experts per layer, least recently used out), or
 *   - from the model files: the raw bytes of each array are read (O_DIRECT, aligned scratch buffers, several reads in
 *     parallel) and converted into the layout of the host bank (TRANSFORMS below: the same bytes as the GPU repack
 *     of the load), then kept in the host cache.
 * The kernels then read the same bytes through the same pointer tables as with all offloaded experts in host memory,
 * so the products are the same bit for bit.
 *
 * A decode step needs the experts that it uses and that are in no GPU slot (slot_of -1: the plan copies them from the
 * staging bank or reads them there); a prompt step needs every offloaded expert that it uses (the prompt-step bank
 * copy reads them all from the staging bank). The host function makes no CUDA calls, so the stage can be captured in
 * a CUDA graph (one job per distinct set of arguments, as csrc/ple_stage.cu, kept while the tier lives); an eager
 * stage gets its own job, which the host function frees after it runs. A failed read sets the failed state
 * with its reason (seventy_expert_disk_failed); the engine stops on it before it uses the step's tokens. A tier with
 * exit_on_failure (the ranks of tensor-parallel workers, which have no step check) ends the process with the reason
 * before the step's products run.
 *
 * TRANSFORMS (raw bytes of one expert, n rows of width bytes, to its host-bank row):
 *   1 RAW: the bytes as they are.
 *   2 TILE_Q4K / 3 TILE_Q5K / 4 TILE_Q6K: the 32-row tiles of seventy.ops.kernels.gguf_tile_k.
 *   5 PLANAR: the planes of seventy.ops.kernels.gguf_planar (block bytes, up to 4 byte ranges), rows padded to 16.
 *   6 IQ_TILE: the 8-row tiles of the i-quants (seventy.ops.kernels.GGUF_IQ_PLANES): per tile and block, plane after
 *     plane; a lane plane holds for each of the 32 lanes the byte ranges of unit (lane >> 2) & 3 of row
 *     (lane & 3) + 4 (lane >> 4), a row plane the byte ranges of each of the 8 rows. Up to 8 ranges, each one value:
 *     start | z << 16 | u << 32 | lane plane << 48 | first range of a plane << 49.
 *   7 NVFP4_CODES: NVFP4 codes (rows of k / 2 bytes, two E2M1 codes a byte, low nibble first) to the wpk of
 *     seventy.nvfp4.pack_for_gemm: per 32-row tile (rows past the last one are zero), 32-k chunk and lane (the row of
 *     row_of_lane), 4 little-endian words of 8 codes at the nibbles 3, 7, 2, 6, 1, 5, 0, 4.
 *   8 NVFP4_SCALES: E4M3 scales (rows of k / 16 bytes) to the wsc of pack_for_gemm: per tile, 64-k block and lane, the
 *     4 scales of the block (block 16), or the first and third of them (block 32: MXFP4 experts in NVFP4 form, whose
 *     scales repeat in pairs; ExpertStack.to_gemm scale_group 32).
 *   9 MXFP4_SCALES: MXFP4 experts in NVFP4 form (seventy.mxfp4.nvfp4_scales, scale_group 32): from the UE8M0 scales
 *     (rows of k / 32 bytes) and then the codes (rows of k / 2 bytes) of the expert, the E4M3 power of two of each
 *     32-value group relative to the largest scale of the row's groups with a value other than zero (the codes 0 and 8
 *     are +0 and -0; a group of zeros gets 0), as the wsc of pack_for_gemm with one byte per 32 values.
 *  10 MXFP8_FP16: MXFP8 experts as FP16 values (the 16-bit stacks of the MXFP8 layers of Inkling 2): from the E4M3
 *     codes (rows of k bytes) and then the UE8M0 exponents (rows of k / 32 bytes) of the expert, FP16(FP32(e4m3) x
 *     2^(e - 127)) of each value, rounded to the nearest even as the float to half conversion of the load (NaN gives
 *     the quiet NaN 0x7E00 with its sign). block 1: the output rows are the even rows of the source and then its odd
 *     rows (the gate rows, then the up rows, of a checkpoint whose gate and up rows alternate).
 *  11 NVFP4_BLOCKS / 12 NVFP4_BLOCK_SCALES: GGUF NVFP4 rows (k / 64 blocks of 36 bytes: 4 E4M3 scales, then 32 bytes
 *     where byte 8s + j holds value j of sub-block s in its low half and value j + 8 in its high half) to the wpk and
 *     the wsc of pack_for_gemm (as 7 and 8 of the codes and scales of seventy.gguf.nvfp4_blocks_to_modelopt). block 1:
 *     output row r is source row r / 2 for an even r and n / 2 + r / 2 for an odd r (the gate rows and then the up
 *     rows of the file, alternating for the kernel).
 *  13 MXFP4_BLOCKS / 14 MXFP4_BLOCK_SCALES: ggml MXFP4 rows (k / 32 blocks of 17 bytes: a UE8M0 scale, then 16 bytes
 *     where byte j holds value j in its low half and value j + 16 in its high half; seventy.mxfp4.from_ggml) to the
 *     wpk and the wsc (as 9: scale group 32) of the NVFP4 form.
 *     SHARED READ: a descriptor of kind 11 or 13 with planes 1 gives its raw bytes also to the next array (kind 12 or
 *     14 of the same rows), which reads nothing itself: each expert's blocks are read once.
 *   0 ZERO: zero bytes (the GGUF pad array).
 */

namespace seventy {
namespace {

enum DiskKind {
  kZero = 0, kRaw = 1, kTileQ4K = 2, kTileQ5K = 3, kTileQ6K = 4, kPlanar = 5, kIqTile = 6, kNvfp4Codes = 7,
  kNvfp4Scales = 8, kMxfp4Scales = 9, kMxfp8Fp16 = 10, kNvfp4Blocks = 11, kNvfp4BlockScales = 12, kMxfp4Blocks = 13,
  kMxfp4BlockScales = 14
};

/* Whether an array of this kind reads two parts of each expert (seventy_expert_disk_sources: the second source has
   another width): MXFP4_SCALES (scales, then codes) and MXFP8_FP16 (codes, then exponents). */
bool two_part_kind(int kind) { return kind == kMxfp4Scales || kind == kMxfp8Fp16; }

constexpr int64_t kAlign = 4096;

struct DiskArray {
  int kind = kZero;
  int file = -1;
  int64_t bytes = 0;
  int64_t rows = 0, width = 0;
  int64_t offset0 = 0, stride = 0;
  int64_t block = 0;
  int nplanes = 0;
  int64_t plane_lo[4] = {0, 0, 0, 0}, plane_hi[4] = {0, 0, 0, 0};
  int64_t ranges[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool share_next = false;
  int nsrc = 0;
  int64_t src_rows[2] = {0, 0};
  int64_t src_width[2] = {0, 0};
  std::vector<int> src_file[2];
  std::vector<int64_t> src_off[2];
};

/* An array descriptor of seventy.model.expert_disk (DESC values): kind, bytes per expert, rows, width, block, planes
   or ranges, 8 values of planes (lo, hi pairs) or ranges, file index, file offset of the rank's first expert. */
bool parse_desc(const int64_t *q, DiskArray &d) {
  d.kind = static_cast<int>(q[0]);
  d.bytes = q[1];
  d.rows = q[2];
  d.width = q[3];
  d.block = q[4];
  d.nplanes = static_cast<int>(q[5]);
  if (d.kind == kNvfp4Blocks || d.kind == kMxfp4Blocks) {
    if (q[5] < 0 || q[5] > 1) return false;
    d.share_next = q[5] == 1;
    d.nplanes = 0;
  }
  if (d.nplanes < 0 || d.nplanes > (d.kind == kIqTile ? 8 : 4)) return false;
  for (int p = 0; p < 4; ++p) {
    d.plane_lo[p] = q[6 + 2 * p];
    d.plane_hi[p] = q[7 + 2 * p];
  }
  for (int r = 0; r < 8; ++r) d.ranges[r] = q[6 + r];
  d.file = static_cast<int>(q[14]);
  d.offset0 = q[15];
  d.stride = d.rows * d.width;
  return true;
}

bool iq_tile(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const int64_t n = d.rows, width = d.width, size = d.block;
  const int count = d.nplanes;
  if (size <= 0 || n % 8 || width % size || d.bytes != n * width || count < 1 || count > 8) return false;
  if (!((d.ranges[0] >> 49) & 1)) return false;
  int64_t record = 0;
  for (int r = 0; r < count; ++r) {
    const int64_t start = d.ranges[r] & 0xffff, z = (d.ranges[r] >> 16) & 0xffff, u = (d.ranges[r] >> 32) & 0xffff;
    const bool lane = (d.ranges[r] >> 48) & 1;
    if (start + z + (lane ? 3 * u : 0) > size) return false;
    record += lane ? 32 * z : 8 * z;
  }
  if (record != 8 * size) return false;
  const int64_t nb = width / size;
  uint8_t *o = dst;
  for (int64_t t = 0; t < n / 8; ++t) {
    const uint8_t *tile = src + t * 8 * width;
    for (int64_t b = 0; b < nb; ++b)
      for (int first = 0; first < count;) {
        int last = first + 1;
        while (last < count && !((d.ranges[last] >> 49) & 1)) ++last;
        const bool lane = (d.ranges[first] >> 48) & 1;
        for (int l = 0; l < (lane ? 32 : 8); ++l) {
          const int64_t row = lane ? (l & 3) + 4 * (l >> 4) : l, unit = lane ? (l >> 2) & 3 : 0;
          const uint8_t *s = tile + row * width + b * size;
          for (int r = first; r < last; ++r) {
            const int64_t start = d.ranges[r] & 0xffff, z = (d.ranges[r] >> 16) & 0xffff;
            const int64_t u = (d.ranges[r] >> 32) & 0xffff;
            std::memcpy(o, s + start + u * unit, z);
            o += z;
          }
        }
        first = last;
      }
  }
  return true;
}

const uint8_t kWordOrder[4] = {0, 2, 1, 3};

void copy_words(uint8_t *dst, const uint8_t *src) {
  for (int w = 0; w < 4; ++w)
    for (int i = 0; i < 4; ++i) dst[4 * w + i] = src[4 * w + kWordOrder[i]];
}

void q6_chunks(uint8_t *out, const uint8_t *b) {
  std::memcpy(out, b + 192, 16);
  for (int n = 0; n < 2; ++n) {
    for (int j = 0; j < 2; ++j) {
      uint8_t *u = out + 16 * (1 + 3 * (2 * n + j));
      for (int x = 0; x < 2; ++x) copy_words(u + 16 * x, b + 64 * n + 32 * j + 16 * x);
      const uint8_t *qh = b + 128 + 32 * n;
      uint8_t *p = u + 32;
      for (int A = 0; A < 4; ++A)
        for (int D = 0; D < 2; ++D)
          for (int B = 0; B < 2; ++B) {
            uint8_t v = 0;
            for (int C = 0; C < 2; ++C) {
              const uint8_t q = qh[8 * A + 4 * B + 2 * C + D];
              v |= static_cast<uint8_t>(((q >> (2 * j)) & 3) << (4 * C));
              v |= static_cast<uint8_t>(((q >> (2 * j + 4)) & 3) << (4 * C + 2));
            }
            p[4 * A + 2 * D + B] = v;
          }
    }
  }
}

int64_t row_of_lane(int64_t tile, int lane) {
  const int h = lane / 16, a = (lane / 4) % 4, jj = lane % 4;
  return 32 * tile + 8 * a + 4 * h + jj;
}

/* NVFP4_CODES: d.rows rows of d.width = k / 2 bytes to n_padded / 32 tiles x k / 32 chunks x 32 lanes x 16 bytes. */
bool nvfp4_codes(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  static const int kNibble[8] = {3, 7, 2, 6, 1, 5, 0, 4};
  const int64_t n = d.rows, half = d.width, k = 2 * half, tiles = (n + 31) / 32, chunks = k / 32;
  if (n < 1 || k % 64 || d.bytes != tiles * 32 * half) return false;
  for (int64_t t = 0; t < tiles; ++t)
    for (int64_t c = 0; c < chunks; ++c)
      for (int lane = 0; lane < 32; ++lane) {
        const int64_t row = row_of_lane(t, lane);
        uint8_t *o = dst + ((t * chunks + c) * 32 + lane) * 16;
        for (int j = 0; j < 4; ++j) {
          uint32_t word = 0;
          if (row < n)
            for (int q = 0; q < 8; ++q) {
              const int64_t i = c * 32 + 8 * j + q;
              const uint8_t b = src[row * half + i / 2];
              word |= static_cast<uint32_t>(i & 1 ? b >> 4 : b & 0x0F) << (4 * kNibble[q]);
            }
          for (int y = 0; y < 4; ++y) o[4 * j + y] = static_cast<uint8_t>(word >> (8 * y));
        }
      }
  return true;
}

/* NVFP4_SCALES: d.rows rows of d.width = k / 16 bytes to n_padded / 32 tiles x k / 64 blocks x 32 lanes x 4 bytes
   (d.block 16) or 2 bytes (d.block 32). */
bool nvfp4_scales(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const int64_t n = d.rows, w = d.width, k = 16 * w, tiles = (n + 31) / 32, blocks = k / 64;
  const int per = d.block == 16 ? 4 : d.block == 32 ? 2 : 0;
  if (n < 1 || per == 0 || k % 64 || d.bytes != tiles * blocks * 32 * per) return false;
  for (int64_t t = 0; t < tiles; ++t)
    for (int64_t b = 0; b < blocks; ++b)
      for (int lane = 0; lane < 32; ++lane) {
        const int64_t row = row_of_lane(t, lane);
        uint8_t *o = dst + ((t * blocks + b) * 32 + lane) * per;
        for (int g = 0; g < per; ++g) o[g] = row < n ? src[row * w + 4 * b + g * (4 / per)] : 0;
      }
  return true;
}

/* MXFP4_SCALES: d.rows rows of d.width = k / 32 UE8M0 bytes, then d.rows rows of k / 2 code bytes, to n_padded / 32
   tiles x k / 64 blocks x 32 lanes x 2 bytes. */
bool mxfp4_scales(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const int64_t n = d.rows, w = d.width, k = 32 * w, tiles = (n + 31) / 32, blocks = k / 64;
  if (n < 1 || k % 64 || d.bytes != tiles * blocks * 32 * 2) return false;
  const uint8_t *codes = src + n * w;
  std::vector<uint8_t> e4m3(static_cast<size_t>(w));
  std::vector<uint8_t> live(static_cast<size_t>(w));
  for (int64_t t = 0; t < tiles; ++t)
    for (int lane = 0; lane < 32; ++lane) {
      const int64_t row = row_of_lane(t, lane);
      if (row < n) {
        const uint8_t *s = src + row * w, *c = codes + row * (k / 2);
        int top = -1;
        for (int64_t g = 0; g < w; ++g) {
          uint8_t any = 0;
          for (int b = 0; b < 16; ++b) any |= c[16 * g + b] & 0x77;
          live[g] = any != 0;
          if (live[g] && s[g] > top) top = s[g];
        }
        if (top < 0) top = 127;
        for (int64_t g = 0; g < w; ++g) {
          const int rel = static_cast<int>(s[g]) - top + 8;
          const int v = rel >= -6 ? (rel + 7) << 3 : 1 << std::min(std::max(rel + 9, 0), 2);
          e4m3[g] = live[g] ? static_cast<uint8_t>(v) : 0;
        }
      }
      for (int64_t b = 0; b < blocks; ++b) {
        uint8_t *o = dst + ((t * blocks + b) * 32 + lane) * 2;
        o[0] = row < n ? e4m3[2 * b] : 0;
        o[1] = row < n ? e4m3[2 * b + 1] : 0;
      }
    }
  return true;
}

/* FP16 bits of an FP32 value, rounded to the nearest even; NaN gives the quiet NaN 0x7E00 with its sign. */
uint16_t half_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t a = x & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return sign | 0x7E00u;
  if (a >= 0x477FF000u) return sign | 0x7C00u;
  if (a >= 0x38800000u) {
    const uint32_t m = a - 0x38000000u, rest = m & 0x1FFFu;
    uint32_t h = m >> 13;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
  }
  if (a < 0x33000000u) return sign;
  const int shift = 126 - static_cast<int>(a >> 23);
  const uint32_t mant = (a & 0x7FFFFFu) | 0x800000u, half = 1u << (shift - 1), rest = mant & ((1u << shift) - 1u);
  uint32_t h = mant >> shift;
  if (rest > half || (rest == half && (h & 1u))) ++h;
  return static_cast<uint16_t>(sign | h);
}

/* The FP32 value of each E4M3 (fn) byte: 4 exponent bits (bias 7), 3 mantissa bits, 0x7F and 0xFF NaN. */
const float *e4m3_values() {
  static const std::vector<float> table = [] {
    std::vector<float> t(256);
    for (int b = 0; b < 256; ++b) {
      const int e = (b >> 3) & 15, m = b & 7;
      float v = e == 15 && m == 7 ? std::nanf("")
                                  : e ? std::ldexp(static_cast<float>(8 + m), e - 10)
                                      : std::ldexp(static_cast<float>(m), -9);
      t[b] = b & 0x80 ? -v : v;
    }
    return t;
  }();
  return table.data();
}

/* MXFP8_FP16: d.rows rows of d.width = k E4M3 bytes, then d.rows rows of k / 32 UE8M0 bytes, to d.rows FP16 rows of k
   values; d.block 1 takes the even source rows first, then the odd ones. */
bool mxfp8_fp16(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const int64_t n = d.rows, k = d.width, groups = k / 32;
  if (n < 1 || k % 32 || d.bytes != n * k * 2 || d.block < 0 || d.block > 1 || (d.block == 1 && n % 2)) return false;
  const float *value = e4m3_values();
  const uint8_t *exps = src + n * k;
  uint16_t *out = reinterpret_cast<uint16_t *>(dst);
  for (int64_t r = 0; r < n; ++r) {
    const int64_t s = d.block == 1 ? (r < n / 2 ? 2 * r : 2 * (r - n / 2) + 1) : r;
    const uint8_t *c = src + s * k, *x = exps + s * groups;
    uint16_t *o = out + r * k;
    for (int64_t g = 0; g < groups; ++g) {
      const float scale = std::ldexp(1.0f, static_cast<int>(x[g]) - 127);
      for (int j = 0; j < 32; ++j) o[32 * g + j] = half_bits(value[c[32 * g + j]] * scale);
    }
  }
  return true;
}

/* The codes (rows of k / 2 bytes, low nibble first) and scale bytes (NVFP4: k / 16 E4M3 per row; MXFP4: k / 32 UE8M0
   per row) of the d.rows rows of GGUF NVFP4 (nv) or ggml MXFP4 blocks at src, rows in the order of d.block (see
   NVFP4_BLOCKS); MXFP4 puts the scale rows first, then the code rows (the source of MXFP4_SCALES). Returns the
   (codes, scales) pointers into a buffer of the calling thread, or nullptrs for sizes that do not match. */
std::pair<const uint8_t *, const uint8_t *> unpack_blocks(const DiskArray &d, const uint8_t *src, bool nv) {
  thread_local std::vector<uint8_t> buf;
  const int64_t n = d.rows, w = d.width, size = nv ? 36 : 17, nb = w / size, k = nb * (nv ? 64 : 32);
  const int64_t per = nv ? 4 : 1;
  if (n < 1 || w % size || k % 64 || (d.block != 0 && d.block != 1) || (d.block == 1 && n % 2) || (!nv && d.block))
    return {nullptr, nullptr};
  buf.resize(static_cast<size_t>(n * (k / 2 + nb * per)));
  uint8_t *scales = buf.data(), *codes = scales + n * nb * per;
  if (nv) {
    codes = buf.data();
    scales = codes + n * (k / 2);
  }
  for (int64_t r = 0; r < n; ++r) {
    const int64_t s = d.block == 1 ? (r % 2 ? n / 2 + r / 2 : r / 2) : r;
    const uint8_t *row = src + s * w;
    uint8_t *c = codes + r * (k / 2), *x = scales + r * nb * per;
    for (int64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = row + b * size;
      for (int64_t i = 0; i < per; ++i) x[b * per + i] = blk[i];
      if (nv) {
        for (int sub = 0; sub < 4; ++sub) {
          const uint8_t *q = blk + 4 + 8 * sub;
          uint8_t *o = c + b * 32 + sub * 8;
          for (int p = 0; p < 4; ++p) {
            o[p] = static_cast<uint8_t>((q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4));
            o[4 + p] = static_cast<uint8_t>((q[2 * p] >> 4) | (q[2 * p + 1] & 0xF0));
          }
        }
      } else {
        const uint8_t *q = blk + 1;
        uint8_t *o = c + b * 16;
        for (int p = 0; p < 8; ++p) {
          o[p] = static_cast<uint8_t>((q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4));
          o[8 + p] = static_cast<uint8_t>((q[2 * p] >> 4) | (q[2 * p + 1] & 0xF0));
        }
      }
    }
  }
  return {codes, scales};
}

/* NVFP4_BLOCKS .. MXFP4_BLOCK_SCALES: the blocks to their codes and scales (unpack_blocks), then the transform of
   the GEMM tiles (NVFP4_CODES, NVFP4_SCALES with block 16, or MXFP4_SCALES). */
bool block_tiles(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const bool nv = d.kind == kNvfp4Blocks || d.kind == kNvfp4BlockScales;
  const bool codes = d.kind == kNvfp4Blocks || d.kind == kMxfp4Blocks;
  const auto [c, x] = unpack_blocks(d, src, nv);
  if (c == nullptr) return false;
  const int64_t k = d.width / (nv ? 36 : 17) * (nv ? 64 : 32);
  DiskArray t = d;
  t.kind = codes ? kNvfp4Codes : nv ? kNvfp4Scales : kMxfp4Scales;
  t.width = codes ? k / 2 : nv ? k / 16 : k / 32;
  t.block = 16;
  if (codes) return nvfp4_codes(t, c, dst);
  return nv ? nvfp4_scales(t, x, dst) : mxfp4_scales(t, x, dst);
}

bool transform(const DiskArray &d, const uint8_t *src, uint8_t *dst) {
  const int64_t n = d.rows, width = d.width;
  switch (d.kind) {
    case kZero:
      std::memset(dst, 0, d.bytes);
      return true;
    case kRaw:
      if (d.bytes != n * width) return false;
      std::memcpy(dst, src, d.bytes);
      return true;
    case kTileQ4K:
    case kTileQ5K: {
      const int c = d.kind == kTileQ4K ? 9 : 11;
      if (n % 32 || width % (16 * c) || d.bytes != n * width) return false;
      const int64_t nb = width / (16 * c);
      for (int64_t t = 0; t < n / 32; ++t)
        for (int64_t j = 0; j < nb; ++j)
          for (int ch = 0; ch < c; ++ch)
            for (int lane = 0; lane < 32; ++lane) {
              const uint8_t *s = src + row_of_lane(t, lane) * width + (j * c + ch) * 16;
              uint8_t *o = dst + (((t * nb + j) * c + ch) * 32 + lane) * 16;
              if (ch == 0)
                std::memcpy(o, s, 16);
              else
                copy_words(o, s);
            }
      return true;
    }
    case kTileQ6K: {
      if (n % 32 || width % 210 || d.bytes != n * width) return false;
      const int64_t nb = width / 210;
      uint8_t chunks[13 * 16];
      for (int64_t t = 0; t < n / 32; ++t)
        for (int64_t j = 0; j < nb; ++j) {
          uint8_t *o = dst + (t * nb + j) * 6720;
          for (int lane = 0; lane < 32; ++lane) {
            const uint8_t *b = src + row_of_lane(t, lane) * width + j * 210;
            q6_chunks(chunks, b);
            for (int ch = 0; ch < 13; ++ch) std::memcpy(o + (ch * 32 + lane) * 16, chunks + ch * 16, 16);
            std::memcpy(o + 13 * 512 + lane * 2, b + 208, 2);
          }
        }
      return true;
    }
    case kPlanar: {
      if (d.block <= 0 || width % d.block || d.nplanes < 1) return false;
      const int64_t blocks = width / d.block;
      int64_t out_width = 0;
      for (int p = 0; p < d.nplanes; ++p) out_width += blocks * (d.plane_hi[p] - d.plane_lo[p]);
      const int64_t padded = (out_width + 15) / 16 * 16;
      if (d.bytes != n * padded) return false;
      for (int64_t r = 0; r < n; ++r) {
        const uint8_t *s = src + r * width;
        uint8_t *o = dst + r * padded;
        for (int p = 0; p < d.nplanes; ++p) {
          const int64_t lo = d.plane_lo[p], len = d.plane_hi[p] - lo;
          for (int64_t b = 0; b < blocks; ++b, o += len) std::memcpy(o, s + b * d.block + lo, len);
        }
        std::memset(o, 0, padded - out_width);
      }
      return true;
    }
    case kIqTile:
      return iq_tile(d, src, dst);
    case kNvfp4Codes:
      return nvfp4_codes(d, src, dst);
    case kNvfp4Scales:
      return nvfp4_scales(d, src, dst);
    case kMxfp4Scales:
      return mxfp4_scales(d, src, dst);
    case kMxfp8Fp16:
      return mxfp8_fp16(d, src, dst);
    case kNvfp4Blocks:
    case kNvfp4BlockScales:
    case kMxfp4Blocks:
    case kMxfp4BlockScales:
      return block_tiles(d, src, dst);
    default:
      return false;
  }
}

struct DiskLayer {
  int experts = 0;
  std::vector<int32_t> host_index;
  DiskArray arr[4];
  int slots = 0;
  uint8_t *cache[4] = {nullptr, nullptr, nullptr, nullptr};
  std::vector<int32_t> cached;
  std::vector<int32_t> owner;
  std::vector<uint64_t> stamp;
  std::vector<uint8_t> ahead;
  std::vector<uint32_t> mark;
  uint32_t mark_gen = 0;
};

struct DiskFile {
  std::string path;
  int fd = -1;
  bool direct = false;
};

struct DiskTier;

struct Ahead {
  int layer = -1;
  const int32_t *ids = nullptr;
  int pairs = 0;
  const int32_t *slot_of = nullptr;
};

struct DiskJob {
  DiskTier *tier;
  int layer;
  const int32_t *ids_host;
  int pairs, e0;
  const int32_t *slot_host;
  Ahead ahead;
  bool once;
};

using DiskJobKey = std::tuple<int, const int32_t *, int, int, const int32_t *, int, const int32_t *, int,
                              const int32_t *>;

struct DiskTier {
  bool direct = true;
  bool exit_on_failure = false;
  std::vector<DiskFile> files;
  uint8_t *staging[4] = {nullptr, nullptr, nullptr, nullptr};
  int64_t staging_bytes[4] = {0, 0, 0, 0};
  std::vector<DiskLayer> layers;
  std::unique_ptr<Workers> workers;
  std::vector<uint8_t *> scratch;
  int64_t scratch_bytes = 0;
  std::mutex mutex;
  std::vector<std::unique_ptr<DiskJob>> jobs;
  std::map<DiskJobKey, DiskJob *> index;
  std::atomic<int> failed{0};
  char reason[512] = {0};
  std::atomic<int64_t> hits{0}, misses{0}, bytes_read{0}, read_ns{0}, steps{0}, ahead_reads{0}, ahead_hits{0};
};

void fail(DiskTier &t, const char *fmt, const std::string &path, int64_t offset, int err) {
  int expected = 0;
  if (t.failed.compare_exchange_strong(expected, 1))
    std::snprintf(t.reason, sizeof(t.reason), fmt, path.c_str(), static_cast<long long>(offset), std::strerror(err));
}

/* Read len bytes at off of file `file` into scratch (O_DIRECT: the aligned span around them); *out points to them. */
bool read_span(DiskTier &t, int file, int64_t off, int64_t len, uint8_t *scratch, const uint8_t **out) {
  DiskFile &f = t.files[file];
  const int64_t start = f.direct ? off & ~(kAlign - 1) : off;
  const int64_t end = f.direct ? (off + len + kAlign - 1) & ~(kAlign - 1) : off + len;
  const auto t0 = std::chrono::steady_clock::now();
  int64_t done = 0;
  while (done < end - start) {
    const ssize_t got = pread(f.fd, scratch + done, end - start - done, start + done);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) {
      if (got == 0 && start + done >= off + len) break;
      fail(t, "reading the experts from %s at byte %lld failed: %s", f.path, start + done, got < 0 ? errno : EIO);
      return false;
    }
    done += got;
  }
  if (start + done < off + len) {
    fail(t, "the expert data of %s ends before byte %lld: %s", f.path, off + len, EIO);
    return false;
  }
  if (!f.direct) posix_fadvise(f.fd, start, end - start, POSIX_FADV_DONTNEED);
  t.read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  t.bytes_read += done;
  *out = scratch + (off - start);
  return true;
}

/* Scratch bytes for one read of len bytes, a multiple of kAlign (the next read of an expert's sources starts there,
   aligned for O_DIRECT). */
int64_t aligned_span(int64_t len) { return (len + 3 * kAlign - 1) / kAlign * kAlign; }

/* Bytes of scratch that one read of an array needs: each source's rows and the alignment around them. */
int64_t scratch_need(const DiskArray &d) {
  if (d.kind == kZero) return 0;
  if (d.nsrc == 0) return d.rows * d.width + 2 * kAlign;
  int64_t need = 0;
  for (int s = 0; s < d.nsrc; ++s) need += aligned_span(d.src_rows[s] * d.src_width[s]);
  return need;
}

/* The raw rows of one expert of an array: from offset0 + expert x stride, or with sources (seventy_expert_disk_sources:
   the rows of each source at the expert's own offset in its file, e.g. the gate rows and then the up rows of
   separate checkpoint tensors) read one after the other into scratch and moved together. */
bool read_raw(DiskTier &t, const DiskArray &d, int expert, uint8_t *scratch, const uint8_t **out) {
  if (d.nsrc == 0)
    return read_span(t, d.file, d.offset0 + static_cast<int64_t>(expert) * d.stride, d.rows * d.width, scratch, out);
  uint8_t *first = nullptr;
  int64_t have = 0, pos = 0;
  for (int s = 0; s < d.nsrc; ++s) {
    const int64_t len = d.src_rows[s] * d.src_width[s];
    const uint8_t *p = nullptr;
    if (!read_span(t, d.src_file[s][expert], d.src_off[s][expert], len, scratch + pos, &p)) return false;
    if (s == 0)
      first = const_cast<uint8_t *>(p);
    else
      std::memmove(first + have, p, len);
    have += len;
    pos += aligned_span(len);
  }
  *out = first;
  return true;
}

/* Read expert e of array d and transform it into dst; with next (SHARED READ), the next array's transform of the same
   raw bytes into dst_next. */
bool convert(DiskTier &t, const DiskArray &d, int e, uint8_t *scratch, uint8_t *dst, const DiskArray *next = nullptr,
             uint8_t *dst_next = nullptr) {
  if (d.kind == kZero) {
    std::memset(dst, 0, d.bytes);
    return true;
  }
  if (two_part_kind(d.kind) && d.nsrc != 2) {
    int expected = 0;
    if (t.failed.compare_exchange_strong(expected, 1))
      std::snprintf(t.reason, sizeof(t.reason), "the expert layout of kind %d has no sources of its two parts", d.kind);
    return false;
  }
  const uint8_t *raw = nullptr;
  if (!read_raw(t, d, e, scratch, &raw)) return false;
  if (transform(d, raw, dst) && (next == nullptr || transform(*next, raw, dst_next))) return true;
  int expected = 0;
  if (t.failed.compare_exchange_strong(expected, 1))
    std::snprintf(t.reason, sizeof(t.reason), "the expert layout of kind %d does not match its sizes", d.kind);
  return false;
}

void next_mark(DiskLayer &L) {
  if (++L.mark_gen == 0) {
    std::fill(L.mark.begin(), L.mark.end(), 0u);
    L.mark_gen = 1;
  }
}

std::vector<int> lru_slots(const DiskLayer &L, bool keep_marked) {
  std::vector<int> victims;
  for (int s = 0; s < L.slots; ++s)
    if (L.owner[s] < 0 || !keep_marked || L.mark[L.owner[s]] != L.mark_gen) victims.push_back(s);
  std::sort(victims.begin(), victims.end(), [&](int x, int y) {
    const bool ex = L.owner[x] < 0, ey = L.owner[y] < 0;
    if (ex != ey) return ex;
    return L.stamp[x] != L.stamp[y] ? L.stamp[x] < L.stamp[y] : x < y;
  });
  return victims;
}

void take_slot(DiskLayer &L, int s, int e, uint64_t now) {
  if (L.owner[s] >= 0) L.cached[L.owner[s]] = -1;
  L.owner[s] = e;
  L.cached[e] = s;
  L.stamp[s] = now;
  L.ahead[s] = 0;
}

/* The experts of the step (ids of layer li) into the staging bank; with ahead, in the same parallel batch, the
   predicted experts of layer ahead->layer that are in neither its GPU slots nor its host cache into its host cache
   (least recently used slots; the predicted ones that are cached become the most recent). */
void fill(DiskTier &t, int li, const int32_t *ids, int pairs, int e0, const int32_t *slot_of, const Ahead *ahead) {
  std::lock_guard<std::mutex> g(t.mutex);
  DiskLayer &L = t.layers[li];
  ++t.steps;
  next_mark(L);
  std::vector<int> need;
  for (int p = 0; p < pairs; ++p) {
    const int e = ids[p] - e0;
    if (e < 0 || e >= L.experts || L.host_index[e] < 0 || L.mark[e] == L.mark_gen) continue;
    if (slot_of != nullptr && slot_of[e] != -1) continue;
    L.mark[e] = L.mark_gen;
    need.push_back(e);
  }
  const uint64_t now = static_cast<uint64_t>(t.steps.load());
  std::vector<int> miss;
  for (int e : need) {
    const int s = L.cached[e];
    if (s < 0) {
      miss.push_back(e);
      continue;
    }
    L.stamp[s] = now;
    if (L.ahead[s]) {
      ++t.ahead_hits;
      L.ahead[s] = 0;
    }
  }
  t.hits += static_cast<int64_t>(need.size() - miss.size());
  t.misses += static_cast<int64_t>(miss.size());
  std::vector<std::pair<int, int>> pre;
  DiskLayer *N = nullptr;
  if (ahead != nullptr && ahead->layer >= 0 && ahead->layer != li &&
      ahead->layer < static_cast<int>(t.layers.size()) && t.layers[ahead->layer].slots > 0) {
    N = &t.layers[ahead->layer];
    next_mark(*N);
    std::vector<int> want;
    for (int p = 0; p < ahead->pairs; ++p) {
      const int e = ahead->ids[p] - e0;
      if (e < 0 || e >= N->experts || N->host_index[e] < 0 || N->mark[e] == N->mark_gen) continue;
      if (ahead->slot_of != nullptr && ahead->slot_of[e] != -1) continue;
      N->mark[e] = N->mark_gen;
      if (N->cached[e] >= 0)
        N->stamp[N->cached[e]] = now;
      else
        want.push_back(e);
    }
    const std::vector<int> victims = lru_slots(*N, true);
    for (size_t i = 0; i < want.size() && i < victims.size(); ++i) {
      take_slot(*N, victims[i], want[i], now);
      N->ahead[victims[i]] = 1;
      pre.emplace_back(want[i], victims[i]);
    }
    t.ahead_reads += static_cast<int64_t>(pre.size());
  }
  const int mine = static_cast<int>(need.size()) * 4;
  t.workers->run(mine + static_cast<int>(pre.size()) * 4, [&](int worker, int task) {
    if (task >= mine) {
      const auto [e, s] = pre[(task - mine) / 4];
      const int a = task % 4;
      const DiskArray &d = N->arr[a];
      if (a > 0 && N->arr[a - 1].share_next) return;
      const DiskArray *next = d.share_next ? &N->arr[a + 1] : nullptr;
      convert(t, d, e, t.scratch[worker], N->cache[a] + static_cast<int64_t>(s) * d.bytes, next,
              next != nullptr ? N->cache[a + 1] + static_cast<int64_t>(s) * next->bytes : nullptr);
      return;
    }
    const int e = need[task / 4], a = task % 4;
    const DiskArray &d = L.arr[a];
    uint8_t *dst = t.staging[a] + static_cast<int64_t>(L.host_index[e]) * d.bytes;
    if (L.cached[e] >= 0) {
      std::memcpy(dst, L.cache[a] + static_cast<int64_t>(L.cached[e]) * d.bytes, d.bytes);
      return;
    }
    if (a > 0 && L.arr[a - 1].share_next) return;
    const DiskArray *next = d.share_next ? &L.arr[a + 1] : nullptr;
    convert(t, d, e, t.scratch[worker], dst, next,
            next != nullptr ? t.staging[a + 1] + static_cast<int64_t>(L.host_index[e]) * next->bytes : nullptr);
  });
  if (L.slots == 0) return;
  const std::vector<int> victims = lru_slots(L, true);
  const size_t take = victims.size() < miss.size() ? victims.size() : miss.size();
  for (size_t i = 0; i < take; ++i) {
    const int s = victims[i], e = miss[i];
    take_slot(L, s, e, now);
    for (int a = 0; a < 4; ++a)
      std::memcpy(L.cache[a] + static_cast<int64_t>(s) * L.arr[a].bytes,
                  t.staging[a] + static_cast<int64_t>(L.host_index[e]) * L.arr[a].bytes, L.arr[a].bytes);
  }
}

void disk_job_run(void *data) {
  DiskJob *j = static_cast<DiskJob *>(data);
  fill(*j->tier, j->layer, j->ids_host, j->pairs, j->e0, j->slot_host, j->ahead.layer >= 0 ? &j->ahead : nullptr);
  if (j->tier->failed && j->tier->exit_on_failure) {
    std::fprintf(stderr, "seventy: the expert disk tier failed: %s; stopping\n", j->tier->reason);
    std::fflush(stderr);
    _exit(71);
  }
  if (j->once) delete j;
}

}  // namespace
}  // namespace seventy

namespace seventy {
namespace {

/* Scratch buffers of at least need bytes for every read thread. */
bool grow_scratch(DiskTier &t, int64_t need) {
  if (need <= t.scratch_bytes) return true;
  for (uint8_t *s : t.scratch) std::free(s);
  t.scratch.clear();
  for (int w = 0; w < t.workers->size(); ++w) {
    void *s = nullptr;
    if (posix_memalign(&s, kAlign, need) != 0) return false;
    t.scratch.push_back(static_cast<uint8_t *>(s));
  }
  t.scratch_bytes = need;
  return true;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_expert_disk_transform(const int64_t *desc, const void *src, void *dst) {
  using namespace seventy;
  if (desc == nullptr || src == nullptr || dst == nullptr) return SEVENTY_ERR_INVALID_ARGUMENT;
  DiskArray d;
  if (!parse_desc(desc, d)) return SEVENTY_ERR_INVALID_ARGUMENT;
  return transform(d, static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst)) ? SEVENTY_OK
                                                                                     : SEVENTY_ERR_INVALID_ARGUMENT;
}

SEVENTY_API void *seventy_expert_disk_new(int threads, int direct, int exit_on_failure) {
  using namespace seventy;
  auto t = std::make_unique<DiskTier>();
  t->direct = direct != 0;
  t->exit_on_failure = exit_on_failure != 0;
  t->workers = std::make_unique<Workers>(threads < 1 ? 1 : threads);
  return t.release();
}

SEVENTY_API int seventy_expert_disk_file(void *tier, const char *path) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || path == nullptr) return -1;
  DiskFile f;
  f.path = path;
  if (t->direct) {
    f.fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    f.direct = f.fd >= 0;
  }
  if (f.fd < 0) f.fd = open(path, O_RDONLY | O_CLOEXEC);
  if (f.fd < 0) return -1;
  if (!f.direct) posix_fadvise(f.fd, 0, 0, POSIX_FADV_RANDOM);
  t->files.push_back(f);
  return static_cast<int>(t->files.size()) - 1;
}

SEVENTY_API int seventy_expert_disk_staging(void *tier, const uint64_t *staging, const int64_t *staging_bytes) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || staging == nullptr || staging_bytes == nullptr) return SEVENTY_ERR_INVALID_ARGUMENT;
  for (const DiskLayer &L : t->layers) {
    int64_t hosted = 0;
    for (int32_t h : L.host_index) hosted = h + 1 > hosted ? h + 1 : hosted;
    for (int a = 0; a < 4; ++a)
      if (hosted * L.arr[a].bytes > staging_bytes[a] || staging[a] == 0) return SEVENTY_ERR_INVALID_ARGUMENT;
  }
  std::lock_guard<std::mutex> g(t->mutex);
  for (int a = 0; a < 4; ++a) {
    t->staging[a] = reinterpret_cast<uint8_t *>(staging[a]);
    t->staging_bytes[a] = staging_bytes[a];
  }
  return SEVENTY_OK;
}

SEVENTY_API int seventy_expert_disk_layer(void *tier, int experts, const int32_t *host_index, const int64_t *desc,
                                          int slots) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || experts < 1 || host_index == nullptr || desc == nullptr || slots < 0) return -1;
  DiskLayer L;
  L.experts = experts;
  L.host_index.assign(host_index, host_index + experts);
  int hosted = 0;
  for (int e = 0; e < experts; ++e) {
    if (host_index[e] >= experts) return -1;
    hosted += host_index[e] >= 0;
  }
  for (int a = 0; a < 4; ++a) {
    DiskArray &d = L.arr[a];
    if (!parse_desc(desc + 16 * a, d)) return -1;
    if (d.kind != kZero && (d.file < 0 || d.file >= static_cast<int>(t->files.size()))) return -1;
    if (d.bytes % 16 || d.bytes < 16) return -1;
  }
  for (int a = 0; a < 4; ++a) {
    const DiskArray &d = L.arr[a];
    if (!d.share_next) continue;
    if (a % 2 || L.arr[a + 1].kind != d.kind + 1 || L.arr[a + 1].rows != d.rows || L.arr[a + 1].width != d.width ||
        L.arr[a + 1].block != d.block)
      return -1;
  }
  int64_t need = 0;
  for (int a = 0; a < 4; ++a) need = std::max(need, scratch_need(L.arr[a]));
  if (!grow_scratch(*t, need)) return -1;
  L.slots = slots < hosted ? slots : hosted;
  for (int a = 0; a < 4 && L.slots > 0; ++a) {
    void *c = nullptr;
    if (posix_memalign(&c, kAlign, static_cast<size_t>(L.slots) * L.arr[a].bytes) != 0) return -1;
    L.cache[a] = static_cast<uint8_t *>(c);
  }
  L.cached.assign(experts, -1);
  L.owner.assign(L.slots, -1);
  L.stamp.assign(L.slots, 0);
  L.ahead.assign(L.slots, 0);
  L.mark.assign(experts, 0);
  t->layers.push_back(std::move(L));
  return static_cast<int>(t->layers.size()) - 1;
}

SEVENTY_API int seventy_expert_disk_put(void *tier, int layer, int expert, const uint64_t *src) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || layer < 0 || layer >= static_cast<int>(t->layers.size())) return SEVENTY_ERR_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> g(t->mutex);
  DiskLayer &L = t->layers[layer];
  if (expert < 0 || expert >= L.experts || L.host_index[expert] < 0 || L.slots == 0 || src == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int s = L.cached[expert];
  if (s < 0) {
    for (int i = 0; i < L.slots && s < 0; ++i)
      if (L.owner[i] < 0) s = i;
    if (s < 0) {
      s = 0;
      for (int i = 1; i < L.slots; ++i)
        if (L.stamp[i] < L.stamp[s]) s = i;
      L.cached[L.owner[s]] = -1;
    }
  }
  take_slot(L, s, expert, static_cast<uint64_t>(t->steps.load()));
  for (int a = 0; a < 4; ++a) {
    uint8_t *dst = L.cache[a] + static_cast<int64_t>(s) * L.arr[a].bytes;
    if (L.arr[a].kind == kZero || src[a] == 0)
      std::memset(dst, 0, L.arr[a].bytes);
    else
      std::memcpy(dst, reinterpret_cast<const uint8_t *>(src[a]), L.arr[a].bytes);
  }
  return SEVENTY_OK;
}

SEVENTY_API int seventy_expert_disk_fill(void *tier, int layer, const int32_t *ids, int pairs, int e0,
                                         const int32_t *slot_of, int ahead_layer, const int32_t *ahead_ids,
                                         int ahead_pairs, const int32_t *ahead_slot_of) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || layer < 0 || layer >= static_cast<int>(t->layers.size()) || (pairs > 0 && ids == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (t->staging[0] == nullptr || (ahead_layer >= 0 && ahead_pairs > 0 && ahead_ids == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const Ahead ahead{ahead_layer, ahead_ids, ahead_pairs, ahead_slot_of};
  fill(*t, layer, ids, pairs, e0, slot_of, ahead_layer >= 0 ? &ahead : nullptr);
  return t->failed ? SEVENTY_ERR_INVALID_ARGUMENT : SEVENTY_OK;
}

SEVENTY_API int seventy_expert_disk_stage(void *tier, int layer, const int32_t *ids, int32_t *ids_host, int pairs,
                                          int e0, const int32_t *slot_of, int32_t *slot_host, int ahead_layer,
                                          const int32_t *ahead_ids, int32_t *ahead_host, int ahead_pairs,
                                          const int32_t *ahead_slot_of, int32_t *ahead_slot_host,
                                          cudaStream_t stream) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  const int nl = t != nullptr ? static_cast<int>(t->layers.size()) : 0;
  const bool ahead = ahead_layer >= 0 && ahead_pairs > 0;
  if (t == nullptr || layer < 0 || layer >= nl || ids == nullptr || ids_host == nullptr ||
      (slot_of != nullptr && slot_host == nullptr) || t->staging[0] == nullptr ||
      (ahead && (ahead_layer >= nl || ahead_ids == nullptr || ahead_host == nullptr ||
                 (ahead_slot_of != nullptr && ahead_slot_host == nullptr))))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (pairs == 0) return SEVENTY_OK;
  auto d2h = [&](int32_t *dst, const int32_t *src, int n) {
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  };
  cudaError_t err = d2h(ids_host, ids, pairs);
  if (err == cudaSuccess && slot_of != nullptr) err = d2h(slot_host, slot_of, t->layers[layer].experts);
  if (err == cudaSuccess && ahead) err = d2h(ahead_host, ahead_ids, ahead_pairs);
  if (err == cudaSuccess && ahead && ahead_slot_of != nullptr)
    err = d2h(ahead_slot_host, ahead_slot_of, t->layers[ahead_layer].experts);
  if (err != cudaSuccess) return static_cast<int>(err);
  const int32_t *sh = slot_of != nullptr ? slot_host : nullptr;
  const Ahead a = ahead ? Ahead{ahead_layer, ahead_host, ahead_pairs, ahead_slot_of != nullptr ? ahead_slot_host
                                                                                              : nullptr}
                        : Ahead{};
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  err = cudaStreamIsCapturing(stream, &capture);
  if (err != cudaSuccess) return static_cast<int>(err);
  if (capture == cudaStreamCaptureStatusNone) {
    auto *job = new DiskJob{t, layer, ids_host, pairs, e0, sh, a, true};
    err = cudaLaunchHostFunc(stream, disk_job_run, job);
    if (err != cudaSuccess) delete job;
    return static_cast<int>(err);
  }
  const DiskJobKey key{layer, ids_host, pairs, e0, sh, a.layer, a.ids, a.pairs, a.slot_of};
  DiskJob *job;
  {
    std::lock_guard<std::mutex> g(t->mutex);
    auto it = t->index.find(key);
    if (it == t->index.end()) {
      t->jobs.push_back(std::make_unique<DiskJob>(DiskJob{t, layer, ids_host, pairs, e0, sh, a, false}));
      job = t->jobs.back().get();
      t->index.emplace(key, job);
    } else {
      job = it->second;
    }
  }
  return static_cast<int>(cudaLaunchHostFunc(stream, disk_job_run, job));
}

SEVENTY_API int seventy_expert_disk_failed(void *tier, char *reason, int size) {
  auto *t = static_cast<seventy::DiskTier *>(tier);
  if (t == nullptr || !t->failed) return 0;
  if (reason != nullptr && size > 0) std::snprintf(reason, size, "%s", t->reason);
  return 1;
}

SEVENTY_API void seventy_expert_disk_stats(void *tier, int64_t *out) {
  auto *t = static_cast<seventy::DiskTier *>(tier);
  if (t == nullptr || out == nullptr) return;
  out[0] = t->hits;
  out[1] = t->misses;
  out[2] = t->bytes_read;
  out[3] = t->read_ns;
  out[4] = t->steps;
  out[5] = t->ahead_reads;
  out[6] = t->ahead_hits;
}

SEVENTY_API int64_t seventy_expert_disk_jobs(void *tier) {
  auto *t = static_cast<seventy::DiskTier *>(tier);
  if (t == nullptr) return 0;
  std::lock_guard<std::mutex> g(t->mutex);
  return static_cast<int64_t>(t->jobs.size());
}

SEVENTY_API int seventy_expert_disk_cached(void *tier, int layer, int32_t *out) {
  auto *t = static_cast<seventy::DiskTier *>(tier);
  if (t == nullptr || layer < 0 || layer >= static_cast<int>(t->layers.size()) || out == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const auto &L = t->layers[layer];
  for (int e = 0; e < L.experts; ++e) out[e] = L.cached[e];
  return SEVENTY_OK;
}

SEVENTY_API void seventy_expert_disk_free(void *tier) {
  auto *t = static_cast<seventy::DiskTier *>(tier);
  if (t == nullptr) return;
  t->workers.reset();
  for (auto &L : t->layers)
    for (int a = 0; a < 4; ++a) std::free(L.cache[a]);
  for (uint8_t *s : t->scratch) std::free(s);
  for (const auto &f : t->files) close(f.fd);
  delete t;
}

/* The sources of array `array` of a registered layer (before seventy_expert_disk_staging): nsrc (1 or 2) row ranges
   that make up each expert's raw rows in order, source s with rows[s] rows of the array's width, for local expert e
   in file files[s * experts + e] at offsets[s * experts + e] (experts stored as separate tensors, possibly in several
   files: gate rows, then up rows). The rows of the sources add up to the array's rows. Returns SEVENTY_OK, or
   SEVENTY_ERR_INVALID_ARGUMENT. */
SEVENTY_API int seventy_expert_disk_sources(void *tier, int layer, int array, int nsrc, const int *files,
                                            const int64_t *rows, const int64_t *widths, const int64_t *offsets) {
  using namespace seventy;
  auto *t = static_cast<DiskTier *>(tier);
  if (t == nullptr || layer < 0 || layer >= static_cast<int>(t->layers.size()) || array < 0 || array > 3 ||
      nsrc < 1 || nsrc > 2 || files == nullptr || rows == nullptr || offsets == nullptr || widths == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> g(t->mutex);
  DiskLayer &L = t->layers[layer];
  DiskArray &d = L.arr[array];
  int64_t total = 0;
  for (int s = 0; s < nsrc; ++s) {
    if (rows[s] < 1 || widths[s] < 1) return SEVENTY_ERR_INVALID_ARGUMENT;
    for (int e = 0; e < L.experts; ++e) {
      const int f = files[static_cast<int64_t>(s) * L.experts + e];
      if (f < 0 || f >= static_cast<int>(t->files.size())) return SEVENTY_ERR_INVALID_ARGUMENT;
    }
    total += rows[s];
  }
  const bool two_parts = two_part_kind(d.kind);
  if (d.kind == kZero || total != (two_parts ? 2 * d.rows : d.rows) || (two_parts && nsrc != 2))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t second = d.kind == kMxfp4Scales ? 16 * d.width : d.kind == kMxfp8Fp16 ? d.width / 32 : d.width;
  for (int s = 0; s < nsrc; ++s)
    if (widths[s] != (s == 1 ? second : d.width)) return SEVENTY_ERR_INVALID_ARGUMENT;
  d.nsrc = nsrc;
  for (int s = 0; s < nsrc; ++s) {
    d.src_rows[s] = rows[s];
    d.src_width[s] = widths[s];
    const int64_t *first = offsets + static_cast<int64_t>(s) * L.experts;
    d.src_off[s].assign(first, first + L.experts);
    const int *ff = files + static_cast<int64_t>(s) * L.experts;
    d.src_file[s].assign(ff, ff + L.experts);
  }
  return grow_scratch(*t, scratch_need(d)) ? SEVENTY_OK : SEVENTY_ERR_INVALID_ARGUMENT;
}
