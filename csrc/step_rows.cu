#include "common.cuh"

/*
 * The device inputs of a decode, verify or draft step with `rows` consecutive rows per sequence, in one launch (CUDA
 * graphs of speculative steps): for sequence s and row r (i = s * rows + r), pos = starts[s] + r,
 *   kv[i] = tables[s][pos / bs] * bs + pos % bs (the scratch block when pos / bs is past the table's width),
 *   positions[k][i] = pos + delta[s] for k < 3, logit_rows[i] = i,
 *   context_lens[s] = starts[s], slots_out[s] = slots[s] (int32), query_start[s] = s * rows (s <= b).
 * These are the PyTorch steps of seventy.engine.spec_graphs.SpecGraphs._body and seventy.model.mtp.MtpDrafter.
 * one_row_step (division and remainder rounded down, as Python's).
 */

namespace seventy {
namespace {

__global__ void step_rows_kernel(const int64_t *starts, const int64_t *delta, const int32_t *tables, int width,
                                 int bs, int64_t scratch, const int64_t *slots, int b, int rows, int32_t *kv,
                                 int64_t *positions, int32_t *context_lens, int32_t *slots_out, int64_t *logit_rows,
                                 int32_t *query_start) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = b * rows;
  if (i < n) {
    const int s = i / rows;
    const int64_t pos = starts[s] + i % rows;
    const int64_t col = pos >= 0 ? pos / bs : -((-pos + bs - 1) / bs);
    const int64_t rem = pos - col * bs;
    const int64_t blk = col < width ? static_cast<int64_t>(tables[static_cast<int64_t>(s) * width + col]) : scratch;
    kv[i] = static_cast<int32_t>(blk * bs + rem);
    const int64_t p = pos + delta[s];
    positions[i] = p;
    positions[n + i] = p;
    positions[2 * n + i] = p;
    logit_rows[i] = i;
  }
  if (i < b) {
    context_lens[i] = static_cast<int32_t>(starts[i]);
    slots_out[i] = static_cast<int32_t>(slots[i]);
  }
  if (i <= b) query_start[i] = i * rows;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_step_rows(const int64_t *starts, const int64_t *delta, const int32_t *tables, int width,
                                  int block_size, int64_t scratch_block, const int64_t *slots, int b, int rows,
                                  int32_t *kv, int64_t *positions, int32_t *context_lens, int32_t *slots_out,
                                  int64_t *logit_rows, int32_t *query_start, cudaStream_t stream) {
  using namespace seventy;
  if (starts == nullptr || delta == nullptr || tables == nullptr || slots == nullptr || kv == nullptr ||
      positions == nullptr || context_lens == nullptr || slots_out == nullptr || logit_rows == nullptr ||
      query_start == nullptr || width <= 0 || block_size <= 0 || b <= 0 || rows <= 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int threads = b * rows + 1;
  step_rows_kernel<<<(threads + 127) / 128, 128, 0, stream>>>(starts, delta, tables, width, block_size, scratch_block,
                                                               slots, b, rows, kv, positions, context_lens, slots_out,
                                                               logit_rows, query_start);
  return launch_status();
}
