#include "m24_v3.hip"
#include "remap896.hip"
#include "stage_sum.hip"

namespace {
template<int Block>
__global__ __launch_bounds__(256) void prepare_decode_kernel(
    const b16 *x, const int *ids, signed char *aq, float *scale, int *sorted,
    int *experts, int *padded, int rows) {
  const int t = threadIdx.x;
  if (blockIdx.x != 0) {
    const int row = blockIdx.x - 1;
    quantize<256>(x + row * 3584, aq + row * 3584, scale + row, t);
    return;
  }

  __shared__ int counts[224];
  __shared__ int offsets[224];
  __shared__ int total;
  const int routes = rows * 16;
  const int cap = ((routes + 224 * (Block - 1) + Block - 1) / Block) * Block;
  if (t < 224) counts[t] = 0;
  if (t == 0) total = 0;
  for (int i = t; i < cap / 4; i += 256)
    reinterpret_cast<int4 *>(sorted)[i] = make_int4(routes, routes, routes, routes);
  __syncthreads();
  for (int i = t; i < routes; i += 256) {
    const unsigned id = ids[i];
    if (id < 224) atomicAdd(counts + id, 1);
  }
  __syncthreads();
  if (t < 224) {
    const int blocks = (counts[t] + Block - 1) / Block;
    if (blocks != 0) {
      const int start = atomicAdd(&total, blocks);
      offsets[t] = start * Block;
      for (int i = 0; i < blocks; ++i) experts[start + i] = t;
    }
  }
  __syncthreads();
  if (!t) *padded = total * Block;
  for (int i = t; i < routes; i += 256) {
    const unsigned id = ids[i];
    if (id < 224) sorted[atomicAdd(offsets + id, 1)] = i;
  }
}
}

extern "C" hipError_t prepare_decode(
    const b16 *x, const int *ids, signed char *aq, float *scale, int *sorted,
    int *experts, int *padded, int rows, int block, hipStream_t stream) {
  if (!((rows >= 32 && rows <= 1024 && rows % 32 == 0) || (rows >= 24 && rows <= 768 && rows % 24 == 0)))
    return hipErrorInvalidValue;
  switch (block) {
    case 16:
      prepare_decode_kernel<16><<<rows + 1, 256, 0, stream>>>(
          x, ids, aq, scale, sorted, experts, padded, rows);
      break;
    case 32:
      prepare_decode_kernel<32><<<rows + 1, 256, 0, stream>>>(
          x, ids, aq, scale, sorted, experts, padded, rows);
      break;
    case 48:
      prepare_decode_kernel<48><<<rows + 1, 256, 0, stream>>>(
          x, ids, aq, scale, sorted, experts, padded, rows);
      break;
    default:
      return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}
