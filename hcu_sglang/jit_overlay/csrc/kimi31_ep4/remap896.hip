#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

constexpr int kThreads = 64;
constexpr int kExperts = 896;
constexpr int kTopK = 16;

template <typename ExpertId, typename TokenCount, int MaxLen>
__global__ void remap_expert_ids(const ExpertId *input, const int32_t *mapping,
                                 const TokenCount *counts, int32_t *output) {
  const int offset = blockIdx.x * kThreads + threadIdx.x;
  if constexpr (MaxLen != 0) {
    const int row = offset / kTopK;
    if (row % MaxLen >= counts[row / MaxLen]) {
      output[offset] = -1;
      return;
    }
  }
  const ExpertId expert = input[offset];
  output[offset] = 0 <= expert && expert < kExperts ? mapping[expert] : -1;
}

template <typename ExpertId>
hipError_t launch_remap(const void *input, const int32_t *mapping, const void *counts,
                        int count_bits, int32_t *output, int rows, hipStream_t stream) {
  const int blocks = rows * kTopK / kThreads;
  auto ids = static_cast<const ExpertId *>(input);
  if (!counts) {
    remap_expert_ids<ExpertId, int32_t, 0><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, nullptr, output);
  } else if (count_bits == 32 && rows == 32) {
    remap_expert_ids<ExpertId, int32_t, 8><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, static_cast<const int32_t *>(counts), output);
  } else if (count_bits == 32 && rows == 64) {
    remap_expert_ids<ExpertId, int32_t, 16><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, static_cast<const int32_t *>(counts), output);
  } else if (count_bits == 64 && rows == 32) {
    remap_expert_ids<ExpertId, int64_t, 8><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, static_cast<const int64_t *>(counts), output);
  } else if (count_bits == 64 && rows == 64) {
    remap_expert_ids<ExpertId, int64_t, 16><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, static_cast<const int64_t *>(counts), output);
  } else {
    return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}

}  // namespace

extern "C" hipError_t ep4_remap_896(const void *input, int id_bits, const int32_t *mapping,
                                   const void *counts, int count_bits, int32_t *output,
                                   int rows, hipStream_t stream) {
  if (rows != 32 && rows != 64)
    return hipErrorInvalidValue;
  if (id_bits == 32)
    return launch_remap<int32_t>(input, mapping, counts, count_bits, output, rows, stream);
  if (id_bits == 64)
    return launch_remap<int64_t>(input, mapping, counts, count_bits, output, rows, stream);
  return hipErrorInvalidValue;
}
