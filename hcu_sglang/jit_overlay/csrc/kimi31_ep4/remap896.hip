#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

constexpr int kThreads = 64;
constexpr int kGlobalExperts = 896;
constexpr int kTopK = 16;

template <typename ExpertId, typename TokenCount, int MaxLen>
__global__ void remap_expert_ids(const ExpertId *input, const int32_t *mapping,
                                 const TokenCount *counts, int32_t *output, int max_len = 0) {
  const int offset = blockIdx.x * kThreads + threadIdx.x;
  if constexpr (MaxLen != 0) {
    const int row = offset / kTopK;
    const int length = MaxLen > 0 ? MaxLen : max_len;
    if (row % length >= counts[row / length]) {
      output[offset] = -1;
      return;
    }
  }
  const ExpertId expert = input[offset];
  output[offset] = 0 <= expert && expert < kGlobalExperts ? mapping[expert] : -1;
}

template <typename ExpertId, typename TokenCount>
hipError_t launch_masked(const ExpertId *ids, const int32_t *mapping, const TokenCount *counts,
                         int32_t *output, int rows, hipStream_t stream) {
  const int blocks = rows * kTopK / kThreads;
  switch (rows) {
    case 24:
      remap_expert_ids<ExpertId, TokenCount, 6><<<blocks, kThreads, 0, stream>>>(
          ids, mapping, counts, output);
      break;
    case 32:
      remap_expert_ids<ExpertId, TokenCount, 8><<<blocks, kThreads, 0, stream>>>(
          ids, mapping, counts, output);
      break;
    case 48:
      remap_expert_ids<ExpertId, TokenCount, 12><<<blocks, kThreads, 0, stream>>>(
          ids, mapping, counts, output);
      break;
    case 64:
      remap_expert_ids<ExpertId, TokenCount, 16><<<blocks, kThreads, 0, stream>>>(
          ids, mapping, counts, output);
      break;
    default:
      remap_expert_ids<ExpertId, TokenCount, -1><<<blocks, kThreads, 0, stream>>>(
          ids, mapping, counts, output, rows / 4);
      break;
  }
  return hipPeekAtLastError();
}

template <typename ExpertId>
hipError_t launch_remap(const void *input, const int32_t *mapping, const void *counts,
                        int count_bits, int32_t *output, int rows, hipStream_t stream) {
  const int blocks = rows * kTopK / kThreads;
  auto ids = static_cast<const ExpertId *>(input);
  if (!counts) {
    remap_expert_ids<ExpertId, int32_t, 0><<<blocks, kThreads, 0, stream>>>(
        ids, mapping, nullptr, output);
  } else if (count_bits == 32) {
    return launch_masked(ids, mapping, static_cast<const int32_t *>(counts), output, rows, stream);
  } else if (count_bits == 64) {
    return launch_masked(ids, mapping, static_cast<const int64_t *>(counts), output, rows, stream);
  } else {
    return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}

}  // namespace

extern "C" hipError_t ep4_remap_896(const void *input, int id_bits, const int32_t *mapping,
                                   const void *counts, int count_bits, int32_t *output,
                                   int rows, hipStream_t stream) {
  if (rows != 24 && rows != 48 && (!((rows >= 32 && rows <= 1024 && rows % 32 == 0) || (rows >= 24 && rows <= 768 && rows % 24 == 0))))
    return hipErrorInvalidValue;
  if (id_bits == 32)
    return launch_remap<int32_t>(input, mapping, counts, count_bits, output, rows, stream);
  if (id_bits == 64)
    return launch_remap<int64_t>(input, mapping, counts, count_bits, output, rows, stream);
  return hipErrorInvalidValue;
}
