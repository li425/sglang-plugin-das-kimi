#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

namespace {

constexpr int kExperts = 225;
constexpr int kSink = kExperts - 1;
constexpr int kThreads = 256;

template <int Block, int kRoutes = 512>
__global__ __launch_bounds__(kThreads) void align_ep4_routes(
    const int *top_ids, int *sorted, int *experts, int *padded) {
  static_assert(kRoutes % 64 == 0);
  constexpr int kWaves = kRoutes / 64;
  constexpr int kPasses = (kRoutes + kThreads - 1) / kThreads;
  constexpr int kCapacity = (kRoutes + kExperts * (Block - 1) + 3) / 4 * 4;
  constexpr int kExpertCapacity = (kCapacity + Block - 1) / Block;
  using BlockScan = hipcub::BlockScan<int, kThreads>;
  __shared__ typename BlockScan::TempStorage scan;
  __shared__ int offsets[kExperts + 1];
  __shared__ int sink_prefix[kWaves];

  const int thread = threadIdx.x;
  const int lane = thread % 64;
  const int wave = thread / 64;
  for (int i = thread; i < kCapacity; i += kThreads)
    sorted[i] = kRoutes;
  if (thread < kExperts)
    offsets[thread] = 0;
  __syncthreads();

  int ids[kPasses];
  unsigned long long sinks[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int route = pass * kThreads + thread;
    const bool active = route < kRoutes;
    const int id = active ? top_ids[route] : kSink;
    const bool local = static_cast<unsigned>(id) < kSink;
    ids[pass] = id;
    sinks[pass] = __ballot(active && !local);
    if (lane == 0 && active)
      sink_prefix[pass * (kThreads / 64) + wave] = __popcll(sinks[pass]);
    if (local)
      atomicAdd(offsets + id, 1);
  }
  __syncthreads();

  int count = thread < kSink ? offsets[thread] : 0;
  if (thread == kSink) {
    for (int i = 0; i < kWaves; ++i) {
      const int contribution = sink_prefix[i];
      sink_prefix[i] = count;
      count += contribution;
    }
  }
  const int block_count = (count + Block - 1) / Block;
  int block_prefix;
  BlockScan(scan).ExclusiveSum(block_count, block_prefix);
  if (thread < kExperts)
    offsets[thread] = block_prefix * Block;
  if (thread == kSink) {
    const int total = block_prefix + block_count;
    offsets[kExperts] = total * Block;
    *padded = total * Block;
  }
  __syncthreads();

  for (int i = block_prefix; i < block_prefix + block_count; ++i)
    experts[i] = thread == kSink ? -1 : thread;
  for (int i = offsets[kExperts] / Block + thread; i < kExpertCapacity; i += kThreads)
    experts[i] = 0;
  const int sink_base = offsets[kSink];
  const unsigned long long previous_lanes = (1ull << lane) - 1ull;
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int route = pass * kThreads + thread;
    if (route < kRoutes) {
      const int id = ids[pass];
      if (static_cast<unsigned>(id) < kSink)
        sorted[atomicAdd(offsets + id, 1)] = route;
      else {
        const int prefix = sink_prefix[pass * (kThreads / 64) + wave];
        sorted[sink_base + prefix + __popcll(sinks[pass] & previous_lanes)] = route;
      }
    }
  }
}

}  // namespace

extern "C" hipError_t align_ep4_225(const int *ids, int *sorted, int *experts,
                                    int *padded, int block, hipStream_t stream) {
  switch (block) {
    case 16:
      align_ep4_routes<16><<<1, kThreads, 0, stream>>>(ids, sorted, experts, padded);
      break;
    case 48:
      align_ep4_routes<48><<<1, kThreads, 0, stream>>>(ids, sorted, experts, padded);
      break;
    case 64:
      align_ep4_routes<64><<<1, kThreads, 0, stream>>>(ids, sorted, experts, padded);
      break;
    default:
      return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}

extern "C" hipError_t align_ep4_225_t6(const int *ids, int *sorted, int *experts,
                                       int *padded, int rows, hipStream_t stream) {
  switch (rows) {
    case 24:
      align_ep4_routes<16, 384><<<1, kThreads, 0, stream>>>(ids, sorted, experts, padded);
      break;
    case 48:
      align_ep4_routes<16, 768><<<1, kThreads, 0, stream>>>(ids, sorted, experts, padded);
      break;
    default:
      return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}
