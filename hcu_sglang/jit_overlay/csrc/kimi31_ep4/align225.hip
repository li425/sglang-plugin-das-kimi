#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

namespace {

constexpr int kExperts = 225;
constexpr int kSink = kExperts - 1;
constexpr int kThreads = 256;
constexpr int kRoutes = 512;
constexpr int kWaves = kRoutes / 64;

template <int Block>
__global__ __launch_bounds__(kThreads) void align_ep4_routes(
    const int *top_ids, int *sorted, int *experts, int *padded) {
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

  const int id0 = top_ids[thread];
  const int id1 = top_ids[thread + kThreads];
  const bool local0 = static_cast<unsigned>(id0) < kSink;
  const bool local1 = static_cast<unsigned>(id1) < kSink;
  const unsigned long long sink0 = __ballot(!local0);
  const unsigned long long sink1 = __ballot(!local1);
  if (lane == 0) {
    sink_prefix[wave] = __popcll(sink0);
    sink_prefix[wave + kWaves / 2] = __popcll(sink1);
  }
  if (local0)
    atomicAdd(offsets + id0, 1);
  if (local1)
    atomicAdd(offsets + id1, 1);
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
  if (local0)
    sorted[atomicAdd(offsets + id0, 1)] = thread;
  else
    sorted[sink_base + sink_prefix[wave] + __popcll(sink0 & previous_lanes)] = thread;
  if (local1)
    sorted[atomicAdd(offsets + id1, 1)] = thread + kThreads;
  else
    sorted[sink_base + sink_prefix[wave + kWaves / 2] + __popcll(sink1 & previous_lanes)] =
        thread + kThreads;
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
