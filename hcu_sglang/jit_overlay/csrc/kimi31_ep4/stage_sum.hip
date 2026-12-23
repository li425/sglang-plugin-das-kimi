#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

namespace {
using bf16 = hip_bfloat16;
template<int Vec, int Threads, int Loads>
__global__ __launch_bounds__(Threads) void sum_pair_stage(
    const bf16 *input, bf16 *out, const int *ids,
    const bf16 *shared, bf16 *registered, int rows, float scale) {
  constexpr int Width = 3584;
  constexpr int RowBlocks = Width / (Vec * Threads);
  const int idx = blockIdx.x;
  const int tid = threadIdx.x;
  if (idx >= RowBlocks * rows) {
    const int pos = (idx - RowBlocks * rows) * (Threads * Loads) + tid;
    auto *dst = reinterpret_cast<uint4 *>(registered + rows * Width);
    auto *src = reinterpret_cast<const uint4 *>(shared);
#pragma unroll
    for (int i = 0; i < Loads; ++i) dst[pos + i * Threads] = src[pos + i * Threads];
    return;
  }
  using Pack = typename std::conditional<Vec == 4, uint2, uint4>::type;
  const int row = idx / RowBlocks;
  const int col = (idx % RowBlocks) * Threads + tid;
  const int offset = row * (Width / Vec) + col;
  const Pack *base = reinterpret_cast<const Pack *>(input) + row * 16 * (Width / Vec) + col;
  float acc[Vec] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (unsigned(ids[row * 16 + i]) < 224) {
      Pack value = base[i * (Width / Vec)];
#pragma unroll
      for (int j = 0; j < Vec; ++j)
        acc[j] += float(reinterpret_cast<bf16 *>(&value)[j]);
    }
  }
  Pack result;
#pragma unroll
  for (int j = 0; j < Vec; ++j)
    reinterpret_cast<bf16 *>(&result)[j] = bf16(acc[j] * scale);
  reinterpret_cast<Pack *>(out)[offset] = result;
  reinterpret_cast<Pack *>(registered)[offset] = result;
}
}

extern "C" hipError_t stage_sum(const bf16 *input, bf16 *out, const int *ids,
                                const bf16 *shared, bf16 *registered, int rows, float scale,
                                int mode, hipStream_t stream) {
  if ((rows != 24 && rows != 48 && (!((rows >= 32 && rows <= 1024 && rows % 32 == 0) || (rows >= 24 && rows <= 768 && rows % 24 == 0)))) || !registered || !shared || !out ||
      (reinterpret_cast<uintptr_t>(registered) | reinterpret_cast<uintptr_t>(shared)) % 16)
    return hipErrorInvalidValue;
#define LAUNCH(I,V,T,L) case I: sum_pair_stage<V,T,L><<<rows*3584/(V*T)+rows*896/(T*L),T,0,stream>>>(input,out,ids,shared,registered,rows,scale);break
  switch (mode) {
    LAUNCH(0,4,128,1);
    LAUNCH(1,4,128,2);
    LAUNCH(2,4,128,4);
    LAUNCH(3,4,128,8);
    LAUNCH(4,8,64,2);
    LAUNCH(5,8,64,4);
    LAUNCH(6,8,64,8);
    LAUNCH(7,4,64,4);
    default: return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}
