// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <stdint.h>
using intx2 = int __attribute__((ext_vector_type(2)));
using v4i = int __attribute__((ext_vector_type(4)));
using fp32x4 = float __attribute__((ext_vector_type(4)));
typedef uint8_t fp8_t;
typedef fp8_t fp8x2 __attribute__((ext_vector_type(2)));
typedef fp8_t fp8x4 __attribute__((ext_vector_type(4)));
typedef fp8_t fp8x8 __attribute__((ext_vector_type(8)));
typedef fp8_t fp8x16 __attribute__((ext_vector_type(16)));

union f8x16_t {
    fp8x16 data;
    struct {
        fp8x8 front;
        fp8x8 rear;
    };
};
template<bool is_e4m3 = true>
inline __device__ __forceinline__ void builtin_fp8_mmac(const fp8x8& reg_a, const fp8x8& reg_b, fp32x4& reg_c) {
    #if defined(__gfx938__)
    if constexpr (is_e4m3) {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    } else {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    }
    #else
    (void)reg_a;
    (void)reg_b;
    (void)reg_c;
    #endif
}
#if defined(__gfx938__)
__device__ __forceinline__ void v1_wait_vm() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void v1_wait_lds() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void v1_mmac_boundary() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 0" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ float v1_relu(float x) {
    float v;
    asm("v_max3_f32 %0, %1, %1, 0" : "=v"(v) : "v"(x));
    return v;
}

using v1_fp32x2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void v1_load_k(const uint8_t* page, int row, int lane, uint8_t* dst) {
    uintptr_t address = reinterpret_cast<uintptr_t>(page);
    v4i desc = {int(__builtin_amdgcn_readfirstlane(uint32_t(address))),
                int(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32))),
                -2,
                0x20000};
    int col = (lane % 8) ^ (lane / 8);
#pragma unroll
    for (int it = 0; it < 2; it++) {
        auto* p = dst + it * 1024;
        __builtin_amdgcn_raw_buffer_load_lds(
            desc, *(__attribute__((address_space(3))) int**)(&p), 16,
            (lane / 8) * 128 + col * 16, (row + it * 8) * 128, 0, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ float v1_xor_head_sum(float x, int lane, int mask) {
    return __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ mask) * 4, __float_as_uint(x)));
}
#endif

template <int kGroupedRows>
__attribute__((amdgpu_flat_work_group_size(64, 64)))
__global__ void paged_mqa_logits_v1_fp8_kernel(
    const uint8_t* q,
    const uint8_t* kv_block,
    uint64_t kv_stride,
    const float* weights,
    uint64_t logits_stride,
    uint64_t table_stride,
    const int* lens,
    float* logits,
    const int* table,
    int16_t* masks,
    int persistent) {
#if defined(__gfx938__)
    static_assert(kGroupedRows == 1 || (kGroupedRows >= 3 && kGroupedRows <= 6));
    constexpr int Rows = 2, Groups = (kGroupedRows + Rows - 1) / Rows;
    int lane = threadIdx.x, req = blockIdx.x / (persistent * Groups), local = blockIdx.x % (persistent * Groups);
    int group = local % Groups;
    int first = req * kGroupedRows + group * Rows, seed = local / Groups;
    int lengths[Rows], max_len = 0;
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        lengths[r] = group * Rows + r < kGroupedRows
            ? max(0, min(int(logits_stride), lens[first + r])) : 0;
        max_len = max(max_len, lengths[r]);
    }
    max_len = __builtin_amdgcn_readfirstlane(max_len);
    // Each query has an independent causal length. Invalid columns must
    // stay -inf when padding changes between graph replays.
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        for (int i=lengths[r]+seed*64+lane; i<int(logits_stride); i+=persistent*64)
            logits[uint64_t(first+r)*logits_stride+i]=-__builtin_inff();
    }
    if (seed * 64 >= max_len) return;
    __shared__ __align__(1024) uint8_t sk[2048];
    f8x16_t rq[Rows][2][2] = {};
    float rw[Rows][8] = {};
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        if (group * Rows + r >= kGroupedRows) continue;
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int d = 0; d < 2; d++)
                rq[r][h][d] = *reinterpret_cast<const f8x16_t*>(q + uint64_t(first + r) * 4096 +
                                                                ((lane % 16) / 4 + ((lane % 16) % 4) * 4 + h * 16) * 128 + (lane / 16) * 16 + d * 64);
#pragma unroll
            for (int c = 0; c < 4; c++) rw[r][h * 4 + c] = weights[(first + r) * 32 + h * 16 + (lane / 16) * 4 + c];
        }
    }
    // The call site only enables dense linear chain verification. The
    // longer row also covers the shorter prefix when crossing a page.
    const uint64_t table_base = uint64_t(first+(lengths[1]>lengths[0]))*table_stride;
    int physical = __builtin_amdgcn_readfirstlane(table[table_base + seed]);
    const uint8_t* page = kv_block + uint64_t(physical) * kv_stride;
    float scale = reinterpret_cast<const float*>(page + 8192)[lane];
    v1_wait_vm();
    v1_load_k(page, 0, lane, sk);
    const uint64_t mask_stride = (logits_stride + 15) / 16;
    for (int pg = seed; pg * 64 < max_len; pg += persistent) {
        int next_pg = pg + persistent;
        bool has_next = next_pg * 64 < max_len;
        int next_physical = 0;
        if (has_next) next_physical = table[table_base + next_pg];
        const uint8_t* next_page = nullptr;
        float next_scale = 0.f;
        float page_sums[Rows][4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v1_wait_vm();
            f8x16_t rk[2];
#pragma unroll
            for (int d = 0; d < 2; d++)
                rk[d] = *reinterpret_cast<const f8x16_t*>(sk + (lane % 16) * 128 +
                                                          (((lane / 16 + d * 4) ^ ((lane % 16) & 7)) * 16));
            v1_wait_lds();
            if (i < 3) v1_load_k(page, (i + 1) * 16, lane, sk);
            if (i == 1 && has_next) {
                next_physical = __builtin_amdgcn_readfirstlane(next_physical);
                next_page = kv_block + uint64_t(next_physical) * kv_stride;
                next_scale = reinterpret_cast<const float*>(next_page + 8192)[lane];
            }
            if (i == 3 && has_next) v1_load_k(next_page, 0, lane, sk);
            fp32x4 acc[Rows][2] = {};
#pragma unroll
            for (int d = 0; d < 2; d++) {
#pragma unroll
                for (int r = 0; r < Rows; r++) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        builtin_fp8_mmac(rk[d].front, rq[r][h][d].front, acc[r][h]);
                        builtin_fp8_mmac(rk[d].rear, rq[r][h][d].rear, acc[r][h]);
                    }
                }
            }
            v1_mmac_boundary();
            v1_fp32x2 partial[4];
#pragma unroll
            for(int c=0;c<4;c++) {
                v1_fp32x2 val0={v1_relu(acc[0][0][c]),v1_relu(acc[1][0][c])};
                v1_fp32x2 val1={v1_relu(acc[0][1][c]),v1_relu(acc[1][1][c])};
                v1_fp32x2 w0={rw[0][c],rw[1][c]};
                v1_fp32x2 w1={rw[0][4+c],rw[1][4+c]};
                partial[c]=__builtin_elementwise_fma(val1,w1,val0*w0);
            }
            v1_fp32x2 pair_sum=(partial[0]+partial[1])+(partial[2]+partial[3]);
            pair_sum += v1_fp32x2{v1_xor_head_sum(pair_sum[0], lane, 16), v1_xor_head_sum(pair_sum[1], lane, 16)};
            pair_sum += v1_fp32x2{v1_xor_head_sum(pair_sum[0], lane, 32), v1_xor_head_sum(pair_sum[1], lane, 32)};
            page_sums[0][i] = pair_sum[0];
            page_sums[1][i] = pair_sum[1];
        }
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            float sum = (lane < 16 ? page_sums[r][0] : lane < 32 ? page_sums[r][1]
                         : lane < 48 ? page_sums[r][2] : page_sums[r][3]) * scale;
            int token = pg * 64 + lane;
            if(token < lengths[r]) logits[uint64_t(first+r)*logits_stride+token]=sum;
        }
        if (has_next) {
            page = next_page;
            scale = next_scale;
        }
    }
#endif
}


extern "C" int score(const uint8_t* q,const uint8_t* cache,const float* w,const int* lengths,const int* table,float* logits,int bs,int width,int stride,int persistent,hipStream_t st) {
    paged_mqa_logits_v1_fp8_kernel<6><<<persistent * bs * 3,64,0,st>>>(q,cache,8448,w,width,stride,lengths,logits,table,nullptr,persistent);
    return int(hipGetLastError());
}
