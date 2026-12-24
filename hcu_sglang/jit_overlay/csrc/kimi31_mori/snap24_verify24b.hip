// SPDX-License-Identifier: Apache-2.0
// Adapted from SGLang's kda_verify_gfx950.cuh, PR #50998.
#include <hip/hip_runtime.h>
#include <stdint.h>
#define SGL_DEVICE __device__ __forceinline__
namespace device {
template <class T, class U> SGL_DEVICE T load_as(const U* p) {
  return *reinterpret_cast<const T*>(p);
}
template <class T, class U> SGL_DEVICE void store_as(U* p, T value) {
  *reinterpret_cast<T*>(p) = value;
  return;
}
}
// KDA chain spec-verify for gfx950 with the ReplaySSM ring: causal conv1d (width 4) on the packed
// q|k|v input, the gated delta-rule recurrence over the T verify tokens and the ring / conv-window
// writes, in one wave per (V tile, request, head). Same contract as the Triton
// fused_kda_conv_gating_verify for a bias-free conv (Kimi-K3's): with kSnap, no ring and a per-step
// state snapshot instead.
//
// Phase 1 computes everything that does not depend on the recurrent state for all T tokens at
// once (conv outputs rounded to bf16, q/k l2 norms, gate decays, beta) into LDS and writes the
// ring and conv-window rows. Phase 2 runs the T serial steps on a [K, BV] state tile: lane
// (c, j) holds K rows [j * KR, (j + 1) * KR) of column c, and the two per-step K reductions stay
// inside a DPP row (LPC = 64 / BV lanes per column).





#include <cstdint>

namespace sglang {

namespace h24_detail {

constexpr int kKdaK = 128;
constexpr int kKdaV = 128;
constexpr int kWave = 64;
constexpr int kWaves = 4;
constexpr int kBlock = kWave * kWaves;

struct KdaVerifyParams {
  const uint16_t* __restrict__ x;              // [seq_len, dim] bf16, pre-conv q | k | v
  const float* __restrict__ conv_w;            // [dim, 4]
  const uint16_t* __restrict__ conv_state;     // [lines, dim, 3] bf16, dim contiguous
  const int32_t* __restrict__ cache_indices;   // [B] conv / ssm / ring slot, < 0 = padded row
  uint16_t* __restrict__ window;               // [lines, steps, dim, 3] bf16, dim contiguous
  const int32_t* __restrict__ ring_indices;
  const int32_t* __restrict__ window_indices;  // [B]
  const uint16_t* __restrict__ a;              // [seq_len, HV * K] bf16
  const uint16_t* __restrict__ b;              // [seq_len, HV] bf16
  const float* __restrict__ A_log;             // [HV]
  const float* __restrict__ dt_bias;           // [HV * K]
  const uint16_t* __restrict__ state;             // [slots, HV, V, K]
  uint16_t* __restrict__ rawv;                 // [slots, HV, L, V] bf16
  uint16_t* __restrict__ rawk;                 // [slots, H, L, K] bf16
  float* __restrict__ ring_g;                  // [slots, HV, L, K]
  float* __restrict__ ring_beta;               // [slots, HV, L]
  uint16_t* __restrict__ snap;                    // [rows, steps, HV, V, K]; row = window_indices[i_n]
  uint16_t* __restrict__ o;                    // [seq_len, HV, V] bf16
  int64_t stride_x_tok;
  int64_t stride_cs_line;
  int64_t stride_cs_win;
  int64_t stride_iw_line;
  int64_t stride_iw_step;
  int64_t stride_iw_win;
  int64_t stride_a_tok;
  int64_t stride_b_tok;
  int64_t stride_state_slot;
  int64_t stride_rawv_slot;
  int64_t stride_rawk_slot;
  int64_t stride_g_slot;
  int64_t stride_beta_slot;
  int64_t stride_snap_row;
  int64_t stride_snap_step;
  float scale;
  float lower_bound;
  float softplus_beta;
  float softplus_threshold;
  int32_t num_heads;
  int32_t ring_len;
};

SGL_DEVICE float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// Round to nearest even, as torch / Triton fp32 -> bf16 (inputs are finite).
SGL_DEVICE uint16_t f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

template <int kCtrl>
SGL_DEVICE float dpp_add(float x) {
  const int moved = __builtin_amdgcn_update_dpp(0, __float_as_int(x), kCtrl, 0xf, 0xf, false);
  return x + __int_as_float(moved);
}

// Butterfly sum over aligned groups of kLanes (4, 8 or 16) lanes inside a DPP row; every lane of
// the group ends with the group total.
template <int kLanes>
SGL_DEVICE float group_sum(float x) {
  x = dpp_add<0xb1>(x);                               // quad_perm [1, 0, 3, 2]
  x = dpp_add<0x4e>(x);                               // quad_perm [2, 3, 0, 1]
  if constexpr (kLanes >= 8) x = dpp_add<0x141>(x);   // row_half_mirror
  if constexpr (kLanes >= 16) x = dpp_add<0x140>(x);  // row_mirror
  return x;
}

SGL_DEVICE float sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// c0 * w0 + c1 * w1 + c2 * w2 + x * w3 with separately rounded products, summed from 0 as the
// unfused bias-free conv does, then SiLU and the bf16 round trip of its output.
SGL_DEVICE float conv_silu(float c0, float c1, float c2, float xt, const float (&w)[4]) {
  float acc = 0.0f;
  acc = __fadd_rn(acc, __fmul_rn(c0, w[0]));
  acc = __fadd_rn(acc, __fmul_rn(c1, w[1]));
  acc = __fadd_rn(acc, __fmul_rn(c2, w[2]));
  acc = __fadd_rn(acc, __fmul_rn(xt, w[3]));
  return acc / (1.0f + __expf(-acc));
}

template <bool kLowerBound>
SGL_DEVICE float kda_gate(float a, float dt_bias, float exp_a_log, const KdaVerifyParams& p) {
  const float x = a + dt_bias;
  if constexpr (kLowerBound) {
    return p.lower_bound * sigmoid(exp_a_log * x);
  } else {
    const float bx = p.softplus_beta * x;
    const float sp = bx <= p.softplus_threshold ? (1.0f / p.softplus_beta) * __logf(1.0f + __expf(bx)) : x;
    return -exp_a_log * sp;
  }
}

SGL_DEVICE float bf16_lane(const uint4& v, int i) {
  const uint32_t w = (&v.x)[i >> 1];
  return __uint_as_float((i & 1) ? (w & 0xffff0000u) : (w << 16));
}

SGL_DEVICE uint4 pack_bf16x8(const float (&f)[8]) {
  uint4 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    (&r.x)[i] = static_cast<uint32_t>(f32_to_bf16(f[2 * i])) | (static_cast<uint32_t>(f32_to_bf16(f[2 * i + 1])) << 16);
  }
  return r;
}

// Raw bf16 input of channel `ch` at position `pos` of the conv sequence [cs0, cs1, cs2, x0, x1, ...]:
// the conv state for pos < 3, else token pos - 3.
SGL_DEVICE const uint16_t* seq_ptr(const KdaVerifyParams& p, const uint16_t* cs, int64_t bos, int pos, int64_t ch) {
  return pos < 3 ? cs + ch + pos * p.stride_cs_win : p.x + (bos + pos - 3) * p.stride_x_tok + ch;
}

// Conv + SiLU + bf16 round trip over 8 channels for one token: hist = sequence positions t .. t + 3.
SGL_DEVICE void conv_octet(const uint4 (&hist)[4], const float4 (&w)[8], float (&y)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float wi[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
    y[i] = bf16_to_f32(f32_to_bf16(
        conv_silu(bf16_lane(hist[0], i), bf16_lane(hist[1], i), bf16_lane(hist[2], i), bf16_lane(hist[3], i), wi)));
  }
  return;
}

// Block = 4 waves sharing one head's state-independent work (phase 1) for 4 * BV value columns;
// each wave then runs the serial recurrence on its own [K, BV] state tile (phase 2).
template <int kBV, int kT, bool kLowerBound, bool kSnap, bool Fixed = false>
__global__ __launch_bounds__(kBlock) void h24_chain_t6_kernel(KdaVerifyParams p) {
  if constexpr (Fixed) {
    p.num_heads = 24;
    p.stride_x_tok = 12288;
    p.stride_a_tok = 3072;
    p.stride_b_tok = 152;
    p.stride_iw_step = 27648;
    p.stride_iw_win = 9216;
    p.stride_snap_step = 393216;
    p.stride_cs_win = 9216;
  }
  constexpr int K = kKdaK;
  constexpr int V = kKdaV;
  constexpr int LPC = kWave / kBV;
  constexpr int KR = K / LPC;
  constexpr int kCols = kWaves * kBV;  // value columns per block
  constexpr int kVIters = (kCols * kT + kBlock - 1) / kBlock;
  // The gate and the q / k conv map the block onto 8 token groups; groups past kT idle.
  constexpr int kTokenGroups = 8;
  constexpr int kGateLanes = kBlock / kTokenGroups;  // lanes per token for the gate, kGateRows rows each
  constexpr int kGateRows = K / kGateLanes;
  static_assert(LPC == 4 || LPC == 8 || LPC == 16, "BV must be 4, 8 or 16");
  static_assert(kT >= 1 && kT <= kTokenGroups, "T must be 1..8");
  static_assert(kGateRows * kGateLanes == K && kGateRows % 2 == 0, "unsupported gate mapping");

  __shared__ float s_q[kT][K];
  __shared__ float s_k[kT][K];
  __shared__ float s_decay[kT][K];
  __shared__ float s_v[kT][kCols];
  __shared__ float s_beta[kT];

  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int i_v = blockIdx.x;
  const int H = p.num_heads;
  const int i_n = blockIdx.y / H;
  const int hv = blockIdx.y % H;
  const int slot = p.cache_indices[i_n];
  if (slot < 0) {
    // Match the zero output of the reference on a captured padding row.
    for (int i = tid; i < kT * kCols; i += kBlock) {
      const int token = i / kCols;
      const int v = i_v * kCols + i % kCols;
      p.o[((i_n * kT + token) * H + hv) * V + v] = 0;
    }
    return;
  }
  const int ring_slot = Fixed ? -1 : (p.ring_indices ? p.ring_indices[i_n] : slot);
  const int64_t bos = static_cast<int64_t>(i_n) * kT;
  const bool owner = i_v == 0;
  const int widx = p.window_indices[i_n];
  const uint16_t* cs = p.conv_state + static_cast<int64_t>(slot) * p.stride_cs_line;

  // ---- global loads, all issued before the first global store (on CDNA vmcnt also counts
  // stores, so a load behind a store waits for its acknowledgement) ----
  const int c = lane / LPC;
  const int j = lane % LPC;
  const int col = i_v * kCols + wave * kBV + c;
  const int r0 = j * KR;
  float h[KR];
  const uint16_t* hp =
      p.state + static_cast<int64_t>(slot) * p.stride_state_slot + (static_cast<int64_t>(hv) * V + col) * K + r0;
#pragma unroll
  for (int i = 0; i < KR; i += 8) {
    const uint4 values = device::load_as<uint4>(hp + i);
#pragma unroll
    for (int lane_index = 0; lane_index < 8; ++lane_index) {
      h[i + lane_index] = bf16_lane(values, lane_index);
    }
  }

  // q / k conv: DPP row r (16 lanes x 8 channels = one head) takes token r % 8 of q (r < 8) or k.
  const int row = tid >> 4;
  const int conv_t = min(row & 7, kT - 1);
  const bool conv_valid = (row & 7) < kT;
  const bool is_k = row >= 8;
  const int c8 = (tid & 15) * 8;
  const int64_t cch = (is_k ? static_cast<int64_t>(H) * K : 0) + static_cast<int64_t>(hv) * K + c8;
  uint4 hist[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    hist[i] = device::load_as<uint4>(seq_ptr(p, cs, bos, conv_t + i, cch));
  float4 w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    w[i] = device::load_as<float4>(p.conv_w + (cch + i) * 4);

  // gate: token tid / kGateLanes, K rows [g0, g0 + kGateRows)
  const int gate_t = min(tid / kGateLanes, kT - 1);
  const bool gate_valid = tid / kGateLanes < kT;
  const int g0 = (tid % kGateLanes) * kGateRows;
  uint32_t a_raw[kGateRows / 2];
  float dt[kGateRows];
#pragma unroll
  for (int i = 0; i < kGateRows; i += 2) {
    a_raw[i / 2] = device::load_as<uint32_t>(p.a + (bos + gate_t) * p.stride_a_tok + hv * K + g0 + i);
    const float2 d = device::load_as<float2>(p.dt_bias + hv * K + g0 + i);
    dt[i] = d.x;
    dt[i + 1] = d.y;
  }
  const float a_log = p.A_log[hv];
  const float b_raw = bf16_to_f32(p.b[(bos + min(tid, kT - 1)) * p.stride_b_tok + hv]);

  // v conv: one (column, token) per lane and iteration
  uint16_t v_hist[kVIters][4];
  float4 wv[kVIters];
#pragma unroll
  for (int it = 0; it < kVIters; ++it) {
    const int idx = min(tid + it * kBlock, kCols * kT - 1);
    const int64_t vc = 2LL * H * K + static_cast<int64_t>(hv) * V + i_v * kCols + idx % kCols;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v_hist[it][i] = *seq_ptr(p, cs, bos, idx / kCols + i, vc);
    wv[it] = device::load_as<float4>(p.conv_w + vc * 4);
  }
  asm volatile("" ::: "memory");  // keep every load above ahead of the compute and stores below

  // ---- phase 1: state-independent work for all T tokens ----
  float y[8];
  conv_octet(hist, w, y);
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    ss += y[i] * y[i];
  const float rn = (1.0f / sqrtf(group_sum<16>(ss) + 1e-6f)) * (is_k ? 1.0f : p.scale);
  if (conv_valid) {
    float* dst = is_k ? &s_k[conv_t][c8] : &s_q[conv_t][c8];
    device::store_as<float4>(dst, make_float4(y[0] * rn, y[1] * rn, y[2] * rn, y[3] * rn));
    device::store_as<float4>(dst + 4, make_float4(y[4] * rn, y[5] * rn, y[6] * rn, y[7] * rn));
  }
  const float exp_a_log = __expf(a_log);
  float g[kGateRows];
#pragma unroll
  for (int i = 0; i < kGateRows; ++i) {
    const uint32_t pair = a_raw[i / 2];
    const float a_i = __uint_as_float((i & 1) ? (pair & 0xffff0000u) : (pair << 16));
    g[i] = kda_gate<kLowerBound>(a_i, dt[i], exp_a_log, p);
    if (gate_valid) s_decay[gate_t][g0 + i] = __expf(g[i]);
  }
  const float beta = sigmoid(b_raw);
  if (tid < kT) s_beta[tid] = beta;
  uint16_t v_out[kVIters];
#pragma unroll
  for (int it = 0; it < kVIters; ++it) {
    const int idx = tid + it * kBlock;
    const float wi[4] = {wv[it].x, wv[it].y, wv[it].z, wv[it].w};
    v_out[it] = f32_to_bf16(conv_silu(
        bf16_to_f32(v_hist[it][0]),
        bf16_to_f32(v_hist[it][1]),
        bf16_to_f32(v_hist[it][2]),
        bf16_to_f32(v_hist[it][3]),
        wi));
    if (idx < kCols * kT) s_v[idx / kCols][idx % kCols] = bf16_to_f32(v_out[it]);
  }

  // ---- global stores: conv windows and ReplaySSM ring rows ----
  uint16_t* iw = p.window + static_cast<int64_t>(widx) * p.stride_iw_line;
  const int64_t ring_head = static_cast<int64_t>(hv) * p.ring_len;
  if (owner) {
    if (conv_valid) {
      if (widx >= 0) {
        uint16_t* wp = iw + conv_t * p.stride_iw_step + cch;
#pragma unroll
        for (int i = 0; i < 3; ++i)
          device::store_as<uint4>(wp + i * p.stride_iw_win, hist[i + 1]);
      }
      if (is_k && ring_slot >= 0 && conv_t < p.ring_len) {
        device::store_as<uint4>(p.rawk + ring_slot * p.stride_rawk_slot + (ring_head + conv_t) * K + c8, pack_bf16x8(y));
      }
    }
    if (ring_slot >= 0 && gate_valid && gate_t < p.ring_len) {
      float* gp = p.ring_g + ring_slot * p.stride_g_slot + (ring_head + gate_t) * K + g0;
#pragma unroll
      for (int i = 0; i < kGateRows; i += 2)
        device::store_as<float2>(gp + i, make_float2(g[i], g[i + 1]));
    }
    if (ring_slot >= 0 && tid < kT && tid < p.ring_len) p.ring_beta[ring_slot * p.stride_beta_slot + ring_head + tid] = beta;
  }
#pragma unroll
  for (int it = 0; it < kVIters; ++it) {
    const int idx = tid + it * kBlock;
    const int t = idx / kCols;
    const int vcol = i_v * kCols + idx % kCols;
    if (idx < kCols * kT) {
      if (widx >= 0) {
        uint16_t* wp = iw + t * p.stride_iw_step + 2LL * H * K + static_cast<int64_t>(hv) * V + vcol;
#pragma unroll
        for (int i = 0; i < 3; ++i)
          wp[i * p.stride_iw_win] = v_hist[it][i + 1];
      }
      if (ring_slot >= 0 && t < p.ring_len) p.rawv[ring_slot * p.stride_rawv_slot + (ring_head + t) * V + vcol] = v_out[it];
    }
  }
  // LDS visibility only needs lgkmcnt; __syncthreads() would also wait for the ring / window
  // stores above to be acknowledged.
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();

  // ---- phase 2: serial recurrence on this wave's [K, BV] tile ----
  const int vcol_local = wave * kBV + c;
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    float u0 = 0.0f, u1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KR; i += 2) {
      h[i] *= s_decay[t][r0 + i];
      h[i + 1] *= s_decay[t][r0 + i + 1];
      u0 += h[i] * s_k[t][r0 + i];
      u1 += h[i + 1] * s_k[t][r0 + i + 1];
    }
    const float u = group_sum<LPC>(u0 + u1);
    const float vn = (s_v[t][vcol_local] - u) * s_beta[t];
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KR; i += 2) {
      h[i] += s_k[t][r0 + i] * vn;
      h[i + 1] += s_k[t][r0 + i + 1] * vn;
      o0 += h[i] * s_q[t][r0 + i];
      o1 += h[i + 1] * s_q[t][r0 + i + 1];
    }
    const float o_sum = group_sum<LPC>(o0 + o1);
    if (j == 0) p.o[((bos + t) * H + hv) * V + col] = f32_to_bf16(o_sum);
    if constexpr (kSnap) {
      if (widx >= 0) {
        uint16_t* sp =
            p.snap + widx * p.stride_snap_row + t * p.stride_snap_step + (static_cast<int64_t>(hv) * V + col) * K + r0;
#pragma unroll
        for (int i = 0; i < KR; i += 8) {
          float values[8];
#pragma unroll
          for (int lane_index = 0; lane_index < 8; ++lane_index) values[lane_index] = h[i + lane_index];
          if constexpr (Fixed) {
            uint4 packed;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
              const auto data = __builtin_hcu_cvt_pk_bf16_f32(
                  0, values[2 * pair], 0, values[2 * pair + 1], false);
              (&packed.x)[pair] = __builtin_bit_cast(uint32_t, data);
            }
            device::store_as<uint4>(sp + i, packed);
          } else {
            device::store_as<uint4>(sp + i, pack_bf16x8(values));
          }
        }
      }
    }
  }
}

}  // namespace h24_detail
}  // namespace sglang
namespace {
using namespace sglang::h24_detail;
template <int BV, bool Snap, int Steps = 8>
int launch(KdaVerifyParams device_params, int batch, hipStream_t stream) {
    const dim3 grid(kKdaV / (kWaves * BV), batch * device_params.num_heads);
    hipLaunchKernelGGL((h24_chain_t6_kernel<BV, Steps, true, Snap>),
                       grid, dim3(kBlock), 0, stream, device_params);
    return static_cast<int>(hipGetLastError());
}
}
extern "C" size_t h24_params_size() { return sizeof(KdaVerifyParams); }
extern "C" int h24_launch(const KdaVerifyParams* p, int batch, int bv,
                                 bool snapshots, hipStream_t stream) {
    switch (bv) {
        case 4: return snapshots ? launch<4, true>(*p, batch, stream) : launch<4, false>(*p, batch, stream);
        case 8: return snapshots ? launch<8, true>(*p, batch, stream) : launch<8, false>(*p, batch, stream);
        case 16: return snapshots ? launch<16, true>(*p, batch, stream) : launch<16, false>(*p, batch, stream);
        default: return static_cast<int>(hipErrorInvalidValue);
    }
}
extern "C" int h24_launch_t6(const KdaVerifyParams* p, int batch, int bv,
                                    bool snapshots, hipStream_t stream) {
    if (!snapshots || p->num_heads!=24 || p->ring_len!=0 || batch<1 || batch>8) return static_cast<int>(hipErrorInvalidValue);
    if (bv == 4 && p->num_heads == 24 && p->ring_len == 0 &&
        (batch == 1 || batch == 2) && p->stride_x_tok == 12288 &&
        p->stride_a_tok == 3072 && p->stride_b_tok == 152 &&
        p->stride_iw_step == 27648 && p->stride_iw_win == 9216 &&
        p->stride_snap_step == 393216 && p->stride_cs_win == 9216) {
        h24_chain_t6_kernel<4, 6, true, true, true>
            <<<dim3(8, 24 * batch), 256, 0, stream>>>(*p);
        return static_cast<int>(hipGetLastError());
    }
    switch (bv) {
        case 4: return launch<4, true, 6>(*p, batch, stream);
        case 8: return launch<8, true, 6>(*p, batch, stream);
        case 16: return launch<16, true, 6>(*p, batch, stream);
        default: return static_cast<int>(hipErrorInvalidValue);
    }
}
