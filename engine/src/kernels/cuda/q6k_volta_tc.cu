// src/kernels/cuda/q6k_volta_tc.cu - Clean-room MIT Volta (sm_70) FP16 Tensor Core Q6_K kernels (V2).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Direct Q6_K (ggml_type == 14, 210 bytes/super-block: ql[128] + qh[64] + scales[16] + half d) Volta
// mma.sync.aligned.m8n8k4 kernels (0 extra VRAM, zero weight repacking):
//   1. Prefill Fused W6A16 GEMM (128x128x64 / 64x128x64 / 64x64x64):
//      Dynamic-smem double-buffered XOR-swizzled LDS.128 with register fragment ping-pong (a[2], b[2])
//      and register-prefetched coalesced X (uint4) & raw Q6_K (ql/qh/scales/d) overlapped with HMMA.
//   2. Decode Single & Segmented Q6_K x Q8_1 TC GEMM (M = 1..16):
//      - Medium/Small-N (N <= 3072, K % 512 == 0): BR=8, NSB_STEP=2 (BK=512, 16 Q8_1 blocks), NT=128 (4 warps),
//        single-buffered smem (13.0 KB for M<=8 -> 6 CTA/SM; 22.8 KB for M<=16 -> 4 CTA/SM -> 0 wave tail on
//        N=2560 = 320 CTAs, N=1280 = 160 CTAs, N=1024 = 128 CTAs!), 128-bit uint4 coalesced weight loads (25 uint4
//        + 5 uint32 = 420 B, zero OOB, zero shuffles), odd row stride 105 -> 0 bank conflicts, branchless unpack.
//      - Large-N (N > 3072, K % 512 == 0): BR=16, NSB_STEP=2 (BK=512, 16 Q8_1 blocks), NT=128 (4 warps),
//        double-buffered smem for M<=8 (32,384 B <= 32 KB -> 3 CTA/SM, 1 __syncthreads()/512 elems!) and
//        single-buffered for M=9..16 (25.6 KB -> 3 CTA/SM), 128-bit uint4 coalesced weight loads, branchless unpack.
//      - General fallback (odd K/256 or 2-byte aligned pointers): BR=16, NSB_STEP=1 (BK=256), double-buffered.
//      Bitwise identical across M = 1..16 for every column.

#include "strata/kernels/q6k_volta_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);

#if !defined(__HIPCC__)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define STRATA_Q6V_SM70 1
#else
#define STRATA_Q6V_SM70 0
#endif

// Exact int8 x4 [-128..127] -> two half2 registers.
__device__ __forceinline__ uint2 q6v_i8x4_to_f16x4(uint32_t w) {
    const uint32_t c = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

// Exact unsigned 6-bit x4 [0..63] (= val + 32) -> signed two half2 registers [-32..31].
__device__ __forceinline__ uint2 q6v_u6x4_to_f16x4(uint32_t q) {
    const uint32_t lo = __byte_perm(q, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(q, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

__device__ __forceinline__ uint2 q6v_u6x4_to_f16x4_scaled(uint32_t q, __half2 dh2) {
    const uint2 v = q6v_u6x4_to_f16x4(q);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&v.x), dh2);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&v.y), dh2);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

__device__ __forceinline__ uint32_t q6v_ld_u32_b2(const uint8_t* p, bool aligned4) {
    if (aligned4) return __ldg(reinterpret_cast<const uint32_t*>(p));
    const auto* u16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(u16) | ((uint32_t) __ldg(u16 + 1) << 16);
}

#if STRATA_Q6V_SM70
__device__ __forceinline__ void q6v_mma_m8n8k4(float (&d)[8], uint2 a, uint2 b) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

// =================================================================================================
// 1. Prefill Fused Q6_K W6A16 GEMM: Double-Buffered Dynamic Smem + LDS.128 + Frag Ping-Pong
// =================================================================================================

__device__ __forceinline__ int q6v_swz8(int r, int c8) {
    return c8 ^ ((r & 3) | ((r >> 1) & 4));
}

template <int BM, int BN, int WARPS_M, int WARPS_N, bool HAS_BETA, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
q6k_volta_prefill_kernel(const uint16_t* __restrict__ X_f16, const uint8_t* __restrict__ W_q6_k,
                         float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if STRATA_Q6V_SM70
    constexpr int NT = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int WTM = WM / 16;
    constexpr int WTN = WN / 16;
    constexpr int X_ITERS = BM / (NT >> 3);
    constexpr int W_ITERS = BN / (NT >> 4);

    extern __shared__ uint4 dyn_smem[];
    uint4* const s_X_base = dyn_smem;
    uint4* const s_W_base = dyn_smem + 2 * BM * 8;
    auto sx_at = [&](int stg, int r, int c8) -> uint4& { return s_X_base[(stg * BM + r) * 8 + q6v_swz8(r, c8)]; };
    auto sw_at = [&](int stg, int r, int c8) -> uint4& { return s_W_base[(stg * BN + r) * 8 + q6v_swz8(r, c8)]; };

    constexpr int kGroupM = 8;
    const int grid_m = (int) ((T + BM - 1) / BM);
    const int grid_n = (int) ((N + BN - 1) / BN);
    const int lin = (int) blockIdx.x;
    const int tiles_per_grp = kGroupM * grid_n;
    const int grp = lin / tiles_per_grp;
    const int first_m = grp * kGroupM;
    const int grp_m = min(kGroupM, grid_m - first_m);
    const int in_grp = lin - grp * tiles_per_grp;
    const int bm_idx = first_m + (in_grp % grp_m);
    const int bn_idx = in_grp / grp_m;
    const int64_t block_m = (int64_t) bm_idx * BM;
    const int64_t block_n = (int64_t) bn_idx * BN;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);

    const int x_r0 = tid >> 3;
    const int x_c8 = tid & 7;
    constexpr int x_rstep = NT >> 3;

    const int w_hw = tid >> 4;
    const int w_l16 = tid & 15;
    constexpr int w_rstep = NT >> 4;
    const size_t w_row_bytes = (size_t) (K >> 8) * 210u;

    const int a_row_base = wm * WM + (qp & 1) * 8 + tl;
    const int b_row_base = wn * WN + (qp >> 1) * 8 + tl;

    float acc[WTM][WTN][8];
#pragma unroll
    for (int tm = 0; tm < WTM; ++tm)
#pragma unroll
        for (int tn = 0; tn < WTN; ++tn)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;

    const int n_steps = (int) (K >> 6);

    uint4 x_reg[X_ITERS];
    uint32_t ql_reg[W_ITERS];
    uint32_t qh_reg[W_ITERS];
    float ds_reg[W_ITERS];

    auto fetch_regs = [&](int step) {
        const int64_t k0 = (int64_t) step * 64;
        const int sb = step >> 2;
        const int half_n = (step >> 1) & 1;
        const int sub = step & 1;
#pragma unroll
        for (int xi = 0; xi < X_ITERS; ++xi) {
            const int r = x_r0 + xi * x_rstep;
            const int64_t gt = block_m + r;
            x_reg[xi] = (gt < T)
                            ? __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t) gt * (size_t) K + (size_t) k0) + x_c8)
                            : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int wi = 0; wi < W_ITERS; ++wi) {
            const int r = w_hw + wi * w_rstep;
            const int64_t gn = block_n + r;
            if (gn < N) {
                const uint8_t* const bp = W_q6_k + (size_t) gn * w_row_bytes + (size_t) sb * 210u;
                const bool al4 = (((uintptr_t) bp) & 3u) == 0u;
                ql_reg[wi] = q6v_ld_u32_b2(bp + (size_t) half_n * 64u + (size_t) w_l16 * 4u, al4);
                qh_reg[wi] = q6v_ld_u32_b2(bp + 128u + (size_t) half_n * 32u + (size_t) (w_l16 & 7) * 4u, al4);
                const int8_t sc = __ldg(reinterpret_cast<const int8_t*>(bp + 192u + half_n * 8 + sub * 4 + (w_l16 >> 2)));
                const uint16_t d_u = __ldg(reinterpret_cast<const uint16_t*>(bp + 208u));
                ds_reg[wi] = __half2float(__ushort_as_half(d_u)) * (float) sc;
            } else {
                ql_reg[wi] = 0u;
                qh_reg[wi] = 0u;
                ds_reg[wi] = 0.0f;
            }
        }
    };

    auto commit_regs = [&](int stage, int step) {
        const int sub = step & 1;
        const uint32_t lo_sh = (uint32_t) (sub * 4);
        const uint32_t hi_lsh = (w_l16 < 8) ? 4u : 2u;
        const uint32_t hi_rsh = (w_l16 < 8) ? 0u : 2u;
#pragma unroll
        for (int xi = 0; xi < X_ITERS; ++xi) {
            const int r = x_r0 + xi * x_rstep;
            sx_at(stage, r, x_c8) = x_reg[xi];
        }
#pragma unroll
        for (int wi = 0; wi < W_ITERS; ++wi) {
            const int r = w_hw + wi * w_rstep;
            const uint32_t vl = ql_reg[wi];
            const uint32_t vh = qh_reg[wi];
            const uint32_t lo4 = (vl >> lo_sh) & 0x0f0f0f0fu;
            const uint32_t hi2 = ((sub == 0) ? (vh << hi_lsh) : (vh >> hi_rsh)) & 0x30303030u;
            const __half2 dh2 = __float2half2_rn(ds_reg[wi]);
            const uint2 h4 = q6v_u6x4_to_f16x4_scaled(lo4 | hi2, dh2);
            uint2* const dst = reinterpret_cast<uint2*>(&sw_at(stage, r, w_l16 >> 1));
            dst[w_l16 & 1] = h4;
        }
    };

    auto compute_stage = [&](int stage) {
        uint4 a[2][WTM];
        uint4 b[2][WTN];
#pragma unroll
        for (int tm = 0; tm < WTM; ++tm) a[0][tm] = sx_at(stage, a_row_base + tm * 16, 0);
#pragma unroll
        for (int tn = 0; tn < WTN; ++tn) b[0][tn] = sw_at(stage, b_row_base + tn * 16, 0);

#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int c = k8 & 1;
            const int n = c ^ 1;
#pragma unroll
            for (int tm = 0; tm < WTM; ++tm)
#pragma unroll
                for (int tn = 0; tn < WTN; ++tn)
                    q6v_mma_m8n8k4(acc[tm][tn], make_uint2(a[c][tm].x, a[c][tm].y), make_uint2(b[c][tn].x, b[c][tn].y));
            if (k8 + 1 < 8) {
#pragma unroll
                for (int tm = 0; tm < WTM; ++tm) a[n][tm] = sx_at(stage, a_row_base + tm * 16, k8 + 1);
#pragma unroll
                for (int tn = 0; tn < WTN; ++tn) b[n][tn] = sw_at(stage, b_row_base + tn * 16, k8 + 1);
            }
#pragma unroll
            for (int tm = 0; tm < WTM; ++tm)
#pragma unroll
                for (int tn = 0; tn < WTN; ++tn)
                    q6v_mma_m8n8k4(acc[tm][tn], make_uint2(a[c][tm].z, a[c][tm].w), make_uint2(b[c][tn].z, b[c][tn].w));
        }
    };

    fetch_regs(0);
    commit_regs(0, 0);
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) fetch_regs(step + 1);
        compute_stage(cur);
        if (step + 1 < n_steps) commit_regs(nxt, step + 1);
        __syncthreads();
    }

    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int r0 = (gg & 1) + 4 * hh;
    const int c0 = gg & 2;

    auto store_elem = [&](int64_t gt, int64_t gn, float val) {
        if (gt < T && gn < N) {
            float* const p = Y + (size_t) gt * (size_t) ldy + (size_t) gn;
            *p = HAS_BETA ? fmaf(beta, *p, val) : val;
        }
    };

#pragma unroll
    for (int tm = 0; tm < WTM; ++tm) {
        const int64_t t0 = block_m + wm * WM + tm * 16 + (qp & 1) * 8 + r0;
        const int64_t t1 = t0 + 2;
#pragma unroll
        for (int tn = 0; tn < WTN; ++tn) {
            const int64_t n0 = block_n + wn * WN + tn * 16 + (qp >> 1) * 8 + c0;
            const int64_t n4 = n0 + 4;
            const float* const d = acc[tm][tn];
            store_elem(t0, n0, d[0]);
            store_elem(t0, n0 + 1, d[1]);
            store_elem(t1, n0, d[2]);
            store_elem(t1, n0 + 1, d[3]);
            store_elem(t0, n4, d[4]);
            store_elem(t0, n4 + 1, d[5]);
            store_elem(t1, n4, d[6]);
            store_elem(t1, n4 + 1, d[7]);
        }
    }
#else
    (void) X_f16; (void) W_q6_k; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
    __trap();
#endif
}

// =================================================================================================
// 2. Decode Single & Segmented Q6_K x Q8_1 TC GEMM V2 (M = 1..16)
// =================================================================================================

struct Q6KVoltaSegPlan {
    int n_segs;
    int seg_blk_end[4];
    const uint8_t* w[4];
    float* y[4];
    int n_out[4];
};

__device__ __forceinline__ void q6v_resolve_seg(const Q6KVoltaSegPlan& plan, int blk,
                                                const uint8_t*& w_base, float*& y_base,
                                                int& seg_n_out, int& blk_in_seg) {
    if (blk < plan.seg_blk_end[0]) {
        w_base = plan.w[0]; y_base = plan.y[0]; seg_n_out = plan.n_out[0]; blk_in_seg = blk;
    } else if (plan.n_segs > 1 && blk < plan.seg_blk_end[1]) {
        w_base = plan.w[1]; y_base = plan.y[1]; seg_n_out = plan.n_out[1]; blk_in_seg = blk - plan.seg_blk_end[0];
    } else if (plan.n_segs > 2 && blk < plan.seg_blk_end[2]) {
        w_base = plan.w[2]; y_base = plan.y[2]; seg_n_out = plan.n_out[2]; blk_in_seg = blk - plan.seg_blk_end[1];
    } else {
        w_base = plan.w[3]; y_base = plan.y[3]; seg_n_out = plan.n_out[3]; blk_in_seg = blk - plan.seg_blk_end[2];
    }
}

// 128-bit coalesced loader for 2 consecutive Q6_K super-blocks (420 B = 105 uint32s, 4-byte aligned).
// Uses 25 strictly in-bounds uint4 loads (400 B) + 5 uint32 loads (20 B) across 16 lanes -> 0 OOB, 0 shuffles!
struct Q6KRow420Reg {
    uint4 v0;
    uint4 v1;
    uint32_t rem;
    int lead;
    int rem_wi;
};

__device__ __forceinline__ void q6v_fetch_420(const uint8_t* rp, bool valid, int l16, Q6KRow420Reg& reg) {
    if (!valid) {
        reg.v0 = make_uint4(0u, 0u, 0u, 0u);
        reg.v1 = make_uint4(0u, 0u, 0u, 0u);
        reg.rem = 0u;
        reg.lead = 0;
        reg.rem_wi = 100 + (l16 - 9);
        return;
    }
    const uintptr_t rp_u = reinterpret_cast<uintptr_t>(rp);
    const uintptr_t al16 = (rp_u + 15u) & ~(uintptr_t) 15u;
    const int lead = (int) ((al16 - rp_u) >> 2);   // 0, 1, 2, or 3
    const uint4* const p16 = reinterpret_cast<const uint4*>(al16);
    const uint32_t* const p4 = reinterpret_cast<const uint32_t*>(rp);
    reg.lead = lead;
    reg.v0 = __ldg(p16 + l16);
    if (l16 < 9) {
        reg.v1 = __ldg(p16 + 16 + l16);
        reg.rem = 0u;
        reg.rem_wi = 0;
    } else if (l16 < 14) {
        const int ri = l16 - 9;
        const int wi = (ri < lead) ? ri : (100 + ri);
        reg.rem_wi = wi;
        reg.rem = __ldg(p4 + wi);
    }
}

__device__ __forceinline__ void q6v_store_420(uint32_t* dst_row, int l16, const Q6KRow420Reg& reg) {
    const int base0 = reg.lead + l16 * 4;
    dst_row[base0 + 0] = reg.v0.x;
    dst_row[base0 + 1] = reg.v0.y;
    dst_row[base0 + 2] = reg.v0.z;
    dst_row[base0 + 3] = reg.v0.w;
    if (l16 < 9) {
        const int base1 = reg.lead + 64 + l16 * 4;
        dst_row[base1 + 0] = reg.v1.x;
        dst_row[base1 + 1] = reg.v1.y;
        dst_row[base1 + 2] = reg.v1.z;
        dst_row[base1 + 3] = reg.v1.w;
    } else if (l16 < 14) {
        dst_row[reg.rem_wi] = reg.rem;
    }
}

#if STRATA_Q6V_SM70
// Branchless Q6_K quarter (32 elements = two 16-element sub-blocks sharing one Q8_1 activation block).
// SB_ODD == false: `wr` points to 4-byte-aligned super-block (words 0..52).
// SB_ODD == true : `wr` points to word 52 of 2-block raw buffer (2-byte shifted super-block 1, words 52..104).
template <bool SB_ODD>
__device__ __forceinline__ void q6v_mma_quarter(const uint32_t* __restrict__ wr, int half_n, int qu, float dw,
                                                const __half* __restrict__ xb,
                                                float dx0, float dx1, float dx2, float dx3,
                                                int lane, float (&acc)[8]) {
    const uint32_t* const ql_p = wr + half_n * 16 + ((qu & 1) ? 8 : 0);
    const uint32_t* const qh_p = wr + 32 + half_n * 8;
    const int sc_idx = 48 + half_n * 2 + (qu >> 1);
    const uint32_t sc_w = SB_ODD ? __funnelshift_r(wr[sc_idx], wr[sc_idx + 1], 16) : wr[sc_idx];
    const int sc_sh = (qu & 1) * 16;
    const float dws0 = dw * (float) (int8_t) (sc_w >> sc_sh);
    const float dws1 = dw * (float) (int8_t) (sc_w >> (sc_sh + 8));

    const float dws0_other = __shfl_xor_sync(0xffffffffu, dws0, 2);
    const float r0_a = (lane & 2) ? dws0_other : dws0;
    const float r0_b = (lane & 2) ? dws0 : dws0_other;

    const float dws1_other = __shfl_xor_sync(0xffffffffu, dws1, 2);
    const float r1_a = (lane & 2) ? dws1_other : dws1;
    const float r1_b = (lane & 2) ? dws1 : dws1_other;

    const bool hi_nib = (qu >= 2);
    const uint32_t lo_sh = hi_nib ? 4u : 0u;
    const uint32_t hi_lsh = (qu & 1) ? 2u : 4u;
    const uint32_t hi_rsh = (qu & 1) ? 2u : 0u;

    // Sub-block 0: elements 0..15 (4 MMAs, 100% branchless)
    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t ql_prev = SB_ODD ? ql_p[0] : 0u;
    uint32_t qh_prev = SB_ODD ? qh_p[0] : 0u;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t vl, vh;
        if constexpr (SB_ODD) {
            const uint32_t ql_cur = ql_p[kk + 1];
            const uint32_t qh_cur = qh_p[kk + 1];
            vl = __funnelshift_r(ql_prev, ql_cur, 16);
            vh = __funnelshift_r(qh_prev, qh_cur, 16);
            ql_prev = ql_cur;
            qh_prev = qh_cur;
        } else {
            vl = ql_p[kk];
            vh = qh_p[kk];
        }
        const uint32_t lo4 = (vl >> lo_sh) & 0x0f0f0f0fu;
        const uint32_t hi2 = (hi_nib ? (vh >> hi_rsh) : (vh << hi_lsh)) & 0x30303030u;
        q6v_mma_m8n8k4(d0, q6v_u6x4_to_f16x4(lo4 | hi2), *reinterpret_cast<const uint2*>(xb + kk * 4));
    }

    float t[8];
    t[0] = r0_a * d0[0];
    t[1] = r0_a * d0[1];
    t[2] = r0_b * d0[2];
    t[3] = r0_b * d0[3];
    t[4] = r0_a * d0[4];
    t[5] = r0_a * d0[5];
    t[6] = r0_b * d0[6];
    t[7] = r0_b * d0[7];

    // Sub-block 1: elements 16..31 (4 MMAs, 100% branchless)
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t vl, vh;
        if constexpr (SB_ODD) {
            const uint32_t ql_cur = ql_p[5 + kk];
            const uint32_t qh_cur = qh_p[5 + kk];
            vl = __funnelshift_r(ql_prev, ql_cur, 16);
            vh = __funnelshift_r(qh_prev, qh_cur, 16);
            ql_prev = ql_cur;
            qh_prev = qh_cur;
        } else {
            vl = ql_p[4 + kk];
            vh = qh_p[4 + kk];
        }
        const uint32_t lo4 = (vl >> lo_sh) & 0x0f0f0f0fu;
        const uint32_t hi2 = (hi_nib ? (vh >> hi_rsh) : (vh << hi_lsh)) & 0x30303030u;
        q6v_mma_m8n8k4(d1, q6v_u6x4_to_f16x4(lo4 | hi2), *reinterpret_cast<const uint2*>(xb + 16 + kk * 4));
    }

    t[0] = fmaf(r1_a, d1[0], t[0]);
    t[1] = fmaf(r1_a, d1[1], t[1]);
    t[2] = fmaf(r1_b, d1[2], t[2]);
    t[3] = fmaf(r1_b, d1[3], t[3]);
    t[4] = fmaf(r1_a, d1[4], t[4]);
    t[5] = fmaf(r1_a, d1[5], t[5]);
    t[6] = fmaf(r1_b, d1[6], t[6]);
    t[7] = fmaf(r1_b, d1[7], t[7]);

    acc[0] = fmaf(dx0, t[0], acc[0]);
    acc[1] = fmaf(dx1, t[1], acc[1]);
    acc[2] = fmaf(dx0, t[2], acc[2]);
    acc[3] = fmaf(dx1, t[3], acc[3]);
    acc[4] = fmaf(dx2, t[4], acc[4]);
    acc[5] = fmaf(dx3, t[5], acc[5]);
    acc[6] = fmaf(dx2, t[6], acc[6]);
    acc[7] = fmaf(dx3, t[7], acc[7]);
}
#endif  // STRATA_Q6V_SM70

// High-occupancy zero-wave-tail BR=8, NSB_STEP=2 (BK=512, 16 Q8_1 blocks), NT=128 (4 warps).
// Single-buffered smem (12.8 KB for M<=8 -> 6 CTA/SM = 24 warps/SM; 22.3 KB for M<=16 -> 4 CTA/SM).
// Used for all M <= 8 (K % 512 == 0) and for small/medium N <= 2048 at M = 9..16.
// 128-bit uint4 coalesced weight loads, odd stride 105 -> 0 bank conflicts, branchless unpack.
// 100% bitwise identical across M = 1..16 for every column!
template <bool WIDE_M>
__global__ void __launch_bounds__(128, WIDE_M ? 4 : 5)
q6k_volta_decode_seg_br8_kernel(Q6KVoltaSegPlan plan, const Q81Block* __restrict__ x_q8_1, int n_in, int ncols) {
#if STRATA_Q6V_SM70
    constexpr int NT = 128;
    constexpr int NB_STEP = 16;   // 2 Q6_K super-blocks = 16 Q8_1 blocks = 512 elems
    constexpr int W_STRIDE = 105; // exact 420 B, odd 105 -> 0 bank conflicts!
    constexpr int MCAP = WIDE_M ? 16 : 8;

    __shared__ union {
        struct {
            uint32_t w[8][W_STRIDE];      //  3,360 B
            __half xh[NB_STEP][MCAP][36]; //  9,216 B (M<=8) or 18,432 B (M<=16)
            __half xd[MCAP][NB_STEP];     //    256 B (M<=8) or    512 B (M<=16) -> 12.8 KB / 22.3 KB
        } pipe;
        float out[4][8][MCAP];
    } smem;

    const uint8_t* w_base = nullptr;
    float* y_base = nullptr;
    int seg_n_out = 0, blk_in_seg = 0;
    q6v_resolve_seg(plan, (int) blockIdx.x, w_base, y_base, seg_n_out, blk_in_seg);
    const int row0 = blk_in_seg * 8;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int c0 = gg & 2;

    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const size_t row_bytes = (size_t) (n_in >> 8) * 210u;

    if (ncols < MCAP) {
        const int pad_c = MCAP - ncols;
        const int total_z = pad_c * NB_STEP * 8;
        for (int i = tid; i < total_z; i += NT) {
            const int k4 = i & 7;
            const int t0 = i >> 3;
            const int bi = t0 & 15;
            const int c = ncols + (t0 >> 4);
            *reinterpret_cast<uint2*>(&smem.pipe.xh[bi][c][k4 * 4]) = make_uint2(0u, 0u);
        }
        const int total_zd = pad_c * NB_STEP;
        for (int i = tid; i < total_zd; i += NT) {
            const int bi = i & 15;
            const int c = ncols + (i >> 4);
            smem.pipe.xd[c][bi] = __float2half(0.0f);
        }
    }

    const int hw = tid >> 4;
    const int l16 = tid & 15;
    const bool valid = (row0 + hw) < seg_n_out;
    const uint8_t* const rp_base = w_base + (size_t) (valid ? (row0 + hw) : 0) * row_bytes;
    const int total_x_halves = ncols * NB_STEP * 2;

    Q6KRow420Reg w_reg;
    auto fetch_w = [&](int st) { q6v_fetch_420(rp_base + (size_t) st * 420u, valid, l16, w_reg); };
    auto store_w = [&]() { q6v_store_420(&smem.pipe.w[hw][0], l16, w_reg); };
    auto load_x = [&](int st) {
        for (int idx = tid; idx < total_x_halves; idx += NT) {
            const int half_b = idx & 1;
            const int lin_b = idx >> 1;
            const int bi = lin_b & 15;
            const int c = lin_b >> 4;
            const Q81Block* const xb = x_q8_1 + (size_t) c * (size_t) nb + st * 16 + bi;
            const uint32_t* const xqp = reinterpret_cast<const uint32_t*>(xb->qs) + half_b * 4;
            uint2* const dst = reinterpret_cast<uint2*>(&smem.pipe.xh[bi][c][half_b * 16]);
            dst[0] = q6v_i8x4_to_f16x4(__ldg(xqp + 0));
            dst[1] = q6v_i8x4_to_f16x4(__ldg(xqp + 1));
            dst[2] = q6v_i8x4_to_f16x4(__ldg(xqp + 2));
            dst[3] = q6v_i8x4_to_f16x4(__ldg(xqp + 3));
            if (half_b == 0) smem.pipe.xd[c][bi] = __low2half(__ldg(&xb->ds));
        }
    };

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int sb_idx = warp >> 1;   // 0 or 1 (warp-uniform!)
    const int half_n = warp & 1;    // 0 or 1 (warp-uniform!)

    fetch_w(0);
    store_w();
    load_x(0);
    __syncthreads();

    for (int st = 0; st < steps; ++st) {
        if (st + 1 < steps) fetch_w(st + 1);

        auto run_sb = [&](auto sb_odd_tag) {
            constexpr bool SB_ODD = decltype(sb_odd_tag)::value;
            const uint32_t* const wr = &smem.pipe.w[tl][SB_ODD ? 52 : 0];
            const uint16_t d_u = (uint16_t) (SB_ODD ? (wr[52] >> 16) : (wr[52] & 0xFFFFu));
            const float dw = __half2float(__ushort_as_half(d_u));
            if constexpr (!WIDE_M) {
                const int qu = qp;
                const int bi = warp * 4 + qu;
                q6v_mma_quarter<SB_ODD>(wr, half_n, qu, dw,
                                        &smem.pipe.xh[bi][tl][0],
                                        __half2float(smem.pipe.xd[c0][bi]),
                                        __half2float(smem.pipe.xd[c0 + 1][bi]),
                                        __half2float(smem.pipe.xd[c0 + 4][bi]),
                                        __half2float(smem.pipe.xd[c0 + 5][bi]),
                                        lane, acc0);
            } else {
                const int q_pair = qp & 1;
                const int col_off = (qp >> 1) * 8;
                const int bi0 = warp * 4 + q_pair;
                const int bi1 = warp * 4 + q_pair + 2;
                q6v_mma_quarter<SB_ODD>(wr, half_n, q_pair, dw,
                                        &smem.pipe.xh[bi0][col_off + tl][0],
                                        __half2float(smem.pipe.xd[col_off + c0][bi0]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 1][bi0]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 4][bi0]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 5][bi0]),
                                        lane, acc0);
                q6v_mma_quarter<SB_ODD>(wr, half_n, q_pair + 2, dw,
                                        &smem.pipe.xh[bi1][col_off + tl][0],
                                        __half2float(smem.pipe.xd[col_off + c0][bi1]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 1][bi1]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 4][bi1]),
                                        __half2float(smem.pipe.xd[col_off + c0 + 5][bi1]),
                                        lane, acc1);
            }
        };

        if (sb_idx == 0) run_sb(std::false_type{});
        else run_sb(std::true_type{});

        __syncthreads();
        if (st + 1 < steps) {
            store_w();
            load_x(st + 1);
            __syncthreads();
        }
    }

    if constexpr (!WIDE_M) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        }
        if (qp == 0) {
            const int r0 = (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[warp][r0][c0] = acc0[0];
            smem.out[warp][r0][c0 + 1] = acc0[1];
            smem.out[warp][r1][c0] = acc0[2];
            smem.out[warp][r1][c0 + 1] = acc0[3];
            smem.out[warp][r0][c0 + 4] = acc0[4];
            smem.out[warp][r0][c0 + 5] = acc0[5];
            smem.out[warp][r1][c0 + 4] = acc0[6];
            smem.out[warp][r1][c0 + 5] = acc0[7];
        }
    } else {
        const int q_pair = qp & 1;
        const int col_off = (qp >> 1) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
            acc0[i] += acc1[i];
        }
        if (q_pair == 0) {
            const int r0 = (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[warp][r0][col_off + c0] = acc0[0];
            smem.out[warp][r0][col_off + c0 + 1] = acc0[1];
            smem.out[warp][r1][col_off + c0] = acc0[2];
            smem.out[warp][r1][col_off + c0 + 1] = acc0[3];
            smem.out[warp][r0][col_off + c0 + 4] = acc0[4];
            smem.out[warp][r0][col_off + c0 + 5] = acc0[5];
            smem.out[warp][r1][col_off + c0 + 4] = acc0[6];
            smem.out[warp][r1][col_off + c0 + 5] = acc0[7];
        }
    }
    __syncthreads();

    constexpr int total_out = 8 * MCAP;
    for (int idx = tid; idx < total_out; idx += NT) {
        const int r = idx / MCAP;
        const int c = idx % MCAP;
        if (c < ncols && row0 + r < seg_n_out) {
            const float sum = (smem.out[0][r][c] + smem.out[1][r][c]) + (smem.out[2][r][c] + smem.out[3][r][c]);
            y_base[(size_t) c * (size_t) seg_n_out + (size_t) (row0 + r)] = sum;
        }
    }
#else
    (void) plan; (void) x_q8_1; (void) n_in; (void) ncols;
    __trap();
#endif
}

// High-bandwidth BR=16, NSB_STEP=2 (BK=512, 16 Q8_1 blocks), NT=128 (4 warps) for large N (>3072) & K%512==0!
// Double-buffered for M<=8 (32,384 B <= 32 KB -> 3 CTA/SM, 1 __syncthreads()/512 elems!);
// Single-buffered for M=9..16 (25,664 B -> 3 CTA/SM). 128-bit uint4 coalesced weight loads, 0 shuffles!
template <bool WIDE_M>
__global__ void __launch_bounds__(128, 3)
q6k_volta_decode_seg_br16_k512_kernel(Q6KVoltaSegPlan plan, const Q81Block* __restrict__ x_q8_1, int n_in, int ncols) {
#if STRATA_Q6V_SM70
    constexpr int NT = 128;
    constexpr int NB_STEP = 16;   // 2 Q6_K super-blocks = 16 Q8_1 blocks = 512 elems
    constexpr int W_STRIDE = 105; // exact 420 B, odd 105 -> 0 bank conflicts!
    constexpr int MCAP = WIDE_M ? 16 : 8;
    constexpr int STAGES = WIDE_M ? 1 : 2;

    __shared__ union {
        struct {
            uint32_t w[STAGES][16][W_STRIDE];      // 13,440 B (DB) or  6,720 B (SB)
            __half xh[STAGES][NB_STEP][MCAP][36];  // 18,432 B (DB) or 18,432 B (SB)
            __half xd[STAGES][MCAP][NB_STEP];      //    512 B (DB) or    512 B (SB) -> 32,384 B (DB) / 25,664 B (SB)
        } pipe;
        float out[2][16][MCAP];
    } smem;

    const uint8_t* w_base = nullptr;
    float* y_base = nullptr;
    int seg_n_out = 0, blk_in_seg = 0;
    q6v_resolve_seg(plan, (int) blockIdx.x, w_base, y_base, seg_n_out, blk_in_seg);
    const int row0 = blk_in_seg * 16;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int c0 = gg & 2;

    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const size_t row_bytes = (size_t) (n_in >> 8) * 210u;

    if (ncols < MCAP) {
        const int pad_c = MCAP - ncols;
        const int total_z = pad_c * NB_STEP * 8;
        const int total_zd = pad_c * NB_STEP;
        for (int stg = 0; stg < STAGES; ++stg) {
            for (int i = tid; i < total_z; i += NT) {
                const int k4 = i & 7;
                const int t0 = i >> 3;
                const int bi = t0 & 15;
                const int c = ncols + (t0 >> 4);
                *reinterpret_cast<uint2*>(&smem.pipe.xh[stg][bi][c][k4 * 4]) = make_uint2(0u, 0u);
            }
            for (int i = tid; i < total_zd; i += NT) {
                const int bi = i & 15;
                const int c = ncols + (i >> 4);
                smem.pipe.xd[stg][c][bi] = __float2half(0.0f);
            }
        }
    }

    const int hw = tid >> 4;
    const int l16 = tid & 15;
    const bool valid0 = (row0 + hw) < seg_n_out;
    const bool valid1 = (row0 + hw + 8) < seg_n_out;
    const uint8_t* const rp0_base = w_base + (size_t) (valid0 ? (row0 + hw) : 0) * row_bytes;
    const uint8_t* const rp1_base = w_base + (size_t) (valid1 ? (row0 + hw + 8) : 0) * row_bytes;
    const int total_x_halves = ncols * NB_STEP * 2;

    Q6KRow420Reg w_reg0, w_reg1;
    auto fetch_w = [&](int st) {
        q6v_fetch_420(rp0_base + (size_t) st * 420u, valid0, l16, w_reg0);
        q6v_fetch_420(rp1_base + (size_t) st * 420u, valid1, l16, w_reg1);
    };
    auto store_w = [&](int stg) {
        q6v_store_420(&smem.pipe.w[stg][hw][0], l16, w_reg0);
        q6v_store_420(&smem.pipe.w[stg][hw + 8][0], l16, w_reg1);
    };
    auto load_x = [&](int st, int stg) {
        for (int idx = tid; idx < total_x_halves; idx += NT) {
            const int half_b = idx & 1;
            const int lin_b = idx >> 1;
            const int bi = lin_b & 15;
            const int c = lin_b >> 4;
            const Q81Block* const xb = x_q8_1 + (size_t) c * (size_t) nb + st * 16 + bi;
            const uint32_t* const xqp = reinterpret_cast<const uint32_t*>(xb->qs) + half_b * 4;
            uint2* const dst = reinterpret_cast<uint2*>(&smem.pipe.xh[stg][bi][c][half_b * 16]);
            dst[0] = q6v_i8x4_to_f16x4(__ldg(xqp + 0));
            dst[1] = q6v_i8x4_to_f16x4(__ldg(xqp + 1));
            dst[2] = q6v_i8x4_to_f16x4(__ldg(xqp + 2));
            dst[3] = q6v_i8x4_to_f16x4(__ldg(xqp + 3));
            if (half_b == 0) smem.pipe.xd[stg][c][bi] = __low2half(__ldg(&xb->ds));
        }
    };

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int rg = warp & 1;        // 0: rows 0..7, 1: rows 8..15
    const int sb_idx = warp >> 1;   // 0: sb0 (0..255), 1: sb1 (256..511) (warp-uniform!)

    fetch_w(0);
    store_w(0);
    load_x(0, 0);
    __syncthreads();

    for (int st = 0; st < steps; ++st) {
        const int cur = (STAGES == 2) ? (st & 1) : 0;
        const int nxt = (STAGES == 2) ? (cur ^ 1) : 0;
        if (st + 1 < steps) fetch_w(st + 1);

        auto run_sb = [&](auto sb_odd_tag) {
            constexpr bool SB_ODD = decltype(sb_odd_tag)::value;
            const uint32_t* const wr = &smem.pipe.w[cur][rg * 8 + tl][SB_ODD ? 52 : 0];
            const uint16_t d_u = (uint16_t) (SB_ODD ? (wr[52] >> 16) : (wr[52] & 0xFFFFu));
            const float dw = __half2float(__ushort_as_half(d_u));
#pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                if constexpr (!WIDE_M) {
                    const int qu = qp;
                    const int bi = sb_idx * 8 + half_n * 4 + qu;
                    q6v_mma_quarter<SB_ODD>(wr, half_n, qu, dw,
                                            &smem.pipe.xh[cur][bi][tl][0],
                                            __half2float(smem.pipe.xd[cur][c0][bi]),
                                            __half2float(smem.pipe.xd[cur][c0 + 1][bi]),
                                            __half2float(smem.pipe.xd[cur][c0 + 4][bi]),
                                            __half2float(smem.pipe.xd[cur][c0 + 5][bi]),
                                            lane, acc0);
                } else {
                    const int q_pair = qp & 1;
                    const int col_off = (qp >> 1) * 8;
                    const int bi0 = sb_idx * 8 + half_n * 4 + q_pair;
                    const int bi1 = sb_idx * 8 + half_n * 4 + q_pair + 2;
                    q6v_mma_quarter<SB_ODD>(wr, half_n, q_pair, dw,
                                            &smem.pipe.xh[cur][bi0][col_off + tl][0],
                                            __half2float(smem.pipe.xd[cur][col_off + c0][bi0]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 1][bi0]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 4][bi0]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 5][bi0]),
                                            lane, acc0);
                    q6v_mma_quarter<SB_ODD>(wr, half_n, q_pair + 2, dw,
                                            &smem.pipe.xh[cur][bi1][col_off + tl][0],
                                            __half2float(smem.pipe.xd[cur][col_off + c0][bi1]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 1][bi1]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 4][bi1]),
                                            __half2float(smem.pipe.xd[cur][col_off + c0 + 5][bi1]),
                                            lane, acc1);
                }
            }
        };

        if (sb_idx == 0) run_sb(std::false_type{});
        else run_sb(std::true_type{});

        if constexpr (STAGES == 2) {
            if (st + 1 < steps) {
                store_w(nxt);
                load_x(st + 1, nxt);
            }
            __syncthreads();
        } else {
            __syncthreads();
            if (st + 1 < steps) {
                store_w(0);
                load_x(st + 1, 0);
                __syncthreads();
            }
        }
    }

    if constexpr (!WIDE_M) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        }
        if (qp == 0) {
            const int r0 = rg * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[sb_idx][r0][c0] = acc0[0];
            smem.out[sb_idx][r0][c0 + 1] = acc0[1];
            smem.out[sb_idx][r1][c0] = acc0[2];
            smem.out[sb_idx][r1][c0 + 1] = acc0[3];
            smem.out[sb_idx][r0][c0 + 4] = acc0[4];
            smem.out[sb_idx][r0][c0 + 5] = acc0[5];
            smem.out[sb_idx][r1][c0 + 4] = acc0[6];
            smem.out[sb_idx][r1][c0 + 5] = acc0[7];
        }
    } else {
        const int q_pair = qp & 1;
        const int col_off = (qp >> 1) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
            acc0[i] += acc1[i];
        }
        if (q_pair == 0) {
            const int r0 = rg * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[sb_idx][r0][col_off + c0] = acc0[0];
            smem.out[sb_idx][r0][col_off + c0 + 1] = acc0[1];
            smem.out[sb_idx][r1][col_off + c0] = acc0[2];
            smem.out[sb_idx][r1][col_off + c0 + 1] = acc0[3];
            smem.out[sb_idx][r0][col_off + c0 + 4] = acc0[4];
            smem.out[sb_idx][r0][col_off + c0 + 5] = acc0[5];
            smem.out[sb_idx][r1][col_off + c0 + 4] = acc0[6];
            smem.out[sb_idx][r1][col_off + c0 + 5] = acc0[7];
        }
    }
    __syncthreads();

    constexpr int total_out = 16 * MCAP;
    for (int idx = tid; idx < total_out; idx += NT) {
        const int r = idx / MCAP;
        const int c = idx % MCAP;
        if (c < ncols && row0 + r < seg_n_out) {
            y_base[(size_t) c * (size_t) seg_n_out + (size_t) (row0 + r)] = smem.out[0][r][c] + smem.out[1][r][c];
        }
    }
#else
    (void) plan; (void) x_q8_1; (void) n_in; (void) ncols;
    __trap();
#endif
}

// General fallback for odd K/256 or 2-byte-aligned Q6_K pointers: BR=16, NSB_STEP=1 (BK=256), double-buffered.
template <bool WIDE_M>
__global__ void __launch_bounds__(128, WIDE_M ? 3 : 4)
q6k_volta_decode_seg_br16_k256_kernel(Q6KVoltaSegPlan plan, const Q81Block* __restrict__ x_q8_1, int n_in, int ncols) {
#if STRATA_Q6V_SM70
    constexpr int NT = 128;
    constexpr int NB_STEP = 8;
    constexpr int W_STRIDE = 53;
    constexpr int MCAP = WIDE_M ? 16 : 8;

    __shared__ union {
        struct {
            uint32_t w[2][16][W_STRIDE];
            __half xh[2][NB_STEP][MCAP][36];
            float xd[2][MCAP][NB_STEP];
        } pipe;
        float out[2][16][MCAP];
    } smem;

    const uint8_t* w_base = nullptr;
    float* y_base = nullptr;
    int seg_n_out = 0, blk_in_seg = 0;
    q6v_resolve_seg(plan, (int) blockIdx.x, w_base, y_base, seg_n_out, blk_in_seg);
    const int row0 = blk_in_seg * 16;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int c0 = gg & 2;

    const int nb = n_in >> 5;
    const int steps = n_in >> 8;
    const size_t row_bytes = (size_t) steps * 210u;

    if (ncols < MCAP) {
        const int pad_c = MCAP - ncols;
        const int total_z = pad_c * NB_STEP * 8;
        for (int stg = 0; stg < 2; ++stg) {
            for (int i = tid; i < total_z; i += NT) {
                const int k4 = i & 7;
                const int t0 = i >> 3;
                const int bi = t0 & 7;
                const int c = ncols + (t0 >> 3);
                *reinterpret_cast<uint2*>(&smem.pipe.xh[stg][bi][c][k4 * 4]) = make_uint2(0u, 0u);
            }
            const int total_zd = pad_c * NB_STEP;
            for (int i = tid; i < total_zd; i += NT) {
                const int bi = i & 7;
                const int c = ncols + (i >> 3);
                smem.pipe.xd[stg][c][bi] = 0.0f;
            }
        }
    }

    const int hw = tid >> 4;
    const int l16 = tid & 15;
    const bool valid0 = (row0 + hw) < seg_n_out;
    const bool valid1 = (row0 + hw + 8) < seg_n_out;
    const uint8_t* const rp0_base = w_base + (size_t) (valid0 ? (row0 + hw) : 0) * row_bytes;
    const uint8_t* const rp1_base = w_base + (size_t) (valid1 ? (row0 + hw + 8) : 0) * row_bytes;
    const int total_x_halves = ncols * NB_STEP * 2;

    uint32_t w0[4], w1[4];
    bool mis0 = false, mis1 = false;

    auto fetch_row = [&](const uint8_t* rp, bool valid, uint32_t (&wr)[4], bool& mis) {
        if (!valid) {
            wr[0] = wr[1] = wr[2] = wr[3] = 0u;
            mis = false;
            return;
        }
        mis = (((uintptr_t) rp) & 2u) != 0u;
        const uint32_t* const p = reinterpret_cast<const uint32_t*>(mis ? (rp + 2) : rp);
        wr[0] = __ldg(p + l16);
        wr[1] = __ldg(p + 16 + l16);
        wr[2] = __ldg(p + 32 + l16);
        if (l16 < 4) wr[3] = __ldg(p + 48 + l16);
        else if (l16 == 4) wr[3] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(mis ? rp : (rp + 208)));
        else wr[3] = 0u;
    };

    auto store_row = [&](int stg, int r, const uint32_t (&wr)[4], bool mis) {
        const uint32_t b01 = __shfl_sync(0xffffffffu, wr[3], 4, 16);
        const uint32_t w0_15 = __shfl_sync(0xffffffffu, wr[0], 15, 16);
        const uint32_t w1_15 = __shfl_sync(0xffffffffu, wr[1], 15, 16);
        const uint32_t w2_15 = __shfl_sync(0xffffffffu, wr[2], 15, 16);
        const uint32_t w3_3 = __shfl_sync(0xffffffffu, wr[3], 3, 16);

        uint32_t p0 = __shfl_up_sync(0xffffffffu, wr[0], 1, 16);
        uint32_t p1 = __shfl_up_sync(0xffffffffu, wr[1], 1, 16);
        uint32_t p2 = __shfl_up_sync(0xffffffffu, wr[2], 1, 16);
        uint32_t p3 = __shfl_up_sync(0xffffffffu, wr[3], 1, 16);

        if (!mis) {
            smem.pipe.w[stg][r][0 * 16 + l16] = wr[0];
            smem.pipe.w[stg][r][1 * 16 + l16] = wr[1];
            smem.pipe.w[stg][r][2 * 16 + l16] = wr[2];
            if (l16 <= 4) smem.pipe.w[stg][r][3 * 16 + l16] = wr[3];
        } else {
            if (l16 == 0) { p0 = b01 << 16; p1 = w0_15; p2 = w1_15; p3 = w2_15; }
            smem.pipe.w[stg][r][0 * 16 + l16] = __funnelshift_r(p0, wr[0], 16);
            smem.pipe.w[stg][r][1 * 16 + l16] = __funnelshift_r(p1, wr[1], 16);
            smem.pipe.w[stg][r][2 * 16 + l16] = __funnelshift_r(p2, wr[2], 16);
            if (l16 < 4) smem.pipe.w[stg][r][3 * 16 + l16] = __funnelshift_r(p3, wr[3], 16);
            else if (l16 == 4) smem.pipe.w[stg][r][52] = w3_3 >> 16;
        }
    };

    auto fetch_w = [&](int st) {
        fetch_row(rp0_base + (size_t) st * 210u, valid0, w0, mis0);
        fetch_row(rp1_base + (size_t) st * 210u, valid1, w1, mis1);
    };
    auto store_w = [&](int stg) {
        store_row(stg, hw, w0, mis0);
        store_row(stg, hw + 8, w1, mis1);
    };
    auto load_x = [&](int st, int stg) {
        for (int idx = tid; idx < total_x_halves; idx += NT) {
            const int half_b = idx & 1;
            const int lin_b = idx >> 1;
            const int bi = lin_b & 7;
            const int c = lin_b >> 3;
            const Q81Block* const xb = x_q8_1 + (size_t) c * (size_t) nb + st * 8 + bi;
            const uint32_t* const xqp = reinterpret_cast<const uint32_t*>(xb->qs) + half_b * 4;
            uint2* const dst = reinterpret_cast<uint2*>(&smem.pipe.xh[stg][bi][c][half_b * 16]);
            dst[0] = q6v_i8x4_to_f16x4(__ldg(xqp + 0));
            dst[1] = q6v_i8x4_to_f16x4(__ldg(xqp + 1));
            dst[2] = q6v_i8x4_to_f16x4(__ldg(xqp + 2));
            dst[3] = q6v_i8x4_to_f16x4(__ldg(xqp + 3));
            if (half_b == 0) smem.pipe.xd[stg][c][bi] = __low2float(__ldg(&xb->ds));
        }
    };

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int rg = warp & 1;
    const int half_n = warp >> 1;

    fetch_w(0);
    store_w(0);
    load_x(0, 0);
    __syncthreads();

    for (int st = 0; st < steps; ++st) {
        const int cur = st & 1;
        const int nxt = cur ^ 1;
        if (st + 1 < steps) fetch_w(st + 1);

        const uint32_t* const wr = &smem.pipe.w[cur][rg * 8 + tl][0];
        const float dw = __half2float(__ushort_as_half((uint16_t) (wr[52] & 0xFFFFu)));

        if constexpr (!WIDE_M) {
            const int qu = qp;
            const int bi = half_n * 4 + qu;
            q6v_mma_quarter<false>(wr, half_n, qu, dw,
                                   &smem.pipe.xh[cur][bi][tl][0],
                                   smem.pipe.xd[cur][c0][bi], smem.pipe.xd[cur][c0 + 1][bi],
                                   smem.pipe.xd[cur][c0 + 4][bi], smem.pipe.xd[cur][c0 + 5][bi],
                                   lane, acc0);
        } else {
            const int q_pair = qp & 1;
            const int col_off = (qp >> 1) * 8;
            const int bi0 = half_n * 4 + q_pair;
            const int bi1 = half_n * 4 + q_pair + 2;
            q6v_mma_quarter<false>(wr, half_n, q_pair, dw,
                                   &smem.pipe.xh[cur][bi0][col_off + tl][0],
                                   smem.pipe.xd[cur][col_off + c0][bi0], smem.pipe.xd[cur][col_off + c0 + 1][bi0],
                                   smem.pipe.xd[cur][col_off + c0 + 4][bi0], smem.pipe.xd[cur][col_off + c0 + 5][bi0],
                                   lane, acc0);
            q6v_mma_quarter<false>(wr, half_n, q_pair + 2, dw,
                                   &smem.pipe.xh[cur][bi1][col_off + tl][0],
                                   smem.pipe.xd[cur][col_off + c0][bi1], smem.pipe.xd[cur][col_off + c0 + 1][bi1],
                                   smem.pipe.xd[cur][col_off + c0 + 4][bi1], smem.pipe.xd[cur][col_off + c0 + 5][bi1],
                                   lane, acc1);
        }

        if (st + 1 < steps) {
            store_w(nxt);
            load_x(st + 1, nxt);
        }
        __syncthreads();
    }

    if constexpr (!WIDE_M) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        }
        if (qp == 0) {
            const int r0 = rg * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[half_n][r0][c0] = acc0[0];
            smem.out[half_n][r0][c0 + 1] = acc0[1];
            smem.out[half_n][r1][c0] = acc0[2];
            smem.out[half_n][r1][c0 + 1] = acc0[3];
            smem.out[half_n][r0][c0 + 4] = acc0[4];
            smem.out[half_n][r0][c0 + 5] = acc0[5];
            smem.out[half_n][r1][c0 + 4] = acc0[6];
            smem.out[half_n][r1][c0 + 5] = acc0[7];
        }
    } else {
        const int q_pair = qp & 1;
        const int col_off = (qp >> 1) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
            acc0[i] += acc1[i];
        }
        if (q_pair == 0) {
            const int r0 = rg * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[half_n][r0][col_off + c0] = acc0[0];
            smem.out[half_n][r0][col_off + c0 + 1] = acc0[1];
            smem.out[half_n][r1][col_off + c0] = acc0[2];
            smem.out[half_n][r1][col_off + c0 + 1] = acc0[3];
            smem.out[half_n][r0][col_off + c0 + 4] = acc0[4];
            smem.out[half_n][r0][col_off + c0 + 5] = acc0[5];
            smem.out[half_n][r1][col_off + c0 + 4] = acc0[6];
            smem.out[half_n][r1][col_off + c0 + 5] = acc0[7];
        }
    }
    __syncthreads();

    constexpr int total_out = 16 * MCAP;
    for (int idx = tid; idx < total_out; idx += NT) {
        const int r = idx / MCAP;
        const int c = idx % MCAP;
        if (c < ncols && row0 + r < seg_n_out) {
            y_base[(size_t) c * (size_t) seg_n_out + (size_t) (row0 + r)] = smem.out[0][r][c] + smem.out[1][r][c];
        }
    }
#else
    (void) plan; (void) x_q8_1; (void) n_in; (void) ncols;
    __trap();
#endif
}

bool device_is_sm70() {
    static int cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cache[dev] == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 7 && min == 0) {
            cache[dev] = 1;
        } else {
            cache[dev] = -1;
        }
    }
    return cache[dev] > 0;
}

int dec_q6k_mode() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DEC_Q6K_V70");
        if (e == nullptr || e[0] == 0) return 1;
        return std::atoi(e);
    }();
    return v;
}

int dec_q6k_br8_wide_max_n() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DEC_Q6K_V70_BR8_MAX_N");
        return (e != nullptr && e[0] != 0) ? std::atoi(e) : 2048;
    }();
    return v;
}

int pf_q6k_tile_override() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PF_Q6K_V70_TILE");
        return (e != nullptr && e[0] != 0) ? std::atoi(e) : 0;
    }();
    return v;
}

template <typename Fn>
void ensure_max_shared(Fn fn, int (&done)[16]) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !done[dev]) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done[dev] = 1;
    }
}

template <int BM, int BN, int WM, int WN, bool HAS_BETA, int MB>
void ensure_dyn_smem(int bytes) {
    static int done[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !done[dev]) {
        cudaFuncSetAttribute(q6k_volta_prefill_kernel<BM, BN, WM, WN, HAS_BETA, MB>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        done[dev] = 1;
    }
}

#endif  // !__HIPCC__

}  // namespace

bool q6k_volta_tc_supported() {
#if !defined(__HIPCC__)
    return device_is_sm70();
#else
    return false;
#endif
}

bool q6k_volta_prefill_enabled() {
#if !defined(__HIPCC__)
    static const bool env_on = [] {
        const char* e = std::getenv("STRATA_PF_Q6K_V70");
        return e == nullptr || e[0] == 0 || std::atoi(e) != 0;
    }();
    return env_on && device_is_sm70();
#else
    return false;
#endif
}

bool q6k_volta_prefill_should_use(int64_t T, int64_t N, int64_t K) {
#if !defined(__HIPCC__)
    if (!q6k_volta_prefill_enabled() || T < 32 || K < 256 || (K & 255) != 0) return false;
    static const int64_t max_t_override = [] {
        const char* e = std::getenv("STRATA_PF_Q6K_V70_MAX_T");
        return (e != nullptr && e[0] != 0) ? (int64_t) std::atoll(e) : (int64_t) 0;
    }();
    if (max_t_override > 0) return T <= max_t_override;
    // Measured on Tesla V100-SXM2 (sm_70): beats dequant_f16+cuBLAS by 1.47x-7.93x for N>=2560, T<=512.
    if (N >= 2560) return T <= 512;
    return false;
#else
    (void) T; (void) N; (void) K;
    return false;
#endif
}

bool q6k_volta_decode_enabled() {
#if !defined(__HIPCC__)
    return dec_q6k_mode() != 0 && device_is_sm70();
#else
    return false;
#endif
}

bool q6k_volta_decode_seg_enabled() {
#if !defined(__HIPCC__)
    return dec_q6k_mode() == 1 && device_is_sm70();
#else
    return false;
#endif
}

bool q6k_volta_decode_should_use_single(int ncols, int n_out) {
#if !defined(__HIPCC__)
    if (!q6k_volta_decode_enabled()) return false;
    if (ncols < 1 || ncols > 16 || n_out < 1024) return false;
    static const int env_min_t = [] {
        const char* e = std::getenv("STRATA_DEC_Q6K_V70_MIN_T");
        return (e != nullptr && e[0] != 0) ? std::max(1, std::atoi(e)) : 0;
    }();
    if (env_min_t > 0) return ncols >= env_min_t;
    // Measured on V100 vs IlQ6K (STRATA_SM70_TABLE=1):
    //   - N <= 4096 (GDN/QSA out 2560, etc.): beats/matches IL from M >= 2 (1.01-1.53x)
    //   - N > 4096 single (e.g. QSA q 12288 on side2_): beats/matches IL from M >= 5 (1.00-2.04x)
    return ncols >= (n_out > 4096 ? 5 : 2);
#else
    (void) ncols; (void) n_out;
    return false;
#endif
}

bool q6k_volta_prefill_gemm(const uint16_t* X_f16, const void* W_q6_k, float* Y,
                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                            void* stream) {
#if !defined(__HIPCC__)
    if (!device_is_sm70() || !X_f16 || !W_q6_k || !Y || !stream) return false;
    if (T < 32 || N < 1 || K < 256 || (K & 255) != 0) return false;
    if (((uintptr_t) X_f16 & 15u) != 0 || ((uintptr_t) W_q6_k & 1u) != 0) return false;

    const int64_t ldy_eff = ldy > 0 ? ldy : N;
    const auto* wb = static_cast<const uint8_t*>(W_q6_k);
    const auto s = static_cast<cudaStream_t>(stream);
    const bool has_beta = (beta != 0.0f);

    int tile = pf_q6k_tile_override();
    if (tile == 0) {
        if (T >= 128 && N >= 1024) tile = 3;
        else if (N >= 1024) tile = 2;
        else tile = 1;
    }

    auto launch = [&](auto bm_tag, auto bn_tag, auto wm_tag, auto wn_tag, auto mb_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int WM = decltype(wm_tag)::value;
        constexpr int WN = decltype(wn_tag)::value;
        constexpr int MB = decltype(mb_tag)::value;
        constexpr int smem_bytes = 2 * (BM + BN) * 8 * (int) sizeof(uint4);
        const unsigned grid = (unsigned) (((T + BM - 1) / BM) * ((N + BN - 1) / BN));
        if (has_beta) {
            if constexpr (smem_bytes > 48 * 1024) ensure_dyn_smem<BM, BN, WM, WN, true, MB>(smem_bytes);
            q6k_volta_prefill_kernel<BM, BN, WM, WN, true, MB><<<grid, WM * WN * 32, smem_bytes, s>>>(
                X_f16, wb, Y, T, N, K, ldy_eff, beta);
        } else {
            if constexpr (smem_bytes > 48 * 1024) ensure_dyn_smem<BM, BN, WM, WN, false, MB>(smem_bytes);
            q6k_volta_prefill_kernel<BM, BN, WM, WN, false, MB><<<grid, WM * WN * 32, smem_bytes, s>>>(
                X_f16, wb, Y, T, N, K, ldy_eff, 0.0f);
        }
    };

    if (tile == 3) {
        launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{},
               std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},
               std::integral_constant<int, 1>{});
    } else if (tile == 2) {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{},
               std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},
               std::integral_constant<int, 1>{});
    } else {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
               std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
               std::integral_constant<int, 2>{});
    }
    return true;
#else
    (void) X_f16; (void) W_q6_k; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}

bool q6k_volta_decode_seg(const Q6KVoltaSeg* segs, int n_segs, const void* x_q8_1,
                          int n_in, int ncols, void* stream) {
#if !defined(__HIPCC__)
    if (!device_is_sm70() || !segs || n_segs < 1 || n_segs > 4 || !x_q8_1 || !stream) return false;
    if (ncols < 1 || ncols > 16 || n_in < 256 || (n_in & 255) != 0) return false;

    bool align4_k512 = ((n_in & 511) == 0);
    int total_n = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!segs[i].w || !segs[i].y || segs[i].n_out < 1) return false;
        const uintptr_t p = reinterpret_cast<uintptr_t>(segs[i].w);
        if ((p & 1u) != 0) return false;
        if ((p & 3u) != 0) align4_k512 = false;
        total_n += segs[i].n_out;
    }

    const bool wide = (ncols > 8);
    // Measured on Tesla V100 (sm_70):
    //   - M <= 8: BR=8 (6 CTA/SM, 12.8 KB smem) beats BR=16 across all N (559-571 GB/s, 100% bitwise M=1..8).
    //   - M = 9..16: BR=8 for N <= 2048 (SH gate+up, QSA k+v: 1.88-2.00x); BR=16 k512 for N > 2048 (-1.0..-2.2 ms).
    const bool use_br8 = align4_k512 && (!wide || total_n <= dec_q6k_br8_wide_max_n());
    const int br = use_br8 ? 8 : 16;

    Q6KVoltaSegPlan plan{};
    plan.n_segs = n_segs;
    int total_blks = 0;
    for (int i = 0; i < n_segs; ++i) {
        total_blks += (segs[i].n_out + br - 1) / br;
        plan.seg_blk_end[i] = total_blks;
        plan.w[i] = static_cast<const uint8_t*>(segs[i].w);
        plan.y[i] = segs[i].y;
        plan.n_out[i] = segs[i].n_out;
    }

    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);

    if (use_br8) {
        if (wide) {
            static int d[16] = {};
            ensure_max_shared(q6k_volta_decode_seg_br8_kernel<true>, d);
            q6k_volta_decode_seg_br8_kernel<true><<<(unsigned) total_blks, 128, 0, s>>>(plan, xq, n_in, ncols);
        } else {
            static int d[16] = {};
            ensure_max_shared(q6k_volta_decode_seg_br8_kernel<false>, d);
            q6k_volta_decode_seg_br8_kernel<false><<<(unsigned) total_blks, 128, 0, s>>>(plan, xq, n_in, ncols);
        }
    } else if (align4_k512) {
        static int d[16] = {};
        ensure_max_shared(q6k_volta_decode_seg_br16_k512_kernel<true>, d);
        q6k_volta_decode_seg_br16_k512_kernel<true><<<(unsigned) total_blks, 128, 0, s>>>(plan, xq, n_in, ncols);
    } else {
        if (wide) {
            static int d[16] = {};
            ensure_max_shared(q6k_volta_decode_seg_br16_k256_kernel<true>, d);
            q6k_volta_decode_seg_br16_k256_kernel<true><<<(unsigned) total_blks, 128, 0, s>>>(plan, xq, n_in, ncols);
        } else {
            static int d[16] = {};
            ensure_max_shared(q6k_volta_decode_seg_br16_k256_kernel<false>, d);
            q6k_volta_decode_seg_br16_k256_kernel<false><<<(unsigned) total_blks, 128, 0, s>>>(plan, xq, n_in, ncols);
        }
    }
    return true;
#else
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) ncols; (void) stream;
    return false;
#endif
}

bool q6k_volta_decode_mmvq(const void* W_q6_k, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) {
    const Q6KVoltaSeg seg{W_q6_k, y, n_out};
    return q6k_volta_decode_seg(&seg, 1, x_q8_1, n_in, ncols, stream);
}

}  // namespace strata::kernels
