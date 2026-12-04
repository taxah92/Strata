// src/kernels/cuda/router_volta_tc.cu - Clean-room MIT Volta (sm_70) Fused FP16 Tensor Core Router + Top-10
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Two-stage stateless Volta (sm_70) mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 router for
// Flash-Next (n_embd = 2560, n_expert = 512, k = 10, n_tok = 1..8):
//   Stage 1 (router_gemm_v70_tc_kernel):
//     - 32 row-tiles (16 rows/CTA) x 10 K-splits (256 cols/CTA) = 320 CTAs (4.0 waves on 80 SMs).
//     - Single BK=256 tile per CTA (no K-loop), 128 threads/CTA (4 CTAs/SM), REG <= 63, STACK:0 LOCAL:0.
//     - Reads BF16 ffn_gate_inp.weight (and optional ffn_gate_inp_shexp.weight on tile 0) on the fly via
//       coalesced 128-bit uint4 loads -> 0 extra weight VRAM, no mutation of WeightTable.
//     - Converts BF16 -> FP16 in registers (lossless for all normal BF16 in [6.1e-5, 65504]).
//     - Supports 1-pass FP16 or 2-pass hi+lo FP16 activation splitting (default 2-pass: rel_l2 < 1e-6).
//   Stage 2 (router_reduce_top10_v70_kernel):
//     - T CTAs in parallel (1 CTA per token, 256 threads = 8 warps, 2 experts/thread, REG ~ 26).
//     - Deterministic 10-split sum, exact tie-breaking by lowest expert index (matching native_router.cu),
//       top-10-before-expf (only 10 expf instead of 512), optional logits_out and sh_g reduction.
//     - 100% stateless (no atomics, no threadfence, CUDA Graph replay safe).

#include "strata/kernels/router_volta_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int kNE = 512;
constexpr int kNEmbd = 2560;
constexpr int kTopK = 10;
constexpr int kMaxTok = 8;
constexpr int kRowTile = 16;
constexpr int kNumRowTiles = kNE / kRowTile;  // 32
constexpr int kSplitK = 10;                   // 2560 / 10 = 256 cols per split (1 tile per CTA)
constexpr int kBK = 256;

struct alignas(16) RouterV70Scratch {
    float part[kSplitK * kMaxTok * kNE];  // 10 * 8 * 512 * 4 = 163,840 B (hot in 6 MiB L2)
    float part_sh[kSplitK * kMaxTok];     // 10 * 8 * 4 = 320 B
};
static_assert(sizeof(RouterV70Scratch) == 164160);

#if !defined(__HIPCC__)

__device__ __forceinline__ float r_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    }
    return v;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) {
    const float f0 = __uint_as_float(u << 16);
    const float f1 = __uint_as_float(u & 0xffff0000u);
    const __half2 h2 = __float22half2_rn(make_float2(f0, f1));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi_f32(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void router_mma_m8n8k4(float (&d)[8], uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

template <int T, bool TWO_PASS>
__global__ void __launch_bounds__(128, 4)
router_gemm_v70_tc_kernel(const float* __restrict__ x, int64_t ldx,
                          const uint16_t* __restrict__ w_router,
                          const uint16_t* __restrict__ w_sgi,
                          bool do_sgi_flag,
                          RouterV70Scratch* __restrict__ scr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int S_STRIDE = kBK + 8;  // 264 halves (528 B): 16-B aligned, bank-conflict-free for s_X
    union SharedBuf {
        alignas(16) uint16_t s_W[kRowTile][S_STRIDE];  // 8,448 B
        float p_acc[4][8][kRowTile];                   // 2,048 B (reuses s_W after MMA)
    };
    __shared__ SharedBuf sh;
    __shared__ alignas(16) uint16_t s_X_hi[T][S_STRIDE];
    __shared__ alignas(16) uint16_t s_X_lo[TWO_PASS ? T : 1][TWO_PASS ? S_STRIDE : 1];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = (int) blockIdx.x;   // 0..31
    const int split = (int) blockIdx.y;  // 0..9
    const int r_base = tile * kRowTile;
    const int k_off = split * kBK;

    const bool do_sgi = (tile == 0) && do_sgi_flag && (w_sgi != nullptr);
    uint4 ws = make_uint4(0u, 0u, 0u, 0u);
    if (do_sgi) {
        ws = __ldg(reinterpret_cast<const uint4*>(w_sgi + k_off) + lane);
    }

    // 1. Coalesced load of X[0..T-1][k_off .. k_off+255] -> s_X_hi (+ s_X_lo)
    //    Also compute exact FP32 partial dot(x[tk], w_sgi) on tile == 0.
    for (int tk = warp; tk < T; tk += 4) {
        const float* x_ptr = x + (size_t) tk * (size_t) ldx + (size_t) k_off + (size_t) lane * 8u;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_ptr));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_ptr + 4));

        if (do_sgi) {
            float sh_acc = 0.0f;
            sh_acc = fmaf(bf16_lo_f32(ws.x), x0.x, sh_acc);
            sh_acc = fmaf(bf16_hi_f32(ws.x), x0.y, sh_acc);
            sh_acc = fmaf(bf16_lo_f32(ws.y), x0.z, sh_acc);
            sh_acc = fmaf(bf16_hi_f32(ws.y), x0.w, sh_acc);
            sh_acc = fmaf(bf16_lo_f32(ws.z), x1.x, sh_acc);
            sh_acc = fmaf(bf16_hi_f32(ws.z), x1.y, sh_acc);
            sh_acc = fmaf(bf16_lo_f32(ws.w), x1.z, sh_acc);
            sh_acc = fmaf(bf16_hi_f32(ws.w), x1.w, sh_acc);
            sh_acc = r_warp_sum(sh_acc);
            if (lane == 0) scr->part_sh[split * kMaxTok + tk] = sh_acc;
        }

        const __half2 h01 = __float22half2_rn(make_float2(x0.x, x0.y));
        const __half2 h23 = __float22half2_rn(make_float2(x0.z, x0.w));
        const __half2 h45 = __float22half2_rn(make_float2(x1.x, x1.y));
        const __half2 h67 = __float22half2_rn(make_float2(x1.z, x1.w));
        uint4 xh4;
        xh4.x = *reinterpret_cast<const uint32_t*>(&h01);
        xh4.y = *reinterpret_cast<const uint32_t*>(&h23);
        xh4.z = *reinterpret_cast<const uint32_t*>(&h45);
        xh4.w = *reinterpret_cast<const uint32_t*>(&h67);
        *reinterpret_cast<uint4*>(&s_X_hi[tk][lane * 8]) = xh4;

        if constexpr (TWO_PASS) {
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const float2 f45 = __half22float2(h45);
            const float2 f67 = __half22float2(h67);
            const __half2 l01 = __float22half2_rn(make_float2(x0.x - f01.x, x0.y - f01.y));
            const __half2 l23 = __float22half2_rn(make_float2(x0.z - f23.x, x0.w - f23.y));
            const __half2 l45 = __float22half2_rn(make_float2(x1.x - f45.x, x1.y - f45.y));
            const __half2 l67 = __float22half2_rn(make_float2(x1.z - f67.x, x1.w - f67.y));
            uint4 xl4;
            xl4.x = *reinterpret_cast<const uint32_t*>(&l01);
            xl4.y = *reinterpret_cast<const uint32_t*>(&l23);
            xl4.z = *reinterpret_cast<const uint32_t*>(&l45);
            xl4.w = *reinterpret_cast<const uint32_t*>(&l67);
            *reinterpret_cast<uint4*>(&s_X_lo[tk][lane * 8]) = xl4;
        }
    }

    // 2. Coalesced 128-bit load of 16 rows x 256 BF16 (4 uint4 per thread -> 4x MLP) + BF16->FP16
    const uint4 r0_w = __ldg(reinterpret_cast<const uint4*>(w_router + (size_t) (r_base + warp) * kNEmbd + k_off) + lane);
    const uint4 r1_w = __ldg(reinterpret_cast<const uint4*>(w_router + (size_t) (r_base + warp + 4) * kNEmbd + k_off) + lane);
    const uint4 r2_w = __ldg(reinterpret_cast<const uint4*>(w_router + (size_t) (r_base + warp + 8) * kNEmbd + k_off) + lane);
    const uint4 r3_w = __ldg(reinterpret_cast<const uint4*>(w_router + (size_t) (r_base + warp + 12) * kNEmbd + k_off) + lane);

    auto cvt4 = [](uint4 raw) -> uint4 {
        return make_uint4(bf16x2_to_f16x2(raw.x), bf16x2_to_f16x2(raw.y),
                          bf16x2_to_f16x2(raw.z), bf16x2_to_f16x2(raw.w));
    };
    *reinterpret_cast<uint4*>(&sh.s_W[warp][lane * 8]) = cvt4(r0_w);
    *reinterpret_cast<uint4*>(&sh.s_W[warp + 4][lane * 8]) = cvt4(r1_w);
    *reinterpret_cast<uint4*>(&sh.s_W[warp + 8][lane * 8]) = cvt4(r2_w);
    *reinterpret_cast<uint4*>(&sh.s_W[warp + 12][lane * 8]) = cvt4(r3_w);
    __syncthreads();

    // 3. Volta FP16 Tensor Core MMA: 4 warps split BK=256 (64 cols/warp, 32 cols/q_k -> 8 steps)
    const int q = (lane & 15) >> 2;
    const int q_row = q & 1;
    const int q_k = q >> 1;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int r0 = 8 * q_row + (gg & 1) + 4 * hh;
    const int r1 = r0 + 2;
    const int c0 = gg & 2;
    const int c1 = c0 + 1;
    const int c2 = c0 + 4;
    const int c3 = c0 + 5;

    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int k_start = warp * 64 + q_k * 32;
    const uint16_t* w_row = &sh.s_W[8 * q_row + tl][k_start];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 a_op = *reinterpret_cast<const uint2*>(w_row + 4 * s);
        const uint2 b_hi = (tl < T)
                               ? *reinterpret_cast<const uint2*>(&s_X_hi[tl][k_start + 4 * s])
                               : make_uint2(0u, 0u);
        router_mma_m8n8k4(d, a_op, b_hi);
        if constexpr (TWO_PASS) {
            const uint2 b_lo = (tl < T)
                                   ? *reinterpret_cast<const uint2*>(&s_X_lo[tl][k_start + 4 * s])
                                   : make_uint2(0u, 0u);
            router_mma_m8n8k4(d, a_op, b_lo);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(0xffffffffu, d[i], 8, 32);
    }

    __syncthreads();
    if (q_k == 0) {
        if (c0 < T) {
            sh.p_acc[warp][c0][r0] = d[0];
            sh.p_acc[warp][c0][r1] = d[2];
        }
        if (c1 < T) {
            sh.p_acc[warp][c1][r0] = d[1];
            sh.p_acc[warp][c1][r1] = d[3];
        }
        if constexpr (T > 4) {
            if (c2 < T) {
                sh.p_acc[warp][c2][r0] = d[4];
                sh.p_acc[warp][c2][r1] = d[6];
            }
            if (c3 < T) {
                sh.p_acc[warp][c3][r0] = d[5];
                sh.p_acc[warp][c3][r1] = d[7];
            }
        }
    }
    __syncthreads();

    if (tid < T * kRowTile) {
        const int tk = tid >> 4;
        const int r = tid & 15;
        const float sum = sh.p_acc[0][tk][r] + sh.p_acc[1][tk][r] + sh.p_acc[2][tk][r] + sh.p_acc[3][tk][r];
        scr->part[((size_t) split * T + (size_t) tk) * (size_t) kNE + (size_t) (r_base + r)] = sum;
    }
#else
    (void) x; (void) ldx; (void) w_router; (void) w_sgi; (void) do_sgi_flag; (void) scr;
    __trap();
#endif
}

__global__ void __launch_bounds__(256, 2)
router_reduce_top10_v70_kernel(const RouterV70Scratch* __restrict__ scr,
                               float* __restrict__ sh_g,
                               float* __restrict__ logits_out,
                               int32_t* __restrict__ ids,
                               float* __restrict__ weights,
                               int n_tok) {
    const int tk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (sh_g != nullptr && tid == 0) {
        float sg = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplitK; ++s) {
            sg += __ldg(scr->part_sh + s * kMaxTok + tk);
        }
        sh_g[tk] = sg;
    }

    float v0 = 0.0f;
    float v1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
        const size_t base = ((size_t) s * (size_t) n_tok + (size_t) tk) * (size_t) kNE;
        v0 += __ldg(scr->part + base + (size_t) tid);
        v1 += __ldg(scr->part + base + (size_t) (tid + 256));
    }
    if (logits_out != nullptr) {
        logits_out[(size_t) tk * (size_t) kNE + (size_t) tid] = v0;
        logits_out[(size_t) tk * (size_t) kNE + (size_t) (tid + 256)] = v1;
    }
    if (__isnanf(v0)) v0 = -FLT_MAX;
    if (__isnanf(v1)) v1 = -FLT_MAX;

    __shared__ float sw_val[8];
    __shared__ int sw_id[8];
    __shared__ int s_win_id;
    __shared__ float s_top_val[kTopK];

    for (int rank = 0; rank < kTopK; ++rank) {
        float best = v0;
        int eid = tid;
        if (v1 > best) {
            best = v1;
            eid = tid + 256;
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, eid, m, 32);
            if (o > best || (o == best && oi < eid)) {
                best = o;
                eid = oi;
            }
        }
        if (lane == 0) {
            sw_val[warp] = best;
            sw_id[warp] = eid;
        }
        __syncthreads();

        if (warp == 0) {
            float wb = (lane < 8) ? sw_val[lane] : -INFINITY;
            int wi = (lane < 8) ? sw_id[lane] : 1024;
#pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, wb, m, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, m, 32);
                if (o > wb || (o == wb && oi < wi)) {
                    wb = o;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_win_id = wi;
                s_top_val[rank] = wb;
                ids[(size_t) tk * (size_t) kTopK + (size_t) rank] = wi;
            }
        }
        __syncthreads();

        const int win = s_win_id;
        if (tid == win) v0 = -INFINITY;
        if (tid + 256 == win) v1 = -INFINITY;
    }

    if (warp == 0) {
        const float m0 = s_top_val[0];
        const float ev = (lane < kTopK) ? expf(s_top_val[lane] - m0) : 0.0f;
        const float es = fmaxf(r_warp_sum(ev), 6.103515625e-5f);
        if (lane < kTopK) weights[(size_t) tk * (size_t) kTopK + (size_t) lane] = ev / es;
    }
}

bool current_device_is_sm70() {
    static int cached[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        cached[dev] = (ok && ma == 7 && mi == 0) ? 2 : 1;
    }
    return cached[dev] == 2;
}

template <bool TWO_PASS>
void dispatch_gemm(const float* x, int64_t ldx, const uint16_t* w_router,
                   const uint16_t* w_sgi, bool do_sgi, RouterV70Scratch* scr,
                   int n_tok, cudaStream_t cs) {
    const dim3 grid(kNumRowTiles, kSplitK);
    const dim3 block(128);
    switch (n_tok) {
        case 1: router_gemm_v70_tc_kernel<1, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 2: router_gemm_v70_tc_kernel<2, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 3: router_gemm_v70_tc_kernel<3, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 4: router_gemm_v70_tc_kernel<4, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 5: router_gemm_v70_tc_kernel<5, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 6: router_gemm_v70_tc_kernel<6, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 7: router_gemm_v70_tc_kernel<7, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        case 8: router_gemm_v70_tc_kernel<8, TWO_PASS><<<grid, block, 0, cs>>>(x, ldx, w_router, w_sgi, do_sgi, scr); break;
        default: break;
    }
}

#endif  // !defined(__HIPCC__)

}  // namespace

bool router_v70_tc_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_ROUTER_V70_TC");
        return v == nullptr || v[0] != 0;
    }();
    return env_on && current_device_is_sm70();
#endif
}

int router_v70_tc_min_t() {
    static const int min_t = [] {
        const char* v = std::getenv("STRATA_ROUTER_V70_TC_MIN_T");
        if (v == nullptr || v[0] == '\0') return 7;
        const int x = std::atoi(v);
        return x < 1 ? 1 : (x > 8 ? 8 : x);
    }();
    return min_t;
}

bool router_v70_tc_two_pass() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_V70_TC_2PASS");
        return v == nullptr || v[0] != 0;
    }();
    return on;
}

size_t router_v70_tc_scratch_bytes() {
    return sizeof(RouterV70Scratch);
}

bool router_top10_v70_tc(const float* x, int64_t ldx, const uint16_t* w_router_bf16,
                         const uint16_t* w_sgi_bf16, float* sh_g, float* logits_out,
                         int32_t* ids, float* weights, void* scratch,
                         int64_t n_embd, int64_t n_expert, int k, int n_tok,
                         bool two_pass, void* stream) {
#if defined(__HIPCC__)
    (void) x; (void) ldx; (void) w_router_bf16; (void) w_sgi_bf16; (void) sh_g;
    (void) logits_out; (void) ids; (void) weights; (void) scratch;
    (void) n_embd; (void) n_expert; (void) k; (void) n_tok; (void) two_pass; (void) stream;
    return false;
#else
    if (!current_device_is_sm70()) return false;
    if (n_embd != kNEmbd || n_expert != kNE || k != kTopK || n_tok < 1 || n_tok > kMaxTok) return false;
    if (!x || !w_router_bf16 || !ids || !weights || !scratch || !stream) return false;
    if ((ldx & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w_router_bf16) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    const bool do_sgi = (w_sgi_bf16 != nullptr && sh_g != nullptr);
    if (do_sgi && (reinterpret_cast<uintptr_t>(w_sgi_bf16) & 15u) != 0) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* scr = static_cast<RouterV70Scratch*>(scratch);
    if (two_pass) {
        dispatch_gemm<true>(x, ldx, w_router_bf16, w_sgi_bf16, do_sgi, scr, n_tok, cs);
    } else {
        dispatch_gemm<false>(x, ldx, w_router_bf16, w_sgi_bf16, do_sgi, scr, n_tok, cs);
    }
    router_reduce_top10_v70_kernel<<<(unsigned) n_tok, 256, 0, cs>>>(
        scr, do_sgi ? sh_g : nullptr, logits_out, ids, weights, n_tok);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("router_top10_v70_tc launch: ") + cudaGetErrorString(err));
    }
    return true;
#endif
}

bool router_top10_v70_tc(const float* x, int64_t ldx, const uint16_t* w_router_bf16,
                         const uint16_t* w_sgi_bf16, float* sh_g, float* logits_out,
                         int32_t* ids, float* weights, void* scratch,
                         int64_t n_embd, int64_t n_expert, int k, int n_tok,
                         void* stream) {
    return router_top10_v70_tc(x, ldx, w_router_bf16, w_sgi_bf16, sh_g, logits_out,
                               ids, weights, scratch, n_embd, n_expert, k, n_tok,
                               router_v70_tc_two_pass(), stream);
}

}  // namespace strata::kernels
