#include "strata/kernels/mtp_volta_v70.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

constexpr int kQ4BlockBytes = 18;
constexpr int kHeadThreads = 256;   // 8 warps = 32 quarter-warps (8 threads/row) -> high HBM2 latency hiding on Volta
constexpr int kGemvThreads = 128;   // 4 warps = 16 quarter-warps (16 rows/CTA)
constexpr int kMaxHeadCtas = 240;   // 3 waves x 80 SMs on Volta GV100 (<= 256)
constexpr int kMaxHeadNb = 128;     // up to n_in = 4096
constexpr int kMaxGemvNb = 256;     // up to n_in = 8192 (covers o_proj n_in = 6144 = 192 blocks)

struct alignas(64) MtpTopV70Scratch {
    uint32_t counter;
    uint32_t pad[15];
    float m[kMaxHeadCtas];
    float l[kMaxHeadCtas];
    float v0[kMaxHeadCtas], v1[kMaxHeadCtas], v2[kMaxHeadCtas], v3[kMaxHeadCtas];
    int32_t i0[kMaxHeadCtas], i1[kMaxHeadCtas], i2[kMaxHeadCtas], i3[kMaxHeadCtas];
};

__device__ __forceinline__ bool v70_better(float vx, int ix, float vy, int iy) {
    return (vx > vy) || (vx == vy && ix < iy);
}

__device__ __forceinline__ void v70_top4_push(float& v0, int& i0, float& v1, int& i1,
                                              float& v2, int& i2, float& v3, int& i3,
                                              float x, int idx) {
    if (!(x == x)) return;
    if (!v70_better(x, idx, v3, i3)) return;
    if (idx == i0 || idx == i1 || idx == i2 || idx == i3) return;
    if (v70_better(x, idx, v0, i0)) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = v0; i1 = i0;
        v0 = x;  i0 = idx;
    } else if (v70_better(x, idx, v1, i1)) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = x;  i1 = idx;
    } else if (v70_better(x, idx, v2, i2)) {
        v3 = v2; i3 = i2;
        v2 = x;  i2 = idx;
    } else {
        v3 = x;  i3 = idx;
    }
}

__device__ __forceinline__ void v70_online_push(float& m, float& l, float x) {
    if (!(x == x)) return;
    if (l == 0.0f) {
        m = x;
        l = 1.0f;
    } else if (x > m) {
        l = l * __expf(m - x) + 1.0f;
        m = x;
    } else {
        l += __expf(x - m);
    }
}

__device__ __forceinline__ void v70_online_merge(float& m, float& l, float m2, float l2) {
    if (l2 == 0.0f) return;
    if (l == 0.0f) {
        m = m2;
        l = l2;
        return;
    }
    if (m2 > m) {
        l = l * __expf(m - m2) + l2;
        m = m2;
    } else {
        l += l2 * __expf(m2 - m);
    }
}

__device__ __forceinline__ void v70_warp_reduce(float& m, float& l,
                                                float& v0, int& i0, float& v1, int& i1,
                                                float& v2, int& i2, float& v3, int& i3,
                                                int start_offset) {
#pragma unroll
    for (int o = start_offset; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const float ol = __shfl_xor_sync(0xffffffffu, l, o);
        v70_online_merge(m, l, om, ol);
        const float ov0 = __shfl_xor_sync(0xffffffffu, v0, o);
        const int   oi0 = __shfl_xor_sync(0xffffffffu, i0, o);
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const int   oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const int   oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        const float ov3 = __shfl_xor_sync(0xffffffffu, v3, o);
        const int   oi3 = __shfl_xor_sync(0xffffffffu, i3, o);
        v70_top4_push(v0, i0, v1, i1, v2, i2, v3, i3, ov0, oi0);
        v70_top4_push(v0, i0, v1, i1, v2, i2, v3, i3, ov1, oi1);
        v70_top4_push(v0, i0, v1, i1, v2, i2, v3, i3, ov2, oi2);
        v70_top4_push(v0, i0, v1, i1, v2, i2, v3, i3, ov3, oi3);
    }
}

// Divergence-free paired Q4_0 dot: reads 2 consecutive Q4_0 blocks (36 bytes = 9 aligned uint32) with 0 branches.
// Requires 4-byte aligned ptr (guaranteed when row_bytes is a multiple of 4, i.e. nb is even).
__device__ __forceinline__ float q4_pair_dot_ldg(const uint8_t* __restrict__ ptr,
                                                 const int* __restrict__ xq0, float xd0, float xs8_0,
                                                 const int* __restrict__ xq1, float xd1, float xs8_1) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    const uint32_t u0 = __ldg(p + 0);
    const uint32_t u1 = __ldg(p + 1);
    const uint32_t u2 = __ldg(p + 2);
    const uint32_t u3 = __ldg(p + 3);
    const uint32_t u4 = __ldg(p + 4);

    const uint32_t v0 = __byte_perm(u0, u1, 0x5432);
    const uint32_t v1 = __byte_perm(u1, u2, 0x5432);
    const uint32_t v2 = __byte_perm(u2, u3, 0x5432);
    const uint32_t v3 = __byte_perm(u3, u4, 0x5432);

    int s0 = 0;
    s0 = __dp4a((int) (v0 & 0x0f0f0f0fu), xq0[0], s0);
    s0 = __dp4a((int) ((v0 >> 4) & 0x0f0f0f0fu), xq0[4], s0);
    s0 = __dp4a((int) (v1 & 0x0f0f0f0fu), xq0[1], s0);
    s0 = __dp4a((int) ((v1 >> 4) & 0x0f0f0f0fu), xq0[5], s0);
    s0 = __dp4a((int) (v2 & 0x0f0f0f0fu), xq0[2], s0);
    s0 = __dp4a((int) ((v2 >> 4) & 0x0f0f0f0fu), xq0[6], s0);
    s0 = __dp4a((int) (v3 & 0x0f0f0f0fu), xq0[3], s0);
    s0 = __dp4a((int) ((v3 >> 4) & 0x0f0f0f0fu), xq0[7], s0);
    const float d0 = __half2float(__ushort_as_half((uint16_t) (u0 & 0xffffu)));
    const float acc0 = d0 * fmaf((float) s0, xd0, xs8_0);

    const uint32_t u5 = __ldg(p + 5);
    const uint32_t u6 = __ldg(p + 6);
    const uint32_t u7 = __ldg(p + 7);
    const uint32_t u8 = __ldg(p + 8);

    int s1 = 0;
    s1 = __dp4a((int) (u5 & 0x0f0f0f0fu), xq1[0], s1);
    s1 = __dp4a((int) ((u5 >> 4) & 0x0f0f0f0fu), xq1[4], s1);
    s1 = __dp4a((int) (u6 & 0x0f0f0f0fu), xq1[1], s1);
    s1 = __dp4a((int) ((u6 >> 4) & 0x0f0f0f0fu), xq1[5], s1);
    s1 = __dp4a((int) (u7 & 0x0f0f0f0fu), xq1[2], s1);
    s1 = __dp4a((int) ((u7 >> 4) & 0x0f0f0f0fu), xq1[6], s1);
    s1 = __dp4a((int) (u8 & 0x0f0f0f0fu), xq1[3], s1);
    s1 = __dp4a((int) ((u8 >> 4) & 0x0f0f0f0fu), xq1[7], s1);
    const float d1 = __half2float(__ushort_as_half((uint16_t) (u4 >> 16)));
    return fmaf(d1, fmaf((float) s1, xd1, xs8_1), acc0);
}

__device__ __forceinline__ float qwarp_sum8(float v, int lane) {
    const unsigned mask = 0xffu << (lane & 24);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
    return v;
}

template <int MAX_NB, int NTHREADS>
__device__ __forceinline__ void load_x_smem(const Q81Block* __restrict__ x, int nb, int tid,
                                            int (&sx_q)[MAX_NB][8], float (&sx_d)[MAX_NB], float (&sx_s8)[MAX_NB]) {
    for (int b = tid; b < nb; b += NTHREADS) {
        const Q81Block& xb = x[b];
        const float2 ds = __half22float2(__ldg(&xb.ds));
        sx_d[b] = ds.x;
        sx_s8[b] = -8.0f * ds.y;
        const int* qsrc = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) sx_q[b][k] = __ldg(qsrc + k);
    }
}

__global__ void __launch_bounds__(kHeadThreads, 3) mtp_dhead_q4_topk_v70_kernel(
    const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
    int nb, int n_vocab, int per_block,
    const int32_t* __restrict__ dvocab,
    const float* __restrict__ R_src, int64_t R_stride, const int32_t* __restrict__ row_dev,
    float* __restrict__ R_dst, int32_t* __restrict__ tok_dst,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
    int32_t* m_out, float* m_prob,
    int32_t* __restrict__ top4_ids, float* __restrict__ top4_probs,
    int step_j, MtpTopV70Scratch* __restrict__ scr) {

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qw = tid >> 3;        // 0..31 quarter-warp index in CTA (32 rows per step)
    const int lane8 = tid & 7;      // 0..7 lane in quarter-warp
    const int bidx = (int) blockIdx.x;
    const int ncta = (int) gridDim.x;

    __shared__ int sx_q[kMaxHeadNb][8];
    __shared__ float sx_d[kMaxHeadNb];
    __shared__ float sx_s8[kMaxHeadNb];
    load_x_smem<kMaxHeadNb, kHeadThreads>(x, nb, tid, sx_q, sx_d, sx_s8);
    __syncthreads();

    const int row_lo = bidx * per_block;
    const int row_hi = min(n_vocab, row_lo + per_block);
    const size_t row_bytes = (size_t) nb * kQ4BlockBytes;
    const int npairs = nb >> 1;

    const float ninf = __int_as_float(0xff800000);
    float m = ninf, lsum = 0.0f;
    float v0 = ninf, v1 = ninf, v2 = ninf, v3 = ninf;
    int i0 = n_vocab + qw, i1 = n_vocab + 32 + qw, i2 = n_vocab + 64 + qw, i3 = n_vocab + 96 + qw;

    for (int r = row_lo + qw; r < row_hi; r += 32) {
        const uint8_t* rptr = w + (size_t) r * row_bytes;
        float acc = 0.0f;
        for (int p = lane8; p < npairs; p += 8) {
            const int b0 = p << 1;
            acc += q4_pair_dot_ldg(rptr + (size_t) b0 * kQ4BlockBytes,
                                   sx_q[b0], sx_d[b0], sx_s8[b0],
                                   sx_q[b0 + 1], sx_d[b0 + 1], sx_s8[b0 + 1]);
        }
        acc = qwarp_sum8(acc, lane);
        if (lane8 == 0) {
            v70_online_push(m, lsum, acc);
            v70_top4_push(v0, i0, v1, i1, v2, i2, v3, i3, acc, r);
        }
    }

    // Reduce 32 quarter-warp leaders within this CTA (warp 0 loads all 32 slots directly!)
    __shared__ float sm[32], sl[32];
    __shared__ float sv0[32], sv1[32], sv2[32], sv3[32];
    __shared__ int   si0[32], si1[32], si2[32], si3[32];
    if (lane8 == 0) {
        sm[qw] = m; sl[qw] = lsum;
        sv0[qw] = v0; si0[qw] = i0;
        sv1[qw] = v1; si1[qw] = i1;
        sv2[qw] = v2; si2[qw] = i2;
        sv3[qw] = v3; si3[qw] = i3;
    }
    __syncthreads();

    __shared__ bool last;
    if (warp == 0) {
        m = sm[lane]; lsum = sl[lane];
        v0 = sv0[lane]; i0 = si0[lane];
        v1 = sv1[lane]; i1 = si1[lane];
        v2 = sv2[lane]; i2 = si2[lane];
        v3 = sv3[lane]; i3 = si3[lane];
        v70_warp_reduce(m, lsum, v0, i0, v1, i1, v2, i2, v3, i3, 16);
        if (lane == 0) {
            scr->m[bidx] = m; scr->l[bidx] = lsum;
            scr->v0[bidx] = v0; scr->i0[bidx] = i0;
            scr->v1[bidx] = v1; scr->i1[bidx] = i1;
            scr->v2[bidx] = v2; scr->i2[bidx] = i2;
            scr->v3[bidx] = v3; scr->i3[bidx] = i3;
            __threadfence();
            last = (atomicAdd(&scr->counter, 1u) == (unsigned) (ncta - 1));
        }
    }
    __syncthreads();
    if (!last) return;

    __threadfence();
    if (R_src != nullptr && R_dst != nullptr && R_stride > 0) {
        const int rsrc = row_dev ? *row_dev : 0;
        const float* src_row = R_src + (size_t) rsrc * (size_t) R_stride;
        if (((R_stride & 3) == 0) && ((((uintptr_t) src_row) & 15u) == 0) && ((((uintptr_t) R_dst) & 15u) == 0)) {
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            const int64_t n4 = R_stride >> 2;
            for (int64_t k = tid; k < n4; k += kHeadThreads) d4[k] = s4[k];
        } else {
            for (int64_t k = tid; k < R_stride; k += kHeadThreads) R_dst[k] = src_row[k];
        }
    }

    // Final merge across ncta <= 240 blocks using all 256 threads (1 block per thread!)
    if (tid < ncta) {
        m = ((volatile const float*) scr->m)[tid];
        lsum = ((volatile const float*) scr->l)[tid];
        v0 = ((volatile const float*) scr->v0)[tid]; i0 = ((volatile const int32_t*) scr->i0)[tid];
        v1 = ((volatile const float*) scr->v1)[tid]; i1 = ((volatile const int32_t*) scr->i1)[tid];
        v2 = ((volatile const float*) scr->v2)[tid]; i2 = ((volatile const int32_t*) scr->i2)[tid];
        v3 = ((volatile const float*) scr->v3)[tid]; i3 = ((volatile const int32_t*) scr->i3)[tid];
    } else {
        m = ninf; lsum = 0.0f;
        v0 = ninf; v1 = ninf; v2 = ninf; v3 = ninf;
        i0 = n_vocab + 256 + tid; i1 = n_vocab + 512 + tid;
        i2 = n_vocab + 768 + tid; i3 = n_vocab + 1024 + tid;
    }

    v70_warp_reduce(m, lsum, v0, i0, v1, i1, v2, i2, v3, i3, 16);
    if (lane == 0) {
        sm[warp] = m; sl[warp] = lsum;
        sv0[warp] = v0; si0[warp] = i0;
        sv1[warp] = v1; si1[warp] = i1;
        sv2[warp] = v2; si2[warp] = i2;
        sv3[warp] = v3; si3[warp] = i3;
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < 8) {
            m = sm[lane]; lsum = sl[lane];
            v0 = sv0[lane]; i0 = si0[lane];
            v1 = sv1[lane]; i1 = si1[lane];
            v2 = sv2[lane]; i2 = si2[lane];
            v3 = sv3[lane]; i3 = si3[lane];
        } else {
            m = ninf; lsum = 0.0f;
            v0 = ninf; v1 = ninf; v2 = ninf; v3 = ninf;
            i0 = n_vocab + 1300 + lane; i1 = n_vocab + 1340 + lane;
            i2 = n_vocab + 1380 + lane; i3 = n_vocab + 1420 + lane;
        }
        v70_warp_reduce(m, lsum, v0, i0, v1, i1, v2, i2, v3, i3, 4);
        if (lane == 0) {
            const float M_tot = m;
            const float L_tot = lsum;
            const float invL = L_tot > 0.0f ? (1.0f / L_tot) : 0.0f;
            const int r0 = i0, r1 = i1, r2 = i2, r3 = i3;
            const int32_t t0 = (r0 >= 0 && r0 < n_vocab) ? (dvocab ? dvocab[r0] : r0) : 0;
            const int32_t t1 = (r1 >= 0 && r1 < n_vocab) ? (dvocab ? dvocab[r1] : r1) : -1;
            const int32_t t2 = (r2 >= 0 && r2 < n_vocab) ? (dvocab ? dvocab[r2] : r2) : -1;
            const int32_t t3 = (r3 >= 0 && r3 < n_vocab) ? (dvocab ? dvocab[r3] : r3) : -1;
            const float p0 = (r0 >= 0 && r0 < n_vocab && invL > 0.0f) ? (__expf(v0 - M_tot) * invL) : 0.0f;
            const float p1 = (r1 >= 0 && r1 < n_vocab && invL > 0.0f) ? (__expf(v1 - M_tot) * invL) : 0.0f;
            const float p2 = (r2 >= 0 && r2 < n_vocab && invL > 0.0f) ? (__expf(v2 - M_tot) * invL) : 0.0f;
            const float p3 = (r3 >= 0 && r3 < n_vocab && invL > 0.0f) ? (__expf(v3 - M_tot) * invL) : 0.0f;

            if (out_ids != nullptr) out_ids[0] = t0;
            if (out_probs != nullptr) out_probs[0] = p0;
            if (tok_dst != nullptr) *tok_dst = t0;
            if (top4_ids != nullptr) {
                const int base = step_j * 4;
                top4_ids[base + 0] = t0;
                top4_ids[base + 1] = t1;
                top4_ids[base + 2] = t2;
                top4_ids[base + 3] = t3;
            }
            if (top4_probs != nullptr) {
                const int base = step_j * 4;
                top4_probs[base + 0] = p0;
                top4_probs[base + 1] = p1;
                top4_probs[base + 2] = p2;
                top4_probs[base + 3] = p3;
            }
            if (m_prob != nullptr) ((volatile float*) m_prob)[step_j] = p0;
            if (m_out != nullptr) {
                __threadfence_system();
                ((volatile int32_t*) m_out)[step_j] = t0;
            }
            scr->counter = 0;
        }
    }
}

// Fast divergence-free Volta Q4_0 GEMV for T=1 dense projections (16 rows per CTA, 8 threads/row)
template <int MAX_NB>
__global__ void __launch_bounds__(kGemvThreads, 8) mtp_q4_gemv_v70_kernel(
    const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nb, int n_out) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int qw = tid >> 3;      // 0..15
    const int lane8 = tid & 7;    // 0..7
    const int row = (int) blockIdx.x * 16 + qw;

    __shared__ int sx_q[MAX_NB][8];
    __shared__ float sx_d[MAX_NB];
    __shared__ float sx_s8[MAX_NB];
    load_x_smem<MAX_NB, kGemvThreads>(x, nb, tid, sx_q, sx_d, sx_s8);
    __syncthreads();

    if (row >= n_out) return;
    const uint8_t* rptr = w + (size_t) row * (size_t) nb * kQ4BlockBytes;
    const int npairs = nb >> 1;
    float acc = 0.0f;
    for (int p = lane8; p < npairs; p += 8) {
        const int b0 = p << 1;
        acc += q4_pair_dot_ldg(rptr + (size_t) b0 * kQ4BlockBytes,
                               sx_q[b0], sx_d[b0], sx_s8[b0],
                               sx_q[b0 + 1], sx_d[b0 + 1], sx_s8[b0 + 1]);
    }
    acc = qwarp_sum8(acc, lane);
    if (lane8 == 0) y[row] = acc;
}

// Dual Q4_0 GEMV sharing x_q8_1 (e.g. k_proj + v_proj in one launch)
template <int MAX_NB>
__global__ void __launch_bounds__(kGemvThreads, 8) mtp_q4_gemv_dual_v70_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int n_out0, int blocks0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n_out1,
    const Q81Block* __restrict__ x, int nb) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int qw = tid >> 3;
    const int lane8 = tid & 7;
    const int bidx = (int) blockIdx.x;
    const bool is_second = (bidx >= blocks0);
    const int local_b = is_second ? (bidx - blocks0) : bidx;
    const int row = local_b * 16 + qw;
    const int n_out = is_second ? n_out1 : n_out0;
    const uint8_t* w = is_second ? w1 : w0;
    float* y = is_second ? y1 : y0;

    __shared__ int sx_q[MAX_NB][8];
    __shared__ float sx_d[MAX_NB];
    __shared__ float sx_s8[MAX_NB];
    load_x_smem<MAX_NB, kGemvThreads>(x, nb, tid, sx_q, sx_d, sx_s8);
    __syncthreads();

    if (row >= n_out) return;
    const uint8_t* rptr = w + (size_t) row * (size_t) nb * kQ4BlockBytes;
    const int npairs = nb >> 1;
    float acc = 0.0f;
    for (int p = lane8; p < npairs; p += 8) {
        const int b0 = p << 1;
        acc += q4_pair_dot_ldg(rptr + (size_t) b0 * kQ4BlockBytes,
                               sx_q[b0], sx_d[b0], sx_s8[b0],
                               sx_q[b0 + 1], sx_d[b0 + 1], sx_s8[b0 + 1]);
    }
    acc = qwarp_sum8(acc, lane);
    if (lane8 == 0) y[row] = acc;
}


void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

bool mtp_v70_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_MTP_V70");
        if (e != nullptr && *e != 0) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

uint64_t mtp_dhead_q4_topk_v70_scratch_bytes() {
    return sizeof(MtpTopV70Scratch);
}

bool mtp_dhead_q4_topk_v70(
    const void* w_q4, const void* x_q8_1, int n_in, int n_vocab,
    const int32_t* dvocab, const float* R_src, int64_t R_stride, const int32_t* row_dev,
    float* R_dst, int32_t* tok_dst, int32_t* out_ids, float* out_probs,
    int32_t* m_out, float* m_prob, int32_t* top4_ids, float* top4_probs,
    int step_j, void* scratch, void* stream, int variant) {
    if (w_q4 == nullptr || x_q8_1 == nullptr || scratch == nullptr) return false;
    if (n_in <= 0 || (n_in % 64) != 0 || n_vocab <= 0) return false;
    if ((((uintptr_t) w_q4) & 3u) != 0u) return false;
    const int nb = n_in / 32;
    if (nb > kMaxHeadNb) return false;

    int ncta = std::min(kMaxHeadCtas, std::max(1, (n_vocab + 127) / 128));
    int per_block = ((n_vocab + ncta - 1) / ncta + 31) & ~31;
    ncta = std::max(1, (n_vocab + per_block - 1) / per_block);

    (void) variant;
    mtp_dhead_q4_topk_v70_kernel<<<dim3((unsigned) ncta), kHeadThreads, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) w_q4, (const Q81Block*) x_q8_1, nb, n_vocab, per_block,
        dvocab, R_src, R_stride, row_dev, R_dst, tok_dst, out_ids, out_probs,
        m_out, m_prob, top4_ids, top4_probs, step_j, (MtpTopV70Scratch*) scratch);
    check_cuda("mtp_dhead_q4_topk_v70");
    return true;
}

bool mtp_q4_gemv_v70(
    const void* w_q4, const void* x_q8_1, float* y, int n_in, int n_out, void* stream, int variant) {
    (void) variant;
    if (w_q4 == nullptr || x_q8_1 == nullptr || y == nullptr) return false;
    if (n_in <= 0 || (n_in % 64) != 0 || n_out <= 0) return false;
    if ((((uintptr_t) w_q4) & 3u) != 0u) return false;
    const int nb = n_in / 32;
    if (nb > kMaxGemvNb) return false;

    const unsigned blocks = (unsigned) ((n_out + 15) / 16);
    if (nb <= kMaxHeadNb) {
        mtp_q4_gemv_v70_kernel<kMaxHeadNb><<<blocks, kGemvThreads, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) w_q4, (const Q81Block*) x_q8_1, y, nb, n_out);
    } else {
        mtp_q4_gemv_v70_kernel<kMaxGemvNb><<<blocks, kGemvThreads, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) w_q4, (const Q81Block*) x_q8_1, y, nb, n_out);
    }
    check_cuda("mtp_q4_gemv_v70");
    return true;
}

bool mtp_q4_gemv_dual_v70(
    const void* w0_q4, float* y0, int n_out0,
    const void* w1_q4, float* y1, int n_out1,
    const void* x_q8_1, int n_in, void* stream, int variant) {
    (void) variant;
    if (w0_q4 == nullptr || y0 == nullptr || w1_q4 == nullptr || y1 == nullptr || x_q8_1 == nullptr) return false;
    if (n_in <= 0 || (n_in % 64) != 0 || n_out0 <= 0 || n_out1 <= 0) return false;
    if ((((uintptr_t) w0_q4) & 3u) != 0u || (((uintptr_t) w1_q4) & 3u) != 0u) return false;
    const int nb = n_in / 32;
    if (nb > kMaxHeadNb) return false;

    const int b0 = (n_out0 + 15) / 16;
    const int b1 = (n_out1 + 15) / 16;
    mtp_q4_gemv_dual_v70_kernel<kMaxHeadNb><<<(unsigned) (b0 + b1), kGemvThreads, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) w0_q4, y0, n_out0, b0,
        (const uint8_t*) w1_q4, y1, n_out1,
        (const Q81Block*) x_q8_1, nb);
    check_cuda("mtp_q4_gemv_dual_v70");
    return true;
}

}  // namespace strata::kernels
