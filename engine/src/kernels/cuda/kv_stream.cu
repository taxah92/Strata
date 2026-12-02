// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

template <int PS_SHIFT>
__device__ __forceinline__ void resolve_v70_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                                 const int32_t* __restrict__ steps, int n_q, int cap,
                                                 int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = __ldg(steps + q * kStepCount + kStepWidth);
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int cell = __ldg(qi + i);
            const int b = PS_SHIFT > 0 ? (cell >> PS_SHIFT) : (cell / page_size);
            if (i > 0) {
                const int prev = __ldg(qi + i - 1);
                const int bp = PS_SHIFT > 0 ? (prev >> PS_SHIFT) : (prev / page_size);
                if (bp == b) continue;
            }
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                if (m.slot_stamp[sl] != epoch) {
                    m.slot_stamp[sl] = epoch;
                    m.slot_ref[sl] = 1;
                }
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    // 2. one victim per miss: clock sweep from hand (no 64-bit modulo; n >= RT is checked on host).
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        int j = hand + threadIdx.x;
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

template <int PS_SHIFT>
__global__ void __launch_bounds__(RT) resolve_kernel_v70(KvStreamMap m, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int n_q, int cap,
                                                         int page_size) {
    resolve_v70_body<PS_SHIFT>(m, ids, steps, n_q, cap, page_size);
}

// Flat zero-spill copy kernels (PR 3.3c): scalar pointer args avoid the STACK:88 local spill of `Runs` array
// indexing, and map all runs of a missed block onto one parallel 256-thread uint4 PCIe burst.
constexpr int CT = 256;

__global__ void __launch_bounds__(CT)
copy_2run_kernel(KvStreamMap m, const uint4* __restrict__ s0, uint4* __restrict__ d0, int n0,
                 const uint4* __restrict__ s1, uint4* __restrict__ d1, int n1) {
    const int need = __ldg(m.ctl + 2);
    if (blockIdx.x >= need) return;
    const int total = n0 + n1;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = __ldg(m.miss_block + k), sl = __ldg(m.miss_slot + k);
        for (int i = threadIdx.x; i < total; i += CT) {
            if (i < n0) d0[sl * n0 + i] = s0[b * n0 + i];
            else { const int j = i - n0; d1[sl * n1 + j] = s1[b * n1 + j]; }
        }
    }
}

__global__ void __launch_bounds__(CT)
copy_3run_kernel(KvStreamMap m, const uint4* __restrict__ s0, uint4* __restrict__ d0, int n0,
                 const uint4* __restrict__ s1, uint4* __restrict__ d1, int n1,
                 const uint4* __restrict__ s2, uint4* __restrict__ d2, int n2) {
    const int need = __ldg(m.ctl + 2);
    if (blockIdx.x >= need) return;
    const int n01 = n0 + n1;
    const int total = n01 + n2;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = __ldg(m.miss_block + k), sl = __ldg(m.miss_slot + k);
        for (int i = threadIdx.x; i < total; i += CT) {
            if (i < n0) d0[sl * n0 + i] = s0[b * n0 + i];
            else if (i < n01) { const int j = i - n0; d1[sl * n1 + j] = s1[b * n1 + j]; }
            else { const int j = i - n01; d2[sl * n2 + j] = s2[b * n2 + j]; }
        }
    }
}

__global__ void __launch_bounds__(CT)
copy_4run_kernel(KvStreamMap m, const uint4* __restrict__ s0, uint4* __restrict__ d0, int n0,
                 const uint4* __restrict__ s1, uint4* __restrict__ d1, int n1,
                 const uint4* __restrict__ s2, uint4* __restrict__ d2, int n2,
                 const uint4* __restrict__ s3, uint4* __restrict__ d3, int n3) {
    const int need = __ldg(m.ctl + 2);
    if (blockIdx.x >= need) return;
    const int n01 = n0 + n1, n012 = n01 + n2, total = n012 + n3;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = __ldg(m.miss_block + k), sl = __ldg(m.miss_slot + k);
        for (int i = threadIdx.x; i < total; i += CT) {
            if (i < n0) d0[sl * n0 + i] = s0[b * n0 + i];
            else if (i < n01) { const int j = i - n0; d1[sl * n1 + j] = s1[b * n1 + j]; }
            else if (i < n012) { const int j = i - n01; d2[sl * n2 + j] = s2[b * n2 + j]; }
            else { const int j = i - n012; d3[sl * n3 + j] = s3[b * n3 + j]; }
        }
    }
}

bool kv_stream_v70_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KV_STREAM_V70");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body(m, ids, steps, n_q, cap, page_size);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// PR 7.2: Zero-spill Volta group resolve & 256-thread flat uint4 copy kernels for multi-slot KV streaming.
template <int PS_SHIFT>
__global__ void __launch_bounds__(RT) resolve_groups_v70_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                                const int32_t* __restrict__ steps, int cap,
                                                                int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_v70_body<PS_SHIFT>(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

__global__ void __launch_bounds__(CT) copy_groups_v70_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = __ldg(cg.ctl[g] + 2);
    if (blockIdx.x >= (unsigned) need) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const int rn = cg.runs[g].n;
    const uint4* s0 = reinterpret_cast<const uint4*>(cg.runs[g].src[0]);
    uint4* d0 = reinterpret_cast<uint4*>(cg.runs[g].dst[0]);
    const int n0 = (int) (cg.runs[g].len[0] / 16);
    const uint4* s1 = rn > 1 ? reinterpret_cast<const uint4*>(cg.runs[g].src[1]) : nullptr;
    uint4* d1 = rn > 1 ? reinterpret_cast<uint4*>(cg.runs[g].dst[1]) : nullptr;
    const int n1 = rn > 1 ? (int) (cg.runs[g].len[1] / 16) : 0;
    const uint4* s2 = rn > 2 ? reinterpret_cast<const uint4*>(cg.runs[g].src[2]) : nullptr;
    uint4* d2 = rn > 2 ? reinterpret_cast<uint4*>(cg.runs[g].dst[2]) : nullptr;
    const int n2 = rn > 2 ? (int) (cg.runs[g].len[2] / 16) : 0;
    const uint4* s3 = rn > 3 ? reinterpret_cast<const uint4*>(cg.runs[g].src[3]) : nullptr;
    uint4* d3 = rn > 3 ? reinterpret_cast<uint4*>(cg.runs[g].dst[3]) : nullptr;
    const int n3 = rn > 3 ? (int) (cg.runs[g].len[3] / 16) : 0;
    const int n01 = n0 + n1, n012 = n01 + n2, total = n012 + n3;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = __ldg(miss_block + k), sl = __ldg(miss_slot + k);
        for (int i = threadIdx.x; i < total; i += CT) {
            if (i < n0) d0[sl * n0 + i] = s0[b * n0 + i];
            else if (i < n01) { const int j = i - n0; d1[sl * n1 + j] = s1[b * n1 + j]; }
            else if (i < n012) { const int j = i - n01; d2[sl * n2 + j] = s2[b * n2 + j]; }
            else { const int j = i - n012; d3[sl * n3 + j] = s3[b * n3 + j]; }
        }
    }
}

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (kv_stream_v70_on()) {
        if (s.page_size == 4)
            resolve_kernel_v70<2><<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
        else
            resolve_kernel_v70<0><<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
        check("resolve");
        const Runs r = runs_of(slots, host, fmt, s);
        if (r.n == 3)
            copy_3run_kernel<<<96, CT, 0, (cudaStream_t) stream>>>(
                m, reinterpret_cast<const uint4*>(r.src[0]), reinterpret_cast<uint4*>(r.dst[0]), r.len[0] / 16,
                reinterpret_cast<const uint4*>(r.src[1]), reinterpret_cast<uint4*>(r.dst[1]), r.len[1] / 16,
                reinterpret_cast<const uint4*>(r.src[2]), reinterpret_cast<uint4*>(r.dst[2]), r.len[2] / 16);
        else if (r.n == 4)
            copy_4run_kernel<<<96, CT, 0, (cudaStream_t) stream>>>(
                m, reinterpret_cast<const uint4*>(r.src[0]), reinterpret_cast<uint4*>(r.dst[0]), r.len[0] / 16,
                reinterpret_cast<const uint4*>(r.src[1]), reinterpret_cast<uint4*>(r.dst[1]), r.len[1] / 16,
                reinterpret_cast<const uint4*>(r.src[2]), reinterpret_cast<uint4*>(r.dst[2]), r.len[2] / 16,
                reinterpret_cast<const uint4*>(r.src[3]), reinterpret_cast<uint4*>(r.dst[3]), r.len[3] / 16);
        else
            copy_2run_kernel<<<96, CT, 0, (cudaStream_t) stream>>>(
                m, reinterpret_cast<const uint4*>(r.src[0]), reinterpret_cast<uint4*>(r.dst[0]), r.len[0] / 16,
                reinterpret_cast<const uint4*>(r.src[1]), reinterpret_cast<uint4*>(r.dst[1]), r.len[1] / 16);
        check("copy");
        return;
    }
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    if (kv_stream_v70_on()) {
        if (s.page_size == 4)
            resolve_groups_v70_kernel<2><<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
        else
            resolve_groups_v70_kernel<0><<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
        check("resolve groups v70");
        copy_groups_v70_kernel<<<dim3(copy_x, (unsigned) g.ng), CT, 0, cs>>>(cg);
        check("copy groups v70");
        return;
    }
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    const int64_t cb = host.chunk_blocks;
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots;
        int64_t run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        if (cb > 0) run = std::min<int64_t>(run, cb - (b % cb)); // never span two cudaHostRegister chunks
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    const int64_t cb = host.chunk_blocks;
    for (int64_t b = 0; b < n_blocks;) {
        const int64_t run = cb > 0 ? std::min<int64_t>(n_blocks - b, cb - (b % cb)) : (n_blocks - b);
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + b * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("stage");
        b += run;
    }
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    const int64_t cb = host.chunk_blocks;
    for (int64_t b = b0; b < b1;) {
        const int64_t run = cb > 0 ? std::min<int64_t>(b1 - b, cb - (b % cb)) : (b1 - b);
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync((void*) (r.src[a] + b * r.len[a]), r.dst[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("unstage");
        b += run;
    }
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
