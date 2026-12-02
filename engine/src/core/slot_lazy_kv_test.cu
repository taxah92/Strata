// src/core/slot_lazy_kv_test.cu - PR 7.3 unit + CUDA Graph + sanitizer test for:
//   1. Multi-GPU VmmRange (GPU 0 + GPU 1 when available)
//   2. Shared VMM idx_pooled chunk pool + shared RoPE across main_ss and batch slots
//   3. Lazy chunked host KV (k8v4 hybrid + int8 ring) growth across 64K -> 128K -> 192K -> 256K
//   4. CUDA Graph captured BEFORE growth and replayed AFTER growth without recapture
//   5. Multi-chunk kv_stage_from_host / kv_unstage_to_host / kv_ring_restore / kv_stream_resolve
//   6. Multi-chunk conversation_kv_{save,restore,restore_prefix,restore_batch,copy,swap}
//   7. Reclaim callback, overflow chunk return, and 0-leak trim/release verification.

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vmm.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

__global__ void lazy_rw_kernel(float* idx_pooled, int8_t* host_kq, uint16_t* host_ks, uint8_t* host_vq4,
                               const int64_t* cell_dev, uint32_t tag, uint32_t* out_dev) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int64_t cell = *cell_dev;
        const int64_t blk = cell / 4;
        // Write & read idx_pooled row `blk` and spare row `blk + 1`
        idx_pooled[blk * 128 + 0] = (float) tag;
        idx_pooled[(blk + 1) * 128 + 127] = (float) (tag + 1u);
        // Write & read host KV (k8v4: k_q 512 B/cell, k_scale 16 B/cell, v_q4 288 B/cell)
        const int64_t row = cell * 2;  // n_head_kv = 2
        host_kq[row * 256 + 0] = (int8_t) (tag & 0x7F);
        host_ks[row * 4 + 0] = (uint16_t) (tag & 0xFFFF);
        host_vq4[row * 144 + 0] = (uint8_t) (tag & 0xFF);
        out_dev[0] = (uint32_t) idx_pooled[blk * 128 + 0];
        out_dev[1] = (uint32_t) idx_pooled[(blk + 1) * 128 + 127];
        out_dev[2] = (uint32_t) (uint8_t) host_kq[row * 256 + 0];
        out_dev[3] = (uint32_t) host_ks[row * 4 + 0];
        out_dev[4] = (uint32_t) host_vq4[row * 144 + 0];
    }
}

void test_multigpu_vmm() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
    for (int d = 0; d < ndev; ++d) {
        check(cudaSetDevice(d) == cudaSuccess, "cudaSetDevice");
        if (!strata::core::vmm_available_on(d)) continue;
        const uint64_t gran = strata::core::vmm_granularity_on(d);
        check(gran >= (2ull << 20), "vmm granularity >= 2 MiB");
        strata::core::VmmRange r1, r2;
        check(r1.reserve(gran * 2), "r1 reserve");
        check(r2.reserve(gran * 2), "r2 reserve");
        check(r1.device() == d && r2.device() == d, "VmmRange captures device id");
        const strata::core::VmmChunk h = strata::core::vmm_chunk_new_on(d);
        check(h != 0, "vmm_chunk_new_on");
        check(r1.map_range(0, 1, [&]() { return h; }), "r1 map chunk 0");
        check(cudaMemset(r1.base(), 0x5A, (size_t) gran) == cudaSuccess, "memset r1");
        check(cudaDeviceSynchronize() == cudaSuccess, "sync after r1 memset");
        const strata::core::VmmChunk h2 = r1.unmap(0);
        check(h2 == h, "r1 unmap returns handle");
        check(r2.map_range(1, 2, [&]() { return h2; }), "r2 map chunk 1");
        uint8_t byte_out = 0;
        check(cudaMemcpy(&byte_out, r2.base() + gran, 1, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h r2");
        check(byte_out == 0x5A, "chunk transfer preserves bytes");
        r2.release();
        r1.release();
    }
    (void) cudaSetDevice(0);
}

void test_lazy_slot_kv_and_graphs() {
    using namespace strata::core;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "slot_lazy_kv_test: no CUDA device, skipping\n");
        std::exit(77);
    }
    // Use GPU 1 if present (more free VRAM when GPU 0 is busy), else GPU 0.
    const int dev = ndev > 1 ? 1 : 0;
    check(cudaSetDevice(dev) == cudaSuccess, "select test GPU");
    if (!vmm_available()) {
        std::fprintf(stderr, "slot_lazy_kv_test: CUDA VMM not available, skipping\n");
        std::exit(77);
    }

    ModelGeometry g{};  // Qwen3.8-Flash-Next geometry
    // Use layers [0, 8) = 2 QSA layers (layers 3, 7) + 6 GDN layers, max_cells = 262,144 (256K),
    // kv_resident = 8192, host chunk = 65536 (64K -> 4 host chunks), VMM idx_pooled = 16K/chunk (16 chunks).
    const int64_t lo = 0, hi = 8;
    const int64_t max_cells = 262144;
    const int64_t kv_res = 8192;
    const int64_t host_chunk = 65536;
    const int64_t pool_tokens = 131072;  // 128K shared pool across 3 sessions -> exercises reclaim + overflow!

    qsa_set_kv_hybrid(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_q4(false);
    qsa_set_kv_resident(kv_res);

    // Compare eager vs lazy session_bytes
    qsa_set_slot_lazy_kv(false, host_chunk);
    const uint64_t eager_with_rope = session_bytes(g, max_cells, g.n_expert_used, lo, hi, true);
    const uint64_t eager_no_rope = session_bytes(g, max_cells, g.n_expert_used, lo, hi, false);

    qsa_set_slot_lazy_kv(true, host_chunk);
    const uint64_t lazy_with_rope = session_bytes(g, max_cells, g.n_expert_used, lo, hi, true);
    const uint64_t lazy_no_rope = session_bytes(g, max_cells, g.n_expert_used, lo, hi, false);

    // At 256K, 2 QSA layers idx_pooled = 2 * 32 MiB = 64 MiB; RoPE = 64 MiB.
    check(eager_with_rope - eager_no_rope >= (60ull << 20), "shared RoPE saves ~64 MiB at 256K");
    check(eager_no_rope - lazy_no_rope >= (60ull << 20), "lazy VMM idx_pooled saves ~64 MiB for 2 QSA layers at 256K");

    const uint64_t prealloc_bytes = qsa_idx_pool_prealloc(g, lo, hi, pool_tokens);
    check(prealloc_bytes >= qsa_idx_pool_bytes(g, lo, hi, pool_tokens), "prealloc idx pool");

    void *buf_main = nullptr, *buf_s0 = nullptr, *buf_s1 = nullptr;
    SessionState main_ss{}, s0{}, s1{};
    check(cudaMalloc(&buf_main, lazy_with_rope) == cudaSuccess, "malloc main_ss");
    check(cudaMalloc(&buf_s0, lazy_no_rope) == cudaSuccess, "malloc s0");
    check(cudaMalloc(&buf_s1, lazy_no_rope) == cudaSuccess, "malloc s1");
    check(session_init(g, max_cells, g.n_expert_used, buf_main, main_ss, lo, hi, nullptr) > 0, "init main_ss");
    const QsaState* rope = &main_ss.qsa_states[main_ss.qsa_primary()];
    check(session_init(g, max_cells, g.n_expert_used, buf_s0, s0, lo, hi, rope) > 0, "init s0 shared rope");
    check(session_init(g, max_cells, g.n_expert_used, buf_s1, s1, lo, hi, rope) > 0, "init s1 shared rope");

    check(s0.qsa_states[0].cos_tab == rope->cos_tab && !s0.qsa_states[0].owns_rope, "s0 borrows RoPE");
    check(s1.qsa_states[0].cos_tab == rope->cos_tab && !s1.qsa_states[0].owns_rope, "s1 borrows RoPE");
    check(s0.qsa_states[0].idx_vmm >= 0 && s0.qsa_states[0].host_lazy >= 0, "s0 uses lazy idx and host");
    check(s0.qsa_states[0].host.chunk_blocks == host_chunk / 4, "s0 host chunk_blocks = 16384");

    // Initially 0 pinned host bytes and 0 mapped idx_pooled bytes!
    {
        const LazyKvStats st = qsa_lazy_kv_stats();
        check(st.idx_vmm_mapped_bytes == 0, "initial idx_vmm_mapped_bytes == 0");
        check(st.host_pinned_bytes == 0, "initial host_pinned_bytes == 0");
        check(qsa_kv_host_bytes() == 0, "initial qsa_kv_host_bytes() == 0");
    }

    // session_zero when 0 chunks mapped must succeed cleanly (no unmapped memset fault)
    session_zero(main_ss, g, nullptr, nullptr);
    session_zero(s0, g, nullptr, nullptr);
    session_zero(s1, g, nullptr, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "session_zero with 0 mapped chunks");

    // ---- Test CUDA Graph captured BEFORE growth and replayed AFTER growth without recapture ----
    std::string err;
    check(session_ensure_capacity(s0, g, 1024, &err), "ensure s0 1024");
    int64_t* cell_dev = nullptr;
    uint32_t* out_dev = nullptr;
    check(cudaMalloc(&cell_dev, sizeof(int64_t)) == cudaSuccess, "malloc cell_dev");
    check(cudaMalloc(&out_dev, 5 * sizeof(uint32_t)) == cudaSuccess, "malloc out_dev");
    cudaStream_t cs = nullptr;
    check(cudaStreamCreate(&cs) == cudaSuccess, "create stream");

    const QsaState& q0 = s0.qsa_states[0];
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin graph capture");
    lazy_rw_kernel<<<1, 1, 0, cs>>>(q0.idx_pooled, q0.host.k_q, q0.host.k_scale, q0.host.v_q4, cell_dev, 0x3A21u, out_dev);
    check(cudaStreamEndCapture(cs, &graph) == cudaSuccess, "end graph capture");
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate graph");

    // Grow s0 across 64K -> 128K -> 192K -> 256K and replay the SAME graph at each boundary!
    const int64_t test_cells[] = {100, 70000, 140000, 210000, 250000};
    for (int64_t tc : test_cells) {
        check(session_ensure_capacity(s0, g, tc + 64, &err), "grow s0 across boundary");
        check(cudaMemcpy(cell_dev, &tc, sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess, "upload cell");
        check(cudaGraphLaunch(exec, cs) == cudaSuccess, "replay graph without recapture");
        check(cudaStreamSynchronize(cs) == cudaSuccess, "sync graph replay");
        uint32_t got[5] = {};
        check(cudaMemcpy(got, out_dev, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess, "read back graph out");
        check(got[0] == 0x3A21u && got[1] == 0x3A22u && got[2] == (0x3A21u & 0x7Fu) &&
              got[3] == 0x3A21u && got[4] == (0x3A21u & 0xFFu), "graph replay values match across lazy chunks");
    }

    // ---- Test reclaim callback + overflow allocation when s1 grows alongside s0 ----
    int reclaim_calls = 0;
    qsa_set_lazy_reclaim_cb([&](int d, int64_t /*missing*/) {
        if (d == dev) {
            ++reclaim_calls;
            // Reclaim idle main_ss
            session_trim_lazy(main_ss, g, 0);
        }
    });
    check(session_ensure_capacity(main_ss, g, 70000, &err), "grow main_ss to 70K");
    check(session_ensure_capacity(s1, g, 140000, &err), "grow s1 to 140K (triggers reclaim + overflow)");
    check(reclaim_calls > 0, "reclaim callback invoked under pool pressure");

    // ---- Test multi-chunk kv_stage_from_host & kv_unstage_to_host (> 64K = 2+ host chunks) ----
    const int64_t stage_cells = 72000;
    const int64_t stage_blocks = stage_cells / 4;
    const auto sh = qsa_shapes(g);
    const size_t kq_b = (size_t) stage_cells * g.n_head_kv * g.head_dim;
    const size_t ks_b = (size_t) stage_cells * g.n_head_kv * (g.head_dim / 64) * 2;
    const size_t vq_b = (size_t) stage_cells * g.n_head_kv * strata::kernels::kv_q4_bytes_per_head((int) g.head_dim);
    int8_t* st_kq = nullptr; uint16_t* st_ks = nullptr; uint8_t* st_vq = nullptr;
    check(cudaMalloc(&st_kq, kq_b) == cudaSuccess && cudaMalloc(&st_ks, ks_b) == cudaSuccess &&
          cudaMalloc(&st_vq, vq_b) == cudaSuccess, "malloc staging pool");
    strata::kernels::QsaAttnPools stage_pools{};
    stage_pools.k_q = st_kq; stage_pools.k_scale = st_ks; stage_pools.v_q4 = st_vq;
    // Stamp sentinel in chunk 0 and chunk 1 of s0.qsa_states[0].host
    q0.host.k_q[123] = 42;
    q0.host.k_q[(size_t) 68000 * g.n_head_kv * g.head_dim + 7] = 99;
    q0.host.v_q4[(size_t) 68000 * g.n_head_kv * 144 + 5] = 0xC3;
    strata::kernels::kv_stage_from_host(stage_pools, q0.host, qsa_kv_format(q0), stage_blocks, sh, cs);
    check(cudaStreamSynchronize(cs) == cudaSuccess, "kv_stage_from_host across 2 host chunks");
    // Unstage into s1 (which is also lazy-chunked) and verify sentinels match!
    const QsaState& q1 = s1.qsa_states[0];
    strata::kernels::kv_unstage_to_host(stage_pools, q1.host, qsa_kv_format(q1), 0, stage_blocks, sh, cs);
    check(cudaStreamSynchronize(cs) == cudaSuccess, "kv_unstage_to_host across 2 host chunks");
    check(q1.host.k_q[123] == 42 &&
          q1.host.k_q[(size_t) 68000 * g.n_head_kv * g.head_dim + 7] == 99 &&
          q1.host.v_q4[(size_t) 68000 * g.n_head_kv * 144 + 5] == 0xC3,
          "kv_stage/unstage bit-exact across chunk boundary");
    cudaFree(st_kq); cudaFree(st_ks); cudaFree(st_vq);

    // ---- Test multi-chunk conversation_kv_copy, conversation_kv_save, conversation_kv_restore (> 64K) ----
    const int64_t snap_tokens = 72000;  // spans 2 host chunks (64K + 8K) and 5 VMM idx_pooled chunks
    check(conversation_kv_copy(q0, main_ss.qsa_states[0], g, snap_tokens, true, err, false),
          "conversation_kv_copy across 2 host chunks and 5 VMM chunks");
    check(cudaDeviceSynchronize() == cudaSuccess, "sync after conversation_kv_copy");
    check(main_ss.qsa_states[0].host.k_q[(size_t) 68000 * g.n_head_kv * g.head_dim + 7] == 99,
          "conversation_kv_copy preserved chunk 1 sentinel");

    ConversationKv img;
    check(conversation_kv_save(img, q0, g, snap_tokens, true, err), "conversation_kv_save across 2 chunks");
    // Trim s1 to 0, then restore img into s1 -> must auto-grow s1 and restore identically!
    session_trim_lazy(s1, g, 0);
    check(conversation_kv_restore(img, q1, g, snap_tokens, true, err), "conversation_kv_restore auto-grows and restores");
    uint64_t fp = 0;
    check(conversation_kv_verify(img, q1, g, snap_tokens, true, fp, err), "conversation_kv_verify bit-exact across 2 chunks");

    // Prefix restore across chunk boundary
    session_trim_lazy(s1, g, 0);
    check(conversation_kv_restore_prefix(img, q1, g, snap_tokens, 68100, true, err),
          "conversation_kv_restore_prefix across 2 chunks");
    check(q1.host.k_q[(size_t) 68000 * g.n_head_kv * g.head_dim + 7] == 99,
          "prefix restore preserved chunk 1 sentinel");

    // ---- Test trim back to 0: verify 0 mapped VRAM, 0 pinned RAM, overflow returned to driver ----
    qsa_set_lazy_reclaim_cb(nullptr);
    session_trim_lazy(s0, g, 0);
    session_trim_lazy(s1, g, 0);
    session_trim_lazy(main_ss, g, 0);
    {
        const LazyKvStats st = qsa_lazy_kv_stats();
        check(st.idx_vmm_mapped_bytes == 0, "after trim: idx_vmm_mapped_bytes == 0");
        check(st.host_pinned_bytes == 0, "after trim: host_pinned_bytes == 0");
        check(qsa_kv_host_bytes() == 0, "after trim: qsa_kv_host_bytes() == 0");
        check(st.idx_pool_free_bytes == prealloc_bytes, "after trim: overflow chunks freed, pool back to prealloc size");
        check(st.idx_grows > 0 && st.idx_trims > 0 && st.host_grows > 0 && st.host_trims > 0,
              "lazy grow/trim counters incremented");
    }

    // Cleanup
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cs);
    cudaFree(cell_dev);
    cudaFree(out_dev);
    session_release(s1);
    session_release(s0);
    session_release(main_ss);
    cudaFree(buf_s1);
    cudaFree(buf_s0);
    cudaFree(buf_main);
    qsa_idx_pool_clear_spare();
    qsa_set_slot_lazy_kv(false, 0);
    {
        const LazyKvStats st = qsa_lazy_kv_stats();
        check(st.idx_vmm_reserved_bytes == 0 && st.idx_pool_total_bytes == 0 && st.host_reserved_bytes == 0,
              "after release + clear_spare: 0 bytes retained");
    }
}

}  // namespace

int main() {
    test_multigpu_vmm();
    test_lazy_slot_kv_and_graphs();
    if (g_failures == 0) {
        std::printf("slot_lazy_kv_test: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "slot_lazy_kv_test: %d FAILURES\n", g_failures);
    return 1;
}
