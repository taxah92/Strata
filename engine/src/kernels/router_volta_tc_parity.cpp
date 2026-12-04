// Parity test + 48-layer microbench for Volta sm_70 fused FP16 TC router (router_volta_tc.cu).

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_volta_tc.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool is_sm70() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int ma = 0, mi = 0;
    if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    return ma == 7 && mi == 0;
}

struct Metrics {
    double rel_l2 = 0.0;
    double max_abs_logit = 0.0;
    double max_abs_w = 0.0;
    double max_abs_shg = 0.0;
    int id_matches = 0;
    int id_total = 0;
};

Metrics run_case(int T, bool two_pass, bool with_sgi, bool graph_replay, uint32_t seed,
                 float* d_x, uint16_t* d_w, uint16_t* d_sgi,
                 float* d_ref_logits, int32_t* d_ref_ids, float* d_ref_w,
                 float* d_tc_logits, int32_t* d_tc_ids, float* d_tc_w, float* d_tc_shg,
                 void* d_scratch, cudaStream_t cs) {
    constexpr int N = 2560;
    constexpr int NE = 512;
    constexpr int K = 10;

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);

    std::vector<float> h_x((size_t) T * N);
    std::vector<uint16_t> h_w((size_t) NE * N);
    std::vector<uint16_t> h_sgi(N);
    for (float& v : h_x) v = dist_x(rng);
    for (uint16_t& v : h_w) v = f32_to_bf16_rn(dist_w(rng));
    for (uint16_t& v : h_sgi) v = f32_to_bf16_rn(dist_w(rng));

    ck(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "H2D x");
    ck(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, cs), "H2D w");
    ck(cudaMemcpyAsync(d_sgi, h_sgi.data(), h_sgi.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, cs), "H2D sgi");

    // Reference: bf16_gemv_fp32_mmvf_multi + native_router_top10_multi
    strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, N, d_w, d_ref_logits, NE, N, NE, T, cs);
    strata::kernels::native_router_top10_multi(d_ref_logits, d_ref_ids, d_ref_w, T, cs);

    // CPU reference for sh_g
    std::vector<float> h_ref_shg(T, 0.0f);
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int j = 0; j < N; ++j) acc += (double) h_x[(size_t) t * N + j] * (double) bf16_to_f32(h_sgi[j]);
        h_ref_shg[t] = (float) acc;
    }

    // Volta TC fused router
    if (graph_replay) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "begin capture");
        bool ok = strata::kernels::router_top10_v70_tc(
            d_x, N, d_w, with_sgi ? d_sgi : nullptr, with_sgi ? d_tc_shg : nullptr,
            d_tc_logits, d_tc_ids, d_tc_w, d_scratch, N, NE, K, T, two_pass, cs);
        ck(cudaStreamEndCapture(cs, &graph), "end capture");
        if (!ok) {
            std::fprintf(stderr, "router_top10_v70_tc returned false during graph capture!\n");
            std::exit(1);
        }
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        for (int rep = 0; rep < 3; ++rep) {
            ck(cudaGraphLaunch(exec, cs), "graph launch");
        }
        ck(cudaStreamSynchronize(cs), "sync graph");
        ck(cudaGraphExecDestroy(exec), "destroy exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
    } else {
        bool ok = strata::kernels::router_top10_v70_tc(
            d_x, N, d_w, with_sgi ? d_sgi : nullptr, with_sgi ? d_tc_shg : nullptr,
            d_tc_logits, d_tc_ids, d_tc_w, d_scratch, N, NE, K, T, two_pass, cs);
        if (!ok) {
            std::fprintf(stderr, "router_top10_v70_tc returned false!\n");
            std::exit(1);
        }
        ck(cudaStreamSynchronize(cs), "sync");
    }

    std::vector<float> h_ref_l((size_t) T * NE), h_tc_l((size_t) T * NE);
    std::vector<int32_t> h_ref_i((size_t) T * K), h_tc_i((size_t) T * K);
    std::vector<float> h_ref_wt((size_t) T * K), h_tc_wt((size_t) T * K);
    std::vector<float> h_tc_shg(T, 0.0f);

    ck(cudaMemcpy(h_ref_l.data(), d_ref_logits, h_ref_l.size() * 4, cudaMemcpyDeviceToHost), "D2H ref_l");
    ck(cudaMemcpy(h_tc_l.data(), d_tc_logits, h_tc_l.size() * 4, cudaMemcpyDeviceToHost), "D2H tc_l");
    ck(cudaMemcpy(h_ref_i.data(), d_ref_ids, h_ref_i.size() * 4, cudaMemcpyDeviceToHost), "D2H ref_i");
    ck(cudaMemcpy(h_tc_i.data(), d_tc_ids, h_tc_i.size() * 4, cudaMemcpyDeviceToHost), "D2H tc_i");
    ck(cudaMemcpy(h_ref_wt.data(), d_ref_w, h_ref_wt.size() * 4, cudaMemcpyDeviceToHost), "D2H ref_w");
    ck(cudaMemcpy(h_tc_wt.data(), d_tc_w, h_tc_wt.size() * 4, cudaMemcpyDeviceToHost), "D2H tc_w");
    if (with_sgi) {
        ck(cudaMemcpy(h_tc_shg.data(), d_tc_shg, h_tc_shg.size() * 4, cudaMemcpyDeviceToHost), "D2H tc_shg");
    }

    Metrics m;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < h_ref_l.size(); ++i) {
        const double d = (double) h_tc_l[i] - (double) h_ref_l[i];
        err2 += d * d;
        ref2 += (double) h_ref_l[i] * (double) h_ref_l[i];
        m.max_abs_logit = std::max(m.max_abs_logit, std::abs(d));
    }
    m.rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));

    m.id_total = T * K;
    for (int i = 0; i < T * K; ++i) {
        if (h_ref_i[i] == h_tc_i[i]) {
            ++m.id_matches;
            m.max_abs_w = std::max(m.max_abs_w, (double) std::abs(h_tc_wt[i] - h_ref_wt[i]));
        }
    }
    if (with_sgi) {
        for (int t = 0; t < T; ++t) {
            m.max_abs_shg = std::max(m.max_abs_shg, (double) std::abs(h_tc_shg[t] - h_ref_shg[t]));
        }
    }
    return m;
}

bool run_tiebreak_test(float* d_x, uint16_t* d_w, int32_t* d_tc_ids, float* d_tc_w, void* d_scratch, cudaStream_t cs) {
    constexpr int N = 2560;
    constexpr int NE = 512;
    constexpr int K = 10;
    // All zeros -> all 512 logits are 0.0f -> tie-breaker must pick experts 0..9 in order!
    ck(cudaMemsetAsync(d_x, 0, N * sizeof(float), cs), "zero x");
    ck(cudaMemsetAsync(d_w, 0, (size_t) NE * N * sizeof(uint16_t), cs), "zero w");
    bool ok = strata::kernels::router_top10_v70_tc(
        d_x, N, d_w, nullptr, nullptr, nullptr, d_tc_ids, d_tc_w, d_scratch, N, NE, K, 1, true, cs);
    ck(cudaStreamSynchronize(cs), "sync tiebreak");
    if (!ok) return false;
    int32_t h_ids[K] = {};
    float h_w[K] = {};
    ck(cudaMemcpy(h_ids, d_tc_ids, sizeof(h_ids), cudaMemcpyDeviceToHost), "D2H tie ids");
    ck(cudaMemcpy(h_w, d_tc_w, sizeof(h_w), cudaMemcpyDeviceToHost), "D2H tie w");
    for (int i = 0; i < K; ++i) {
        if (h_ids[i] != i || std::abs(h_w[i] - 0.1f) > 1e-5f) {
            std::fprintf(stderr, "TIEBREAK FAIL at rank %d: id=%d (want %d) w=%f\n", i, h_ids[i], i, h_w[i]);
            return false;
        }
    }
    return true;
}

void run_bench(cudaStream_t cs) {
    constexpr int L = 48;
    constexpr int N = 2560;
    constexpr int NE = 512;
    constexpr int K = 10;
    constexpr int MAX_T = 8;

    std::printf("\n=== 48-Layer Router Microbench (N=%d, NE=%d, K=%d) ===\n", N, NE, K);
    // Allocate 48 distinct layer weights (120 MiB) to bust L2 cache realistically
    uint16_t* d_w48 = nullptr;
    uint16_t* d_sgi48 = nullptr;
    float* d_x = nullptr;
    float* d_logits = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wt = nullptr;
    float* d_shg = nullptr;
    void* d_scratch = nullptr;

    ck(cudaMalloc(&d_w48, (size_t) L * NE * N * sizeof(uint16_t)), "malloc w48");
    ck(cudaMalloc(&d_sgi48, (size_t) L * N * sizeof(uint16_t)), "malloc sgi48");
    ck(cudaMalloc(&d_x, (size_t) MAX_T * N * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_logits, (size_t) MAX_T * NE * sizeof(float)), "malloc logits");
    ck(cudaMalloc(&d_ids, (size_t) MAX_T * K * sizeof(int32_t)), "malloc ids");
    ck(cudaMalloc(&d_wt, (size_t) MAX_T * K * sizeof(float)), "malloc wt");
    ck(cudaMalloc(&d_shg, (size_t) MAX_T * sizeof(float)), "malloc shg");
    ck(cudaMalloc(&d_scratch, strata::kernels::router_v70_tc_scratch_bytes()), "malloc scratch");
    ck(cudaMemset(d_w48, 0x3c, (size_t) L * NE * N * sizeof(uint16_t)), "init w48");
    ck(cudaMemset(d_sgi48, 0x3c, (size_t) L * N * sizeof(uint16_t)), "init sgi48");
    ck(cudaMemset(d_x, 0x3c, (size_t) MAX_T * N * sizeof(float)), "init x");
    ck(cudaMemset(d_scratch, 0, strata::kernels::router_v70_tc_scratch_bytes()), "zero scratch");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    auto measure_graph = [&](auto fn) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "cap");
        for (int l = 0; l < L; ++l) fn(l);
        ck(cudaStreamEndCapture(cs, &g), "endcap");
        ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "inst");
        for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(ex, cs), "warm");
        ck(cudaStreamSynchronize(cs), "wsync");
        constexpr int ITERS = 50;
        ck(cudaEventRecord(ev0, cs), "ev0");
        for (int i = 0; i < ITERS; ++i) ck(cudaGraphLaunch(ex, cs), "run");
        ck(cudaEventRecord(ev1, cs), "ev1");
        ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        ck(cudaGraphExecDestroy(ex), "dex");
        ck(cudaGraphDestroy(g), "dg");
        return (double) ms / ITERS;
    };

    const double bytes48 = (double) L * (double) (NE + 1) * N * 2.0;
    for (int T : {1, 2, 4, 5, 6, 7, 8}) {
        const double base_ms = measure_graph([&](int l) {
            const uint16_t* wl = d_w48 + (size_t) l * NE * N;
            strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, N, wl, d_logits, NE, N, NE, T, cs);
            strata::kernels::native_router_top10_multi(d_logits, d_ids, d_wt, T, cs);
        });
        const double tc1_ms = measure_graph([&](int l) {
            const uint16_t* wl = d_w48 + (size_t) l * NE * N;
            const uint16_t* sl = d_sgi48 + (size_t) l * N;
            strata::kernels::router_top10_v70_tc(d_x, N, wl, sl, d_shg, nullptr, d_ids, d_wt,
                                                 d_scratch, N, NE, K, T, false, cs);
        });
        const double tc2_ms = measure_graph([&](int l) {
            const uint16_t* wl = d_w48 + (size_t) l * NE * N;
            const uint16_t* sl = d_sgi48 + (size_t) l * N;
            strata::kernels::router_top10_v70_tc(d_x, N, wl, sl, d_shg, nullptr, d_ids, d_wt,
                                                 d_scratch, N, NE, K, T, true, cs);
        });
        std::printf("T=%d: base=%.3f ms (%.0f GB/s) | v70_tc 1-pass=%.3f ms (%.0f GB/s, %.2fx) | v70_tc 2-pass=%.3f ms (%.0f GB/s, %.2fx)\n",
                    T,
                    base_ms, bytes48 / (base_ms * 1e6),
                    tc1_ms, bytes48 / (tc1_ms * 1e6), base_ms / tc1_ms,
                    tc2_ms, bytes48 / (tc2_ms * 1e6), base_ms / tc2_ms);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_w48);
    cudaFree(d_sgi48);
    cudaFree(d_x);
    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_wt);
    cudaFree(d_shg);
    cudaFree(d_scratch);
}

}  // namespace

int main(int argc, char** argv) {
    if (!is_sm70()) {
        std::printf("router_volta_tc_parity: skipping (not sm_70)\n");
        return 77;
    }

    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    constexpr int N = 2560;
    constexpr int NE = 512;
    constexpr int K = 10;
    constexpr int MAX_T = 8;

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");

    float* d_x = nullptr;
    uint16_t* d_w = nullptr;
    uint16_t* d_sgi = nullptr;
    float* d_ref_logits = nullptr;
    int32_t* d_ref_ids = nullptr;
    float* d_ref_w = nullptr;
    float* d_tc_logits = nullptr;
    int32_t* d_tc_ids = nullptr;
    float* d_tc_w = nullptr;
    float* d_tc_shg = nullptr;
    void* d_scratch = nullptr;

    ck(cudaMalloc(&d_x, (size_t) MAX_T * N * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_w, (size_t) NE * N * sizeof(uint16_t)), "malloc w");
    ck(cudaMalloc(&d_sgi, (size_t) N * sizeof(uint16_t)), "malloc sgi");
    ck(cudaMalloc(&d_ref_logits, (size_t) MAX_T * NE * sizeof(float)), "malloc ref_l");
    ck(cudaMalloc(&d_ref_ids, (size_t) MAX_T * K * sizeof(int32_t)), "malloc ref_i");
    ck(cudaMalloc(&d_ref_w, (size_t) MAX_T * K * sizeof(float)), "malloc ref_w");
    ck(cudaMalloc(&d_tc_logits, (size_t) MAX_T * NE * sizeof(float)), "malloc tc_l");
    ck(cudaMalloc(&d_tc_ids, (size_t) MAX_T * K * sizeof(int32_t)), "malloc tc_i");
    ck(cudaMalloc(&d_tc_w, (size_t) MAX_T * K * sizeof(float)), "malloc tc_w");
    ck(cudaMalloc(&d_tc_shg, (size_t) MAX_T * sizeof(float)), "malloc tc_shg");
    ck(cudaMalloc(&d_scratch, strata::kernels::router_v70_tc_scratch_bytes()), "malloc scratch");
    ck(cudaMemset(d_scratch, 0, strata::kernels::router_v70_tc_scratch_bytes()), "zero scratch");

    int passed = 0, failed = 0;

    // 1. Tie-breaking test
    if (run_tiebreak_test(d_x, d_w, d_tc_ids, d_tc_w, d_scratch, cs)) {
        std::printf("[PASS] tiebreak (lowest expert index wins)\n");
        ++passed;
    } else {
        ++failed;
    }

    // 2. Parity across T = 1, 2, 4, 5, 8 for 1-pass and 2-pass (with sgi & graph replay)
    for (bool two_pass : {false, true}) {
        int tot_match = 0, tot_ids = 0;
        for (int T : {1, 2, 4, 5, 6, 7, 8}) {
            const bool graph = (T == 5 || T == 8);
            const Metrics m = run_case(T, two_pass, true, graph, 1337u + (uint32_t) T + (two_pass ? 100u : 0u),
                                       d_x, d_w, d_sgi, d_ref_logits, d_ref_ids, d_ref_w,
                                       d_tc_logits, d_tc_ids, d_tc_w, d_tc_shg, d_scratch, cs);
            tot_match += m.id_matches;
            tot_ids += m.id_total;
            const double rel_lim = two_pass ? 1e-6 : 5e-4;
            const bool ok = (m.rel_l2 < rel_lim) && (m.max_abs_shg < 1e-5) &&
                            (!two_pass || m.id_matches == m.id_total);
            std::printf("[%s] %s T=%d%s: rel_l2=%.2e max_l=%.2e ids=%d/%d max_w=%.2e shg=%.2e\n",
                        ok ? "PASS" : "FAIL", two_pass ? "2-pass" : "1-pass", T,
                        graph ? " (graph x3)" : "",
                        m.rel_l2, m.max_abs_logit, m.id_matches, m.id_total, m.max_abs_w, m.max_abs_shg);
            if (ok) ++passed;
            else ++failed;
        }
        const double match_pct = 100.0 * (double) tot_match / (double) tot_ids;
        std::printf("  %s aggregate top-10 match: %d/%d (%.2f%%)\n",
                    two_pass ? "2-pass" : "1-pass", tot_match, tot_ids, match_pct);
        if (!two_pass && match_pct < 98.0) {
            std::fprintf(stderr, "1-pass top-10 match below threshold!\n");
            ++failed;
        }
    }

    if (do_bench && failed == 0) {
        run_bench(cs);
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_sgi);
    cudaFree(d_ref_logits);
    cudaFree(d_ref_ids);
    cudaFree(d_ref_w);
    cudaFree(d_tc_logits);
    cudaFree(d_tc_ids);
    cudaFree(d_tc_w);
    cudaFree(d_tc_shg);
    cudaFree(d_scratch);
    cudaStreamDestroy(cs);

    std::printf("\nrouter_volta_tc_parity: %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
