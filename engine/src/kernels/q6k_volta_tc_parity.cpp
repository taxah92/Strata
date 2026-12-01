// src/kernels/q6k_volta_tc_parity.cpp - Parity, bitwise multi-column, segmented, and CUDA Graph tests
// for Volta (sm_70) Q6_K FP16 Tensor Core kernels (PR 7.1).
//
// Usage: build-sm70/q6k_volta_tc_parity [--quick]

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q6k_volta_tc.hpp"

#include <cuda_fp16.h>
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

namespace k = strata::kernels;

namespace {

static void quant_q8_1_any(const float* dx, void* dxq, int n_in, int ncols, cudaStream_t st) {
    const size_t col_b = k::native_q8_1_bytes(n_in, 1);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        k::native_quantize_q8_1(dx + (size_t) c0 * n_in, static_cast<uint8_t*>(dxq) + (size_t) c0 * col_b, n_in, nc, st);
    }
}

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(Q6KBlock) == 210);

struct Q81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

bool ck(cudaError_t e, const char* w) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
    return false;
}

float fp16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

uint16_t f32_to_fp16(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

std::vector<Q6KBlock> make_q6_k(int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_int_distribution<int> scd(-128, 127);
    std::uniform_real_distribution<float> dd(0.0005f, 0.01f);
    const int nsb = K / 256;
    std::vector<Q6KBlock> out((size_t) N * nsb);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nsb; ++b) {
            Q6KBlock& blk = out[(size_t) r * nsb + b];
            for (int i = 0; i < 128; ++i) blk.ql[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 64; ++i) blk.qh[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) blk.scales[i] = (int8_t) scd(rng);
            const float sign = (rng() & 1u) ? 1.0f : -1.0f;
            blk.d = f32_to_fp16(sign * dd(rng));
        }
    }
    return out;
}

// Unpack Q6KBlock to 256 exact dequantized double weights.
void unpack_q6_k_f64(const Q6KBlock& blk, double (&w)[256]) {
    const double d = (double) fp16_to_f32(blk.d);
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = blk.ql + 64 * n;
        const uint8_t* qh = blk.qh + 32 * n;
        const int8_t* sc = blk.scales + 8 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            w[n * 128 + 0 * 32 + l] = d * (double) sc[is + 0] * (double) q1;
            w[n * 128 + 1 * 32 + l] = d * (double) sc[is + 2] * (double) q2;
            w[n * 128 + 2 * 32 + l] = d * (double) sc[is + 4] * (double) q3;
            w[n * 128 + 3 * 32 + l] = d * (double) sc[is + 6] * (double) q4;
        }
    }
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

int test_prefill_case(int T, int N, int K, int ldy, float beta, uint32_t seed, cudaStream_t st) {
    auto w = make_q6_k(N, K, seed);
    std::mt19937 rng(seed + 1000u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> xh((size_t) T * K);
    std::vector<float> xf((size_t) T * K);
    for (size_t i = 0; i < xh.size(); ++i) {
        const float v = std::max(-8.0f, std::min(8.0f, nd(rng)));
        xh[i] = f32_to_fp16(v);
        xf[i] = fp16_to_f32(xh[i]);
    }
    const int ldy_eff = ldy > 0 ? ldy : N;
    std::vector<float> y_init((size_t) T * ldy_eff, 0.0f);
    for (auto& v : y_init) v = nd(rng);

    const int nsb = K / 256;
    std::vector<double> w_f64((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < nsb; ++b) {
            double tmp[256];
            unpack_q6_k_f64(w[(size_t) n * nsb + b], tmp);
            std::memcpy(w_f64.data() + (size_t) n * K + (size_t) b * 256, tmp, sizeof(tmp));
        }
    }

    std::vector<double> ref((size_t) T * N, 0.0);
    for (int t = 0; t < T; ++t) {
        const float* xr = xf.data() + (size_t) t * K;
        for (int n = 0; n < N; ++n) {
            const double* wr = w_f64.data() + (size_t) n * K;
            double acc = 0.0;
            for (int k_i = 0; k_i < K; ++k_i) acc += wr[k_i] * (double) xr[k_i];
            if (beta != 0.0f) acc += (double) beta * (double) y_init[(size_t) t * ldy_eff + n];
            ref[(size_t) t * N + n] = acc;
        }
    }

    void* dw = nullptr;
    uint16_t* dx = nullptr;
    float* dy = nullptr;
    if (!ck(cudaMalloc(&dw, w.size() * sizeof(Q6KBlock)), "pf dw") ||
        !ck(cudaMalloc(&dx, xh.size() * sizeof(uint16_t)), "pf dx") ||
        !ck(cudaMalloc(&dy, (size_t) T * ldy_eff * sizeof(float)), "pf dy")) {
        return 1;
    }
    cudaMemcpy(dw, w.data(), w.size() * sizeof(Q6KBlock), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (beta == 0.0f) cudaMemset(dy, 0xff, (size_t) T * ldy_eff * sizeof(float));
    else cudaMemcpy(dy, y_init.data(), y_init.size() * sizeof(float), cudaMemcpyHostToDevice);

    const bool launched = k::q6k_volta_prefill_gemm(dx, dw, dy, T, N, K, ldy, beta, st);
    if (!launched || !ck(cudaStreamSynchronize(st), "pf sync")) {
        std::printf("  FAIL prefill T=%d N=%d K=%d ldy=%d beta=%.1f: launch=%d\n", T, N, K, ldy, beta, (int) launched);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
        return 1;
    }
    std::vector<float> y_got_raw((size_t) T * ldy_eff);
    cudaMemcpy(y_got_raw.data(), dy, y_got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<float> y_got((size_t) T * N);
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) y_got[(size_t) t * N + n] = y_got_raw[(size_t) t * ldy_eff + n];

    const double err = rel_l2(y_got, ref);
    const int fail = (err < 5e-4) ? 0 : 1;
    std::printf("  prefill T=%-4d N=%-5d K=%-4d ldy=%-5d beta=%.1f: rel_l2=%.2e %s\n",
                T, N, K, ldy_eff, beta, err, fail ? "FAIL" : "ok");
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    return fail;
}

int test_decode_case(int n_in, const std::vector<int>& n_outs, const std::vector<int>& ms, uint32_t seed,
                     bool graph_check, bool misalign_w_by_2, cudaStream_t st) {
    const int n_segs = (int) n_outs.size();
    const int max_m = *std::max_element(ms.begin(), ms.end());
    const int nsb = n_in / 256;
    const int nb = n_in / 32;
    const size_t pad2 = misalign_w_by_2 ? 2u : 0u;

    std::vector<std::vector<Q6KBlock>> ws(n_segs);
    std::vector<void*> dws_raw(n_segs, nullptr);
    std::vector<const void*> dws(n_segs, nullptr);
    std::vector<float*> dys(n_segs, nullptr);
    for (int s = 0; s < n_segs; ++s) {
        ws[s] = make_q6_k(n_outs[s], n_in, seed + (uint32_t) s * 17u);
        if (!ck(cudaMalloc(&dws_raw[s], ws[s].size() * sizeof(Q6KBlock) + pad2), "dec dw") ||
            !ck(cudaMalloc(&dys[s], (size_t) max_m * n_outs[s] * sizeof(float)), "dec dy"))
            return 1;
        uint8_t* ptr = static_cast<uint8_t*>(dws_raw[s]) + pad2;
        cudaMemcpy(ptr, ws[s].data(), ws[s].size() * sizeof(Q6KBlock), cudaMemcpyHostToDevice);
        dws[s] = ptr;
    }

    std::mt19937 rng(seed + 5000u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xf((size_t) max_m * n_in);
    for (auto& v : xf) v = nd(rng);
    for (int j = 0; j < max_m; ++j) xf[(size_t) j * n_in + (size_t) (j * 29 % n_in)] *= 10.0f;

    float* dx = nullptr;
    void* dxq = nullptr;
    if (!ck(cudaMalloc(&dx, xf.size() * sizeof(float)), "dec dx") ||
        !ck(cudaMalloc(&dxq, (size_t) max_m * k::native_q8_1_bytes(n_in, 1)), "dec dxq"))
        return 1;
    cudaMemcpy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice);
    quant_q8_1_any(dx, dxq, n_in, max_m, st);
    cudaStreamSynchronize(st);

    std::vector<Q81Block> xq_host((size_t) max_m * nb);
    cudaMemcpy(xq_host.data(), dxq, xq_host.size() * sizeof(Q81Block), cudaMemcpyDeviceToHost);

    // Exact FP64 Q6_K x Q8_1 reference.
    std::vector<std::vector<double>> refs(n_segs);
    for (int s = 0; s < n_segs; ++s) {
        refs[s].assign((size_t) max_m * n_outs[s], 0.0);
        for (int r = 0; r < n_outs[s]; ++r) {
            std::vector<double> wr((size_t) n_in);
            for (int b = 0; b < nsb; ++b) {
                double tmp[256];
                unpack_q6_k_f64(ws[s][(size_t) r * nsb + b], tmp);
                std::memcpy(wr.data() + (size_t) b * 256, tmp, sizeof(tmp));
            }
            for (int c = 0; c < max_m; ++c) {
                double acc = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const Q81Block& xb = xq_host[(size_t) c * nb + b];
                    const double dx_f = (double) fp16_to_f32(xb.d);
                    double s_b = 0.0;
                    for (int i = 0; i < 32; ++i) s_b += wr[(size_t) b * 32 + i] * (double) xb.qs[i];
                    acc += dx_f * s_b;
                }
                refs[s][(size_t) c * n_outs[s] + r] = acc;
            }
        }
    }

    int fails = 0;
    // Reference M=1 single-column outputs for bitwise multi-column verification.
    std::vector<std::vector<float>> ref_m1(n_segs);
    for (int s = 0; s < n_segs; ++s) {
        ref_m1[s].resize((size_t) max_m * n_outs[s]);
        for (int c = 0; c < max_m; ++c) {
            const k::Q6KVoltaSeg seg{dws[s], dys[s], n_outs[s]};
            const Q81Block* xcol = static_cast<const Q81Block*>(dxq) + (size_t) c * nb;
            cudaMemset(dys[s], 0xff, (size_t) n_outs[s] * sizeof(float));
            if (!k::q6k_volta_decode_seg(&seg, 1, xcol, n_in, 1, st)) { ++fails; break; }
            cudaStreamSynchronize(st);
            cudaMemcpy(ref_m1[s].data() + (size_t) c * n_outs[s], dys[s], (size_t) n_outs[s] * sizeof(float),
                       cudaMemcpyDeviceToHost);
        }
    }

    double worst_err = 0.0;
    bool all_bitwise = true;
    for (int m : ms) {
        k::Q6KVoltaSeg segs[4];
        for (int s = 0; s < n_segs; ++s) {
            cudaMemset(dys[s], 0xff, (size_t) m * n_outs[s] * sizeof(float));
            segs[s] = {dws[s], dys[s], n_outs[s]};
        }
        if (!k::q6k_volta_decode_seg(segs, n_segs, dxq, n_in, m, st) || !ck(cudaStreamSynchronize(st), "dec sync")) {
            ++fails;
            continue;
        }
        for (int s = 0; s < n_segs; ++s) {
            std::vector<float> got((size_t) m * n_outs[s]);
            cudaMemcpy(got.data(), dys[s], got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<double> rr(refs[s].begin(), refs[s].begin() + (ptrdiff_t) got.size());
            worst_err = std::max(worst_err, rel_l2(got, rr));
            if (!(worst_err < 1e-5)) ++fails;
            // Bitwise equality against M=1 holds for all M=1..8 (g_multi_exact contract) and for all M=1..16
            // whenever the same BR kernel handles narrow and wide (N <= 2048 or odd K/256 / al2).
            const bool same_br_wide = (n_outs[s] <= 2048) || ((n_in & 511) != 0) || misalign_w_by_2;
            if (n_segs == 1 && (m <= 8 || same_br_wide) &&
                std::memcmp(got.data(), ref_m1[s].data(), got.size() * sizeof(float)) != 0)
                all_bitwise = false;
        }
    }
    if (n_segs == 1 && !all_bitwise) ++fails;

    // Optional CUDA Graph capture & replay with mutated inputs.
    bool graph_ok = true;
    if (graph_check) {
        for (int gm : {5, 12}) {
            if (gm > max_m) continue;
            k::Q6KVoltaSeg segs[4];
            for (int s = 0; s < n_segs; ++s) segs[s] = {dws[s], dys[s], n_outs[s]};
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            if (!ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap")) { graph_ok = false; break; }
            k::q6k_volta_decode_seg(segs, n_segs, dxq, n_in, gm, st);
            if (!ck(cudaStreamEndCapture(st, &graph), "end cap") ||
                !ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst")) {
                graph_ok = false;
                if (graph) cudaGraphDestroy(graph);
                break;
            }
            for (int rep = 0; rep < 3; ++rep) {
                for (auto& v : xf) v = nd(rng);
                cudaMemcpy(dx, xf.data(), (size_t) gm * n_in * sizeof(float), cudaMemcpyHostToDevice);
                quant_q8_1_any(dx, dxq, n_in, gm, st);
                cudaGraphLaunch(exec, st);
                cudaStreamSynchronize(st);
                std::vector<std::vector<float>> g_out(n_segs);
                for (int s = 0; s < n_segs; ++s) {
                    g_out[s].resize((size_t) gm * n_outs[s]);
                    cudaMemcpy(g_out[s].data(), dys[s], g_out[s].size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemset(dys[s], 0, g_out[s].size() * sizeof(float));
                }
                k::q6k_volta_decode_seg(segs, n_segs, dxq, n_in, gm, st);
                cudaStreamSynchronize(st);
                for (int s = 0; s < n_segs; ++s) {
                    std::vector<float> e_out((size_t) gm * n_outs[s]);
                    cudaMemcpy(e_out.data(), dys[s], e_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    if (std::memcmp(g_out[s].data(), e_out.data(), e_out.size() * sizeof(float)) != 0) graph_ok = false;
                }
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
        if (!graph_ok) ++fails;
    }

    std::string ns_str;
    for (int s = 0; s < n_segs; ++s) { if (s) ns_str += "+"; ns_str += std::to_string(n_outs[s]); }
    std::printf("  decode n_in=%-4d n_out=%-18s%s rel_l2=%.2e%s%s  %s\n",
                n_in, ns_str.c_str(), misalign_w_by_2 ? " (al2)" : "      ", worst_err,
                n_segs == 1 ? (all_bitwise ? " bitwise=yes" : " bitwise=NO") : "",
                graph_check ? (graph_ok ? " graph=ok" : " graph=FAIL") : "",
                fails ? "FAIL" : "ok");

    for (auto p : dws_raw) cudaFree(p);
    for (auto p : dys) cudaFree(p);
    cudaFree(dx);
    cudaFree(dxq);
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool quick = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1 || !k::q6k_volta_tc_supported()) {
        std::printf("q6k_volta_tc_parity: not sm_70 (skipped)\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;

    int fails = 0;
    std::printf("=== Prefill Fused Q6_K W6A16 GEMM ===\n");
    if (quick) {
        fails += test_prefill_case(33, 65, 256, 0, 0.0f, 1, st);
        fails += test_prefill_case(65, 1025, 256, 1088, 1.0f, 2, st);
        fails += test_prefill_case(129, 1025, 512, 0, 0.0f, 3, st);
        fails += test_prefill_case(128, 512, 512, 0, 0.5f, 4, st);
    } else {
        fails += test_prefill_case(32, 64, 256, 0, 0.0f, 10, st);
        fails += test_prefill_case(33, 65, 512, 80, 1.0f, 11, st);
        fails += test_prefill_case(64, 1024, 768, 0, 0.0f, 12, st);
        fails += test_prefill_case(65, 1025, 512, 1088, 0.5f, 13, st);
        fails += test_prefill_case(129, 1025, 512, 0, 0.0f, 14, st);
        // Real Flash-Next dense Q6_K shapes
        fails += test_prefill_case(130, 512, 2560, 0, 0.0f, 20, st);
        fails += test_prefill_case(130, 640, 2560, 0, 0.0f, 21, st);
        fails += test_prefill_case(130, 2560, 4096, 0, 0.0f, 22, st);
        fails += test_prefill_case(130, 2560, 6144, 0, 1.0f, 23, st);
        fails += test_prefill_case(130, 6144, 2560, 0, 0.0f, 24, st);
        fails += test_prefill_case(130, 10240, 2560, 0, 0.0f, 25, st);
        fails += test_prefill_case(130, 12288, 2560, 0, 0.0f, 26, st);
    }

    std::printf("=== Decode Single & Segmented Q6_K x Q8_1 TC ===\n");
    const std::vector<int> ms_quick = {1, 5, 12};
    const std::vector<int> ms_full = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16};
    const auto& ms = quick ? ms_quick : ms_full;

    // Edge cases: BR=8 (K%512==0, N<=3072), BR=16 (odd K/256, 2-byte misaligned, N>3072), partial tails
    fails += test_decode_case(512, {17}, ms, 100, true, false, st);
    fails += test_decode_case(256, {31}, ms, 101, true, false, st);
    fails += test_decode_case(512, {19}, ms, 102, false, true, st);
    if (!quick) {
        fails += test_decode_case(768, {33}, ms, 103, false, false, st);
        fails += test_decode_case(2560, {512}, ms, 104, false, false, st);
        fails += test_decode_case(2560, {640}, ms, 105, false, false, st);
        fails += test_decode_case(2560, {4096}, ms, 106, true, false, st);
        fails += test_decode_case(2560, {6144}, ms, 107, true, false, st);
        fails += test_decode_case(4096, {2560}, ms, 108, true, false, st);
        fails += test_decode_case(6144, {2560}, ms, 109, true, false, st);
        // Segmented Flash-Next bundles
        fails += test_decode_case(2560, {640, 640}, ms, 110, true, false, st);         // shared gate+up
        fails += test_decode_case(2560, {512, 512}, ms, 111, true, false, st);         // QSA k+v
        fails += test_decode_case(2560, {10240, 6144}, ms, 112, true, false, st);      // GDN qkv+gate
        fails += test_decode_case(2560, {12288, 512, 512}, ms, 113, true, false, st);  // QSA q+k+v
        fails += test_decode_case(512, {13, 17, 31, 65}, ms, 114, false, false, st);   // 4-seg unaligned
    } else {
        fails += test_decode_case(512, {33, 19}, ms, 115, true, false, st);
        fails += test_decode_case(512, {2560, 640}, ms, 116, true, false, st);         // exercises BR=16 (>3072)
    }

    cudaStreamDestroy(st);
    std::printf("q6k_volta_tc_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
