#include "strata/kernels/mtp_volta_v70.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kGgmlQ40 = 2;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void fill_random_q4_0(std::vector<uint8_t>& buf, int n_out, int n_in, uint32_t seed) {
    const int nb = n_in / 32;
    buf.resize((size_t) n_out * (size_t) nb * 18);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.002f, 0.05f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + ((size_t) r * nb + b) * 18;
            __half h = __float2half(d_dist(rng));
            std::memcpy(p, &h, 2);
            for (int k = 0; k < 16; ++k) p[2 + k] = (uint8_t) byte_dist(rng);
        }
    }
}

void fill_random_f32(std::vector<float>& v, int n, uint32_t seed, float scale = 1.0f) {
    v.resize((size_t) n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (int i = 0; i < n; ++i) v[i] = dist(rng);
}

bool test_dhead(int n_in, int n_vocab, int variant, bool use_graph) {
    using namespace strata::kernels;
    const int64_t R_stride = 10240;

    std::vector<uint8_t> h_w;
    fill_random_q4_0(h_w, n_vocab, n_in, 12345u + (uint32_t) n_vocab + (uint32_t) variant * 7u);
    std::vector<float> h_x;
    fill_random_f32(h_x, n_in, 67890u + (uint32_t) n_in);
    std::vector<int32_t> h_dvocab((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) h_dvocab[i] = 100000 + i * 3;
    std::vector<float> h_Rsrc;
    fill_random_f32(h_Rsrc, (int) (2 * R_stride), 99991u);

    uint8_t *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_logits = nullptr, *d_Rsrc = nullptr, *d_Rdst_ref = nullptr, *d_Rdst_v70 = nullptr;
    int32_t *d_dvocab = nullptr, *d_rowdev = nullptr;
    int32_t *d_tok_ref = nullptr, *d_tok_v70 = nullptr;
    int32_t *d_oid_ref = nullptr, *d_oid_v70 = nullptr;
    float *d_op_ref = nullptr, *d_op_v70 = nullptr;
    int32_t *d_t4i_ref = nullptr, *d_t4i_v70 = nullptr;
    float *d_t4p_ref = nullptr, *d_t4p_v70 = nullptr;
    uint8_t *d_scr_ref = nullptr, *d_scr_v70 = nullptr;
    int32_t *h_mout_ref = nullptr, *h_mout_v70 = nullptr;
    float *h_mprob_ref = nullptr, *h_mprob_v70 = nullptr;

    ck(cudaMalloc(&d_w, h_w.size()), "d_w");
    ck(cudaMalloc(&d_x, (size_t) n_in * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, (size_t) (n_in / 32) * 36), "d_xq");
    ck(cudaMalloc(&d_logits, (size_t) n_vocab * sizeof(float)), "d_logits");
    ck(cudaMalloc(&d_dvocab, (size_t) n_vocab * sizeof(int32_t)), "d_dvocab");
    ck(cudaMalloc(&d_Rsrc, h_Rsrc.size() * sizeof(float)), "d_Rsrc");
    ck(cudaMalloc(&d_Rdst_ref, (size_t) R_stride * sizeof(float)), "d_Rdst_ref");
    ck(cudaMalloc(&d_Rdst_v70, (size_t) R_stride * sizeof(float)), "d_Rdst_v70");
    ck(cudaMalloc(&d_rowdev, sizeof(int32_t)), "d_rowdev");
    ck(cudaMalloc(&d_tok_ref, sizeof(int32_t)), "d_tok_ref");
    ck(cudaMalloc(&d_tok_v70, sizeof(int32_t)), "d_tok_v70");
    ck(cudaMalloc(&d_oid_ref, sizeof(int32_t)), "d_oid_ref");
    ck(cudaMalloc(&d_oid_v70, sizeof(int32_t)), "d_oid_v70");
    ck(cudaMalloc(&d_op_ref, sizeof(float)), "d_op_ref");
    ck(cudaMalloc(&d_op_v70, sizeof(float)), "d_op_v70");
    ck(cudaMalloc(&d_t4i_ref, 16 * sizeof(int32_t)), "d_t4i_ref");
    ck(cudaMalloc(&d_t4i_v70, 16 * sizeof(int32_t)), "d_t4i_v70");
    ck(cudaMalloc(&d_t4p_ref, 16 * sizeof(float)), "d_t4p_ref");
    ck(cudaMalloc(&d_t4p_v70, 16 * sizeof(float)), "d_t4p_v70");
    const uint64_t sb_ref = mtp_topk_prob_select_scratch_bytes(1);
    const uint64_t sb_v70 = mtp_dhead_q4_topk_v70_scratch_bytes();
    ck(cudaMalloc(&d_scr_ref, sb_ref), "d_scr_ref");
    ck(cudaMalloc(&d_scr_v70, sb_v70), "d_scr_v70");
    ck(cudaMemset(d_scr_ref, 0, sb_ref), "zero scr_ref");
    ck(cudaMemset(d_scr_v70, 0, sb_v70), "zero scr_v70");
    ck(cudaHostAlloc(&h_mout_ref, 4 * sizeof(int32_t), cudaHostAllocMapped), "h_mout_ref");
    ck(cudaHostAlloc(&h_mout_v70, 4 * sizeof(int32_t), cudaHostAllocMapped), "h_mout_v70");
    ck(cudaHostAlloc(&h_mprob_ref, 4 * sizeof(float), cudaHostAllocMapped), "h_mprob_ref");
    ck(cudaHostAlloc(&h_mprob_v70, 4 * sizeof(float), cudaHostAllocMapped), "h_mprob_v70");
    std::memset(h_mout_ref, 0, 16);
    std::memset(h_mout_v70, 0, 16);
    std::memset(h_mprob_ref, 0, 16);
    std::memset(h_mprob_v70, 0, 16);

    int32_t* m_out_ref = nullptr;
    int32_t* m_out_v70 = nullptr;
    float* m_prob_ref = nullptr;
    float* m_prob_v70 = nullptr;
    ck(cudaHostGetDevicePointer(&m_out_ref, h_mout_ref, 0), "devptr");
    ck(cudaHostGetDevicePointer(&m_out_v70, h_mout_v70, 0), "devptr");
    ck(cudaHostGetDevicePointer(&m_prob_ref, h_mprob_ref, 0), "devptr");
    ck(cudaHostGetDevicePointer(&m_prob_v70, h_mprob_v70, 0), "devptr");

    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "cp w");
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice), "cp x");
    ck(cudaMemcpy(d_dvocab, h_dvocab.data(), (size_t) n_vocab * sizeof(int32_t), cudaMemcpyHostToDevice), "cp dvocab");
    ck(cudaMemcpy(d_Rsrc, h_Rsrc.data(), h_Rsrc.size() * sizeof(float), cudaMemcpyHostToDevice), "cp Rsrc");
    int32_t rdev = 1;
    ck(cudaMemcpy(d_rowdev, &rdev, sizeof(int32_t), cudaMemcpyHostToDevice), "cp rdev");

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");

    native_quantize_q8_1(d_x, d_xq, n_in, 1, cs);

    // Reference
    const int step_j = 2;
    native_mmvq(kGgmlQ40, d_w, d_xq, d_logits, n_in, n_vocab, 1, cs);
    mtp_topk_prob_select(d_logits, 1, n_vocab, d_dvocab, d_Rsrc, R_stride, d_rowdev,
                         d_Rdst_ref, d_tok_ref, d_oid_ref, d_op_ref,
                         m_out_ref, m_prob_ref, d_t4i_ref, d_t4p_ref, step_j, d_scr_ref, cs);

    // V70 (direct or CUDA Graph with 3 replays)
    if (use_graph) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin cap");
        bool ok = mtp_dhead_q4_topk_v70(
            d_w, d_xq, n_in, n_vocab, d_dvocab, d_Rsrc, R_stride, d_rowdev,
            d_Rdst_v70, d_tok_v70, d_oid_v70, d_op_v70,
            m_out_v70, m_prob_v70, d_t4i_v70, d_t4p_v70, step_j, d_scr_v70, cs, variant);
        ck(cudaStreamEndCapture(cs, &g), "end cap");
        if (!ok) { std::fprintf(stderr, "FAIL: mtp_dhead_q4_topk_v70 returned false\n"); return false; }
        ck(cudaGraphInstantiate(&ge, g, 0), "inst");
        cudaGraphDestroy(g);
        for (int rep = 0; rep < 3; ++rep) ck(cudaGraphLaunch(ge, cs), "launch");
        ck(cudaStreamSynchronize(cs), "sync");
        cudaGraphExecDestroy(ge);
    } else {
        bool ok = mtp_dhead_q4_topk_v70(
            d_w, d_xq, n_in, n_vocab, d_dvocab, d_Rsrc, R_stride, d_rowdev,
            d_Rdst_v70, d_tok_v70, d_oid_v70, d_op_v70,
            m_out_v70, m_prob_v70, d_t4i_v70, d_t4p_v70, step_j, d_scr_v70, cs, variant);
        if (!ok) { std::fprintf(stderr, "FAIL: mtp_dhead_q4_topk_v70 returned false\n"); return false; }
        ck(cudaStreamSynchronize(cs), "sync");
    }

    int32_t tok_ref = 0, tok_v70 = 0, oid_ref = 0, oid_v70 = 0;
    float op_ref = 0, op_v70 = 0;
    int32_t t4i_ref[4] = {}, t4i_v70[4] = {};
    float t4p_ref[4] = {}, t4p_v70[4] = {};
    std::vector<float> Rref((size_t) R_stride), Rv70((size_t) R_stride);

    ck(cudaMemcpy(&tok_ref, d_tok_ref, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(&tok_v70, d_tok_v70, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(&oid_ref, d_oid_ref, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(&oid_v70, d_oid_v70, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(&op_ref, d_op_ref, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(&op_v70, d_op_v70, 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(t4i_ref, d_t4i_ref + step_j * 4, 16, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(t4i_v70, d_t4i_v70 + step_j * 4, 16, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(t4p_ref, d_t4p_ref + step_j * 4, 16, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(t4p_v70, d_t4p_v70 + step_j * 4, 16, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(Rref.data(), d_Rdst_ref, (size_t) R_stride * 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(Rv70.data(), d_Rdst_v70, (size_t) R_stride * 4, cudaMemcpyDeviceToHost), "cp");

    bool pass = true;
    if (tok_ref != tok_v70 || oid_ref != oid_v70 || h_mout_ref[step_j] != h_mout_v70[step_j]) {
        std::fprintf(stderr, "FAIL top1 mismatch: tok %d vs %d, oid %d vs %d, mout %d vs %d\n",
                     tok_ref, tok_v70, oid_ref, oid_v70, h_mout_ref[step_j], h_mout_v70[step_j]);
        pass = false;
    }
    double max_rel = 0.0;
    for (int k = 0; k < 4; ++k) {
        if (t4i_ref[k] != t4i_v70[k]) {
            std::fprintf(stderr, "FAIL top4[%d] id mismatch: %d vs %d (p=%.8g vs %.8g)\n",
                         k, t4i_ref[k], t4i_v70[k], t4p_ref[k], t4p_v70[k]);
            pass = false;
        }
        double denom = std::max(1e-7, (double) std::fabs(t4p_ref[k]));
        double rel = std::fabs((double) t4p_ref[k] - (double) t4p_v70[k]) / denom;
        if (rel > max_rel) max_rel = rel;
    }
    double rel_p = std::fabs((double) op_ref - (double) op_v70) / std::max(1e-7, (double) std::fabs(op_ref));
    if (rel_p > max_rel) max_rel = rel_p;
    double rel_mp = std::fabs((double) h_mprob_ref[step_j] - (double) h_mprob_v70[step_j]) / std::max(1e-7, (double) std::fabs(h_mprob_ref[step_j]));
    if (rel_mp > max_rel) max_rel = rel_mp;
    if (max_rel > 1e-5) {
        std::fprintf(stderr, "FAIL prob rel_err=%.3e > 1e-5 (ref=%.8g v70=%.8g)\n", max_rel, op_ref, op_v70);
        pass = false;
    }
    if (std::memcmp(Rref.data(), Rv70.data(), (size_t) R_stride * 4) != 0) {
        std::fprintf(stderr, "FAIL R_dst copy mismatch\n");
        pass = false;
    }

    std::printf("dhead n_in=%d n_vocab=%d var=%d graph=%d: %s (max_rel_prob=%.2e, top0=%d p0=%.6f)\n",
                n_in, n_vocab, variant, (int) use_graph, pass ? "PASS" : "FAIL", max_rel, tok_v70, op_v70);

    cudaStreamDestroy(cs);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_logits); cudaFree(d_dvocab);
    cudaFree(d_Rsrc); cudaFree(d_Rdst_ref); cudaFree(d_Rdst_v70); cudaFree(d_rowdev);
    cudaFree(d_tok_ref); cudaFree(d_tok_v70); cudaFree(d_oid_ref); cudaFree(d_oid_v70);
    cudaFree(d_op_ref); cudaFree(d_op_v70); cudaFree(d_t4i_ref); cudaFree(d_t4i_v70);
    cudaFree(d_t4p_ref); cudaFree(d_t4p_v70); cudaFree(d_scr_ref); cudaFree(d_scr_v70);
    cudaFreeHost(h_mout_ref); cudaFreeHost(h_mout_v70); cudaFreeHost(h_mprob_ref); cudaFreeHost(h_mprob_v70);
    return pass;
}

bool test_gemv(int n_in, int n_out, int variant) {
    using namespace strata::kernels;
    std::vector<uint8_t> h_w;
    fill_random_q4_0(h_w, n_out, n_in, 54321u + (uint32_t) n_out + (uint32_t) n_in);
    std::vector<float> h_x;
    fill_random_f32(h_x, n_in, 11111u + (uint32_t) n_in);

    uint8_t *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_yref = nullptr, *d_yv70 = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "d_w");
    ck(cudaMalloc(&d_x, (size_t) n_in * 4), "d_x");
    ck(cudaMalloc(&d_xq, (size_t) (n_in / 32) * 36), "d_xq");
    ck(cudaMalloc(&d_yref, (size_t) n_out * 4), "d_yref");
    ck(cudaMalloc(&d_yv70, (size_t) n_out * 4), "d_yv70");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) n_in * 4, cudaMemcpyHostToDevice), "cp");

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    native_quantize_q8_1(d_x, d_xq, n_in, 1, cs);
    native_mmvq(kGgmlQ40, d_w, d_xq, d_yref, n_in, n_out, 1, cs);
    bool ok = mtp_q4_gemv_v70(d_w, d_xq, d_yv70, n_in, n_out, cs, variant);
    ck(cudaStreamSynchronize(cs), "sync");

    std::vector<float> yref((size_t) n_out), yv70((size_t) n_out);
    ck(cudaMemcpy(yref.data(), d_yref, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(yv70.data(), d_yv70, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "cp");

    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < n_out; ++i) {
        double d = (double) yref[i] - (double) yv70[i];
        max_abs = std::max(max_abs, std::fabs(d));
        num += d * d;
        den += (double) yref[i] * (double) yref[i];
    }
    double rel_l2 = std::sqrt(num / std::max(1e-20, den));
    bool pass = ok && rel_l2 < 1e-6;
    std::printf("gemv n_in=%d n_out=%d var=%d: %s (max_abs=%.2e rel_l2=%.2e)\n",
                n_in, n_out, variant, pass ? "PASS" : "FAIL", max_abs, rel_l2);

    cudaStreamDestroy(cs);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_yref); cudaFree(d_yv70);
    return pass;
}

bool test_dual(int n_in, int n_out0, int n_out1) {
    using namespace strata::kernels;
    std::vector<uint8_t> h_w0, h_w1;
    fill_random_q4_0(h_w0, n_out0, n_in, 7771u);
    fill_random_q4_0(h_w1, n_out1, n_in, 7772u);
    std::vector<float> h_x;
    fill_random_f32(h_x, n_in, 7773u);

    uint8_t *d_w0 = nullptr, *d_w1 = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y0r = nullptr, *d_y1r = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_w0, h_w0.size()), "d_w0");
    ck(cudaMalloc(&d_w1, h_w1.size()), "d_w1");
    ck(cudaMalloc(&d_x, (size_t) n_in * 4), "d_x");
    ck(cudaMalloc(&d_xq, (size_t) (n_in / 32) * 36), "d_xq");
    ck(cudaMalloc(&d_y0r, (size_t) n_out0 * 4), "y0r");
    ck(cudaMalloc(&d_y1r, (size_t) n_out1 * 4), "y1r");
    ck(cudaMalloc(&d_y0, (size_t) n_out0 * 4), "y0");
    ck(cudaMalloc(&d_y1, (size_t) n_out1 * 4), "y1");
    ck(cudaMemcpy(d_w0, h_w0.data(), h_w0.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) n_in * 4, cudaMemcpyHostToDevice), "cp");

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    native_quantize_q8_1(d_x, d_xq, n_in, 1, cs);
    native_mmvq(kGgmlQ40, d_w0, d_xq, d_y0r, n_in, n_out0, 1, cs);
    native_mmvq(kGgmlQ40, d_w1, d_xq, d_y1r, n_in, n_out1, 1, cs);
    bool ok = mtp_q4_gemv_dual_v70(d_w0, d_y0, n_out0, d_w1, d_y1, n_out1, d_xq, n_in, cs);
    ck(cudaStreamSynchronize(cs), "sync");

    std::vector<float> y0r((size_t) n_out0), y1r((size_t) n_out1), y0((size_t) n_out0), y1((size_t) n_out1);
    ck(cudaMemcpy(y0r.data(), d_y0r, (size_t) n_out0 * 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(y1r.data(), d_y1r, (size_t) n_out1 * 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(y0.data(), d_y0, (size_t) n_out0 * 4, cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(y1.data(), d_y1, (size_t) n_out1 * 4, cudaMemcpyDeviceToHost), "cp");

    double num = 0.0, den = 0.0;
    for (int i = 0; i < n_out0; ++i) { double d = y0r[i] - y0[i]; num += d*d; den += (double)y0r[i]*y0r[i]; }
    for (int i = 0; i < n_out1; ++i) { double d = y1r[i] - y1[i]; num += d*d; den += (double)y1r[i]*y1r[i]; }
    double rel_l2 = std::sqrt(num / std::max(1e-20, den));
    bool pass = ok && rel_l2 < 1e-6;
    std::printf("dual n_in=%d n_out=%d+%d: %s (rel_l2=%.2e)\n", n_in, n_out0, n_out1, pass ? "PASS" : "FAIL", rel_l2);

    cudaStreamDestroy(cs);
    cudaFree(d_w0); cudaFree(d_w1); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_y0r); cudaFree(d_y1r); cudaFree(d_y0); cudaFree(d_y1);
    return pass;
}

void run_bench() {
    using namespace strata::kernels;
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");

    auto measure = [&](const char* name, double bytes, int iters, auto fn) {
        for (int i = 0; i < 30; ++i) fn();
        ck(cudaStreamSynchronize(cs), "warm");
        ck(cudaEventRecord(e0, cs), "e0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(e1, cs), "e1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        double us = (double) ms * 1000.0 / iters;
        double gbs = (bytes / (us * 1e-6)) / 1e9;
        std::printf("BENCH %-36s: %7.2f us  (%6.1f GB/s)\n", name, us, gbs);
    };

    // 1. dhead 58963 x 2560
    {
        const int n_in = 2560, n_vocab = 58963;
        const size_t wbytes = (size_t) n_vocab * (n_in / 32) * 18;
        uint8_t *d_w, *d_xq, *d_scr_ref, *d_scr_v70;
        float *d_x, *d_logits, *d_Rsrc, *d_Rdst, *d_op, *d_t4p;
        int32_t *d_dvocab, *d_rdev, *d_tok, *d_oid, *d_t4i;
        ck(cudaMalloc(&d_w, wbytes), "w");
        ck(cudaMemset(d_w, 0x33, wbytes), "w");
        ck(cudaMalloc(&d_x, n_in * 4), "x");
        ck(cudaMemset(d_x, 0, n_in * 4), "x");
        ck(cudaMalloc(&d_xq, (n_in / 32) * 36), "xq");
        ck(cudaMalloc(&d_logits, n_vocab * 4), "lg");
        ck(cudaMalloc(&d_dvocab, n_vocab * 4), "dv");
        ck(cudaMemset(d_dvocab, 0, n_vocab * 4), "dv");
        ck(cudaMalloc(&d_Rsrc, 10240 * 4), "Rsrc");
        ck(cudaMalloc(&d_Rdst, 10240 * 4), "Rdst");
        ck(cudaMalloc(&d_rdev, 4), "rdev"); ck(cudaMemset(d_rdev, 0, 4), "rdev");
        ck(cudaMalloc(&d_tok, 4), "tok"); ck(cudaMalloc(&d_oid, 4), "oid");
        ck(cudaMalloc(&d_op, 4), "op"); ck(cudaMalloc(&d_t4i, 64), "t4i"); ck(cudaMalloc(&d_t4p, 64), "t4p");
        ck(cudaMalloc(&d_scr_ref, mtp_topk_prob_select_scratch_bytes(1)), "sr");
        ck(cudaMemset(d_scr_ref, 0, mtp_topk_prob_select_scratch_bytes(1)), "sr");
        ck(cudaMalloc(&d_scr_v70, mtp_dhead_q4_topk_v70_scratch_bytes()), "sv");
        ck(cudaMemset(d_scr_v70, 0, mtp_dhead_q4_topk_v70_scratch_bytes()), "sv");
        native_quantize_q8_1(d_x, d_xq, n_in, 1, cs);

        measure("dhead ref (mmvq + topk_select)", (double) wbytes, 200, [&]() {
            native_mmvq(kGgmlQ40, d_w, d_xq, d_logits, n_in, n_vocab, 1, cs);
            mtp_topk_prob_select(d_logits, 1, n_vocab, d_dvocab, d_Rsrc, 10240, d_rdev,
                                 d_Rdst, d_tok, d_oid, d_op, nullptr, nullptr, d_t4i, d_t4p, 0, d_scr_ref, cs);
        });
        measure("dhead v70 var=0 (direct ldg)", (double) wbytes, 200, [&]() {
            mtp_dhead_q4_topk_v70(d_w, d_xq, n_in, n_vocab, d_dvocab, d_Rsrc, 10240, d_rdev,
                                  d_Rdst, d_tok, d_oid, d_op, nullptr, nullptr, d_t4i, d_t4p, 0, d_scr_v70, cs, 0);
        });
        measure("dhead v70 var=1 (uint4 smem)", (double) wbytes, 200, [&]() {
            mtp_dhead_q4_topk_v70(d_w, d_xq, n_in, n_vocab, d_dvocab, d_Rsrc, 10240, d_rdev,
                                  d_Rdst, d_tok, d_oid, d_op, nullptr, nullptr, d_t4i, d_t4p, 0, d_scr_v70, cs, 1);
        });

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_logits); cudaFree(d_dvocab);
        cudaFree(d_Rsrc); cudaFree(d_Rdst); cudaFree(d_rdev); cudaFree(d_tok); cudaFree(d_oid);
        cudaFree(d_op); cudaFree(d_t4i); cudaFree(d_t4p); cudaFree(d_scr_ref); cudaFree(d_scr_v70);
    }

    // 2. Dense Q4_0 projections
    auto bench_proj = [&](const char* label, int n_in, int n_out) {
        const size_t wbytes = (size_t) n_out * (n_in / 32) * 18;
        uint8_t *d_w, *d_xq;
        float *d_y;
        ck(cudaMalloc(&d_w, wbytes), "w"); ck(cudaMemset(d_w, 0x33, wbytes), "w");
        ck(cudaMalloc(&d_xq, (n_in / 32) * 36), "xq"); ck(cudaMemset(d_xq, 0, (n_in / 32) * 36), "xq");
        ck(cudaMalloc(&d_y, n_out * 4), "y");
        std::string s_ref = std::string(label) + " ref (mmvq)";
        std::string s_v0  = std::string(label) + " v70 var=0";
        std::string s_v1  = std::string(label) + " v70 var=1";
        measure(s_ref.c_str(), (double) wbytes, 400, [&]() {
            native_mmvq(kGgmlQ40, d_w, d_xq, d_y, n_in, n_out, 1, cs);
        });
        measure(s_v0.c_str(), (double) wbytes, 400, [&]() {
            mtp_q4_gemv_v70(d_w, d_xq, d_y, n_in, n_out, cs, 0);
        });
        if (n_in == 2560) {
            measure(s_v1.c_str(), (double) wbytes, 400, [&]() {
                mtp_q4_gemv_v70(d_w, d_xq, d_y, n_in, n_out, cs, 1);
            });
        }
        cudaFree(d_w); cudaFree(d_xq); cudaFree(d_y);
    };
    bench_proj("fc_emb (2560->2560)", 2560, 2560);
    bench_proj("q_proj (2560->12288)", 2560, 12288);
    bench_proj("o_proj (6144->2560)", 6144, 2560);

    // 3. k+v dual (512 + 512 x 2560)
    {
        const int n_in = 2560, n_out = 512;
        const size_t wbytes = (size_t) n_out * (n_in / 32) * 18;
        uint8_t *d_w0, *d_w1, *d_xq;
        float *d_y0, *d_y1;
        ck(cudaMalloc(&d_w0, wbytes), "w0"); ck(cudaMemset(d_w0, 0x33, wbytes), "w0");
        ck(cudaMalloc(&d_w1, wbytes), "w1"); ck(cudaMemset(d_w1, 0x33, wbytes), "w1");
        ck(cudaMalloc(&d_xq, (n_in / 32) * 36), "xq"); ck(cudaMemset(d_xq, 0, (n_in / 32) * 36), "xq");
        ck(cudaMalloc(&d_y0, n_out * 4), "y0"); ck(cudaMalloc(&d_y1, n_out * 4), "y1");
        measure("k+v ref (2x mmvq)", (double) (2 * wbytes), 400, [&]() {
            native_mmvq(kGgmlQ40, d_w0, d_xq, d_y0, n_in, n_out, 1, cs);
            native_mmvq(kGgmlQ40, d_w1, d_xq, d_y1, n_in, n_out, 1, cs);
        });
        measure("k+v v70 dual (1 launch)", (double) (2 * wbytes), 400, [&]() {
            mtp_q4_gemv_dual_v70(d_w0, d_y0, n_out, d_w1, d_y1, n_out, d_xq, n_in, cs);
        });
        cudaFree(d_w0); cudaFree(d_w1); cudaFree(d_xq); cudaFree(d_y0); cudaFree(d_y1);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(cs);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA device available; skipping.\n");
        return 77;
    }

    bool ok = true;
    ok &= test_dhead(2560, 58963, 0, false);
    ok &= test_dhead(2560, 58963, 1, false);
    ok &= test_dhead(2560, 58963, 0, true);
    ok &= test_dhead(2560, 58963, 1, true);
    ok &= test_dhead(2560, 1, 0, false);
    ok &= test_dhead(2560, 7, 1, false);
    ok &= test_dhead(2560, 1025, 1, true);
    ok &= test_dhead(1024, 4099, 0, false);

    ok &= test_gemv(2560, 2560, 0);
    ok &= test_gemv(2560, 2560, 1);
    ok &= test_gemv(2560, 12288, 0);
    ok &= test_gemv(2560, 12288, 1);
    ok &= test_gemv(6144, 2560, 0);
    ok &= test_dual(2560, 512, 512);

    if (!ok) {
        std::fprintf(stderr, "mtp_volta_v70_parity: FAILED\n");
        return 1;
    }
    std::printf("mtp_volta_v70_parity: ALL PASS\n");

    if (do_bench) run_bench();
    return 0;
}
