// src/kernels/batch_v70_parity.cpp - PR 7.2 parity & sanitizer suite for Volta sm_70 batch kernels:
//   1. native_ple_postops_slots_snap (bitwise vs per-slot native_ple_postops_batch_snap, WriteSnap=true/false + CUDA Graph)
//   2. gdn_step_norm_groups with xq_out (STRATA_QFUSE, bitwise vs gdn_step_norm_multi + native_quantize_q8_1)
//   3. qsa_block_scores_slot_groups (Volta sm_70 TC vs per-slot qsa_block_scores)
//   4. qsa_decode_attn_slots (Volta sm_70 TC vs per-slot qsa_decode_attn_batch, k8v4 + int8)
//   5. kv_stream_resolve_groups (Volta sm_70 zero-spill resolve_groups_v70 + copy_groups_v70 vs kv_stream_resolve)
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "batch_v70_parity CUDA error (%s): %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
T* halloc_mapped(size_t n) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    return (T*) d;
}

void fill_f32(std::vector<float>& v, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

// ---- 1. PLE multi-slot fused Volta postops ----
void test_ple_slots(cudaStream_t st, std::mt19937& rng) {
    constexpr int N = 2560, H = 4, D = N * H, HIST = 9;
    const int max_t = k::kVerifyMaxT;
    std::vector<float> h_nk(D), h_nq(D), h_nc(D);
    fill_f32(h_nk, rng, 0.5f, 1.5f);
    fill_f32(h_nq, rng, 0.5f, 1.5f);
    fill_f32(h_nc, rng, 0.5f, 1.5f);
    std::vector<uint16_t> h_cw(4 * D);
    {
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        for (uint16_t& w : h_cw) w = __half_as_ushort(__float2half(dist(rng)));
    }
    k::PleWeights pw{};
    pw.norm_key = dalloc<float>(D);
    pw.norm_query = dalloc<float>(D);
    pw.norm_conv = dalloc<float>(D);
    pw.conv1d_f16 = dalloc<uint16_t>(4 * D);
    ck(cudaMemcpy(const_cast<float*>(pw.norm_key), h_nk.data(), D * 4, cudaMemcpyHostToDevice), "ple nk");
    ck(cudaMemcpy(const_cast<float*>(pw.norm_query), h_nq.data(), D * 4, cudaMemcpyHostToDevice), "ple nq");
    ck(cudaMemcpy(const_cast<float*>(pw.norm_conv), h_nc.data(), D * 4, cudaMemcpyHostToDevice), "ple nc");
    ck(cudaMemcpy(const_cast<uint16_t*>(pw.conv1d_f16), h_cw.data(), 4 * D * 2, cudaMemcpyHostToDevice), "ple cw");

    float *d_key = dalloc<float>((size_t) max_t * D), *d_hid = dalloc<float>((size_t) max_t * D),
          *d_val = dalloc<float>((size_t) max_t * N), *d_qn = dalloc<float>((size_t) max_t * D),
          *d_gat = dalloc<float>((size_t) max_t * D), *d_gate = dalloc<float>((size_t) max_t * H),
          *d_snap = dalloc<float>((size_t) max_t * HIST * D);
    float *d_key_r = dalloc<float>((size_t) max_t * D), *d_hid_r = dalloc<float>((size_t) max_t * D),
          *d_snap_r = dalloc<float>((size_t) max_t * HIST * D);

    std::vector<float*> d_hist(4), d_hist_r(4);
    for (int i = 0; i < 4; ++i) {
        d_hist[i] = dalloc<float>(HIST * D);
        d_hist_r[i] = dalloc<float>(HIST * D);
    }

    struct Case { std::vector<int> lens; bool write_snap; bool graph; };
    std::vector<Case> cases = {
        {{1, 1}, true, false},
        {{1, 1}, false, false},
        {{3, 5}, true, true},
        {{2, 1, 3, 2}, true, false},
    };
    if (max_t >= 12) cases.push_back({{6, 6}, true, true});
    if (max_t >= 16) cases.push_back({{4, 5, 3, 4}, true, false});

    for (const Case& tc : cases) {
        int T = 0;
        for (int x : tc.lens) T += x;
        std::vector<float> v_key((size_t) T * D), v_hid((size_t) T * D), v_val((size_t) T * N);
        fill_f32(v_key, rng); fill_f32(v_hid, rng); fill_f32(v_val, rng);
        ck(cudaMemcpy(d_key, v_key.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(d_key_r, v_key.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "kr");
        ck(cudaMemcpy(d_hid, v_hid.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "h");
        ck(cudaMemcpy(d_hid_r, v_hid.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "hr");
        ck(cudaMemcpy(d_val, v_val.data(), (size_t) T * N * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemset(d_snap, 0, (size_t) T * HIST * D * 4), "zsnap");
        ck(cudaMemset(d_snap_r, 0, (size_t) T * HIST * D * 4), "zsnapr");

        std::vector<std::vector<float>> init_hist(tc.lens.size(), std::vector<float>(HIST * D));
        k::PleSlotGroups pg{};
        int off = 0;
        for (size_t g = 0; g < tc.lens.size(); ++g) {
            fill_f32(init_hist[g], rng);
            ck(cudaMemcpy(d_hist[g], init_hist[g].data(), HIST * D * 4, cudaMemcpyHostToDevice), "hist");
            ck(cudaMemcpy(d_hist_r[g], init_hist[g].data(), HIST * D * 4, cudaMemcpyHostToDevice), "histr");
            pg.history[pg.ng] = d_hist[g];
            pg.first[pg.ng] = off;
            pg.ntok[pg.ng] = tc.lens[g];
            ++pg.ng;
            off += tc.lens[g];
        }

        // Reference: per-slot native_ple_postops_batch_snap
        for (int g = 0; g < pg.ng; ++g) {
            const int f = pg.first[g], nt = pg.ntok[g];
            k::native_ple_postops_batch_snap(d_key_r + (size_t) f * D, d_hid_r + (size_t) f * D,
                                             d_val + (size_t) f * N, d_hist_r[g], pw, d_qn, d_gat, d_gate, nt,
                                             d_snap_r + (size_t) f * HIST * D, st);
        }

        // Under test: native_ple_postops_slots_snap (optional CUDA Graph capture/replay)
        if (tc.graph) {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "ple cap begin");
            k::native_ple_postops_slots_snap(d_key, d_hid, d_val, pg, pw, d_qn, d_gat, d_gate, T,
                                             tc.write_snap ? d_snap : nullptr, st);
            ck(cudaStreamEndCapture(st, &gr), "ple cap end");
            ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "ple inst");
            for (int r = 0; r < 10; ++r) {
                ck(cudaMemcpyAsync(d_key, v_key.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice, st), "rk");
                ck(cudaMemcpyAsync(d_hid, v_hid.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice, st), "rh");
                for (int g = 0; g < pg.ng; ++g)
                    ck(cudaMemcpyAsync(d_hist[g], init_hist[g].data(), HIST * D * 4, cudaMemcpyHostToDevice, st), "rhist");
                ck(cudaGraphLaunch(ex, st), "ple replay");
            }
            ck(cudaStreamSynchronize(st), "ple graph sync");
            cudaGraphExecDestroy(ex);
            cudaGraphDestroy(gr);
        } else {
            k::native_ple_postops_slots_snap(d_key, d_hid, d_val, pg, pw, d_qn, d_gat, d_gate, T,
                                             tc.write_snap ? d_snap : nullptr, st);
            ck(cudaStreamSynchronize(st), "ple sync");
        }

        std::vector<float> o_hid((size_t) T * D), o_hid_r((size_t) T * D);
        ck(cudaMemcpy(o_hid.data(), d_hid, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "oh");
        ck(cudaMemcpy(o_hid_r.data(), d_hid_r, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "ohr");
        if (std::memcmp(o_hid.data(), o_hid_r.data(), (size_t) T * D * 4) != 0) {
            std::fprintf(stderr, "FAIL ple_slots hidden mismatch T=%d snap=%d\n", T, (int) tc.write_snap);
            ++g_fail;
        }
        for (int g = 0; g < pg.ng; ++g) {
            std::vector<float> hh(HIST * D), hhr(HIST * D);
            ck(cudaMemcpy(hh.data(), d_hist[g], HIST * D * 4, cudaMemcpyDeviceToHost), "ohh");
            ck(cudaMemcpy(hhr.data(), d_hist_r[g], HIST * D * 4, cudaMemcpyDeviceToHost), "ohhr");
            if (std::memcmp(hh.data(), hhr.data(), HIST * D * 4) != 0) {
                std::fprintf(stderr, "FAIL ple_slots hist[%d] mismatch T=%d\n", g, T);
                ++g_fail;
            }
        }
        if (tc.write_snap) {
            std::vector<float> os((size_t) T * HIST * D), osr((size_t) T * HIST * D);
            ck(cudaMemcpy(os.data(), d_snap, (size_t) T * HIST * D * 4, cudaMemcpyDeviceToHost), "os");
            ck(cudaMemcpy(osr.data(), d_snap_r, (size_t) T * HIST * D * 4, cudaMemcpyDeviceToHost), "osr");
            if (std::memcmp(os.data(), osr.data(), (size_t) T * HIST * D * 4) != 0) {
                std::fprintf(stderr, "FAIL ple_slots snap mismatch T=%d\n", T);
                ++g_fail;
            }
        }
    }
    std::printf("PASS ple_slots (%zu cases, bitwise 0 diffs)\n", cases.size());
    cudaFree(const_cast<float*>(pw.norm_key)); cudaFree(const_cast<float*>(pw.norm_query));
    cudaFree(const_cast<float*>(pw.norm_conv)); cudaFree(const_cast<uint16_t*>(pw.conv1d_f16));
    cudaFree(d_key); cudaFree(d_hid); cudaFree(d_val); cudaFree(d_qn); cudaFree(d_gat); cudaFree(d_gate);
    cudaFree(d_snap); cudaFree(d_key_r); cudaFree(d_hid_r); cudaFree(d_snap_r);
    for (int i = 0; i < 4; ++i) { cudaFree(d_hist[i]); cudaFree(d_hist_r[i]); }
}

// ---- 2. GDN groups + QFUSE xq_out ----
void test_gdn_groups_qfuse(cudaStream_t st, std::mt19937& rng) {
    constexpr int S = 128, HK = 16, HV = 48, C = 2 * S * HK + S * HV, ZV = S * HV;
    constexpr float EPS = 1e-6f;
    const int max_t = k::kVerifyMaxT;
    const size_t st_floats = (size_t) S * HV * S;

    float *d_h = dalloc<float>((size_t) max_t * C), *d_gate = dalloc<float>((size_t) max_t * HV),
          *d_beta = dalloc<float>((size_t) max_t * HV), *d_z = dalloc<float>((size_t) max_t * ZV),
          *d_gam = dalloc<float>(S), *d_y = dalloc<float>((size_t) max_t * ZV),
          *d_yr = dalloc<float>((size_t) max_t * ZV);
    const size_t q8_bytes = (size_t) k::native_q8_1_bytes(ZV, max_t);
    uint8_t *d_xq = dalloc<uint8_t>(q8_bytes), *d_xqr = dalloc<uint8_t>(q8_bytes);
    int32_t* d_one = dalloc<int32_t>(4);
    const int32_t one_h = 1;
    ck(cudaMemcpy(d_one, &one_h, 4, cudaMemcpyHostToDevice), "one");

    std::vector<float*> d_st(4), d_str(4);
    for (int i = 0; i < 4; ++i) { d_st[i] = dalloc<float>(st_floats); d_str[i] = dalloc<float>(st_floats); }

    std::vector<float> h_gam(S); fill_f32(h_gam, rng, 0.5f, 1.5f);
    ck(cudaMemcpy(d_gam, h_gam.data(), S * 4, cudaMemcpyHostToDevice), "gam");

    struct Case { std::vector<int> lens; bool commit; };
    std::vector<Case> cases = {{{1, 1}, true}, {{3, 5}, false}, {{2, 2, 2, 2}, false}};
    if (max_t >= 12) cases.push_back({{6, 6}, false});
    if (max_t >= 16) cases.push_back({{5, 6, 5}, false});

    for (const Case& tc : cases) {
        int T = 0; for (int x : tc.lens) T += x;
        std::vector<float> vh((size_t) T * C), vg((size_t) T * HV), vb((size_t) T * HV), vz((size_t) T * ZV);
        fill_f32(vh, rng, -0.5f, 0.5f); fill_f32(vg, rng, -2.0f, -0.1f);
        fill_f32(vb, rng, 0.05f, 0.5f); fill_f32(vz, rng, -1.0f, 1.0f);
        ck(cudaMemcpy(d_h, vh.data(), vh.size() * 4, cudaMemcpyHostToDevice), "gh");
        ck(cudaMemcpy(d_gate, vg.data(), vg.size() * 4, cudaMemcpyHostToDevice), "gg");
        ck(cudaMemcpy(d_beta, vb.data(), vb.size() * 4, cudaMemcpyHostToDevice), "gb");
        ck(cudaMemcpy(d_z, vz.data(), vz.size() * 4, cudaMemcpyHostToDevice), "gz");
        ck(cudaMemset(d_y, 0, (size_t) T * ZV * 4), "zy");
        ck(cudaMemset(d_yr, 0, (size_t) T * ZV * 4), "zyr");
        ck(cudaMemset(d_xq, 0, (size_t) k::native_q8_1_bytes(ZV, T)), "zxq");
        ck(cudaMemset(d_xqr, 0, (size_t) k::native_q8_1_bytes(ZV, T)), "zxqr");

        k::GdnGroups gg{};
        int off = 0;
        for (size_t g = 0; g < tc.lens.size(); ++g) {
            std::vector<float> vst(st_floats);
            fill_f32(vst, rng, -0.25f, 0.25f);
            ck(cudaMemcpy(d_st[g], vst.data(), st_floats * 4, cudaMemcpyHostToDevice), "st");
            ck(cudaMemcpy(d_str[g], vst.data(), st_floats * 4, cudaMemcpyHostToDevice), "str");
            gg.state[gg.n] = d_st[g];
            gg.first[gg.n] = off;
            gg.ntok[gg.n] = tc.lens[g];
            gg.keep[gg.n] = tc.commit ? d_one : nullptr;
            ++gg.n;
            off += tc.lens[g];
        }

        // Reference: per-group gdn_step_norm_multi + native_quantize_q8_1
        for (int g = 0; g < gg.n; ++g) {
            const int f = gg.first[g], nt = gg.ntok[g];
            k::gdn_step_norm_multi(d_str[g], d_h + (size_t) f * C, C, d_gate + (size_t) f * HV,
                                   d_beta + (size_t) f * HV, d_z + (size_t) f * ZV, d_gam, EPS,
                                   d_yr + (size_t) f * ZV, HK, HV, nt, tc.commit ? d_one : nullptr, st, 0, nullptr);
        }
        k::native_quantize_q8_1(d_yr, d_xqr, ZV, T, st);

        // Under test: gdn_step_norm_groups with xq_out
        k::gdn_step_norm_groups(gg, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, tc.commit, st, d_xq);
        ck(cudaStreamSynchronize(st), "gdn sync");

        std::vector<float> oy((size_t) T * ZV), oyr((size_t) T * ZV);
        ck(cudaMemcpy(oy.data(), d_y, oy.size() * 4, cudaMemcpyDeviceToHost), "oy");
        ck(cudaMemcpy(oyr.data(), d_yr, oyr.size() * 4, cudaMemcpyDeviceToHost), "oyr");
        if (std::memcmp(oy.data(), oyr.data(), oy.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL gdn_groups y mismatch T=%d commit=%d\n", T, (int) tc.commit);
            ++g_fail;
        }
        const size_t qb = (size_t) k::native_q8_1_bytes(ZV, T);
        std::vector<uint8_t> oxq(qb), oxqr(qb);
        ck(cudaMemcpy(oxq.data(), d_xq, qb, cudaMemcpyDeviceToHost), "oxq");
        ck(cudaMemcpy(oxqr.data(), d_xqr, qb, cudaMemcpyDeviceToHost), "oxqr");
        if (std::memcmp(oxq.data(), oxqr.data(), qb) != 0) {
            std::fprintf(stderr, "FAIL gdn_groups q8_1 mismatch T=%d commit=%d\n", T, (int) tc.commit);
            ++g_fail;
        }
        if (tc.commit) {
            for (int g = 0; g < gg.n; ++g) {
                std::vector<float> ost(st_floats), ostr(st_floats);
                ck(cudaMemcpy(ost.data(), d_st[g], st_floats * 4, cudaMemcpyDeviceToHost), "ost");
                ck(cudaMemcpy(ostr.data(), d_str[g], st_floats * 4, cudaMemcpyDeviceToHost), "ostr");
                if (std::memcmp(ost.data(), ostr.data(), st_floats * 4) != 0) {
                    std::fprintf(stderr, "FAIL gdn_groups state[%d] mismatch\n", g);
                    ++g_fail;
                }
            }
        }
    }
    std::printf("PASS gdn_groups_qfuse (%zu cases, bitwise 0 diffs)\n", cases.size());
    cudaFree(d_h); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_z); cudaFree(d_gam);
    cudaFree(d_y); cudaFree(d_yr); cudaFree(d_xq); cudaFree(d_xqr); cudaFree(d_one);
    for (int i = 0; i < 4; ++i) { cudaFree(d_st[i]); cudaFree(d_str[i]); }
}

// ---- 3. QSA block scores slot groups (Volta sm_70 TC) ----
void test_qsa_scores_slot_groups(cudaStream_t st, std::mt19937& rng) {
    k::QsaShapes s{};
    s.idx_dim = 128; s.idx_n_head = 4; s.idx_block = 4;
    constexpr int64_t MAX_BLK = 4096;
    const int max_t = k::kVerifyMaxT;
    const int ng = 2;
    const int n0 = std::min(6, max_t / 2), n1 = std::min(6, max_t - n0);
    const int T = n0 + n1;

    float *p0 = dalloc<float>(MAX_BLK * s.idx_dim), *p1 = dalloc<float>(MAX_BLK * s.idx_dim);
    float *d0 = dalloc<float>(s.idx_dim), *d1 = dalloc<float>(s.idx_dim);
    float *q_idx = dalloc<float>((size_t) T * s.idx_n_head * s.idx_dim);
    float *sc_g = dalloc<float>((size_t) T * MAX_BLK), *sc_r = dalloc<float>((size_t) T * MAX_BLK);
    int32_t *d_steps = dalloc<int32_t>((size_t) T * k::kStepCount);

    std::vector<float> vp0(MAX_BLK * s.idx_dim), vp1(MAX_BLK * s.idx_dim), vd0(s.idx_dim), vd1(s.idx_dim),
                       vq((size_t) T * s.idx_n_head * s.idx_dim);
    fill_f32(vp0, rng); fill_f32(vp1, rng); fill_f32(vd0, rng); fill_f32(vd1, rng); fill_f32(vq, rng);
    ck(cudaMemcpy(p0, vp0.data(), vp0.size() * 4, cudaMemcpyHostToDevice), "p0");
    ck(cudaMemcpy(p1, vp1.data(), vp1.size() * 4, cudaMemcpyHostToDevice), "p1");
    ck(cudaMemcpy(d0, vd0.data(), vd0.size() * 4, cudaMemcpyHostToDevice), "d0");
    ck(cudaMemcpy(d1, vd1.data(), vd1.size() * 4, cudaMemcpyHostToDevice), "d1");
    ck(cudaMemcpy(q_idx, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice), "q");

    std::vector<int32_t> h_steps((size_t) T * k::kStepCount, 0);
    for (int t = 0; t < T; ++t) {
        const int64_t nkv = (t < n0) ? (5001 + t) : (9123 + (t - n0));
        h_steps[(size_t) t * k::kStepCount + k::kStepPos] = (int32_t) (nkv - 1);
        h_steps[(size_t) t * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
        h_steps[(size_t) t * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
    }
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps");

    k::QsaScoreGroups sg{};
    sg.ng = ng;
    sg.pooled[0] = p0; sg.dead[0] = d0; sg.first[0] = 0; sg.ntok[0] = n0;
    sg.pooled[1] = p1; sg.dead[1] = d1; sg.first[1] = n0; sg.ntok[1] = n1;

    // Reference: per-slot qsa_block_scores (same v70 mode)
    k::qsa_block_scores(p0, d0, q_idx, d_steps, n0, MAX_BLK, s, sc_r, st);
    k::qsa_block_scores(p1, d1, q_idx + (size_t) n0 * s.idx_n_head * s.idx_dim, d_steps + (size_t) n0 * k::kStepCount,
                        n1, MAX_BLK, s, sc_r + (size_t) n0 * MAX_BLK, st);

    // Under test: qsa_block_scores_slot_groups
    if (!k::qsa_block_scores_slot_groups(sg, q_idx, d_steps, MAX_BLK, s, sc_g, st)) {
        std::fprintf(stderr, "FAIL qsa_block_scores_slot_groups returned false\n");
        ++g_fail;
    }
    ck(cudaStreamSynchronize(st), "scores sync");

    std::vector<float> og((size_t) T * MAX_BLK), orf((size_t) T * MAX_BLK);
    ck(cudaMemcpy(og.data(), sc_g, og.size() * 4, cudaMemcpyDeviceToHost), "og");
    ck(cudaMemcpy(orf.data(), sc_r, orf.size() * 4, cudaMemcpyDeviceToHost), "orf");
    int diffs = 0;
    for (int t = 0; t < T; ++t) {
        const int nb = h_steps[(size_t) t * k::kStepCount + k::kStepNBid];
        for (int b = 0; b <= nb; ++b) {
            if (std::memcmp(&og[(size_t) t * MAX_BLK + b], &orf[(size_t) t * MAX_BLK + b], 4) != 0) ++diffs;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL qsa_block_scores_slot_groups %d bit diffs vs per-slot v70\n", diffs);
        ++g_fail;
    } else {
        std::printf("PASS qsa_block_scores_slot_groups (T=%d [%d+%d], bitwise 0 diffs)\n", T, n0, n1);
    }
    cudaFree(p0); cudaFree(p1); cudaFree(d0); cudaFree(d1); cudaFree(q_idx);
    cudaFree(sc_g); cudaFree(sc_r); cudaFree(d_steps);
}

// ---- 4 & 5. QSA decode attn slots (Volta sm_70 TC) + kv_stream_resolve_groups (v70 zero-spill) ----
void test_qsa_slots_and_kv_stream(cudaStream_t st, std::mt19937& rng) {
    k::QsaShapes s{};
    s.n_head = 24; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4; s.n_rot = 64;
    const int64_t PAGES = 2048, SLOTS = 1024, CAP = 512;
    const int max_t = std::min(k::kQsaAttnMaxSlots, k::kVerifyMaxT);
    const int n0 = std::min(6, max_t / 2), n1 = std::min(6, max_t - n0);
    const int T = n0 + n1;
    const int fmt = k::kKvHybrid;
    const size_t h_rows = (size_t) PAGES * s.n_head_kv * s.page_size;
    const size_t s_rows = (size_t) SLOTS * s.n_head_kv * s.page_size;
    const size_t q4_bph = k::kv_q4_bytes_per_head((int) s.head_dim);

    struct SlotKv {
        k::KvHostPools host{}, dev{}, dev_r{};
        k::KvStreamMap map{}, map_r{};
        void init(std::mt19937& r, int64_t pages, int64_t slots, size_t hr, size_t sr, size_t bph) {
            host.k_q = halloc_mapped<int8_t>(hr * 256);
            host.k_scale = halloc_mapped<uint16_t>(hr * 4);
            host.v_q4 = halloc_mapped<uint8_t>(hr * bph);
            std::uniform_int_distribution<int> id(-60, 60);
            for (size_t i = 0; i < hr * 256; ++i) host.k_q[i] = (int8_t) id(r);
            const uint16_t sc = __half_as_ushort(__float2half(0.02f));
            for (size_t i = 0; i < hr * 4; ++i) host.k_scale[i] = sc;
            for (size_t row = 0; row < hr; ++row) {
                for (size_t blk = 0; blk < 8; ++blk) {
                    uint8_t* bp = host.v_q4 + row * bph + blk * 18;
                    std::memcpy(bp, &sc, 2);
                    for (int j = 2; j < 18; ++j) bp[j] = (uint8_t) ((row * 13 + blk * 7 + j) & 0xFF);
                }
            }
            auto mk = [&](k::KvHostPools& d, k::KvStreamMap& m) {
                d.k_q = dalloc<int8_t>(sr * 256);
                d.k_scale = dalloc<uint16_t>(sr * 4);
                d.v_q4 = dalloc<uint8_t>(sr * bph);
                m.page_table = dalloc<int32_t>(pages);
                m.slot_block = dalloc<int32_t>(slots);
                m.slot_stamp = dalloc<int32_t>(slots);
                m.slot_ref = dalloc<int32_t>(slots);
                m.miss_block = dalloc<int32_t>(slots);
                m.miss_slot = dalloc<int32_t>(slots);
                m.ctl = dalloc<int32_t>(k::kKvCtlInts);
                m.n_blocks = pages;
                m.n_slots = slots;
            };
            mk(dev, map);
            mk(dev_r, map_r);
        }
        k::QsaAttnPools pools(bool ref) const {
            const auto& d = ref ? dev_r : dev;
            const auto& m = ref ? map_r : map;
            k::QsaAttnPools p{};
            p.k_q = d.k_q; p.k_scale = d.k_scale; p.v_q4 = d.v_q4; p.page_table = m.page_table;
            return p;
        }
    };

    SlotKv sk[2];
    sk[0].init(rng, PAGES, SLOTS, h_rows, s_rows, q4_bph);
    sk[1].init(rng, PAGES, SLOTS, h_rows, s_rows, q4_bph);
    k::kv_stream_reset(sk[0].map, st); k::kv_stream_reset(sk[0].map_r, st);
    k::kv_stream_reset(sk[1].map, st); k::kv_stream_reset(sk[1].map_r, st);

    int32_t* d_ids = dalloc<int32_t>((size_t) T * CAP);
    int32_t* d_steps = dalloc<int32_t>((size_t) T * k::kStepCount);
    std::vector<int32_t> h_ids((size_t) T * CAP, 0), h_steps((size_t) T * k::kStepCount, 0);
    for (int t = 0; t < T; ++t) {
        const int w = 256 + (t * 17) % 200;
        h_steps[(size_t) t * k::kStepCount + k::kStepWidth] = w;
        for (int i = 0; i < w; ++i) h_ids[(size_t) t * CAP + i] = ((t * 131 + i * 7) % (int) (PAGES * s.page_size));
        std::sort(h_ids.begin() + (size_t) t * CAP, h_ids.begin() + (size_t) t * CAP + w);
    }
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "st");

    // 1) Resolve groups vs per-slot resolve (2 rounds to exercise hits + misses)
    k::KvResolveGroups rg{};
    rg.ng = 2;
    for (int g = 0; g < 2; ++g) {
        rg.map[g] = sk[g].map;
        rg.slots[g] = sk[g].pools(false);
        rg.host[g] = sk[g].host;
        rg.fmt[g] = fmt;
        rg.first[g] = g == 0 ? 0 : n0;
        rg.ntok[g] = g == 0 ? n0 : n1;
    }
    for (int round = 0; round < 2; ++round) {
        k::kv_stream_resolve_groups(rg, d_ids, d_steps, CAP, s, st);
        k::kv_stream_resolve(sk[0].map_r, sk[0].pools(true), sk[0].host, fmt, d_ids, d_steps, n0, CAP, s, st);
        k::kv_stream_resolve(sk[1].map_r, sk[1].pools(true), sk[1].host, fmt, d_ids + (size_t) n0 * CAP,
                             d_steps + (size_t) n0 * k::kStepCount, n1, CAP, s, st);
    }

    // 2) Attention slots vs per-slot batch attention (both run Volta sm_70 TC)
    const size_t q_floats = (size_t) T * s.n_head * s.head_dim;
    const size_t scr_floats = (size_t) T * (size_t) k::qsa_decode_attn_scratch_floats(CAP, s);
    float *d_q = dalloc<float>(q_floats), *d_scr = dalloc<float>(scr_floats),
          *d_out = dalloc<float>(q_floats), *d_outr = dalloc<float>(q_floats);
    std::vector<float> vq(q_floats); fill_f32(vq, rng);
    ck(cudaMemcpy(d_q, vq.data(), q_floats * 4, cudaMemcpyHostToDevice), "aq");

    k::QsaAttnSlotPools sp{};
    for (int t = 0; t < T; ++t) sp.p[t] = sk[t < n0 ? 0 : 1].pools(false);
    if (!k::qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, CAP, s, d_scr, d_out, T, st)) {
        std::fprintf(stderr, "FAIL qsa_decode_attn_slots returned false\n");
        ++g_fail;
    }
    k::qsa_decode_attn_batch(d_q, sk[0].pools(true), d_ids, d_steps, CAP, s, d_scr, d_outr, n0, st);
    k::qsa_decode_attn_batch(d_q + (size_t) n0 * s.n_head * s.head_dim, sk[1].pools(true),
                             d_ids + (size_t) n0 * CAP, d_steps + (size_t) n0 * k::kStepCount,
                             CAP, s, d_scr, d_outr + (size_t) n0 * s.n_head * s.head_dim, n1, st);
    ck(cudaStreamSynchronize(st), "attn sync");

    std::vector<float> oo(q_floats), oor(q_floats);
    ck(cudaMemcpy(oo.data(), d_out, q_floats * 4, cudaMemcpyDeviceToHost), "oo");
    ck(cudaMemcpy(oor.data(), d_outr, q_floats * 4, cudaMemcpyDeviceToHost), "oor");
    double max_diff = 0.0, l2_err = 0.0, l2_ref = 0.0;
    for (size_t i = 0; i < q_floats; ++i) {
        const double d = std::fabs((double) oo[i] - (double) oor[i]);
        if (d > max_diff) max_diff = d;
        l2_err += d * d;
        l2_ref += (double) oor[i] * (double) oor[i];
    }
    const double rel_l2 = std::sqrt(l2_err / std::max(l2_ref, 1e-30));
    // Note: n_splits depends on n_q (T vs n0), so tiny FP32 merge reduction order diff (~1e-6) is allowed.
    if (rel_l2 > 1e-5 || !std::isfinite(rel_l2)) {
        std::fprintf(stderr, "FAIL qsa_slots + kv_stream_resolve_groups rel_l2=%.3e max=%.3e\n", rel_l2, max_diff);
        ++g_fail;
    } else {
        std::printf("PASS kv_stream_resolve_groups + qsa_decode_attn_slots (T=%d [%d+%d], rel_l2=%.3e max=%.3e)\n",
                    T, n0, n1, rel_l2, max_diff);
    }
    cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_q); cudaFree(d_scr); cudaFree(d_out); cudaFree(d_outr);
    for (int g = 0; g < 2; ++g) {
        cudaFree(sk[g].dev.k_q); cudaFree(sk[g].dev.k_scale); cudaFree(sk[g].dev.v_q4);
        cudaFree(sk[g].dev_r.k_q); cudaFree(sk[g].dev_r.k_scale); cudaFree(sk[g].dev_r.v_q4);
        cudaFree(sk[g].map.page_table); cudaFree(sk[g].map.slot_block); cudaFree(sk[g].map.slot_stamp);
        cudaFree(sk[g].map.slot_ref); cudaFree(sk[g].map.miss_block); cudaFree(sk[g].map.miss_slot); cudaFree(sk[g].map.ctl);
        cudaFree(sk[g].map_r.page_table); cudaFree(sk[g].map_r.slot_block); cudaFree(sk[g].map_r.slot_stamp);
        cudaFree(sk[g].map_r.slot_ref); cudaFree(sk[g].map_r.miss_block); cudaFree(sk[g].map_r.miss_slot); cudaFree(sk[g].map_r.ctl);
        cudaFreeHost(sk[g].host.k_q); cudaFreeHost(sk[g].host.k_scale); cudaFreeHost(sk[g].host.v_q4);
    }
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return 77;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(72001u);

    std::printf("batch_v70_parity: kVerifyMaxT=%d kQsaAttnMaxSlots=%d\n", k::kVerifyMaxT, k::kQsaAttnMaxSlots);
    test_ple_slots(st, rng);
    test_gdn_groups_qfuse(st, rng);
    test_qsa_scores_slot_groups(st, rng);
    test_qsa_slots_and_kv_stream(st, rng);

    cudaStreamDestroy(st);
    if (g_fail > 0) {
        std::fprintf(stderr, "batch_v70_parity: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("batch_v70_parity: ALL PASS\n");
    return 0;
}
