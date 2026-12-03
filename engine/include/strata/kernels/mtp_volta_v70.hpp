#pragma once

#include <cstdint>

namespace strata::kernels {

/// Whether Volta sm_70 MTP kernels are enabled (default true on CUDA sm_70+, kill-switch STRATA_MTP_V70=0).
bool mtp_v70_enabled();

/// Scratch bytes required by mtp_dhead_q4_topk_v70 (single-row fused Q4_0 draft head + online softmax + top-4 + select).
uint64_t mtp_dhead_q4_topk_v70_scratch_bytes();

/// Fused Q4_0 draft head GEMV (T=1) + online softmax + top-4 + dvocab map + R_src->R_dst copy + host mailbox publish.
/// Eliminates writing and re-reading n_vocab logits in HBM2.
/// Requirements: n_in > 0, (n_in % 32) == 0, n_in <= 4096, n_vocab > 0.
/// Returns true if launched, false if geometry is unsupported (caller falls back to native_mmvq + mtp_topk_prob_select).
bool mtp_dhead_q4_topk_v70(
    const void* w_q4, const void* x_q8_1, int n_in, int n_vocab,
    const int32_t* dvocab, const float* R_src, int64_t R_stride, const int32_t* row_dev,
    float* R_dst, int32_t* tok_dst, int32_t* out_ids, float* out_probs,
    int32_t* m_out, float* m_prob, int32_t* top4_ids, float* top4_probs,
    int step_j, void* scratch, void* stream, int variant = -1);

/// Fast Volta sm_70 Q4_0 GEMV for T=1 dense MTP projections (n_in % 32 == 0, n_in <= 8192).
bool mtp_q4_gemv_v70(
    const void* w_q4, const void* x_q8_1, float* y, int n_in, int n_out, void* stream, int variant = -1);

/// Fused dual Q4_0 GEMV sharing the same quantized input x_q8_1 (e.g. k_proj + v_proj, T=1).
bool mtp_q4_gemv_dual_v70(
    const void* w0_q4, float* y0, int n_out0,
    const void* w1_q4, float* y1, int n_out1,
    const void* x_q8_1, int n_in, void* stream, int variant = -1);

}  // namespace strata::kernels
