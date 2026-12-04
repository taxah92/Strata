#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Kill-switch: STRATA_ROUTER_V70_TC=0 disables Volta sm_70 fused FP16 TC router.
/// Default: ON on CUDA sm_70 (Volta).
bool router_v70_tc_enabled();

/// Minimum token batch size for Volta sm_70 TC router (default: 7, where SIMT BF16 GEMV
/// drops 2.3x from 0.76 ms to 1.62-1.76 ms; overridable via STRATA_ROUTER_V70_TC_MIN_T).
int router_v70_tc_min_t();

/// Whether 2-pass hi+lo FP16 activation splitting is enabled.
/// Default: ON (STRATA_ROUTER_V70_TC_2PASS=0 forces 1-pass FP16).
bool router_v70_tc_two_pass();

/// Device scratch bytes required by router_top10_v70_tc (must be zero-initialized once before
/// first use; self-resets atomic counter on every launch so it is CUDA Graph replay safe).
size_t router_v70_tc_scratch_bytes();

/// Single-launch Volta sm_70 fused FP16 Tensor Core (mma.m8n8k4) router + top-10 + softmax
/// (+ optional shared-expert gate dot product w_sgi -> sh_g).
///
/// Supports: n_embd == 2560, n_expert == 512, k == 10, 1 <= n_tok <= 8, sm_70.
/// Reads BF16 weights on the fly (0 extra weight VRAM, no mutation of WeightTable).
/// If w_sgi_bf16 != nullptr && sh_g != nullptr, computes sh_g[t] = dot(x[t], w_sgi) in the same launch.
/// If logits_out != nullptr, also materializes [n_tok, 512] logits (for route_prior/route_resident/tests).
/// Returns true if launched, false if unsupported (caller falls back to BF16 path).
bool router_top10_v70_tc(const float* x, int64_t ldx, const uint16_t* w_router_bf16,
                         const uint16_t* w_sgi_bf16, float* sh_g, float* logits_out,
                         int32_t* ids, float* weights, void* scratch,
                         int64_t n_embd, int64_t n_expert, int k, int n_tok,
                         bool two_pass, void* stream);

/// Convenience overload using router_v70_tc_two_pass().
bool router_top10_v70_tc(const float* x, int64_t ldx, const uint16_t* w_router_bf16,
                         const uint16_t* w_sgi_bf16, float* sh_g, float* logits_out,
                         int32_t* ids, float* weights, void* scratch,
                         int64_t n_embd, int64_t n_expert, int k, int n_tok,
                         void* stream);

}  // namespace strata::kernels
