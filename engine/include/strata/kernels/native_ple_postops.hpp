#pragma once
#include "strata/kernels/ple.hpp"
#include "strata/kernels/window_limits.hpp"

namespace strata::kernels {

// Fixed qwen4exp single-token geometry: embd=2560, streams=4, history=9,
// convolution kernel=4/dilation=3. All buffers are caller-owned and capture-safe.
struct NativePlePostopsBuffers {
    float* key;        // 10240, normalized projected key
    float* query;      // 10240, temporary normalized hidden; may equal normalized
    float* gate;       // 4
    float* gated;      // 10240
    float* normalized; // 10240, append this to history AFTER this function
    float* conv;       // 10240
    float* result;     // 10240, may equal hidden exactly
};

// Matches pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d CUDA
// build_ple AFTER the two projections. Only norm_key/query/conv and conv1d_f16
// fields of weights are used. Gamma is full [2560,4]; history is row-fastest
// [9,10240], and F16 taps are [4,10240]. Inputs must be finite.
// Require an explicit stream, nonnull aligned pointers and disjoint writable
// spans, with only the two exact aliases documented above allowed. No allocation
// or synchronization; retain every buffer through any captured graph execution.
void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream);

/// The prompt path: T tokens at once, element for element the arithmetic of T calls of native_ple_postops with
/// the history advanced after each.  `key` (T x 10240) holds the projected keys and is normalized in place;
/// `hidden` (T x 10240) becomes the result; `value` T x 2560; `query_norm` (T x 10240, the normalized hidden, then
/// the normalized gated values), `gated` (T x 10240) and `gate` (T x 4) are scratch; `history` (9 rows per
/// channel) is advanced past the T tokens.
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);

/// The verify window: native_ple_postops_batch whose norms divide by the column count at run time, exactly as
/// native_gr_rms_norm_weighted (the per-token path's) does, so every value is bitwise that of T native_ple_postops
/// calls with the history advanced after each; it also writes `snap` (T x 9 x 10240): the history after each token,
/// as the per-token path's copies leave it for the commit.
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream);


/// PR 6.2b: Tree verify PLE postops: uses dilated conv taps `ple_tap[T][3]` and writes history snapshots `snap`
/// using `ple_hist_src[T][9]` without modifying `history` (committed later from `snap[path[n_keep-1]]`).
/// PR 6.3b: runtime override for Volta fused PLE postops (default follows STRATA_PLE_FUSED_V70, ON unless 0).
void native_ple_set_fused_v70(bool enabled);
bool native_ple_fused_v70_enabled();

void native_ple_postops_tree_snap(float* key, float* hidden, const float* value, const float* history,
                                  const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                  const int32_t* ple_tap, const int32_t* ple_hist_src, float* snap, void* stream);

/// PR 7.2: Multi-slot fused Volta PLE postops for batch windows: each group g owns contiguous rows
/// [first[g], first[g] + ntok[g]) and advances its own `history[g]` (9 x 10240). When `snap != nullptr`,
/// also writes per-row history snapshots `snap[t]` (matching the per-token batch loop bitwise).
struct PleSlotGroups {
    int ng = 0;
    float* history[kWindowMaxT] = {};
    int first[kWindowMaxT] = {};
    int ntok[kWindowMaxT] = {};
};
static_assert(sizeof(PleSlotGroups) <= 2048, "sm_86 4KB kernel param limit");

void native_ple_postops_slots_snap(float* key, float* hidden, const float* value, const PleSlotGroups& groups,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream);

} // namespace strata::kernels
