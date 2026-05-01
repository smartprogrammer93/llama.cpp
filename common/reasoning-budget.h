#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

enum common_reasoning_budget_state {
    REASONING_BUDGET_IDLE,         // waiting for start sequence
    REASONING_BUDGET_COUNTING,     // counting down tokens
    REASONING_BUDGET_FORCING,      // forcing budget message + end sequence
    REASONING_BUDGET_WAITING_UTF8, // budget exhausted, waiting for UTF-8 completion
    REASONING_BUDGET_DONE,         // passthrough forever
};

// Creates a reasoning budget sampler that limits token generation inside a
// reasoning block (e.g. between <think> and </think>).
//
// State machine: IDLE -> COUNTING -> WAITING_UTF8 -> FORCING -> DONE
//   IDLE:         passthrough, watching for start_tokens sequence
//   COUNTING:     counting down remaining tokens, watching for natural end_tokens
//   WAITING_UTF8: budget exhausted, allowing tokens to complete a UTF-8 sequence
//   FORCING:      forces forced_tokens token-by-token (all other logits -> -inf)
//   DONE:         passthrough forever
//
// Soft taper (optional; activates when soft_threshold > 0 and soft_bias_max > 0):
//   While COUNTING, once `used_fraction = 1 - remaining/budget` reaches
//   `soft_threshold`, add a logit bias to `end_tokens[end_matcher.pos]` so the
//   model is *encouraged* (not forced) to emit the natural end tag before the
//   hard cap. The bias is computed as
//       scale = (used_fraction - soft_threshold) / (1 - soft_threshold)
//       bias  = soft_floor + (soft_bias_max - soft_floor) * scale^soft_exponent
//   so soft_floor is applied immediately at the threshold (kick-start) and the
//   bias curves up to soft_bias_max at the hard cap. soft_exponent shapes the
//   curve: 1 = linear (legacy), 2 = quadratic (gentle early, steep near cap),
//   <1 = convex (steep early, flat near cap). Helps the model wrap up
//   gracefully on complex prompts instead of being abruptly cut mid-thought.
//
// Parameters:
//   vocab          - vocabulary (used for UTF-8 boundary detection; can be nullptr)
//   start_tokens   - token sequence that activates counting
//   end_tokens     - token sequence for natural deactivation
//   forced_tokens  - token sequence forced when budget expires
//   budget         - max tokens allowed in the reasoning block
//   initial_state  - initial state (default IDLE). Prefill tokens should be
//                    fed via llama_sampler_accept after init, not via this fn.
//   soft_threshold - fraction of budget at which soft taper begins
//                    (e.g. 0.55 = start tapering at 55%% used). 0 disables.
//   soft_bias_max  - maximum logit bonus on end_tokens[0] at the cap (e.g. 8.0)
//                    0 disables.
//   soft_floor     - bias applied immediately at the threshold (kick-start;
//                    e.g. 1.0). 0 = ramp from zero (legacy).
//   soft_exponent  - curve power. 1 = linear ramp (legacy), 2 = quadratic.
//   soft_tokens    - independent ramp reference (token count). When > 0,
//                    the soft taper uses tokens_consumed / soft_tokens as
//                    its scale, instead of the hard-cap budget. 0 = use
//                    the hard-cap budget (legacy).
//
struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state  = REASONING_BUDGET_IDLE,
        float                            soft_threshold = 0.0f,
        float                            soft_bias_max  = 0.0f,
        float                            soft_floor     = 0.0f,
        float                            soft_exponent  = 1.0f,
        int32_t                          soft_tokens    = 0);

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl);
