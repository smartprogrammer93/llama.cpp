#include "reasoning-budget.h"
#include "common.h"
#include "unicode.h"

#include "log.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

struct token_matcher {
    std::vector<llama_token> tokens;
    size_t pos = 0;

    bool advance(llama_token token) {
        if (tokens.empty()) {
            return false;
        }

        if (token == tokens[pos]) {
            pos++;
            if (pos >= tokens.size()) {
                pos = 0;
                return true;
            }
        } else {
            pos = 0;
            if (token == tokens[0]) {
                pos = 1;
            }
        }
        return false;
    }

    void reset() { pos = 0; }
};

struct common_reasoning_budget_ctx {
    const llama_vocab * vocab;

    token_matcher start_matcher;
    token_matcher end_matcher;
    std::vector<llama_token> forced_tokens;

    int32_t budget;           // maximum tokens in reasoning block
    int32_t remaining;        // tokens remaining in budget

    common_reasoning_budget_state state;

    // for forcing
    size_t force_pos;         // next position in forced_tokens to force

    // soft taper: while COUNTING, when used_fraction >= soft_threshold,
    // add a logit bonus to end_matcher.tokens[end_matcher.pos]:
    //   scale = (used_fraction - soft_threshold) / (1 - soft_threshold)
    //   bias  = soft_floor + (soft_bias_max - soft_floor) * scale^soft_exponent
    // Activates when soft_threshold > 0 and soft_bias_max > 0. Disabled by default.
    float soft_threshold;
    float soft_bias_max;
    float soft_floor;
    float soft_exponent;
    int32_t soft_tokens;  // 0 = use ctx->budget
};

static const char * common_reasoning_budget_name(const struct llama_sampler * /*smpl*/) {
    return "reasoning-budget";
}

static void common_reasoning_budget_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    switch (ctx->state) {
        case REASONING_BUDGET_IDLE:
        {
            if (ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                LOG_INF("reasoning-budget: activated, budget=%d tokens\n", ctx->budget);

                if (ctx->remaining <= 0) {
                    ctx->state = REASONING_BUDGET_FORCING;
                    ctx->force_pos = 0;
                    LOG_INF("reasoning-budget: budget=0, forcing immediately\n");
                }
            }
            break;
        }
        case REASONING_BUDGET_COUNTING:
        case REASONING_BUDGET_WAITING_UTF8:
        {
            if (ctx->end_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_DONE;
                LOG_INF("reasoning-budget: deactivated (natural end)\n");
                break;
            }

            bool utf8_complete = true;
            if (ctx->vocab != nullptr) {
                const std::string piece = common_token_to_piece(ctx->vocab, token, false);
                utf8_complete = common_utf8_is_complete(piece);
            }

            if (ctx->state == REASONING_BUDGET_WAITING_UTF8) {
                if (utf8_complete) {
                    ctx->state = REASONING_BUDGET_FORCING;
                    ctx->force_pos = 0;
                    ctx->end_matcher.reset();
                    LOG_INF("reasoning-budget: UTF-8 complete, now forcing end sequence\n");
                }
            } else if (ctx->state == REASONING_BUDGET_COUNTING) {
                ctx->remaining--;
                if (ctx->remaining <= 0) {
                    if (utf8_complete) {
                        ctx->state = REASONING_BUDGET_FORCING;
                        ctx->force_pos = 0;
                        ctx->end_matcher.reset();
                        LOG_INF("reasoning-budget: budget exhausted, forcing end sequence\n");
                    } else {
                        ctx->state = REASONING_BUDGET_WAITING_UTF8;
                        ctx->end_matcher.reset();
                        LOG_INF("reasoning-budget: budget exhausted, waiting for UTF-8 completion\n");
                    }
                }
            }
            break;
        }
        case REASONING_BUDGET_FORCING:
            ctx->force_pos++;
            if (ctx->force_pos >= ctx->forced_tokens.size()) {
                ctx->state = REASONING_BUDGET_DONE;
                LOG_INF("reasoning-budget: forced sequence complete, done\n");
            }
            break;
        case REASONING_BUDGET_DONE:
        {
            // Re-arm on a new start tag: some models emit multiple <think> blocks
            // per response, and each should get a fresh budget window. Also fixes
            // the multi-turn case where prefill processing of a prior turn's
            // <think>...</think> would walk us to DONE before this turn's
            // generation begins.
            if (ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                ctx->force_pos = 0;
                ctx->end_matcher.reset();
                LOG_INF("reasoning-budget: re-activated on new start tag, budget=%d tokens\n", ctx->budget);

                if (ctx->remaining <= 0) {
                    ctx->state = REASONING_BUDGET_FORCING;
                    ctx->force_pos = 0;
                    LOG_INF("reasoning-budget: budget=0, forcing immediately\n");
                }
            }
            break;
        }
    }
}

static void common_reasoning_budget_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    // Soft taper: while COUNTING, encourage the natural end-tag once the
    // model has consumed `soft_threshold` of its budget. Bias =
    //   soft_floor + (soft_bias_max - soft_floor) * scale^soft_exponent
    // where scale ramps from 0 at the threshold to 1 at the hard cap. With
    // soft_floor > 0 the model gets an immediate kick-start at the threshold;
    // soft_exponent > 1 makes the curve concave (gentle early, steep near
    // the cap) so the model has runway to wrap up gracefully.
    if (ctx->state == REASONING_BUDGET_COUNTING &&
            ctx->soft_threshold > 0.0f && ctx->soft_bias_max > 0.0f &&
            !ctx->end_matcher.tokens.empty() && ctx->budget > 0) {
        // Soft taper ramp reference: prefer soft_tokens (independent of the
        // hard-cap budget) when set, otherwise fall back to budget.
        const int32_t soft_ref = ctx->soft_tokens > 0 ? ctx->soft_tokens : ctx->budget;
        const int32_t consumed = ctx->budget - ctx->remaining;
        const float used_fraction = (float) consumed / (float) soft_ref;
        if (used_fraction >= ctx->soft_threshold && ctx->soft_threshold < 1.0f) {
            float scale = (used_fraction - ctx->soft_threshold) /
                          (1.0f - ctx->soft_threshold);
            if (scale > 1.0f) scale = 1.0f;  // clamp past soft_tokens (defensive)
            const float curved = (ctx->soft_exponent == 1.0f)
                                 ? scale
                                 : powf(scale, ctx->soft_exponent);
            const float bias = ctx->soft_floor +
                               (ctx->soft_bias_max - ctx->soft_floor) * curved;
            const llama_token target =
                ctx->end_matcher.tokens[ctx->end_matcher.pos % ctx->end_matcher.tokens.size()];
            for (size_t i = 0; i < cur_p->size; i++) {
                if (cur_p->data[i].id == target) {
                    cur_p->data[i].logit += bias;
                    break;
                }
            }
        }
    }

    if (ctx->state != REASONING_BUDGET_FORCING) {
        // passthrough — don't modify logits
        return;
    }

    if (ctx->force_pos >= ctx->forced_tokens.size()) {
        return;
    }

    const llama_token forced = ctx->forced_tokens[ctx->force_pos];

    // set all logits to -inf except the forced token
    for (size_t i = 0; i < cur_p->size; i++) {
        if (cur_p->data[i].id != forced) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

static void common_reasoning_budget_reset(struct llama_sampler * smpl) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;
    ctx->state = REASONING_BUDGET_IDLE;
    ctx->remaining = ctx->budget;
    ctx->start_matcher.reset();
    ctx->end_matcher.reset();
    ctx->force_pos = 0;
}

// forward declaration for use in clone
static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab * vocab, const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens, const std::vector<llama_token> & forced_tokens,
        int32_t budget, common_reasoning_budget_state initial_state,
        float soft_threshold, float soft_bias_max,
        float soft_floor, float soft_exponent, int32_t soft_tokens);

static struct llama_sampler * common_reasoning_budget_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const common_reasoning_budget_ctx *) smpl->ctx;
    return common_reasoning_budget_init_state(
        ctx->vocab,
        ctx->start_matcher.tokens,
        ctx->end_matcher.tokens,
        ctx->forced_tokens,
        ctx->budget,
        ctx->state,
        ctx->soft_threshold,
        ctx->soft_bias_max,
        ctx->soft_floor,
        ctx->soft_exponent,
        ctx->soft_tokens);
}

static void common_reasoning_budget_free(struct llama_sampler * smpl) {
    delete (common_reasoning_budget_ctx *) smpl->ctx;
}

static struct llama_sampler_i common_reasoning_budget_i = {
    /* .name              = */ common_reasoning_budget_name,
    /* .accept            = */ common_reasoning_budget_accept,
    /* .apply             = */ common_reasoning_budget_apply,
    /* .reset             = */ common_reasoning_budget_reset,
    /* .clone             = */ common_reasoning_budget_clone,
    /* .free              = */ common_reasoning_budget_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab             * vocab,
        const std::vector<llama_token>       & start_tokens,
        const std::vector<llama_token>       & end_tokens,
        const std::vector<llama_token>       & forced_tokens,
        int32_t                                budget,
        common_reasoning_budget_state          initial_state,
        float                                  soft_threshold,
        float                                  soft_bias_max,
        float                                  soft_floor,
        float                                  soft_exponent,
        int32_t                                soft_tokens) {
    // promote COUNTING with budget <= 0 to FORCING
    if (initial_state == REASONING_BUDGET_COUNTING && budget <= 0) {
        initial_state = REASONING_BUDGET_FORCING;
    }

    return llama_sampler_init(
        /* .iface = */ &common_reasoning_budget_i,
        /* .ctx   = */ new common_reasoning_budget_ctx {
            /* .vocab          = */ vocab,
            /* .start_matcher  = */ { start_tokens, 0 },
            /* .end_matcher    = */ { end_tokens, 0 },
            /* .forced_tokens  = */ forced_tokens,
            /* .budget         = */ budget,
            /* .remaining      = */ budget,
            /* .state          = */ initial_state,
            /* .force_pos      = */ 0,
            /* .soft_threshold = */ soft_threshold,
            /* .soft_bias_max  = */ soft_bias_max,
            /* .soft_floor     = */ soft_floor,
            /* .soft_exponent  = */ soft_exponent,
            /* .soft_tokens    = */ soft_tokens,
        }
    );
}

struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state,
        float                            soft_threshold,
        float                            soft_bias_max,
        float                            soft_floor,
        float                            soft_exponent,
        int32_t                          soft_tokens) {
    return common_reasoning_budget_init_state(vocab, start_tokens, end_tokens, forced_tokens,
        budget, initial_state, soft_threshold, soft_bias_max, soft_floor, soft_exponent, soft_tokens);
}

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl) {
    if (!smpl) {
        return REASONING_BUDGET_IDLE;
    }
    return ((const common_reasoning_budget_ctx *)smpl->ctx)->state;
}
