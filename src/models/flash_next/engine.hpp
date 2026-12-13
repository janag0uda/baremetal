#pragma once
#include "../../core/engine.hpp"
#include "engram.hpp"
#include "weights.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace baremetal::flash_next {

using baremetal::SamplingParams;
using baremetal::PrefillResult;

struct MTPStats {
    int rounds = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_generated = 0;
    bool hit_eos = false;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
};

class QFlashEngine {
public:
    struct Impl;

    QFlashEngine();
    ~QFlashEngine();

    bool init(const std::string& model_dir,
              const std::string& kernel_dir,
              int max_seq = 16384,
              bool warm_pages = false,
              bool disable_engram = false,
              int prefill_bound_ms = 2000,
              double keep_alive_sec = 0.0);

    void reset_state();

    int32_t step(int32_t token_id, bool compute_logits = true, float* out_logits = nullptr);

    int32_t prefill(const std::vector<int32_t>& tokens);

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {});

    MTPStats generate_mtp(int32_t first_token,
                          int max_new_tokens,
                          int mtp_k,
                          int32_t eos_id,
                          int32_t im_end_id,
                          const std::function<bool(int32_t)>& on_token,
                          const SamplingParams& sampling = {});

    void profile_step(int32_t token_id);

    int32_t mtp_step(int32_t next_tok_id, int mtp_pos);

    const ModelConfig& config() const;
    uint64_t mapped_weight_bytes() const;
    uint64_t residency_bytes() const;
    bool residency_active() const;
    int current_pos() const;
    uint64_t engram_hits() const;
    uint64_t engram_misses() const;

private:
    Impl* impl_ = nullptr;
};

} // namespace baremetal::flash_next
