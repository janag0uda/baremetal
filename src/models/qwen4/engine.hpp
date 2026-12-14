#pragma once
#include "../../core/engine.hpp"
#include "ple_streamer.hpp"
#include "weights.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace baremetal::qwen4 {

using baremetal::SamplingParams;
using baremetal::PrefillResult;
using baremetal::ImageData;
using baremetal::QwenTokenizer;

struct BenchProfile {
    double hc_ms = 0;
    double ple_ms = 0;
    double linear_attn_ms = 0;
    double full_attn_ms = 0;
    double moe_ms = 0;
    double lm_head_ms = 0;
    double ple_cpu_ms = 0;
    double total_ms = 0;
};

struct GenStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ple_cpu_ms = 0.0;
    uint64_t ple_hits = 0;
    uint64_t ple_misses = 0;
    int spec_steps = 0;
    int spec_accepted = 0;
};

class Qwen4Engine {
    struct Impl;
    Impl* impl_ = nullptr;

public:
    Qwen4Engine();
    ~Qwen4Engine();

    bool load(const std::string& model_dir, int max_ctx = 8192, bool warm_pages = true,
              bool lock_core = false, bool ple_ram = false, bool kv_int8 = false,
              const std::string& dflash_dir = "", const std::string& kernel_dir = "",
              int prefill_bound_ms = 2000, double keep_alive_sec = 0.0);
    void reset();
    void clear_prefix_cache();

    const Qwen4Config& config() const;
    const QwenTokenizer& tokenizer() const;
    uint64_t core_weight_bytes() const;
    uint64_t residency_bytes() const;
    bool residency_active() const;
    uint64_t ple_hits() const;
    uint64_t ple_misses() const;
    int current_pos() const;
    int max_ctx() const;
    bool has_dflash() const;
    bool supports_vision() const;

    int32_t prefill(const std::vector<int32_t>& tokens, double* prefill_ms_out = nullptr, double* ple_ms_out = nullptr);

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {});

    PrefillResult prefill_multimodal(const std::vector<int32_t>& tokens,
                                     const std::vector<ImageData>& images,
                                     const SamplingParams& sampling = {});

    int32_t decode_step(int32_t tok_id, double* ple_ms_out = nullptr, const SamplingParams& sampling = {});

    int decode_spec_step(int32_t anchor_tok, int max_emit, std::vector<int32_t>& out_tokens,
                         double* ple_ms_out = nullptr, const SamplingParams& sampling = {});

    BenchProfile profile_decode_step(int32_t tok_id);

    std::string generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        GenStats* stats_out = nullptr,
        const std::function<void(const std::string&)>& on_token = nullptr);
};

} // namespace baremetal::qwen4
