#pragma once
#include "json.hpp"
#include "tokenizer.hpp"
#include "types.hpp"
#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace baremetal {

class ModelEngine {
public:
    virtual ~ModelEngine() = default;

    virtual bool load(const LoadOptions& opts) = 0;
    virtual void reset() = 0;
    virtual void clear_prefix_cache() = 0;

    virtual EngineInfo info() const = 0;
    virtual const QwenTokenizer& tokenizer() const = 0;
    virtual int current_pos() const = 0;
    virtual uint64_t aux_hits() const = 0;
    virtual uint64_t aux_misses() const = 0;

    // Direct prompt prefill without prefix-cache checkpoint overhead (for CLI / benchmarks).
    virtual PrefillResult prefill(const std::vector<int32_t>& tokens,
                                  const SamplingParams& sampling = {}) = 0;

    // Prompt prefill with automatic prefix-state caching across turns.
    virtual PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                         const std::vector<int>& checkpoint_hints = {},
                                         const SamplingParams& sampling = {}) = 0;

    // Multimodal prompt prefill (text tokens containing <|image_pad|> placeholders + raw image bytes).
    virtual PrefillResult prefill_multimodal(const std::vector<int32_t>& tokens,
                                             const std::vector<ImageData>& images,
                                             const SamplingParams& sampling = {}) {
        (void)images;
        return prefill_cached(tokens, {}, sampling);
    }

    // Generate up to `max_new_tokens` tokens starting from `first_token` (the token returned by prefill).
    // Calls `on_token(tok)` for each newly generated token (not for `first_token`); return false to stop early.
    // `mtp_k_override`: >= 0 overrides Flash-Next's default MTP depth; < 0 uses loaded default.
    virtual StreamStats generate_stream(int32_t first_token,
                                        int max_new_tokens,
                                        int32_t eos_id,
                                        int32_t im_end_id,
                                        const SamplingParams& sampling,
                                        const std::function<bool(int32_t)>& on_token,
                                        int mtp_k_override = -1) = 0;

    // Warm GPU pipelines during server startup (leaves state reset afterwards).
    virtual void warm_pipelines() = 0;

    // Per-component GPU breakdown on a single decode step (prints to stdout/stderr).
    virtual void profile_step(const std::vector<int32_t>& prompt_ids) = 0;
};

// Auto-detect model architecture from `<model_dir>/config.json`.
inline ModelArch detect_arch(const std::string& model_dir) {
    std::ifstream f(model_dir + "/config.json");
    if (!f) return ModelArch::Unknown;
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        JsonValue j = JsonParser::parse(ss.str());
        if (j.contains("model") && j["model"].is_str() &&
            j["model"].as_str().find("ace-music") != std::string::npos) {
            return ModelArch::AceMusic;
        }
        std::string mt = j.contains("model_type") && j["model_type"].is_str() ? j["model_type"].as_str() : "";
        std::string tmt;
        if (j.contains("text_config") && j["text_config"].is_obj()) {
            const auto& tc = j["text_config"];
            if (tc.contains("model_type") && tc["model_type"].is_str()) tmt = tc["model_type"].as_str();
        }
        if (mt == "qwen4_moe" || tmt == "qwen4_moe_text") return ModelArch::Qwen4Moe;
        if (mt == "qwen4_exp" || tmt == "qwen4_exp_text") return ModelArch::Qwen38FlashNext;
        if (mt == "nemochonk" || mt == "mistral_large5" || tmt == "nemochonk") return ModelArch::NemoChonk;
        if (mt == "muse_glimmer" || tmt == "muse_glimmer_text") return ModelArch::MuseGlimmer;
        if (mt == "minicpmo" || mt == "minicpmo5_5" || tmt == "qwen3_5_moe_text") return ModelArch::MiniCPMO;
        // Fallback by architectures array
        if (j.contains("architectures") && j["architectures"].is_arr() && !j["architectures"].arr.empty()) {
            std::string arch = j["architectures"].arr[0].as_str();
            if (arch.find("Qwen4Moe") != std::string::npos) return ModelArch::Qwen4Moe;
            if (arch.find("Qwen4Exp") != std::string::npos) return ModelArch::Qwen38FlashNext;
            if (arch.find("NemoChonk") != std::string::npos || arch.find("MistralLarge5") != std::string::npos) return ModelArch::NemoChonk;
            if (arch.find("MuseGlimmer") != std::string::npos) return ModelArch::MuseGlimmer;
            if (arch.find("MiniCPMO") != std::string::npos) return ModelArch::MiniCPMO;
        }
    } catch (...) {}
    return ModelArch::Unknown;
}

// Backend factories (implemented in src/models/{qwen4,flash_next,nemochonk,acemusic,muse_glimmer}/engine.mm).
std::unique_ptr<ModelEngine> create_qwen4_engine();
std::unique_ptr<ModelEngine> create_flash_next_engine();
std::unique_ptr<ModelEngine> create_nemochonk_engine();
namespace acemusic { std::unique_ptr<ModelEngine> create_acemusic_engine(); }
namespace muse_glimmer { std::unique_ptr<ModelEngine> create_muse_glimmer_engine(); }
namespace minicpmo { std::unique_ptr<ModelEngine> create_minicpmo_engine(); }

inline std::unique_ptr<ModelEngine> create_engine(ModelArch arch) {
    switch (arch) {
        case ModelArch::Qwen4Moe: return create_qwen4_engine();
        case ModelArch::Qwen38FlashNext: return create_flash_next_engine();
        case ModelArch::NemoChonk: return create_nemochonk_engine();
        case ModelArch::AceMusic: return acemusic::create_acemusic_engine();
        case ModelArch::MuseGlimmer: return muse_glimmer::create_muse_glimmer_engine();
        case ModelArch::MiniCPMO: return minicpmo::create_minicpmo_engine();
        default: return nullptr;
    }
}

} // namespace baremetal
