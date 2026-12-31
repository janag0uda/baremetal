#pragma once
#include <cstdint>
#include <mach-o/dyld.h>
#include <string>
#include <vector>

namespace baremetal {

enum class ModelArch {
    Unknown = 0,
    Qwen4Moe,       // qwen4_moe / qwen4_moe_text (Qwen4-35B-A3B: 40L, H=2048, E=256, top-8)
    Qwen38FlashNext,// qwen4_exp / qwen4_exp_text (Qwen3.8-Flash-Next: 48L, H=2560, E=512, top-10)
    NemoChonk,      // nemochonk / mistral_large5 (Mistral 5 Nano: 40B, H=3072, E=512, top-10, MXFP4+Q8)
    AceMusic,       // ace-music-v1-flash (ACE-Music-V1-Flash: Looped Qwen3.5 LM + Bidir DiT + Audio Decoder)
    MuseGlimmer,    // muse_glimmer / muse_glimmer_text (Muse-Glimmer-1.5-30B: 52L dense, H=6656, 32Q/2KV, DFlash2)
    MiniCPMO        // minicpmo (MiniCPM-o 5.5: 40L Qwen3.5-MoE + SigLIP Vision + Whisper Audio + 20L Llama TTS + CausalHiFT)
};

inline const char* arch_name(ModelArch a) {
    switch (a) {
        case ModelArch::Qwen4Moe: return "qwen4_moe";
        case ModelArch::Qwen38FlashNext: return "qwen4_exp";
        case ModelArch::NemoChonk: return "nemochonk";
        case ModelArch::AceMusic: return "ace_music";
        case ModelArch::MuseGlimmer: return "muse_glimmer";
        case ModelArch::MiniCPMO: return "minicpmo";
        default: return "unknown";
    }
}

inline const char* arch_label(ModelArch a) {
    switch (a) {
        case ModelArch::Qwen4Moe: return "Qwen4-35B-A3B";
        case ModelArch::Qwen38FlashNext: return "Qwen3.8-Flash-Next";
        case ModelArch::NemoChonk: return "NemoChonk-Nano-95B-A7B";
        case ModelArch::AceMusic: return "ACE-Music-V1-Flash";
        case ModelArch::MuseGlimmer: return "Muse-Glimmer-1.5-30B";
        case ModelArch::MiniCPMO: return "MiniCPM-o-5.5";
        default: return "Unknown";
    }
}

inline std::string executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
        size_t pos = buf.find_last_of('/');
        if (pos != std::string::npos) return buf.substr(0, pos);
    }
    return ".";
}

struct SamplingParams {
    float temperature = 0.0f; // <= 0 -> zero-overhead greedy GPU argmax
    float top_p = 1.0f;
    float min_p = 0.0f;       // <= 0 -> disabled
    int top_k = 0;            // <= 0 -> disabled
    uint64_t seed = 0;        // 0 -> random seed
};

struct ImageData {
    std::vector<uint8_t> bytes;
    std::string mime;
};

struct PrefillResult {
    int32_t first_token = -1;
    int cached_tokens = 0;
    int computed_tokens = 0;
    int expanded_prompt_tokens = 0;
    double prefill_ms = 0.0;
    double vision_ms = 0.0;
    double aux_ms = 0.0;      // PLE / Engram lookup CPU ms
};

struct StreamStats {
    int generated_tokens = 0; // excluding first_token
    int spec_rounds = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    bool hit_eos = false;
    double aux_ms = 0.0;      // PLE / Engram CPU ms during decode
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
};

struct LoadOptions {
    std::string model_dir;
    std::string kernel_dir;   // optional override; empty -> auto-resolve relative to executable
    int max_ctx = 8192;
    bool warm_pages = true;
    bool lock_core = true;    // Qwen4 mlock() core text weights
    bool ple_ram = false;     // Qwen4 PLE n-gram table pre-warmed into RAM
    bool kv_int8 = false;     // Qwen4 int8 KV cache
    std::string dflash_dir;   // Qwen4 DFlash 2 drafter dir (empty = disabled)
    int mtp_k = 3;            // Flash-Next MTP draft depth (0 = disabled)
    bool disable_engram = false; // Flash-Next Engram table toggle
    int prefill_bound_ms = 2000; // Bounded prefill command buffer guard (0 = unbounded)
    double keep_alive_sec = 120.0; // MTLResidencySet keep-alive timeout (0 = disabled)
    bool use_dflash_tree = false;  // Muse-Glimmer 8-node Best-First DFlash 2 Tree Verification (--tree)
    std::string prefix_cache_dir;  // Optional on-disk persistent KV/prefix cache directory
};

struct EngineInfo {
    ModelArch arch = ModelArch::Unknown;
    std::string spec_mode = "none"; // "dflash2", "mtp", "none"
    int num_layers = 0;
    int hidden_size = 0;
    int num_experts = 0;
    int top_k = 0;
    int max_ctx = 0;
    int32_t eos_token_id = 248044;
    int32_t im_end_token_id = 248046;
    uint64_t core_weight_bytes = 0;
    uint64_t residency_bytes = 0;
    bool residency_active = false;
    bool supports_vision = false;
};

} // namespace baremetal
