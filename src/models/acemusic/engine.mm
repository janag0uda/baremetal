#import "engine.hpp"
#import "../../core/residency.hpp"
#import "../../core/tokenizer.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace baremetal::acemusic {

namespace {

using Clock = std::chrono::steady_clock;

struct Conv2dParamsHost {
    uint32_t T_in;
    uint32_t F_in;
    uint32_t C_in;
    uint32_t C_out;
    uint32_t N_total;
    uint32_t KT;
    uint32_t KF;
    uint32_t pad_t;
    uint32_t pad_f;
    uint32_t stride_t;
    uint32_t stride_f;
    uint32_t n_tp;
    uint32_t n_fp;
    uint32_t mode;
    uint32_t t_phases[4];
    uint32_t f_phases[4];
};

static inline std::string trim_str(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static inline std::string lower_str(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return s;
}

static inline bool is_instrumental_lyric(const std::string& lyrics) {
    if (trim_str(lyrics).empty()) return true;
    std::istringstream iss(lyrics);
    std::string line;
    while (std::getline(iss, line)) {
        std::string st = trim_str(line);
        if (st.empty()) continue;
        // Check if line consists purely of [bracketed] tags
        size_t pos = 0;
        bool only_tags = true;
        while (pos < st.size()) {
            while (pos < st.size() && (st[pos] == ' ' || st[pos] == '\t')) ++pos;
            if (pos >= st.size()) break;
            if (st[pos] == '[') {
                size_t close = st.find(']', pos + 1);
                if (close == std::string::npos) { only_tags = false; break; }
                pos = close + 1;
            } else {
                only_tags = false;
                break;
            }
        }
        if (!only_tags) return false;
    }
    return true;
}

static inline std::string prepare_user_prompt(const std::string& caption, const std::string& lyrics, bool force_inst) {
    std::string cap = trim_str(caption);
    std::string norm_lyr;
    if (force_inst || is_instrumental_lyric(lyrics)) {
        norm_lyr = "[Instrumental]";
    } else {
        std::string tmp;
        tmp.reserve(lyrics.size());
        for (size_t i = 0; i < lyrics.size(); ++i) {
            if (lyrics[i] == '\r') {
                if (i + 1 < lyrics.size() && lyrics[i + 1] == '\n') continue;
                tmp.push_back('\n');
            } else {
                tmp.push_back(lyrics[i]);
            }
        }
        std::istringstream iss(tmp);
        std::string line;
        bool first = true;
        while (std::getline(iss, line)) {
            if (!first) norm_lyr.push_back('\n');
            first = false;
            norm_lyr += trim_str(line);
        }
    }
    std::string out = "# Caption\n" + cap + "\n\n# Lyric\n" + norm_lyr + "\n";
    if (out.size() > 4096) out.resize(4096);
    return out;
}

static inline std::string build_chat_prompt(const std::string& user_prompt, bool use_abc) {
    // Exact contract.py:build_chat_prompt (system prompt rstripped!)
    return std::string("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n")
         + "<|im_start|>user\n" + user_prompt + "\n\n# Reference\nnone\nuse_abc: " + (use_abc ? "true" : "false")
         + "<|im_end|>\n<|im_start|>assistant\n";
}

// Parse simple YAML plan inside <think>...</think>
static bool parse_plan_yaml(const std::string& raw_plan, PlanMetadata& meta) {
    meta = PlanMetadata{};
    meta.raw_plan = raw_plan;
    size_t s = raw_plan.find("<think>");
    size_t e = raw_plan.find("</think>");
    if (e == std::string::npos) return false;
    size_t body_start = (s == std::string::npos) ? 0 : s + 7;
    if (body_start > e) return false;
    std::string body = raw_plan.substr(body_start, e - body_start);

    std::istringstream iss(body);
    std::string line;
    std::string cur_key;
    std::map<std::string, std::string> kv;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        // Check if top-level key: value
        bool is_indented = (!line.empty() && (line[0] == ' ' || line[0] == '\t'));
        size_t colon = line.find(':');
        if (!is_indented && colon != std::string::npos && colon > 0) {
            bool valid_key = true;
            for (size_t i = 0; i < colon; ++i) {
                char c = line[i];
                if (!((c >= 'a' && c <= 'z') || c == '_')) { valid_key = false; break; }
            }
            if (valid_key) {
                cur_key = line.substr(0, colon);
                std::string val = trim_str(line.substr(colon + 1));
                if (val.size() >= 2 && ((val.front() == '"' && val.back() == '"') || (val.front() == '\'' && val.back() == '\''))) {
                    val = val.substr(1, val.size() - 2);
                }
                kv[cur_key] = val;
                continue;
            }
        }
        // Folded continuation line (YAML multiline caption)
        if (!cur_key.empty() && !trim_str(line).empty()) {
            if (!kv[cur_key].empty()) kv[cur_key] += " ";
            kv[cur_key] += trim_str(line);
        }
    }

    auto clean_val = [](const std::string& v) -> std::string {
        std::string t = trim_str(v);
        std::string lo = lower_str(t);
        if (t.empty() || lo == "n/a" || lo == "none" || lo == "null") return "";
        return t;
    };
    meta.bpm           = clean_val(kv["bpm"]);
    meta.caption       = clean_val(kv["caption"]);
    meta.duration      = clean_val(kv["duration"]);
    meta.keyscale      = clean_val(kv["keyscale"]);
    meta.language      = clean_val(kv["language"]);
    meta.timesignature = clean_val(kv["timesignature"]);

    if (meta.duration.empty()) return false;
    try {
        double d = std::stod(meta.duration);
        if (!std::isfinite(d) || d <= 0.0) return false;
        meta.duration_seconds = d;
    } catch (...) {
        return false;
    }
    return true;
}

// Check if plan matches all user-given fields; if not, return forced prefix to resume from (stages.py:given_plan_prefix)
static std::string given_plan_prefix(const std::string& plan, const std::map<std::string, std::string>& given) {
    static const char* kOrder[6] = {"bpm", "caption", "duration", "keyscale", "language", "timesignature"};
    struct Found { size_t pos; std::string key; std::string val; int order_idx; };
    std::vector<Found> fields;
    size_t pos = 0;
    while (pos < plan.size()) {
        size_t nl = plan.find('\n', pos);
        size_t end = (nl == std::string::npos) ? plan.size() : nl;
        std::string line = plan.substr(pos, end - pos);
        size_t col = line.find(':');
        if (col != std::string::npos && col > 0) {
            std::string k = line.substr(0, col);
            int oidx = -1;
            for (int i = 0; i < 6; ++i) if (k == kOrder[i]) { oidx = i; break; }
            if (oidx >= 0) {
                fields.push_back({pos, k, trim_str(line.substr(col + 1)), oidx});
            }
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }

    for (int oi = 0; oi < 6; ++oi) {
        std::string key = kOrder[oi];
        auto git = given.find(key);
        if (git == given.end()) continue;
        const Found* written = nullptr;
        for (const auto& f : fields) if (f.key == key) { written = &f; break; }
        if (written && written->val == git->second) continue;
        size_t cut = plan.find("</think>");
        if (cut == std::string::npos) cut = plan.size();
        if (written) {
            cut = written->pos;
        } else {
            for (const auto& f : fields) {
                if (f.order_idx > oi && f.pos < cut) cut = f.pos;
            }
        }
        return plan.substr(0, cut) + key + ": " + git->second + "\n";
    }
    return "";
}

static std::string format_dit_prompt(const PlanMetadata& meta, const std::string& fallback_caption, double dur_sec) {
    auto meta_txt = [](const std::string& v) -> std::string {
        std::string t = trim_str(v);
        std::string lo = lower_str(t);
        if (t.empty() || t == "-1" || lo == "none" || lo == "null" || lo == "n/a") return "N/A";
        return t;
    };
    std::string ts = meta_txt(meta.timesignature);
    if (ts != "N/A") {
        size_t p = ts.find("time signature");
        if (p != std::string::npos) ts.erase(p, 14);
        ts = meta_txt(ts);
    }
    std::string cap = meta.caption.empty() ? fallback_caption : meta.caption;
    int dur_i = (int)std::ceil(dur_sec);
    std::ostringstream oss;
    oss << "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
        << "# Caption\n" << cap << "\n\n"
        << "# Metas\n"
        << "- bpm: " << meta_txt(meta.bpm) << "\n"
        << "- timesignature: " << ts << "\n"
        << "- keyscale: " << meta_txt(meta.keyscale) << "\n"
        << "- duration: " << dur_i << " seconds\n"
        << "<|endoftext|>\n";
    return oss.str();
}

static std::string format_dit_lyric(const std::string& planned_lang, const std::string& user_lang,
                                    const std::string& lyrics, bool instrumental) {
    std::string lang = "zxx";
    if (!instrumental && !is_instrumental_lyric(lyrics)) {
        std::string cand = !user_lang.empty() ? user_lang : planned_lang;
        size_t comma = cand.find(',');
        if (comma != std::string::npos) cand = cand.substr(0, comma);
        cand = trim_str(cand);
        std::string lo = lower_str(cand);
        if (!cand.empty() && lo != "unknown" && lo != "und" && lo != "zxx" && lo != "none" && lo != "null" && lo != "n/a") {
            lang = cand;
        } else {
            // Simple script heuristic fallback (Devanagari -> hi, else en)
            bool has_deva = false;
            for (size_t i = 0; i + 2 < lyrics.size(); ++i) {
                if ((uint8_t)lyrics[i] == 0xE0 && ((uint8_t)lyrics[i + 1] == 0xA4 || (uint8_t)lyrics[i + 1] == 0xA5)) {
                    has_deva = true;
                    break;
                }
            }
            lang = has_deva ? "hi" : "en";
        }
    }
    std::string lyr = (instrumental || is_instrumental_lyric(lyrics)) ? "[Instrumental]" : lyrics;
    return "# Languages\n" + lang + "\n\n# Lyric\n" + lyr + "<|endoftext|>\n";
}

// Exact ACE-Music sampling: windowed repetition penalty -> temperature -> top_k -> renormalize -> top_p -> multinomial
static int32_t sample_logits_ace(float* logits,
                                 int n_logits,
                                 const StageSampling& sp,
                                 const std::vector<int32_t>& history_local_idx,
                                 std::mt19937_64& rng) {
    // 1. Windowed repetition penalty (penalty ** occurrences in last window tokens)
    if (sp.repetition_penalty > 1.0f && sp.repetition_window > 0 && !history_local_idx.empty()) {
        int start = std::max(0, (int)history_local_idx.size() - sp.repetition_window);
        std::unordered_map<int32_t, int> counts;
        for (int i = start; i < (int)history_local_idx.size(); ++i) {
            int32_t idx = history_local_idx[i];
            if (idx >= 0 && idx < n_logits) counts[idx]++;
        }
        for (const auto& kv : counts) {
            float mult = std::pow(sp.repetition_penalty, (float)kv.second);
            float v = logits[kv.first];
            if (std::isfinite(v)) {
                logits[kv.first] = (v < 0.0f) ? (v * mult) : (v / mult);
            }
        }
    }

    // Greedy if temperature <= 0
    if (sp.temperature <= 1e-5f) {
        int best = 0;
        float best_v = -1e38f;
        for (int i = 0; i < n_logits; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    // 2. Top-K selection
    int k = (sp.top_k > 0 && sp.top_k < n_logits) ? sp.top_k : n_logits;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n_logits);
    for (int i = 0; i < n_logits; ++i) {
        if (logits[i] > -1e29f) cand.push_back({logits[i], i});
    }
    if (cand.empty()) return 0;
    if ((int)cand.size() > k) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) {
                             return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                         });
        cand.resize(k);
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) {
                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
              });

    // 3. Softmax over top-k at temperature
    float inv_t = 1.0f / sp.temperature;
    float mx = cand[0].first;
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        double p = std::exp((double)(cand[i].first - mx) * (double)inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) return cand[0].second;
    for (double& p : probs) p /= sum;

    // 4. Top-P truncation (keep prefix until cumsum >= top_p, including crossing token)
    double top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? (double)sp.top_p : 1.0;
    size_t keep = cand.size();
    if (top_p < 1.0) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    double norm = 0.0;
    for (size_t i = 0; i < keep; ++i) norm += probs[i];
    std::uniform_real_distribution<double> u01(0.0, norm);
    double r = u01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
}

static inline std::string generate_track_id() {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    char buf[64];
    snprintf(buf, sizeof(buf), "ace-%lld", (long long)ms);
    return std::string(buf);
}

} // namespace

// ============================================================================
// AceMusicEngineImpl
// ============================================================================
class AceMusicEngineImpl final : public AceMusicEngine {
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;

    // Metal Compute Pipelines
    id<MTLComputePipelineState> p_offset_rmsnorm_ = nil;
    id<MTLComputePipelineState> p_add_f32_ = nil;
    id<MTLComputePipelineState> p_f32_to_f16_ = nil;
    id<MTLComputePipelineState> p_swiglu_to_f16_ = nil;
    id<MTLComputePipelineState> p_lm_embed_q8_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_idx_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_amx_ = nil;
    id<MTLComputePipelineState> p_loop_boundary_ = nil;
    id<MTLComputePipelineState> p_gdn_decode_conv_ = nil;
    id<MTLComputePipelineState> p_gdn_decode_step_ = nil;
    id<MTLComputePipelineState> p_gdn_conv_silu_seq_ = nil;
    id<MTLComputePipelineState> p_gdn_save_conv_ = nil;
    id<MTLComputePipelineState> p_gdn_prep_scan_ = nil;
    id<MTLComputePipelineState> p_gdn_scan_seq_ = nil;
    id<MTLComputePipelineState> p_gdn_norm_gate_seq_ = nil;
    id<MTLComputePipelineState> p_attn_prep_seq_ = nil;
    id<MTLComputePipelineState> p_gqa_sdpa_gated_ = nil;
    id<MTLComputePipelineState> p_gemm_bf16_amx_ = nil;
    id<MTLComputePipelineState> p_embed_bf16_ = nil;
    id<MTLComputePipelineState> p_dit_pack_8192_ = nil;
    id<MTLComputePipelineState> p_dit_refiner_ = nil;
    id<MTLComputePipelineState> p_dec_snake_1d_ = nil;
    id<MTLComputePipelineState> p_dec_snake_2d_ = nil;
    id<MTLComputePipelineState> p_dec_bn_reshape_ = nil;
    id<MTLComputePipelineState> p_dec_split_side_ = nil;
    id<MTLComputePipelineState> p_dec_gemm_f16_amx_ = nil;
    id<MTLComputePipelineState> p_dec_conv2d_amx_ = nil;
    id<MTLComputePipelineState> p_dec_output_conv7x7_ = nil;

    AceMusicWeights w_;
    QwenTokenizer lm_tok_;
    QwenTokenizer dit_tok_;
    FastISTFT istft_;
    MetalResidency residency_;

    int max_ctx_ = 16384;
    int lm_pos_ = 0;

    // LM Caches (allocated for max depth=3 -> 40 logical layers: 30 GDN, 10 Full Attn)
    std::vector<id<MTLBuffer>> lm_gdn_conv_;   // [30] x F32 [6144, 3]
    std::vector<id<MTLBuffer>> lm_gdn_state_;  // [30] x F32 [16, 128, 128]
    std::vector<id<MTLBuffer>> lm_k_cache_;    // [10] x F16 [2, max_ctx, 256]
    std::vector<id<MTLBuffer>> lm_v_cache_;    // [10] x F16 [2, max_ctx, 256]

    // LM Scratch Buffers (up to max_prefill_chunk = 2048 tokens)
    static constexpr int kMaxLMChunk = 2048;
    id<MTLBuffer> lm_tok_ids_ = nil;
    id<MTLBuffer> lm_x_ = nil;        // F32 [2048, 2048]
    id<MTLBuffer> lm_x_h_ = nil;      // F16 [2048, 2048]
    id<MTLBuffer> lm_delta_ = nil;    // F32 [2048, 2048]
    id<MTLBuffer> lm_write_ = nil;    // F32 [2048, 2048]
    id<MTLBuffer> lm_proj_ = nil;     // F32 [2048, 2048]
    id<MTLBuffer> lm_qkv_ = nil;      // F32 [2048, 6144] (also MLP gate)
    id<MTLBuffer> lm_conv_out_ = nil; // F32 [2048, 6144] (also MLP up)
    id<MTLBuffer> lm_z_ = nil;        // F32 [2048, 2048]
    id<MTLBuffer> lm_a_ = nil;        // F32 [2048, 16]
    id<MTLBuffer> lm_b_ = nil;        // F32 [2048, 16]
    id<MTLBuffer> lm_qn_ = nil;       // F32 [2048, 2048]
    id<MTLBuffer> lm_kn_ = nil;       // F32 [2048, 2048]
    id<MTLBuffer> lm_gb_ = nil;       // F32 [2048, 32]
    id<MTLBuffer> lm_y_ = nil;        // F32 [2048, 2048]
    id<MTLBuffer> lm_out_h_ = nil;    // F16 [2048, 6144]
    id<MTLBuffer> lm_q_raw_ = nil;    // F32 [2048, 4096]
    id<MTLBuffer> lm_k_raw_ = nil;    // F32 [2048, 512]
    id<MTLBuffer> lm_v_raw_ = nil;    // F32 [2048, 512]
    id<MTLBuffer> lm_q_ = nil;        // F32 [2048, 2048]
    id<MTLBuffer> lm_gate_ = nil;     // F32 [2048, 2048]
    id<MTLBuffer> lm_logits_ = nil;   // F32 [280845]
    id<MTLBuffer> lm_stop_ids_ = nil; // I32 [2]

    // DiT Scratch Buffers (resized dynamically for S)
    int dit_cap_S_ = 0;
    id<MTLBuffer> dit_x_ = nil;
    id<MTLBuffer> dit_x_h_ = nil;
    id<MTLBuffer> dit_delta_ = nil;
    id<MTLBuffer> dit_qkv_ = nil;
    id<MTLBuffer> dit_conv_ = nil;
    id<MTLBuffer> dit_z_ = nil;
    id<MTLBuffer> dit_a_ = nil;
    id<MTLBuffer> dit_b_ = nil;
    id<MTLBuffer> dit_qn_ = nil;
    id<MTLBuffer> dit_kn_ = nil;
    id<MTLBuffer> dit_gb_ = nil;
    id<MTLBuffer> dit_y_ = nil;
    id<MTLBuffer> dit_out_h_ = nil;
    id<MTLBuffer> dit_q_raw_ = nil;
    id<MTLBuffer> dit_k_raw_ = nil;
    id<MTLBuffer> dit_v_raw_ = nil;
    id<MTLBuffer> dit_q_ = nil;
    id<MTLBuffer> dit_gate_ = nil;
    id<MTLBuffer> dit_k_tmp_ = nil;
    id<MTLBuffer> dit_v_tmp_ = nil;
    id<MTLBuffer> dit_ref_q_ = nil;
    id<MTLBuffer> dit_dummy_state_ = nil;

    // DiT Condition LRU Cache (text -> [len, 1024] F32)
    struct TextCacheEntry {
        std::string text;
        int tokens = 0;
        std::vector<float> emb;
    };
    std::list<TextCacheEntry> prompt_cache_;
    std::list<TextCacheEntry> lyric_cache_;

    // Audio Decoder Scratch Buffers (fixed for max chunk_frames = 128)
    id<MTLBuffer> dec_in_f32_ = nil;      // F32 [128, 128]
    id<MTLBuffer> dec_bn_h_ = nil;        // F16 [128, 8192]
    id<MTLBuffer> dec_bn_f32_ = nil;      // F32 [128, 8192]
    id<MTLBuffer> dec_bn_short_ = nil;    // F32 [128, 8192]
    id<MTLBuffer> dec_presplit_ = nil;    // F16 [128, 8, 2048]
    id<MTLBuffer> dec_ping_ = nil;        // F16 [512 * 2048 * 128] = 256 MB
    id<MTLBuffer> dec_pong_ = nil;        // F16 [512 * 2048 * 128] = 256 MB
    id<MTLBuffer> dec_short_ = nil;       // F16 [512 * 1024 * 128] = 128 MB
    id<MTLBuffer> dec_spec_ = nil;        // F32 [512 * 2048 * 2] = 8 MB

    std::atomic<bool> cancel_flag_{false};
    std::atomic<bool> generating_{false};

    id<MTLBuffer> alloc_buf(size_t bytes) {
        return [device_ newBufferWithLength:std::max<size_t>(bytes, 16)
                                    options:MTLResourceStorageModeShared];
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "[acemusic] Missing Metal kernel: %s\n", name);
            return nil;
        }
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[acemusic] Pipeline error (%s): %s\n", name, [[err localizedDescription] UTF8String]);
        }
        return pso;
    }

    void ensure_dit_scratch(int S) {
        if (S <= dit_cap_S_) return;
        int cap = std::max(S, 1536);
        cap = ((cap + 255) / 256) * 256;
        dit_cap_S_ = cap;
        dit_x_       = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_x_h_     = alloc_buf((size_t)cap * 2048 * sizeof(uint16_t));
        dit_delta_   = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_qkv_     = alloc_buf((size_t)cap * 6144 * sizeof(float));
        dit_conv_    = alloc_buf((size_t)cap * 6144 * sizeof(float));
        dit_z_       = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_a_       = alloc_buf((size_t)cap * 16   * sizeof(float));
        dit_b_       = alloc_buf((size_t)cap * 16   * sizeof(float));
        dit_qn_      = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_kn_      = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_gb_      = alloc_buf((size_t)cap * 32   * sizeof(float));
        dit_y_       = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_out_h_   = alloc_buf((size_t)cap * 6144 * sizeof(uint16_t));
        dit_q_raw_   = alloc_buf((size_t)cap * 4096 * sizeof(float));
        dit_k_raw_   = alloc_buf((size_t)cap * 512  * sizeof(float));
        dit_v_raw_   = alloc_buf((size_t)cap * 512  * sizeof(float));
        dit_q_       = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_gate_    = alloc_buf((size_t)cap * 2048 * sizeof(float));
        dit_k_tmp_   = alloc_buf((size_t)2 * cap * 256 * sizeof(uint16_t));
        dit_v_tmp_   = alloc_buf((size_t)2 * cap * 256 * sizeof(uint16_t));
        dit_ref_q_   = alloc_buf((size_t)cap * 2048 * sizeof(float));
        if (!dit_dummy_state_) dit_dummy_state_ = alloc_buf(16);
    }

    // ------------------------------------------------------------------------
    // Metal Encoding Helpers
    // ------------------------------------------------------------------------
    void enc_offset_rmsnorm(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> x, uint64_t x_off,
                            id<MTLBuffer> delta, uint64_t d_off,
                            const RawTensor& w,
                            id<MTLBuffer> out_f32, id<MTLBuffer> out_h,
                            uint32_t T, uint32_t D, float eps, uint32_t add_delta,
                            float norm_offset) {
        [enc setComputePipelineState:p_offset_rmsnorm_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:(delta ? delta : x) offset:(delta ? d_off : 0) atIndex:1];
        [enc setBuffer:w.buf offset:w.off atIndex:2];
        [enc setBuffer:out_f32 offset:0 atIndex:3];
        [enc setBuffer:out_h offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc setBytes:&add_delta length:4 atIndex:7];
        [enc setBytes:&norm_offset length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_add_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, uint32_t N) {
        [enc setComputePipelineState:p_add_f32_];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_f32_to_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint64_t src_off,
                        id<MTLBuffer> dst, uint64_t dst_off, uint32_t N) {
        [enc setComputePipelineState:p_f32_to_f16_];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_swiglu_to_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gate, id<MTLBuffer> up,
                           id<MTLBuffer> out_h, uint32_t N, float scale = 1.0f) {
        [enc setComputePipelineState:p_swiglu_to_f16_];
        [enc setBuffer:gate offset:0 atIndex:0];
        [enc setBuffer:up offset:0 atIndex:1];
        [enc setBuffer:out_h offset:0 atIndex:2];
        [enc setBytes:&N length:4 atIndex:3];
        [enc setBytes:&scale length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_q8_linear(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_h, const Q8Tensor& qt, id<MTLBuffer> out,
                       uint32_t M, uint32_t add_mode = 0) {
        uint32_t N = (uint32_t)qt.out_dim;
        uint32_t K = (uint32_t)qt.in_dim;
        if (M == 1) {
            uint32_t row_off = 0;
            [enc setComputePipelineState:p_qgemv_q8_];
            [enc setBuffer:x_h offset:0 atIndex:0];
            [enc setBuffer:qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&row_off length:4 atIndex:7];
            [enc setBytes:&add_mode length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:p_qgemm_q8_amx_];
            [enc setBuffer:x_h offset:0 atIndex:0];
            [enc setBuffer:qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&M length:4 atIndex:5];
            [enc setBytes:&N length:4 atIndex:6];
            [enc setBytes:&K length:4 atIndex:7];
            [enc setBytes:&add_mode length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_bf16_linear(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_h, uint64_t x_off,
                         const RawTensor& w, const RawTensor* bias,
                         id<MTLBuffer> y, uint64_t y_off,
                         uint32_t M, uint32_t N, uint32_t K,
                         uint32_t add_mode = 0, float out_scale = 1.0f) {
        uint32_t has_bias = (bias && bias->buf) ? 1u : 0u;
        [enc setComputePipelineState:p_gemm_bf16_amx_];
        [enc setBuffer:x_h offset:x_off atIndex:0];
        [enc setBuffer:w.buf offset:w.off atIndex:1];
        [enc setBuffer:(has_bias ? bias->buf : w.buf) offset:(has_bias ? bias->off : w.off) atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc setBytes:&has_bias length:4 atIndex:7];
        [enc setBytes:&add_mode length:4 atIndex:8];
        [enc setBytes:&out_scale length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // ------------------------------------------------------------------------
    // Looped Qwen3.5 LM Forward (Prefill T>=1 or Decode T=1)
    // ------------------------------------------------------------------------
    void reset_lm_caches() {
        lm_pos_ = 0;
        for (auto b : lm_gdn_conv_) std::memset([b contents], 0, [b length]);
        for (auto b : lm_gdn_state_) std::memset([b contents], 0, [b length]);
    }

    // Run T tokens through the looped LM (depth=1|2|3) and compute logits for the LAST token
    // head_mode: 0 = full vocab [0..280844], 1 = restricted music [248077..280844] + [eos, im_end] (32770 logits)
    void lm_forward(const int32_t* tok_ids, int T, int loop_depth, int head_mode, bool compute_logits) {
        const uint32_t D = (uint32_t)w_.lm.cfg.hidden_size;
        const uint32_t Inter = (uint32_t)w_.lm.cfg.intermediate_size;
        const float eps = w_.lm.cfg.rms_norm_eps;
        const float theta = w_.lm.cfg.rope_theta;
        const uint32_t max_seq = (uint32_t)max_ctx_;
        const uint32_t start_pos = (uint32_t)lm_pos_;
        const uint32_t Tu = (uint32_t)T;

        std::memcpy([lm_tok_ids_ contents], tok_ids, (size_t)T * sizeof(int32_t));

        // Build logical layer visit plan: [0..7], [8..15] x depth, [16..23]
        struct Visit { int phys; bool boundary; bool first_visit; };
        std::vector<Visit> plan;
        plan.reserve(16 + 8 * loop_depth);
        for (int i = 0; i < w_.lm.loop.core_start; ++i) plan.push_back({i, false, false});
        for (int v = 0; v < loop_depth; ++v) {
            for (int i = w_.lm.loop.core_start; i < w_.lm.loop.core_end; ++i) {
                plan.push_back({i, i == w_.lm.loop.core_start, v == 0});
            }
        }
        for (int i = w_.lm.loop.core_end; i < w_.lm.cfg.num_layers; ++i) plan.push_back({i, false, false});

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Embedding lookup
            [enc setComputePipelineState:p_lm_embed_q8_];
            [enc setBuffer:w_.lm.embed_tokens.w_buf offset:w_.lm.embed_tokens.w_off atIndex:0];
            [enc setBuffer:w_.lm.embed_tokens.s_buf offset:w_.lm.embed_tokens.s_off atIndex:1];
            [enc setBuffer:w_.lm.embed_tokens.b_buf offset:w_.lm.embed_tokens.b_off atIndex:2];
            [enc setBuffer:lm_tok_ids_ offset:0 atIndex:3];
            [enc setBuffer:lm_x_ offset:0 atIndex:4];
            [enc setBytes:&Tu length:4 atIndex:5];
            [enc setBytes:&D length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, (Tu + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            int gdn_idx = 0;
            int attn_idx = 0;

            for (const auto& vis : plan) {
                const LMLayerWeights& l = w_.lm.layers[vis.phys];

                // Loop boundary before core layer 8 on every visit
                if (vis.boundary) {
                    if (vis.first_visit) {
                        enc_f32_to_f16(enc, lm_x_, 0, lm_x_h_, 0, Tu * D);
                        enc_bf16_linear(enc, lm_x_h_, 0, w_.lm.loop.projection, nullptr,
                                        lm_proj_, 0, Tu, D, D, 0, 1.0f);
                    }
                    uint32_t is_first = vis.first_visit ? 1u : 0u;
                    float oeps = w_.lm.loop.ortho_eps;
                    [enc setComputePipelineState:p_loop_boundary_];
                    [enc setBuffer:lm_x_ offset:0 atIndex:0];
                    [enc setBuffer:lm_proj_ offset:0 atIndex:1];
                    [enc setBuffer:lm_write_ offset:0 atIndex:2];
                    [enc setBuffer:w_.lm.loop.initial_state.buf offset:w_.lm.loop.initial_state.off atIndex:3];
                    [enc setBuffer:w_.lm.loop.scale.buf offset:w_.lm.loop.scale.off atIndex:4];
                    [enc setBuffer:w_.lm.loop.decay.buf offset:w_.lm.loop.decay.off atIndex:5];
                    [enc setBytes:&D length:4 atIndex:6];
                    [enc setBytes:&start_pos length:4 atIndex:7];
                    [enc setBytes:&is_first length:4 atIndex:8];
                    [enc setBytes:&oeps length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(Tu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Input RMSNorm (lm-mlx-8bit already has +1.0 folded in -> norm_offset = 0.0f)
                enc_offset_rmsnorm(enc, lm_x_, 0, nil, 0, l.input_layernorm, lm_delta_, lm_x_h_, Tu, D, eps, 0, 0.0f);

                if (l.is_linear) {
                    id<MTLBuffer> c_st = lm_gdn_conv_[gdn_idx];
                    id<MTLBuffer> r_st = lm_gdn_state_[gdn_idx];
                    gdn_idx++;

                    enc_q8_linear(enc, lm_x_h_, l.in_proj_qkv, lm_qkv_, Tu);
                    enc_q8_linear(enc, lm_x_h_, l.in_proj_z,   lm_z_,   Tu);
                    enc_q8_linear(enc, lm_x_h_, l.in_proj_a,   lm_a_,   Tu);
                    enc_q8_linear(enc, lm_x_h_, l.in_proj_b,   lm_b_,   Tu);

                    if (T == 1) {
                        [enc setComputePipelineState:p_gdn_decode_conv_];
                        [enc setBuffer:lm_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:c_st offset:0 atIndex:1];
                        [enc setBuffer:l.conv1d_w.buf offset:l.conv1d_w.off atIndex:2];
                        [enc setBuffer:lm_conv_out_ offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(6144 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_gdn_decode_step_];
                        [enc setBuffer:lm_conv_out_ offset:0 atIndex:0];
                        [enc setBuffer:lm_a_ offset:0 atIndex:1];
                        [enc setBuffer:lm_b_ offset:0 atIndex:2];
                        [enc setBuffer:lm_z_ offset:0 atIndex:3];
                        [enc setBuffer:l.A_log.buf offset:l.A_log.off atIndex:4];
                        [enc setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:5];
                        [enc setBuffer:l.gdn_norm.buf offset:l.gdn_norm.off atIndex:6];
                        [enc setBuffer:r_st offset:0 atIndex:7];
                        [enc setBuffer:lm_out_h_ offset:0 atIndex:8];
                        [enc setBytes:&eps length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        uint32_t valid_len = Tu, use_st = 1, rev = 0, save_rq = 0;
                        [enc setComputePipelineState:p_gdn_conv_silu_seq_];
                        [enc setBuffer:lm_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:c_st offset:0 atIndex:1];
                        [enc setBuffer:l.conv1d_w.buf offset:l.conv1d_w.off atIndex:2];
                        [enc setBuffer:lm_conv_out_ offset:0 atIndex:3];
                        [enc setBuffer:lm_y_ offset:0 atIndex:4];
                        [enc setBytes:&Tu length:4 atIndex:5];
                        [enc setBytes:&valid_len length:4 atIndex:6];
                        [enc setBytes:&use_st length:4 atIndex:7];
                        [enc setBytes:&rev length:4 atIndex:8];
                        [enc setBytes:&save_rq length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(6144 / 256, Tu, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_gdn_save_conv_];
                        [enc setBuffer:lm_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:c_st offset:0 atIndex:1];
                        [enc setBytes:&Tu length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(6144 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_gdn_prep_scan_];
                        [enc setBuffer:lm_conv_out_ offset:0 atIndex:0];
                        [enc setBuffer:lm_a_ offset:0 atIndex:1];
                        [enc setBuffer:lm_b_ offset:0 atIndex:2];
                        [enc setBuffer:l.A_log.buf offset:l.A_log.off atIndex:3];
                        [enc setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:4];
                        [enc setBuffer:lm_qn_ offset:0 atIndex:5];
                        [enc setBuffer:lm_kn_ offset:0 atIndex:6];
                        [enc setBuffer:lm_gb_ offset:0 atIndex:7];
                        [enc setBytes:&valid_len length:4 atIndex:8];
                        [enc setBytes:&rev length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(16, Tu, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        uint32_t init_zero = 0, save_st = 1;
                        [enc setComputePipelineState:p_gdn_scan_seq_];
                        [enc setBuffer:lm_qn_ offset:0 atIndex:0];
                        [enc setBuffer:lm_kn_ offset:0 atIndex:1];
                        [enc setBuffer:lm_conv_out_ offset:0 atIndex:2];
                        [enc setBuffer:lm_gb_ offset:0 atIndex:3];
                        [enc setBuffer:r_st offset:0 atIndex:4];
                        [enc setBuffer:lm_y_ offset:0 atIndex:5];
                        [enc setBytes:&Tu length:4 atIndex:6];
                        [enc setBytes:&valid_len length:4 atIndex:7];
                        [enc setBytes:&init_zero length:4 atIndex:8];
                        [enc setBytes:&save_st length:4 atIndex:9];
                        [enc setBytes:&rev length:4 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(16, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_gdn_norm_gate_seq_];
                        [enc setBuffer:lm_y_ offset:0 atIndex:0];
                        [enc setBuffer:lm_z_ offset:0 atIndex:1];
                        [enc setBuffer:l.gdn_norm.buf offset:l.gdn_norm.off atIndex:2];
                        [enc setBuffer:lm_out_h_ offset:0 atIndex:3];
                        [enc setBytes:&eps length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(16, Tu, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    enc_q8_linear(enc, lm_out_h_, l.out_proj, lm_delta_, Tu);
                } else {
                    id<MTLBuffer> kc = lm_k_cache_[attn_idx];
                    id<MTLBuffer> vc = lm_v_cache_[attn_idx];
                    attn_idx++;

                    enc_q8_linear(enc, lm_x_h_, l.q_proj, lm_q_raw_, Tu);
                    enc_q8_linear(enc, lm_x_h_, l.k_proj, lm_k_raw_, Tu);
                    enc_q8_linear(enc, lm_x_h_, l.v_proj, lm_v_raw_, Tu);

                    [enc setComputePipelineState:p_attn_prep_seq_];
                    [enc setBuffer:lm_q_raw_ offset:0 atIndex:0];
                    [enc setBuffer:lm_k_raw_ offset:0 atIndex:1];
                    [enc setBuffer:lm_v_raw_ offset:0 atIndex:2];
                    [enc setBuffer:l.q_norm.buf offset:l.q_norm.off atIndex:3];
                    [enc setBuffer:l.k_norm.buf offset:l.k_norm.off atIndex:4];
                    [enc setBuffer:lm_q_ offset:0 atIndex:5];
                    [enc setBuffer:lm_gate_ offset:0 atIndex:6];
                    [enc setBuffer:kc offset:0 atIndex:7];
                    [enc setBuffer:vc offset:0 atIndex:8];
                    float lm_norm_off = 0.0f;
                    [enc setBytes:&start_pos length:4 atIndex:9];
                    [enc setBytes:&max_seq length:4 atIndex:10];
                    [enc setBytes:&theta length:4 atIndex:11];
                    [enc setBytes:&eps length:4 atIndex:12];
                    [enc setBytes:&lm_norm_off length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(10, Tu, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t kv_len = start_pos + Tu;
                    uint32_t is_causal = 1;
                    [enc setComputePipelineState:p_gqa_sdpa_gated_];
                    [enc setBuffer:lm_q_ offset:0 atIndex:0];
                    [enc setBuffer:lm_gate_ offset:0 atIndex:1];
                    [enc setBuffer:kc offset:0 atIndex:2];
                    [enc setBuffer:vc offset:0 atIndex:3];
                    [enc setBuffer:lm_out_h_ offset:0 atIndex:4];
                    [enc setBytes:&start_pos length:4 atIndex:5];
                    [enc setBytes:&kv_len length:4 atIndex:6];
                    [enc setBytes:&max_seq length:4 atIndex:7];
                    [enc setBytes:&is_causal length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(8, Tu, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    enc_q8_linear(enc, lm_out_h_, l.o_proj, lm_delta_, Tu);
                }

                // Fused residual add + post_attention_layernorm (lm-mlx-8bit -> norm_offset = 0.0f)
                enc_offset_rmsnorm(enc, lm_x_, 0, lm_delta_, 0, l.post_attention_layernorm, lm_delta_, lm_x_h_, Tu, D, eps, 1, 0.0f);

                // SwiGLU MLP
                enc_q8_linear(enc, lm_x_h_, l.gate_proj, lm_qkv_, Tu);
                enc_q8_linear(enc, lm_x_h_, l.up_proj,   lm_conv_out_, Tu);
                enc_swiglu_to_f16(enc, lm_qkv_, lm_conv_out_, lm_out_h_, Tu * Inter, 1.0f);
                enc_q8_linear(enc, lm_out_h_, l.down_proj, lm_x_, Tu, 1 /* add residual directly to lm_x_! */);
            }

            if (compute_logits) {
                // Final norm on LAST token only -> lm_x_h_[0..D-1] (lm-mlx-8bit -> norm_offset = 0.0f)
                uint64_t last_off = (uint64_t)(T - 1) * D * sizeof(float);
                enc_offset_rmsnorm(enc, lm_x_, last_off, nil, 0, w_.lm.final_norm, lm_delta_, lm_x_h_, 1, D, eps, 0, 0.0f);

                if (head_mode == 1) {
                    // Restricted music head: 32,768 music tokens [first..last] + 2 stop tokens [eos, im_end]!
                    uint32_t N_mus = 32768u;
                    uint32_t row_off = (uint32_t)w_.lm.cfg.music_first_id;
                    uint32_t add0 = 0;
                    [enc setComputePipelineState:p_qgemv_q8_];
                    [enc setBuffer:lm_x_h_ offset:0 atIndex:0];
                    [enc setBuffer:w_.lm.embed_tokens.w_buf offset:w_.lm.embed_tokens.w_off atIndex:1];
                    [enc setBuffer:w_.lm.embed_tokens.s_buf offset:w_.lm.embed_tokens.s_off atIndex:2];
                    [enc setBuffer:w_.lm.embed_tokens.b_buf offset:w_.lm.embed_tokens.b_off atIndex:3];
                    [enc setBuffer:lm_logits_ offset:0 atIndex:4];
                    [enc setBytes:&N_mus length:4 atIndex:5];
                    [enc setBytes:&D length:4 atIndex:6];
                    [enc setBytes:&row_off length:4 atIndex:7];
                    [enc setBytes:&add0 length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((N_mus + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    uint32_t N_stop = 2u;
                    [enc setComputePipelineState:p_qgemv_q8_idx_];
                    [enc setBuffer:lm_x_h_ offset:0 atIndex:0];
                    [enc setBuffer:w_.lm.embed_tokens.w_buf offset:w_.lm.embed_tokens.w_off atIndex:1];
                    [enc setBuffer:w_.lm.embed_tokens.s_buf offset:w_.lm.embed_tokens.s_off atIndex:2];
                    [enc setBuffer:w_.lm.embed_tokens.b_buf offset:w_.lm.embed_tokens.b_off atIndex:3];
                    [enc setBuffer:lm_stop_ids_ offset:0 atIndex:4];
                    [enc setBuffer:lm_logits_ offset:(uint64_t)N_mus * sizeof(float) atIndex:5];
                    [enc setBytes:&N_stop length:4 atIndex:6];
                    [enc setBytes:&D length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N_stop, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_q8_linear(enc, lm_x_h_, w_.lm.embed_tokens, lm_logits_, 1, 0);
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        lm_pos_ += T;
    }

    void lm_prefill_ids(const std::vector<int32_t>& ids, int loop_depth, int head_mode) {
        reset_lm_caches();
        int n = (int)ids.size();
        for (int off = 0; off < n; off += kMaxLMChunk) {
            int chunk = std::min(kMaxLMChunk, n - off);
            bool last = (off + chunk == n);
            lm_forward(ids.data() + off, chunk, loop_depth, head_mode, last);
        }
    }

    // ------------------------------------------------------------------------
    // DiT Tower Forward (used by prompt_enc, lyric_enc, and bidirectional backbone!)
    // ------------------------------------------------------------------------
    void run_dit_tower(id<MTLComputeCommandEncoder> enc,
                       const DitTowerWeights& tower,
                       id<MTLBuffer> x_buf, // F32 [S, D] in/out
                       uint32_t S,
                       uint32_t valid_end,
                       uint32_t audio_start,
                       bool scale_final_mlp) {
        const uint32_t D = (uint32_t)tower.cfg.hidden_size;
        const uint32_t Inter = (uint32_t)tower.cfg.intermediate_size;
        const float eps = tower.cfg.rms_norm_eps;
        const float theta = tower.cfg.rope_theta;
        const uint32_t start0 = 0;
        const uint32_t is_causal = tower.cfg.bidirectional ? 0u : 1u;
        const uint32_t kv_len = valid_end;
        const uint32_t valid_audio = (valid_end > audio_start) ? (valid_end - audio_start) : 0u;

        for (int i = 0; i < tower.cfg.num_layers; ++i) {
            const DitLayerWeights& l = tower.layers[i];
            enc_offset_rmsnorm(enc, x_buf, 0, nil, 0, l.input_layernorm, dit_delta_, dit_x_h_, S, D, eps, 0, 1.0f);

            if (l.is_linear) {
                uint32_t rev = (tower.cfg.bidirectional && (i % 2 == 1)) ? 1u : 0u;
                uint32_t save_rq = l.has_refiner ? 1u : 0u;
                uint32_t use_st = 0u, init_zero = 1u, save_st = 0u;

                enc_bf16_linear(enc, dit_x_h_, 0, l.in_proj_qkv, nullptr, dit_qkv_, 0, S, 6144, D);
                enc_bf16_linear(enc, dit_x_h_, 0, l.in_proj_z,   nullptr, dit_z_,   0, S, 2048, D);
                enc_bf16_linear(enc, dit_x_h_, 0, l.in_proj_a,   nullptr, dit_a_,   0, S, 16,   D);
                enc_bf16_linear(enc, dit_x_h_, 0, l.in_proj_b,   nullptr, dit_b_,   0, S, 16,   D);

                [enc setComputePipelineState:p_gdn_conv_silu_seq_];
                [enc setBuffer:dit_qkv_ offset:0 atIndex:0];
                [enc setBuffer:dit_dummy_state_ offset:0 atIndex:1];
                [enc setBuffer:l.conv1d_w.buf offset:l.conv1d_w.off atIndex:2];
                [enc setBuffer:dit_conv_ offset:0 atIndex:3];
                [enc setBuffer:dit_ref_q_ offset:0 atIndex:4];
                [enc setBytes:&S length:4 atIndex:5];
                [enc setBytes:&valid_end length:4 atIndex:6];
                [enc setBytes:&use_st length:4 atIndex:7];
                [enc setBytes:&rev length:4 atIndex:8];
                [enc setBytes:&save_rq length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(6144 / 256, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_prep_scan_];
                [enc setBuffer:dit_conv_ offset:0 atIndex:0];
                [enc setBuffer:dit_a_ offset:0 atIndex:1];
                [enc setBuffer:dit_b_ offset:0 atIndex:2];
                [enc setBuffer:l.A_log.buf offset:l.A_log.off atIndex:3];
                [enc setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:4];
                [enc setBuffer:dit_qn_ offset:0 atIndex:5];
                [enc setBuffer:dit_kn_ offset:0 atIndex:6];
                [enc setBuffer:dit_gb_ offset:0 atIndex:7];
                [enc setBytes:&valid_end length:4 atIndex:8];
                [enc setBytes:&rev length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(16, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_gdn_scan_seq_];
                [enc setBuffer:dit_qn_ offset:0 atIndex:0];
                [enc setBuffer:dit_kn_ offset:0 atIndex:1];
                [enc setBuffer:dit_conv_ offset:0 atIndex:2];
                [enc setBuffer:dit_gb_ offset:0 atIndex:3];
                [enc setBuffer:dit_dummy_state_ offset:0 atIndex:4];
                [enc setBuffer:dit_y_ offset:0 atIndex:5];
                [enc setBytes:&S length:4 atIndex:6];
                [enc setBytes:&valid_end length:4 atIndex:7];
                [enc setBytes:&init_zero length:4 atIndex:8];
                [enc setBytes:&save_st length:4 atIndex:9];
                [enc setBytes:&rev length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(16, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_norm_gate_seq_];
                [enc setBuffer:dit_y_ offset:0 atIndex:0];
                [enc setBuffer:dit_z_ offset:0 atIndex:1];
                [enc setBuffer:l.gdn_norm.buf offset:l.gdn_norm.off atIndex:2];
                [enc setBuffer:dit_out_h_ offset:0 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                enc_bf16_linear(enc, dit_out_h_, 0, l.out_proj, nullptr, dit_delta_, 0, S, D, 2048);

                if (l.has_refiner && valid_audio > 0) {
                    uint32_t hd = 128u;
                    float rs = l.refiner_scale;
                    [enc setComputePipelineState:p_dit_refiner_];
                    [enc setBuffer:dit_ref_q_ offset:0 atIndex:0];
                    [enc setBuffer:l.refiner_key.buf offset:l.refiner_key.off atIndex:1];
                    [enc setBuffer:l.refiner_value.buf offset:l.refiner_value.off atIndex:2];
                    [enc setBuffer:dit_delta_ offset:0 atIndex:3];
                    [enc setBytes:&audio_start length:4 atIndex:4];
                    [enc setBytes:&hd length:4 atIndex:5];
                    [enc setBytes:&rs length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, valid_audio, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                enc_bf16_linear(enc, dit_x_h_, 0, l.q_proj, nullptr, dit_q_raw_, 0, S, 4096, D);
                enc_bf16_linear(enc, dit_x_h_, 0, l.k_proj, nullptr, dit_k_raw_, 0, S, 512,  D);
                enc_bf16_linear(enc, dit_x_h_, 0, l.v_proj, nullptr, dit_v_raw_, 0, S, 512,  D);

                [enc setComputePipelineState:p_attn_prep_seq_];
                [enc setBuffer:dit_q_raw_ offset:0 atIndex:0];
                [enc setBuffer:dit_k_raw_ offset:0 atIndex:1];
                [enc setBuffer:dit_v_raw_ offset:0 atIndex:2];
                [enc setBuffer:l.q_norm.buf offset:l.q_norm.off atIndex:3];
                [enc setBuffer:l.k_norm.buf offset:l.k_norm.off atIndex:4];
                [enc setBuffer:dit_q_ offset:0 atIndex:5];
                [enc setBuffer:dit_gate_ offset:0 atIndex:6];
                [enc setBuffer:dit_k_tmp_ offset:0 atIndex:7];
                [enc setBuffer:dit_v_tmp_ offset:0 atIndex:8];
                float dit_norm_off = 1.0f;
                [enc setBytes:&start0 length:4 atIndex:9];
                [enc setBytes:&S length:4 atIndex:10];
                [enc setBytes:&theta length:4 atIndex:11];
                [enc setBytes:&eps length:4 atIndex:12];
                [enc setBytes:&dit_norm_off length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(10, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gqa_sdpa_gated_];
                [enc setBuffer:dit_q_ offset:0 atIndex:0];
                [enc setBuffer:dit_gate_ offset:0 atIndex:1];
                [enc setBuffer:dit_k_tmp_ offset:0 atIndex:2];
                [enc setBuffer:dit_v_tmp_ offset:0 atIndex:3];
                [enc setBuffer:dit_out_h_ offset:0 atIndex:4];
                [enc setBytes:&start0 length:4 atIndex:5];
                [enc setBytes:&kv_len length:4 atIndex:6];
                [enc setBytes:&S length:4 atIndex:7];
                [enc setBytes:&is_causal length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(8, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_bf16_linear(enc, dit_out_h_, 0, l.o_proj, nullptr, dit_delta_, 0, S, D, 2048);

                if (l.has_refiner && valid_audio > 0) {
                    uint32_t hd = 256u;
                    float rs = l.refiner_scale;
                    [enc setComputePipelineState:p_dit_refiner_];
                    [enc setBuffer:dit_q_ offset:0 atIndex:0];
                    [enc setBuffer:l.refiner_key.buf offset:l.refiner_key.off atIndex:1];
                    [enc setBuffer:l.refiner_value.buf offset:l.refiner_value.off atIndex:2];
                    [enc setBuffer:dit_delta_ offset:0 atIndex:3];
                    [enc setBytes:&audio_start length:4 atIndex:4];
                    [enc setBytes:&hd length:4 atIndex:5];
                    [enc setBytes:&rs length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(8, valid_audio, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // Residual add + post_attention_layernorm
            enc_offset_rmsnorm(enc, x_buf, 0, dit_delta_, 0, l.post_attention_layernorm, dit_delta_, dit_x_h_, S, D, eps, 1, 1.0f);

            // MLP
            enc_bf16_linear(enc, dit_x_h_, 0, l.gate_proj, nullptr, dit_qkv_,  0, S, Inter, D);
            enc_bf16_linear(enc, dit_x_h_, 0, l.up_proj,   nullptr, dit_conv_, 0, S, Inter, D);
            bool do_scale = scale_final_mlp && (i + 1 == tower.cfg.num_layers);
            float in_sc  = do_scale ? (1.0f / 32.0f) : 1.0f;
            float out_sc = do_scale ? 32.0f : 1.0f;
            enc_swiglu_to_f16(enc, dit_qkv_, dit_conv_, dit_out_h_, S * Inter, in_sc);
            enc_bf16_linear(enc, dit_out_h_, 0, l.down_proj, nullptr, x_buf, 0, S, D, Inter, 1, out_sc);
        }

        // Final OffsetRMSNorm in-place into x_buf (DiT is zero-centered -> norm_offset = 1.0f)
        enc_offset_rmsnorm(enc, x_buf, 0, nil, 0, tower.final_norm, x_buf, dit_x_h_, S, D, eps, 0, 1.0f);
    }

    // Encode text condition through prompt_enc or lyric_enc with 8-entry LRU cache
    std::vector<float> encode_dit_text(const std::string& text, int max_len, bool is_lyric, int& out_tokens) {
        auto& cache = is_lyric ? lyric_cache_ : prompt_cache_;
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if (it->text == text) {
                out_tokens = it->tokens;
                if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
                return it->emb;
            }
        }

        std::vector<int32_t> ids = dit_tok_.encode(text);
        if (ids.empty()) ids.push_back(dit_tok_.eos_id);
        if ((int)ids.size() > max_len) ids.resize(max_len);
        const uint32_t S = (uint32_t)ids.size();
        const uint32_t D = 1024u;
        ensure_dit_scratch((int)S);

        const DitTowerWeights& tower = is_lyric ? w_.dit.lyric_enc : w_.dit.prompt_enc;
        id<MTLBuffer> id_buf = alloc_buf(S * sizeof(int32_t));
        std::memcpy([id_buf contents], ids.data(), S * sizeof(int32_t));

        auto run_once = [&](bool scale_final) -> std::vector<float> {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                [enc setComputePipelineState:p_embed_bf16_];
                [enc setBuffer:tower.embed_tokens.buf offset:tower.embed_tokens.off atIndex:0];
                [enc setBuffer:id_buf offset:0 atIndex:1];
                [enc setBuffer:dit_x_ offset:0 atIndex:2];
                [enc setBuffer:dit_x_h_ offset:0 atIndex:3];
                [enc setBytes:&S length:4 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, (S + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                run_dit_tower(enc, tower, dit_x_, S, S, 0, scale_final);

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<float> out((size_t)S * D);
            std::memcpy(out.data(), [dit_x_ contents], out.size() * sizeof(float));
            return out;
        };

        std::vector<float> emb = run_once(false);
        bool all_finite = true;
        for (float v : emb) { if (!std::isfinite(v)) { all_finite = false; break; } }
        if (!all_finite) {
            fprintf(stderr, "[acemusic] Non-finite %s encoding; retrying with final MLP 1/32 scaling\n",
                    is_lyric ? "lyric" : "prompt");
            emb = run_once(true);
        }

        out_tokens = (int)S;
        cache.push_front({text, (int)S, emb});
        if (cache.size() > 8) cache.pop_back();
        return emb;
    }

    // ------------------------------------------------------------------------
    // DiT Window Generation (AB3 / Euler / APG)
    // ------------------------------------------------------------------------
    std::vector<float> run_dit_window(const std::vector<int32_t>& codes,
                                      const std::vector<float>& prompt_emb, int n_prompt,
                                      const std::vector<float>& lyric_emb, int n_lyric,
                                      const std::vector<float>& reference, // [ref_frames, 128]
                                      int redo,
                                      int64_t seed,
                                      const std::string& sampler_name,
                                      int steps,
                                      float cfg_scale,
                                      bool full_context,
                                      int window_idx,
                                      const MusicCallbacks& cb) {
        const int frames = (int)codes.size();
        const int model_frames = full_context ? (frames + (frames % 2)) : ACE_WINDOW_FRAMES;
        const int text_len = n_prompt + n_lyric + 1; // +1 null_vocal
        const int audio_start = text_len + 1;        // +1 time token
        const int total_S = audio_start + model_frames;
        const int valid_end = full_context ? total_S : (audio_start + frames);
        ensure_dit_scratch(total_S);

        // Prepare static per-window GPU buffers
        std::vector<float> source((size_t)model_frames * 128);
        const float* sil = (const float*)w_.dit.silence.host_ptr;
        for (int f = 0; f < model_frames; ++f) {
            int sf = f % w_.dit.silence_rows;
            std::memcpy(source.data() + (size_t)f * 128, sil + (size_t)sf * 128, 128 * sizeof(float));
        }

        std::vector<int32_t> masks(model_frames), marks(model_frames), pad_codes(model_frames);
        for (int f = 0; f < model_frames; ++f) {
            masks[f] = full_context ? (f < frames ? 1 : 0) : 1;
            marks[f] = (f % 5 == 0) ? std::min(f / 5 + 1, w_.dit.time_marks - 1) : 0;
            pad_codes[f] = (f < frames) ? codes[f] : codes[frames - 1];
        }

        // Seeded Threefry Gaussian noise (exact MLX parity!)
        std::vector<float> noise((size_t)model_frames * 128, 0.0f);
        if (full_context) {
            std::vector<float> fnoise = mlx_seeded_normal((size_t)frames * 128, (uint64_t)seed);
            std::memcpy(noise.data(), fnoise.data(), fnoise.size() * sizeof(float));
            if (model_frames > frames) {
                std::memcpy(noise.data() + (size_t)frames * 128, source.data() + (size_t)frames * 128,
                            (size_t)(model_frames - frames) * 128 * sizeof(float));
            }
        } else {
            noise = mlx_seeded_normal((size_t)model_frames * 128, (uint64_t)seed);
        }

        // Upload static inputs & precompute projected text, null text, src_proj, music_proj on GPU once!
        id<MTLBuffer> b_prompt_in = alloc_buf((size_t)n_prompt * 1024 * sizeof(float));
        id<MTLBuffer> b_lyric_in  = alloc_buf((size_t)n_lyric  * 1024 * sizeof(float));
        id<MTLBuffer> b_src_in    = alloc_buf((size_t)model_frames * 128 * sizeof(float));
        id<MTLBuffer> b_masks     = alloc_buf((size_t)model_frames * sizeof(int32_t));
        id<MTLBuffer> b_marks     = alloc_buf((size_t)model_frames * sizeof(int32_t));
        id<MTLBuffer> b_codes     = alloc_buf((size_t)model_frames * sizeof(int32_t));
        std::memcpy([b_prompt_in contents], prompt_emb.data(), (size_t)n_prompt * 1024 * sizeof(float));
        std::memcpy([b_lyric_in contents],  lyric_emb.data(),  (size_t)n_lyric  * 1024 * sizeof(float));
        std::memcpy([b_src_in contents],    source.data(),     (size_t)model_frames * 128 * sizeof(float));
        std::memcpy([b_masks contents],     masks.data(),      (size_t)model_frames * sizeof(int32_t));
        std::memcpy([b_marks contents],     marks.data(),      (size_t)model_frames * sizeof(int32_t));
        std::memcpy([b_codes contents],     pad_codes.data(),  (size_t)model_frames * sizeof(int32_t));

        id<MTLBuffer> b_text_cond   = alloc_buf((size_t)text_len * 2048 * sizeof(float));
        id<MTLBuffer> b_text_uncond = alloc_buf((size_t)text_len * 2048 * sizeof(float));
        id<MTLBuffer> b_src_proj    = alloc_buf((size_t)model_frames * 2048 * sizeof(float));
        id<MTLBuffer> b_music_proj  = alloc_buf((size_t)model_frames * 2048 * sizeof(float));
        id<MTLBuffer> b_tmp_h       = alloc_buf((size_t)std::max({n_prompt * 1024, n_lyric * 1024, model_frames * 512, 2048}) * sizeof(uint16_t));
        id<MTLBuffer> b_tmp_f       = alloc_buf((size_t)std::max(model_frames * 512, 2048) * sizeof(float));

        // Precompute null embeddings on host (broadcast prompt_null / lyric_null)
        auto bf16_to_f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; };
        id<MTLBuffer> b_pnull_h = alloc_buf((size_t)n_prompt * 1024 * sizeof(uint16_t));
        id<MTLBuffer> b_lnull_h = alloc_buf((size_t)n_lyric  * 1024 * sizeof(uint16_t));
        {
            const uint16_t* pn = (const uint16_t*)w_.dit.prompt_null.host_ptr;
            const uint16_t* ln = (const uint16_t*)w_.dit.lyric_null.host_ptr;
            __fp16* pd = (__fp16*)[b_pnull_h contents];
            __fp16* ld = (__fp16*)[b_lnull_h contents];
            for (int t = 0; t < n_prompt; ++t) for (int d = 0; d < 1024; ++d) pd[(size_t)t * 1024 + d] = (__fp16)bf16_to_f(pn[d]);
            for (int t = 0; t < n_lyric;  ++t) for (int d = 0; d < 1024; ++d) ld[(size_t)t * 1024 + d] = (__fp16)bf16_to_f(ln[d]);
        }

        // Precompute static projections in 1 command buffer
        @autoreleasepool {
            id<MTLCommandBuffer> cb0 = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb0 computeCommandEncoder];

            // Cond text: prompt_proj + lyric_proj
            enc_f32_to_f16(enc, b_prompt_in, 0, b_tmp_h, 0, (uint32_t)(n_prompt * 1024));
            enc_bf16_linear(enc, b_tmp_h, 0, w_.dit.prompt_w, &w_.dit.prompt_b, b_text_cond, 0, (uint32_t)n_prompt, 2048, 1024);
            enc_f32_to_f16(enc, b_lyric_in, 0, b_tmp_h, 0, (uint32_t)(n_lyric * 1024));
            enc_bf16_linear(enc, b_tmp_h, 0, w_.dit.lyric_w, &w_.dit.lyric_b, b_text_cond,
                            (uint64_t)n_prompt * 2048 * sizeof(float), (uint32_t)n_lyric, 2048, 1024);

            // Uncond text
            enc_bf16_linear(enc, b_pnull_h, 0, w_.dit.prompt_w, &w_.dit.prompt_b, b_text_uncond, 0, (uint32_t)n_prompt, 2048, 1024);
            enc_bf16_linear(enc, b_lnull_h, 0, w_.dit.lyric_w,  &w_.dit.lyric_b,  b_text_uncond,
                            (uint64_t)n_prompt * 2048 * sizeof(float), (uint32_t)n_lyric, 2048, 1024);

            // src_proj(silence)
            enc_f32_to_f16(enc, b_src_in, 0, b_tmp_h, 0, (uint32_t)(model_frames * 128));
            enc_bf16_linear(enc, b_tmp_h, 0, w_.dit.src_w, &w_.dit.src_b, b_src_proj, 0, (uint32_t)model_frames, 2048, 128);

            // music_proj(music_embed[codes])
            uint32_t mf = (uint32_t)model_frames, d512 = 512u;
            [enc setComputePipelineState:p_embed_bf16_];
            [enc setBuffer:w_.dit.music_embed.buf offset:w_.dit.music_embed.off atIndex:0];
            [enc setBuffer:b_codes offset:0 atIndex:1];
            [enc setBuffer:b_tmp_f offset:0 atIndex:2];
            [enc setBuffer:b_tmp_h offset:0 atIndex:3];
            [enc setBytes:&mf length:4 atIndex:4];
            [enc setBytes:&d512 length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(512 / 32, (mf + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            enc_bf16_linear(enc, b_tmp_h, 0, w_.dit.music_proj, nullptr, b_music_proj, 0, mf, 2048, 512);

            [enc endEncoding];
            [cb0 commit];
            [cb0 waitUntilCompleted];
        }
        // Copy null_vocal into last slot of both cond and uncond text
        {
            const uint16_t* nv = (const uint16_t*)w_.dit.null_vocal.host_ptr;
            float* tc = (float*)[b_text_cond contents] + (size_t)(n_prompt + n_lyric) * 2048;
            float* tu = (float*)[b_text_uncond contents] + (size_t)(n_prompt + n_lyric) * 2048;
            for (int d = 0; d < 2048; ++d) {
                float v = bf16_to_f(nv[d]);
                tc[d] = v;
                tu[d] = v;
            }
        }

        // Per-step buffers
        id<MTLBuffer> b_lat_in   = alloc_buf((size_t)model_frames * 128 * sizeof(float));
        id<MTLBuffer> b_lat_h    = alloc_buf((size_t)model_frames * 128 * sizeof(uint16_t));
        id<MTLBuffer> b_tgt_proj = alloc_buf((size_t)model_frames * 2048 * sizeof(float));
        id<MTLBuffer> b_aud_8192 = alloc_buf((size_t)model_frames * 8192 * sizeof(uint16_t));
        id<MTLBuffer> b_wave_h   = alloc_buf(256 * sizeof(uint16_t));
        id<MTLBuffer> b_tmid_f   = alloc_buf(2048 * sizeof(float));
        id<MTLBuffer> b_tmid_h   = alloc_buf(2048 * sizeof(uint16_t));
        id<MTLBuffer> b_po_f     = alloc_buf((size_t)model_frames * 2048 * sizeof(float));
        id<MTLBuffer> b_po_h     = alloc_buf((size_t)model_frames * 2048 * sizeof(uint16_t));
        id<MTLBuffer> b_vel_out  = alloc_buf((size_t)model_frames * 128 * sizeof(float));

        auto run_dit_pass = [&](const std::vector<float>& lat, float time_val, id<MTLBuffer> text_buf, std::vector<float>& out_vel) {
            std::memcpy([b_lat_in contents], lat.data(), (size_t)model_frames * 128 * sizeof(float));
            // Timestep sinusoid: cos(t * freq), sin(t * freq)
            __fp16* wh = (__fp16*)[b_wave_h contents];
            for (int i = 0; i < 128; ++i) {
                float freq = std::expf(-std::logf(10000.0f) * (float)i / 128.0f);
                wh[i]       = (__fp16)std::cosf(time_val * freq);
                wh[128 + i] = (__fp16)std::sinf(time_val * freq);
            }

            @autoreleasepool {
                id<MTLCommandBuffer> cb1 = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];

                // 1. target_proj(lat)
                enc_f32_to_f16(enc, b_lat_in, 0, b_lat_h, 0, (uint32_t)(model_frames * 128));
                enc_bf16_linear(enc, b_lat_h, 0, w_.dit.target_w, &w_.dit.target_b, b_tgt_proj, 0, (uint32_t)model_frames, 2048, 128);

                // 2. Pack [target | src | mask_emb | time_emb] -> [model_frames, 8192] half
                uint32_t mf = (uint32_t)model_frames;
                [enc setComputePipelineState:p_dit_pack_8192_];
                [enc setBuffer:b_tgt_proj offset:0 atIndex:0];
                [enc setBuffer:b_src_proj offset:0 atIndex:1];
                [enc setBuffer:w_.dit.mask_embed.buf offset:w_.dit.mask_embed.off atIndex:2];
                [enc setBuffer:w_.dit.time_embed.buf offset:w_.dit.time_embed.off atIndex:3];
                [enc setBuffer:b_masks offset:0 atIndex:4];
                [enc setBuffer:b_marks offset:0 atIndex:5];
                [enc setBuffer:b_aud_8192 offset:0 atIndex:6];
                [enc setBytes:&mf length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2048 / 32, (mf + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                // 3. proj_in -> dit_x_[audio_start .. total_S-1], then add music_proj!
                uint64_t aud_byte_off = (uint64_t)audio_start * 2048 * sizeof(float);
                enc_bf16_linear(enc, b_aud_8192, 0, w_.dit.proj_in_w, &w_.dit.proj_in_b,
                                dit_x_, aud_byte_off, mf, 2048, 8192, 0, 1.0f);

                // Add music_proj into dit_x_[audio_start:]
                [enc setComputePipelineState:p_add_f32_];
                [enc setBuffer:dit_x_ offset:aud_byte_off atIndex:0];
                [enc setBuffer:b_music_proj offset:0 atIndex:1];
                uint32_t n_aud_elem = mf * 2048u;
                [enc setBytes:&n_aud_elem length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n_aud_elem + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 4. Time embedding MLP: wave(256) -> t0(2048) -> silu -> t2(2048) -> dit_x_[text_len]
                enc_bf16_linear(enc, b_wave_h, 0, w_.dit.t0_w, &w_.dit.t0_b, b_tmid_f, 0, 1, 2048, 256);
                // Reuse swiglu with up=ones? Faster: run tiny CPU or simple SiLU! Wait: let's just do t_embed on CPU or via GPU?
                // Let's keep it 100% GPU: actually t_embed is 1 token, wait - we need SiLU(b_tmid_f) -> b_tmid_h!
                // Wait: we don't have a standalone silu_to_f16 kernel yet, let's check! We have ace_swiglu_to_f16(gate, up, out_h)!
                // Wait: if we pass a 2048-float ones buffer as `up`, ace_swiglu_to_f16(b_tmid_f, ones, b_tmid_h) IS exact SiLU(b_tmid_f) -> b_tmid_h!!
                // Even cleaner: compute t_embed into dit_x_[text_len] right here!
                [enc endEncoding];
                [cb1 commit];
                [cb1 waitUntilCompleted];
            }

            // Finish 1-token SiLU(b_tmid_f) -> b_tmid_h (2048 floats, <2 microseconds on CPU!) + copy text_buf into dit_x_[0..text_len-1]
            std::memcpy([dit_x_ contents], [text_buf contents], (size_t)text_len * 2048 * sizeof(float));
            {
                const float* tf = (const float*)[b_tmid_f contents];
                __fp16* th = (__fp16*)[b_tmid_h contents];
                for (int d = 0; d < 2048; ++d) {
                    float v = tf[d];
                    th[d] = (__fp16)(v / (1.0f + std::expf(-v)));
                }
            }

            // Run t2 + full 24-layer bidirectional backbone + proj_out + flow_head in ONE command buffer!
            @autoreleasepool {
                id<MTLCommandBuffer> cb2 = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];

                enc_bf16_linear(enc, b_tmid_h, 0, w_.dit.t2_w, &w_.dit.t2_b,
                                dit_x_, (uint64_t)text_len * 2048 * sizeof(float), 1, 2048, 2048);

                run_dit_tower(enc, w_.dit.backbone, dit_x_, (uint32_t)total_S, (uint32_t)valid_end, (uint32_t)audio_start, false);

                uint64_t aud_byte_off = (uint64_t)audio_start * 2048 * sizeof(float);
                uint32_t mf = (uint32_t)model_frames;
                enc_f32_to_f16(enc, dit_x_, aud_byte_off, b_po_h, 0, mf * 2048u);
                enc_bf16_linear(enc, b_po_h, 0, w_.dit.proj_out_w, &w_.dit.proj_out_b, b_po_f, 0, mf, 2048, 2048);
                enc_f32_to_f16(enc, b_po_f, 0, b_po_h, 0, mf * 2048u);
                enc_bf16_linear(enc, b_po_h, 0, w_.dit.flow_w, &w_.dit.flow_b, b_vel_out, 0, mf, 128, 2048);

                [enc endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
            }

            out_vel.resize((size_t)model_frames * 128);
            std::memcpy(out_vel.data(), [b_vel_out contents], out_vel.size() * sizeof(float));
        };

        // Run ODE Solver (ab3 / euler / midpoint)
        const int ref_frames = (int)(reference.size() / 128);
        const int locked = std::max(0, ref_frames - redo);
        std::vector<float> momentum((size_t)model_frames * 128, 0.0f);
        std::vector<float> pred_buf, uncond_buf;

        std::string method = (sampler_name == "ab3") ? "ab3" : "euler";
        int forwards = steps + (method == "ab3" ? 1 : 0);
        int eval_idx = 0;

        FlowPredict predict_fn = [&](const FlowState& x0_s, const FlowState& eps_s, double t_d, int step_idx, bool is_mid) -> FlowState {
            float t_val = (float)t_d;
            float keep = 1.0f - t_val;
            std::vector<float> x_cur((size_t)model_frames * 128);
            for (size_t i = 0; i < x_cur.size(); ++i) x_cur[i] = keep * x0_s[i] + t_val * eps_s[i];
            if (locked > 0) {
                for (int f = 0; f < locked; ++f) {
                    for (int c = 0; c < 128; ++c) {
                        size_t idx = (size_t)f * 128 + c;
                        x_cur[idx] = keep * reference[idx] + t_val * noise[idx];
                    }
                }
            }
            if (cb.on_dit_progress) cb.on_dit_progress(window_idx, ++eval_idx, forwards);

            run_dit_pass(x_cur, t_val, b_text_cond, pred_buf);

            float frac = (float)step_idx / (float)std::max(steps, 1);
            bool do_cfg = (cfg_scale > 1.001f) &&
                          (frac >= w_.dit.sampler.cfg_interval_start && frac < w_.dit.sampler.cfg_interval_end);
            FlowState out_v((size_t)model_frames * 128, 0.0f);
            if (!do_cfg) {
                for (int f = 0; f < frames; ++f) {
                    std::memcpy(out_v.data() + (size_t)f * 128, pred_buf.data() + (size_t)f * 128, 128 * sizeof(float));
                }
                return out_v;
            }

            run_dit_pass(x_cur, t_val, b_text_uncond, uncond_buf);
            if (w_.dit.sampler.guidance_mode == "cfg") {
                for (int f = 0; f < frames; ++f) {
                    for (int c = 0; c < 128; ++c) {
                        size_t idx = (size_t)f * 128 + c;
                        out_v[idx] = uncond_buf[idx] + cfg_scale * (pred_buf[idx] - uncond_buf[idx]);
                    }
                }
            } else {
                std::vector<float> tmp_mom = momentum;
                apg_combine(pred_buf, uncond_buf, is_mid ? tmp_mom : momentum,
                            frames, w_.dit.sampler.apg_momentum, w_.dit.sampler.apg_eta,
                            w_.dit.sampler.apg_norm_threshold, cfg_scale, out_v);
            }
            return out_v;
        };

        std::vector<float> result = flow_sample(method, predict_fn, noise, forwards, w_.dit.sampler.shift, &cancel_flag_);
        if (cancel_flag_.load() || result.empty()) return {};

        // Splice locked prefix + linear crossfade over redo frames (exact dit.py:407-417)
        std::vector<float> final_lat((size_t)frames * 128);
        if (locked > 0) {
            std::memcpy(final_lat.data(), reference.data(), (size_t)locked * 128 * sizeof(float));
        }
        if (redo > 0 && ref_frames > locked) {
            for (int i = 0; i < redo && (locked + i) < frames; ++i) {
                float blend = (redo > 1) ? ((float)i / (float)(redo - 1)) : 0.0f;
                int f = locked + i;
                for (int c = 0; c < 128; ++c) {
                    size_t idx = (size_t)f * 128 + c;
                    final_lat[idx] = reference[idx] * (1.0f - blend) + result[idx] * blend;
                }
            }
        }
        if (frames > ref_frames) {
            std::memcpy(final_lat.data() + (size_t)ref_frames * 128,
                        result.data() + (size_t)ref_frames * 128,
                        (size_t)(frames - ref_frames) * 128 * sizeof(float));
        }
        return final_lat;
    }

    // ------------------------------------------------------------------------
    // Spectral Audio Decoder (FP16 AMX + FastISTFT)
    // ------------------------------------------------------------------------
    void encode_decoder_block(id<MTLComputeCommandEncoder> enc,
                              const DecoderBlockWeights& blk,
                              id<MTLBuffer> x_in,
                              id<MTLBuffer> x_out,
                              id<MTLBuffer> tmp_buf,
                              uint32_t T_in, uint32_t F_in) {
        const uint32_t M = T_in * F_in;
        const uint32_t Cin = (uint32_t)blk.c_in;
        const uint32_t Cout = (uint32_t)blk.c_out;
        const uint32_t zero = 0u;

        // 1. Shortcut = 1x1 projection(x_in) + shortcut_bias (already includes proj_b + tconv_b!) -> dec_short_
        [enc setComputePipelineState:p_dec_gemm_f16_amx_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:blk.proj_w.buf offset:blk.proj_w.off atIndex:1];
        [enc setBuffer:blk.shortcut_bias.buf offset:blk.shortcut_bias.off atIndex:2];
        [enc setBuffer:dec_bn_f32_ offset:0 atIndex:3];
        [enc setBuffer:dec_short_ offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&Cout length:4 atIndex:6];
        [enc setBytes:&Cin length:4 atIndex:7];
        [enc setBytes:&zero length:4 atIndex:8]; // write_f32 = 0 -> write FP16
        [enc setBytes:&zero length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((Cout + 31) / 32, (M + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. First Snake2D: x_in -> x_out (temporarily used as activated input buffer!)
        uint32_t total_in = M * Cin;
        [enc setComputePipelineState:p_dec_snake_2d_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:blk.alpha.buf offset:blk.alpha.off atIndex:1];
        [enc setBuffer:blk.inverse_beta.buf offset:blk.inverse_beta.off atIndex:2];
        [enc setBuffer:x_out offset:0 atIndex:3];
        [enc setBytes:&total_in length:4 atIndex:4];
        [enc setBytes:&F_in length:4 atIndex:5];
        [enc setBytes:&Cin length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((total_in + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. conv1 (3x3, pad=1) + bias + FUSED second Snake2D! x_out -> tmp_buf
        {
            Conv2dParamsHost p{};
            p.T_in = T_in; p.F_in = F_in; p.C_in = Cin; p.C_out = Cout; p.N_total = Cout;
            p.KT = 3; p.KF = 3; p.pad_t = 1; p.pad_f = 1;
            p.stride_t = 1; p.stride_f = 1; p.n_tp = 1; p.n_fp = 1; p.mode = 0;
            [enc setComputePipelineState:p_dec_conv2d_amx_];
            [enc setBuffer:x_out offset:0 atIndex:0];
            [enc setBuffer:blk.conv1_w.buf offset:blk.conv1_w.off atIndex:1];
            [enc setBuffer:blk.conv1_b.buf offset:blk.conv1_b.off atIndex:2];
            [enc setBuffer:blk.alpha.buf offset:blk.alpha.off atIndex:3];
            [enc setBuffer:blk.inverse_beta.buf offset:blk.inverse_beta.off atIndex:4];
            [enc setBuffer:dec_short_ offset:0 atIndex:5];
            [enc setBuffer:tmp_buf offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((Cout + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 4. Phase-decomposed transposed_conv with fused scatter + shortcut add: tmp_buf -> x_out!
        for (const auto& pg : blk.phases) {
            Conv2dParamsHost p{};
            p.T_in = T_in; p.F_in = F_in; p.C_in = Cout; p.C_out = Cout;
            p.N_total = (uint32_t)(pg.n_tp * pg.n_fp * (int)Cout);
            p.KT = (uint32_t)pg.kt_p; p.KF = (uint32_t)pg.kf_p;
            p.pad_t = (uint32_t)pg.pad_t_low; p.pad_f = (uint32_t)pg.pad_f_low;
            p.stride_t = (uint32_t)blk.stride_t; p.stride_f = (uint32_t)blk.stride_f;
            p.n_tp = (uint32_t)pg.n_tp; p.n_fp = (uint32_t)pg.n_fp; p.mode = 1;
            for (int k = 0; k < 4; ++k) {
                p.t_phases[k] = (uint32_t)pg.t_phases[k];
                p.f_phases[k] = (uint32_t)pg.f_phases[k];
            }
            [enc setComputePipelineState:p_dec_conv2d_amx_];
            [enc setBuffer:tmp_buf offset:0 atIndex:0];
            [enc setBuffer:pg.weight.buf offset:pg.weight.off atIndex:1];
            [enc setBuffer:blk.conv1_b.buf offset:blk.conv1_b.off atIndex:2];
            [enc setBuffer:blk.alpha.buf offset:blk.alpha.off atIndex:3];
            [enc setBuffer:blk.inverse_beta.buf offset:blk.inverse_beta.off atIndex:4];
            [enc setBuffer:dec_short_ offset:0 atIndex:5];
            [enc setBuffer:x_out offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((p.N_total + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Decode 1 chunk of latent [chunk_len, 128] -> interleaved stereo 48kHz PCM [chunk_len * 1920 * 2]
    void decode_audio_chunk(const float* latent, int frames, std::vector<float>& stereo_out) {
        const int samples = frames * w_.dec.samples_per_latent;
        stereo_out.assign((size_t)samples * 2, 0.0f);
        std::memcpy([dec_in_f32_ contents], latent, (size_t)frames * 128 * sizeof(float));

        const uint32_t Tu = (uint32_t)frames;
        const uint32_t C128 = 128u, C8192 = 8192u, one = 1u, zero = 0u;

        // 1. Bottleneck + pre_split_block (shared L+R)
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Shortcut: linear(latent) -> dec_bn_short_ (F32 [T, 8192])
            enc_f32_to_f16(enc, dec_in_f32_, 0, dec_bn_h_, 0, Tu * 128u);
            [enc setComputePipelineState:p_dec_gemm_f16_amx_];
            [enc setBuffer:dec_bn_h_ offset:0 atIndex:0];
            [enc setBuffer:w_.dec.bn_short_w.buf offset:w_.dec.bn_short_w.off atIndex:1];
            [enc setBuffer:w_.dec.bn_short_b.buf offset:w_.dec.bn_short_b.off atIndex:2];
            [enc setBuffer:dec_bn_short_ offset:0 atIndex:3];
            [enc setBuffer:dec_ping_ offset:0 atIndex:4];
            [enc setBytes:&Tu length:4 atIndex:5];
            [enc setBytes:&C8192 length:4 atIndex:6];
            [enc setBytes:&C128 length:4 atIndex:7];
            [enc setBytes:&one length:4 atIndex:8];
            [enc setBytes:&zero length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(C8192 / 32, (Tu + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Snake1(latent) -> dec_bn_h_ -> conv1 -> dec_bn_f32_
            [enc setComputePipelineState:p_dec_snake_1d_];
            [enc setBuffer:dec_in_f32_ offset:0 atIndex:0];
            [enc setBuffer:w_.dec.bn_act_alpha.buf offset:w_.dec.bn_act_alpha.off atIndex:1];
            [enc setBuffer:w_.dec.bn_act_inv_beta.buf offset:w_.dec.bn_act_inv_beta.off atIndex:2];
            [enc setBuffer:dec_bn_h_ offset:0 atIndex:3];
            [enc setBytes:&Tu length:4 atIndex:4];
            [enc setBytes:&C128 length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(128 / 32, (Tu + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:p_dec_gemm_f16_amx_];
            [enc setBuffer:dec_bn_h_ offset:0 atIndex:0];
            [enc setBuffer:w_.dec.bn_conv1_w.buf offset:w_.dec.bn_conv1_w.off atIndex:1];
            [enc setBuffer:w_.dec.bn_conv1_b.buf offset:w_.dec.bn_conv1_b.off atIndex:2];
            [enc setBuffer:dec_bn_f32_ offset:0 atIndex:3];
            [enc setBuffer:dec_ping_ offset:0 atIndex:4];
            [enc setBytes:&Tu length:4 atIndex:5];
            [enc setBytes:&C8192 length:4 atIndex:6];
            [enc setBytes:&C128 length:4 atIndex:7];
            [enc setBytes:&one length:4 atIndex:8];
            [enc setBytes:&zero length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(C8192 / 32, (Tu + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Snake2(dec_bn_f32_) -> dec_bn_h_ -> conv2 (+ residual into dec_bn_short_!)
            [enc setComputePipelineState:p_dec_snake_1d_];
            [enc setBuffer:dec_bn_f32_ offset:0 atIndex:0];
            [enc setBuffer:w_.dec.bn_act2_alpha.buf offset:w_.dec.bn_act2_alpha.off atIndex:1];
            [enc setBuffer:w_.dec.bn_act2_inv_beta.buf offset:w_.dec.bn_act2_inv_beta.off atIndex:2];
            [enc setBuffer:dec_bn_h_ offset:0 atIndex:3];
            [enc setBytes:&Tu length:4 atIndex:4];
            [enc setBytes:&C8192 length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(C8192 / 32, (Tu + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:p_dec_gemm_f16_amx_];
            [enc setBuffer:dec_bn_h_ offset:0 atIndex:0];
            [enc setBuffer:w_.dec.bn_conv2_w.buf offset:w_.dec.bn_conv2_w.off atIndex:1];
            [enc setBuffer:w_.dec.bn_conv2_b.buf offset:w_.dec.bn_conv2_b.off atIndex:2];
            [enc setBuffer:dec_bn_short_ offset:0 atIndex:3];
            [enc setBuffer:dec_ping_ offset:0 atIndex:4];
            [enc setBytes:&Tu length:4 atIndex:5];
            [enc setBytes:&C8192 length:4 atIndex:6];
            [enc setBytes:&C8192 length:4 atIndex:7];
            [enc setBytes:&one length:4 atIndex:8];
            [enc setBytes:&one length:4 atIndex:9]; // add_mode = 1 -> adds to shortcut!
            [enc dispatchThreadgroups:MTLSizeMake(C8192 / 32, (Tu + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Reshape [T, 1024, 8] -> [T, 8, 1024] FP16 into dec_ping_
            [enc setComputePipelineState:p_dec_bn_reshape_];
            [enc setBuffer:dec_bn_short_ offset:0 atIndex:0];
            [enc setBuffer:dec_ping_ offset:0 atIndex:1];
            [enc setBytes:&Tu length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 32, 8, Tu) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // Block 0 (pre_split_block, stride 1x1): dec_ping_ -> dec_presplit_ (using dec_pong_ as tmp)
            encode_decoder_block(enc, w_.dec.blocks[0], dec_ping_, dec_presplit_, dec_pong_, Tu, 8u);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // 2. Left (side=0) and Right (side=1) streams through decoder_stream.0..6 + output_conv7x7 -> FastISTFT
        for (uint32_t side = 0; side < 2; ++side) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                uint32_t tf = Tu * 8u;
                [enc setComputePipelineState:p_dec_split_side_];
                [enc setBuffer:dec_presplit_ offset:0 atIndex:0];
                [enc setBuffer:dec_ping_ offset:0 atIndex:1];
                [enc setBytes:&tf length:4 atIndex:2];
                [enc setBytes:&side length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1024 / 32, (tf + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                uint32_t cur_T = Tu, cur_F = 8u;
                id<MTLBuffer> cur_in = dec_ping_;
                id<MTLBuffer> cur_out = dec_pong_;
                for (int bi = 1; bi < 8; ++bi) {
                    const DecoderBlockWeights& blk = w_.dec.blocks[bi];
                    // Note: encode_decoder_block uses cur_out for first Snake2D, then tmp (cur_in!) for conv1, then writes final result to cur_out!
                    // Wait: during step 1 (shortcut), cur_in is read; during step 2 (Snake1), cur_in -> cur_out;
                    // during step 3 (conv1), cur_out -> cur_in (safe because cur_in is no longer needed!);
                    // during step 4 (phase upsample), cur_in -> cur_out (+ dec_short_)!
                    // Double-check size of cur_in in step 3: conv1 output has [T_in, F_in, C_out] which is <= 128 MB, ALWAYS fits in dec_ping_/dec_pong_ (256 MB)!
                    encode_decoder_block(enc, blk, cur_in, cur_out, cur_in, cur_T, cur_F);
                    cur_T *= (uint32_t)blk.stride_t;
                    cur_F *= (uint32_t)blk.stride_f;
                    std::swap(cur_in, cur_out);
                }

                // Output 7x7 conv: cur_in [4*T, 2048, 128] -> dec_spec_ [4*T, 2048, 2] F32
                [enc setComputePipelineState:p_dec_output_conv7x7_];
                [enc setBuffer:cur_in offset:0 atIndex:0];
                [enc setBuffer:w_.dec.output_w.buf offset:w_.dec.output_w.off atIndex:1];
                [enc setBuffer:w_.dec.output_b.buf offset:w_.dec.output_b.off atIndex:2];
                [enc setBuffer:dec_spec_ offset:0 atIndex:3];
                [enc setBytes:&cur_T length:4 atIndex:4];
                [enc setBytes:&cur_F length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cur_F, cur_T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            istft_.run_interleaved((const float*)[dec_spec_ contents], frames * 4, samples, stereo_out.data() + side, 2);
        }
    }

    // Decode latent [total_frames, 128] starting from start_sample into stereo PCM (matching audio_decoder.py:iter_pcm)
    std::vector<float> decode_audio_latents(const std::vector<float>& latent, int total_frames, int64_t start_sample) {
        const int64_t spl = w_.dec.samples_per_latent;
        const int chunk = w_.dec.chunk_frames;
        const int overlap = w_.dec.chunk_overlap;
        const int step = chunk - overlap;
        const int last = (total_frames > chunk) ? (total_frames - chunk) : 0;
        int64_t position = start_sample;
        std::vector<float> out, piece;
        if (start_sample >= (int64_t)total_frames * spl) return out;

        for (int start = 0; ; start += step) {
            if (start > last) start = last;
            int end = std::min(start + chunk, total_frames);
            int stable_end = (start == last) ? end : (end - overlap / 2);
            if ((int64_t)stable_end * spl > position) {
                decode_audio_chunk(latent.data() + (size_t)start * 128, end - start, piece);
                int64_t copy_lo = std::max<int64_t>(0, position - (int64_t)start * spl);
                int64_t copy_hi = (int64_t)(stable_end - start) * spl;
                if (copy_hi > copy_lo) {
                    out.insert(out.end(), piece.begin() + copy_lo * 2, piece.begin() + copy_hi * 2);
                    position = (int64_t)stable_end * spl;
                }
            }
            if (start == last) break;
        }
        return out;
    }

public:
    // ------------------------------------------------------------------------
    // ModelEngine interface
    // ------------------------------------------------------------------------
    bool load(const LoadOptions& opts) override {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            fprintf(stderr, "[acemusic] No Metal GPU available\n");
            return false;
        }
        queue_ = [device_ newCommandQueue];
        max_ctx_ = std::min(std::max(opts.max_ctx, 4096), 24576);

        // Locate kernels.metal
        std::vector<std::string> search_paths;
        if (!opts.kernel_dir.empty()) search_paths.push_back(opts.kernel_dir + "/kernels.metal");
        search_paths.push_back(executable_dir() + "/src/models/acemusic/kernels.metal");
        search_paths.push_back("src/models/acemusic/kernels.metal");
        search_paths.push_back(executable_dir() + "/acemusic_kernels.metal");

        std::string shader_src;
        for (const auto& sp : search_paths) {
            std::ifstream f(sp);
            if (f) {
                shader_src.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                break;
            }
        }
        if (shader_src.empty()) {
            fprintf(stderr, "[acemusic] Could not find src/models/acemusic/kernels.metal\n");
            return false;
        }

        NSError* err = nil;
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        copts.mathMode = MTLMathModeFast;
        lib_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:shader_src.c_str()]
                                     options:copts error:&err];
        if (!lib_) {
            fprintf(stderr, "[acemusic] Metal shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }

        p_offset_rmsnorm_     = make_pso("ace_offset_rmsnorm");
        p_add_f32_            = make_pso("ace_add_f32");
        p_f32_to_f16_         = make_pso("ace_f32_to_f16");
        p_swiglu_to_f16_      = make_pso("ace_swiglu_to_f16");
        p_lm_embed_q8_        = make_pso("ace_lm_embed_q8");
        p_qgemv_q8_           = make_pso("ace_qgemv_q8_g64");
        p_qgemv_q8_idx_       = make_pso("ace_qgemv_q8_g64_indexed");
        p_qgemm_q8_amx_       = make_pso("ace_qgemm_q8_g64_amx");
        p_loop_boundary_      = make_pso("ace_loop_boundary");
        p_gdn_decode_conv_    = make_pso("ace_gdn_decode_conv");
        p_gdn_decode_step_    = make_pso("ace_gdn_decode_step");
        p_gdn_conv_silu_seq_  = make_pso("ace_gdn_conv_silu_seq");
        p_gdn_save_conv_      = make_pso("ace_gdn_save_conv_state");
        p_gdn_prep_scan_      = make_pso("ace_gdn_prep_scan");
        p_gdn_scan_seq_       = make_pso("ace_gdn_scan_seq");
        p_gdn_norm_gate_seq_  = make_pso("ace_gdn_norm_gate_seq");
        p_attn_prep_seq_      = make_pso("ace_attn_prep_seq");
        p_gqa_sdpa_gated_     = make_pso("ace_gqa_sdpa_gated");
        p_gemm_bf16_amx_      = make_pso("ace_gemm_bf16_amx");
        p_embed_bf16_         = make_pso("ace_embed_bf16");
        p_dit_pack_8192_      = make_pso("ace_dit_pack_audio_8192");
        p_dit_refiner_        = make_pso("ace_dit_refiner");
        p_dec_snake_1d_       = make_pso("ace_dec_snake_1d_f32_to_f16");
        p_dec_snake_2d_       = make_pso("ace_dec_snake_2d_f16");
        p_dec_bn_reshape_     = make_pso("ace_dec_bottleneck_reshape");
        p_dec_split_side_     = make_pso("ace_dec_split_side");
        p_dec_gemm_f16_amx_   = make_pso("ace_dec_gemm_f16_amx");
        p_dec_conv2d_amx_     = make_pso("ace_dec_conv2d_amx");
        p_dec_output_conv7x7_ = make_pso("ace_dec_output_conv7x7");
        if (!p_offset_rmsnorm_ || !p_qgemv_q8_ || !p_gdn_scan_seq_ || !p_dit_refiner_ || !p_dec_conv2d_amx_) {
            return false;
        }

        // Load tokenizers
        if (!lm_tok_.load(opts.model_dir + "/lm-mlx-8bit")) {
            fprintf(stderr, "[acemusic] Failed to load LM tokenizer\n");
            return false;
        }
        if (!dit_tok_.load(opts.model_dir + "/dit/tokenizer")) {
            fprintf(stderr, "[acemusic] Failed to load DiT tokenizer\n");
            return false;
        }

        // Load weights
        if (!w_.load(opts.model_dir, device_, opts.warm_pages)) return false;

        // Validate music token range & stop token IDs
        int32_t m_first = lm_tok_.token_to_id("<|00000|>");
        int32_t m_last  = lm_tok_.token_to_id("<|32767|>");
        int32_t th_end  = lm_tok_.token_to_id("</think>");
        if (m_first >= 0 && m_last == m_first + 32767) {
            w_.lm.cfg.music_first_id = m_first;
            w_.lm.cfg.music_last_id = m_last;
        }
        if (th_end >= 0) w_.lm.cfg.think_end_token_id = th_end;
        w_.lm.cfg.eos_token_id = lm_tok_.eos_id;
        w_.lm.cfg.im_end_token_id = lm_tok_.im_end_id;

        // Initialize Accelerate vDSP iSTFT (4096-pt Hann, hop 480)
        istft_.init(w_.dec.fft_size, w_.dec.hop_size);

        // Allocate LM caches (30 GDN + 10 KV for max loop_depth=3)
        lm_gdn_conv_.resize(30);
        lm_gdn_state_.resize(30);
        for (int i = 0; i < 30; ++i) {
            lm_gdn_conv_[i]  = alloc_buf(6144 * 3 * sizeof(float));
            lm_gdn_state_[i] = alloc_buf(16 * 128 * 128 * sizeof(float));
        }
        lm_k_cache_.resize(10);
        lm_v_cache_.resize(10);
        for (int i = 0; i < 10; ++i) {
            lm_k_cache_[i] = alloc_buf((size_t)2 * max_ctx_ * 256 * sizeof(uint16_t));
            lm_v_cache_[i] = alloc_buf((size_t)2 * max_ctx_ * 256 * sizeof(uint16_t));
        }

        // Allocate LM scratch buffers
        lm_tok_ids_  = alloc_buf(kMaxLMChunk * sizeof(int32_t));
        lm_x_        = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_x_h_      = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(uint16_t));
        lm_delta_    = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_write_    = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_proj_     = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_qkv_      = alloc_buf((size_t)kMaxLMChunk * 6144 * sizeof(float));
        lm_conv_out_ = alloc_buf((size_t)kMaxLMChunk * 6144 * sizeof(float));
        lm_z_        = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_a_        = alloc_buf((size_t)kMaxLMChunk * 16   * sizeof(float));
        lm_b_        = alloc_buf((size_t)kMaxLMChunk * 16   * sizeof(float));
        lm_qn_       = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_kn_       = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_gb_       = alloc_buf((size_t)kMaxLMChunk * 32   * sizeof(float));
        lm_y_        = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_out_h_    = alloc_buf((size_t)kMaxLMChunk * 6144 * sizeof(uint16_t));
        lm_q_raw_    = alloc_buf((size_t)kMaxLMChunk * 4096 * sizeof(float));
        lm_k_raw_    = alloc_buf((size_t)kMaxLMChunk * 512  * sizeof(float));
        lm_v_raw_    = alloc_buf((size_t)kMaxLMChunk * 512  * sizeof(float));
        lm_q_        = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_gate_     = alloc_buf((size_t)kMaxLMChunk * 2048 * sizeof(float));
        lm_logits_   = alloc_buf((size_t)w_.lm.cfg.vocab_size * sizeof(float));
        lm_stop_ids_ = alloc_buf(2 * sizeof(int32_t));
        {
            int32_t* sp = (int32_t*)[lm_stop_ids_ contents];
            sp[0] = w_.lm.cfg.eos_token_id;
            sp[1] = w_.lm.cfg.im_end_token_id;
        }

        // Allocate DiT initial scratch & Audio Decoder fixed chunk scratch
        ensure_dit_scratch(1536);
        dec_in_f32_   = alloc_buf(128 * 128 * sizeof(float));
        dec_bn_h_     = alloc_buf(128 * 8192 * sizeof(uint16_t));
        dec_bn_f32_   = alloc_buf(128 * 8192 * sizeof(float));
        dec_bn_short_ = alloc_buf(128 * 8192 * sizeof(float));
        dec_presplit_ = alloc_buf(128 * 8 * 2048 * sizeof(uint16_t));
        dec_ping_     = alloc_buf((size_t)512 * 2048 * 128 * sizeof(uint16_t));
        dec_pong_     = alloc_buf((size_t)512 * 2048 * 128 * sizeof(uint16_t));
        dec_short_    = alloc_buf((size_t)512 * 1024 * 128 * sizeof(uint16_t));
        dec_spec_     = alloc_buf((size_t)512 * 2048 * 2 * sizeof(float));

        // Optional residency set
        if (opts.keep_alive_sec > 0.0) {
            std::vector<id<MTLBuffer>> rbufs;
            for (const auto& f : w_.files) if (f.mtl_buf) rbufs.push_back(f.mtl_buf);
            for (const auto& b : w_.extra_bufs) if (b) rbufs.push_back(b);
            if (residency_.init(device_, queue_, opts.keep_alive_sec)) {
                residency_.add_buffers(rbufs);
            }
        }
        return true;
    }

    void reset() override { reset_lm_caches(); }
    void clear_prefix_cache() override { prompt_cache_.clear(); lyric_cache_.clear(); }

    EngineInfo info() const override {
        EngineInfo ei;
        ei.arch = ModelArch::AceMusic;
        ei.spec_mode = "loop-d" + std::to_string(w_.lm.loop.default_depth);
        ei.num_layers = 24;
        ei.hidden_size = 2048;
        ei.max_ctx = max_ctx_;
        ei.eos_token_id = w_.lm.cfg.eos_token_id;
        ei.im_end_token_id = w_.lm.cfg.im_end_token_id;
        ei.core_weight_bytes = w_.total_weight_bytes;
        ei.residency_bytes = residency_.resident_bytes();
        ei.residency_active = residency_.active();
        return ei;
    }

    const QwenTokenizer& tokenizer() const override { return lm_tok_; }
    int current_pos() const override { return lm_pos_; }
    uint64_t aux_hits() const override { return 0; }
    uint64_t aux_misses() const override { return 0; }

    PrefillResult prefill(const std::vector<int32_t>& tokens, const SamplingParams& sampling = {}) override {
        (void)sampling;
        PrefillResult r;
        auto t0 = Clock::now();
        lm_prefill_ids(tokens, w_.lm.loop.default_depth, 0);
        const float* lg = (const float*)[lm_logits_ contents];
        int best = 0; float bv = -1e38f;
        for (int i = 0; i < w_.lm.cfg.vocab_size; ++i) if (lg[i] > bv) { bv = lg[i]; best = i; }
        r.first_token = best;
        r.computed_tokens = (int)tokens.size();
        r.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return r;
    }

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {}) override {
        (void)checkpoint_hints;
        return prefill(tokens, sampling);
    }

    StreamStats generate_stream(int32_t first_token, int max_new_tokens,
                                int32_t eos_id, int32_t im_end_id,
                                const SamplingParams& sampling,
                                const std::function<bool(int32_t)>& on_token,
                                int mtp_k_override = -1) override {
        (void)mtp_k_override;
        StreamStats ss;
        int32_t cur = first_token;
        std::mt19937_64 rng(sampling.seed ? sampling.seed : 42);
        StageSampling sp{sampling.temperature, sampling.top_k, sampling.top_p, 1.0f, 0};
        for (int i = 0; i < max_new_tokens; ++i) {
            lm_forward(&cur, 1, w_.lm.loop.default_depth, 0, true);
            float* lg = (float*)[lm_logits_ contents];
            int32_t next = sample_logits_ace(lg, w_.lm.cfg.vocab_size, sp, {}, rng);
            if (next == eos_id || next == im_end_id) { ss.hit_eos = true; break; }
            ss.generated_tokens++;
            if (!on_token(next)) break;
            cur = next;
        }
        return ss;
    }

    void warm_pipelines() override {
        std::vector<int32_t> tiny = {1, 2, 3, 4};
        lm_prefill_ids(tiny, 2, 0);
        int32_t tok = 5;
        lm_forward(&tok, 1, 2, 1, true);
        reset_lm_caches();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        auto t0 = Clock::now();
        lm_prefill_ids(prompt_ids, 2, 0);
        auto t1 = Clock::now();
        // Print top-5 logits after prefill for sanity check!
        const float* lg = (const float*)[lm_logits_ contents];
        std::vector<std::pair<float, int>> top;
        top.reserve(w_.lm.cfg.vocab_size);
        for (int i = 0; i < w_.lm.cfg.vocab_size; ++i) top.push_back({lg[i], i});
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("[acemusic sanity] prompt_ids(%zu):", prompt_ids.size());
        for (int id : prompt_ids) printf(" %d", id);
        printf("\n  top-5 after prefill (depth=2):\n");
        for (int i = 0; i < 5; ++i) {
            printf("    #%d id=%d logit=%.4f text=%s\n", i + 1, top[i].second, top[i].first,
                   lm_tok_.decode_token(top[i].second).c_str());
        }
        // Also test depth=1 and single-token-at-a-time decode vs prefill!
        reset_lm_caches();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            lm_forward(&prompt_ids[i], 1, 2, 0, i + 1 == prompt_ids.size());
        }
        top.clear();
        for (int i = 0; i < w_.lm.cfg.vocab_size; ++i) top.push_back({lg[i], i});
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("  top-5 token-by-token (depth=2):\n");
        for (int i = 0; i < 5; ++i) {
            printf("    #%d id=%d logit=%.4f text=%s\n", i + 1, top[i].second, top[i].first,
                   lm_tok_.decode_token(top[i].second).c_str());
        }
        auto t2 = Clock::now();
        printf("[acemusic profile] prefill(%zu tok): %.1f ms | tok-by-tok: %.1f ms\n",
               prompt_ids.size(),
               std::chrono::duration<double, std::milli>(t1 - t0).count(),
               std::chrono::duration<double, std::milli>(t2 - t1).count());
    }

    // ------------------------------------------------------------------------
    // Full ACE-Music-V1-Flash End-to-End Music Generation
    // ------------------------------------------------------------------------
    void cancel_music() override { cancel_flag_.store(true); }
    bool is_generating_music() const override { return generating_.load(); }

    MusicGenResult generate_music(const MusicGenRequest& req, const MusicCallbacks& cb = {}) override {
        MusicGenResult res;
        cancel_flag_.store(false);
        generating_.store(true);
        residency_.use();

        auto t_start = Clock::now();
        res.track_id = req.track_id.empty() ? generate_track_id() : req.track_id;
        res.seed = (req.seed > 0) ? req.seed : (int64_t)(std::random_device{}() & 0x7FFFFFFFu);

        struct Guard {
            std::atomic<bool>& flag;
            ~Guard() { flag.store(false); }
        } guard{generating_};

        if (trim_str(req.caption).empty()) {
            res.error = "Caption cannot be empty";
            return res;
        }

        const int depth = std::clamp(req.loop_depth, 1, 3);
        const bool use_abc_flag = req.use_abc || !trim_str(req.score).empty();
        std::string user_prompt = prepare_user_prompt(req.caption, req.lyrics, req.instrumental);
        std::string chat = build_chat_prompt(user_prompt, use_abc_flag);

        // Build user-given forced plan fields
        std::map<std::string, std::string> given;
        if (req.bpm > 0.0) {
            char buf[32];
            if (std::floor(req.bpm) == req.bpm) snprintf(buf, sizeof(buf), "%d", (int)req.bpm);
            else snprintf(buf, sizeof(buf), "%.6g", req.bpm);
            given["bpm"] = buf;
        }
        if (!trim_str(req.keyscale).empty()) given["keyscale"] = trim_str(req.keyscale);
        if (!trim_str(req.language).empty()) given["language"] = trim_str(req.language);
        if (!trim_str(req.timesignature).empty()) {
            std::string ts = trim_str(req.timesignature);
            size_t slash = ts.find('/');
            if (slash != std::string::npos) ts = trim_str(ts.substr(0, slash));
            if (!ts.empty()) given["timesignature"] = ts;
        }
        if (req.duration > 0.0) {
            double d = std::min(req.duration, 600.0);
            char buf[32];
            snprintf(buf, sizeof(buf), "%.15g", d);
            given["duration"] = buf;
        }

        auto t_lm0 = Clock::now();

        // --------------------------------------------------------------------
        // STAGE 1: Plan (<think> YAML metadata </think>)
        // --------------------------------------------------------------------
        if (cb.on_stage) cb.on_stage("plan");
        PlanMetadata plan_meta;
        std::string plan_text;
        bool plan_ok = false;

        for (int attempt = 0; attempt < 5 && !plan_ok; ++attempt) {
            if (cancel_flag_.load()) { res.cancelled = true; return res; }
            std::string stage_prefix = chat;
            std::string plan_gen;
            if (given.count("bpm")) {
                plan_gen = "<think>\nbpm: " + given["bpm"] + "\n";
            }

            std::mt19937_64 rng((uint64_t)(res.seed + (int64_t)attempt * 1000003LL));

            // Allow up to 8 field-forcing restarts within an attempt
            for (int force_iter = 0; force_iter < 8; ++force_iter) {
                std::vector<int32_t> p_ids = lm_tok_.encode(stage_prefix + plan_gen);
                lm_prefill_ids(p_ids, depth, 0);

                std::vector<int32_t> gen_ids;
                std::string gen_str = plan_gen;
                auto st0 = Clock::now();
                double last_rep = 0.0;

                for (int step = 0; step < 1024; ++step) {
                    if (cancel_flag_.load()) { res.cancelled = true; return res; }
                    float* lg = (float*)[lm_logits_ contents];
                    // Mask music tokens [music_first..music_last] during plan stage
                    for (int m = w_.lm.cfg.music_first_id; m <= w_.lm.cfg.music_last_id; ++m) lg[m] = -1e30f;

                    int32_t tok = sample_logits_ace(lg, w_.lm.cfg.vocab_size, req.plan_sampling, gen_ids, rng);
                    gen_ids.push_back(tok);
                    gen_str += lm_tok_.decode_token(tok);

                    double sec = std::chrono::duration<double>(Clock::now() - st0).count();
                    if (cb.on_lm_progress && (sec - last_rep >= 0.35)) {
                        cb.on_lm_progress("plan", (int)gen_ids.size(), sec, sec > 0 ? gen_ids.size() / sec : 0.0);
                        last_rep = sec;
                    }

                    if (tok == w_.lm.cfg.think_end_token_id || tok == w_.lm.cfg.eos_token_id ||
                        tok == w_.lm.cfg.im_end_token_id || gen_str.find("</think>") != std::string::npos) {
                        break;
                    }
                    lm_forward(&tok, 1, depth, 0, true);
                }

                size_t close_p = gen_str.find("</think>");
                if (close_p == std::string::npos) {
                    fprintf(stderr, "[acemusic] Plan attempt %d did not close </think>. Output[:240]: %s\n",
                            attempt, gen_str.substr(0, 240).c_str());
                    break; // retry next attempt
                }
                std::string closed = gen_str.substr(0, close_p + 8);
                std::string forced = given_plan_prefix(closed, given);
                if (!forced.empty()) {
                    plan_gen = forced;
                    continue;
                }
                if (parse_plan_yaml(closed, plan_meta)) {
                    plan_text = closed;
                    plan_ok = true;
                    break;
                }
                fprintf(stderr, "[acemusic] Plan attempt %d YAML parse failed. Closed:\n%s\n",
                        attempt, closed.c_str());
                break;
            }
        }

        if (!plan_ok) {
            res.error = "LM failed to produce valid YAML plan after 5 attempts";
            return res;
        }

        // Resolve final duration (automatic 30s floor only when user did not specify duration)
        double target_dur = plan_meta.duration_seconds;
        if (req.duration <= 0.0) {
            target_dur = std::max(30.0, std::min(target_dur, 600.0));
        } else {
            target_dur = std::min(req.duration, 600.0);
        }
        plan_meta.duration_seconds = target_dur;
        res.meta = plan_meta;
        if (cb.on_metadata) cb.on_metadata(plan_meta);

        // --------------------------------------------------------------------
        // STAGE 2: Optional ABC Score
        // --------------------------------------------------------------------
        std::string music_prefix_text;
        if (!trim_str(req.score).empty()) {
            res.abc_score = trim_str(req.score) + "\n";
            if (cb.on_abc) cb.on_abc(res.abc_score);
            music_prefix_text = chat + plan_text + "\n<abc>\n" + res.abc_score + "</abc>\n\n";
        } else if (req.use_abc) {
            if (cb.on_stage) cb.on_stage("abc");
            std::string abc_prompt = chat + plan_text + "\n<abc>\n";
            std::vector<int32_t> a_ids = lm_tok_.encode(abc_prompt);
            lm_prefill_ids(a_ids, depth, 0);

            std::mt19937_64 rng((uint64_t)res.seed);
            std::vector<int32_t> gen_ids;
            std::string abc_raw;
            auto st0 = Clock::now();
            double last_rep = 0.0;

            for (int step = 0; step < 8192; ++step) {
                if (cancel_flag_.load()) { res.cancelled = true; return res; }
                float* lg = (float*)[lm_logits_ contents];
                // Mask [eos_id .. music_last_id] during ABC stage (lm_runtime.py:106)
                for (int m = w_.lm.cfg.eos_token_id; m <= w_.lm.cfg.music_last_id; ++m) lg[m] = -1e30f;

                int32_t tok = sample_logits_ace(lg, w_.lm.cfg.vocab_size, req.abc_sampling, gen_ids, rng);
                gen_ids.push_back(tok);
                abc_raw += lm_tok_.decode_token(tok);

                double sec = std::chrono::duration<double>(Clock::now() - st0).count();
                if (cb.on_lm_progress && (sec - last_rep >= 0.35)) {
                    cb.on_lm_progress("abc", (int)gen_ids.size(), sec, sec > 0 ? gen_ids.size() / sec : 0.0);
                    last_rep = sec;
                }
                size_t close_a = abc_raw.find("</abc>");
                if (close_a != std::string::npos) {
                    abc_raw = abc_raw.substr(0, close_a);
                    break;
                }
                lm_forward(&tok, 1, depth, 0, true);
            }
            res.abc_score = abc_raw;
            if (cb.on_abc) cb.on_abc(res.abc_score);
            music_prefix_text = chat + plan_text + "\n<abc>\n" + res.abc_score + "</abc>\n\n";
        } else {
            music_prefix_text = chat + plan_text + "\n\n";
        }

        if (!req.generate_music) {
            res.lm_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_lm0).count();
            res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            res.ok = true;
            return res;
        }

        // --------------------------------------------------------------------
        // STAGE 3: Music Semantic Tokens (25 Hz) + Streaming DiT + Audio Decoder
        // --------------------------------------------------------------------
        // Encode DiT text conditions once (cached!)
        auto t_dit_cond0 = Clock::now();
        std::string dit_prompt_txt = format_dit_prompt(plan_meta, req.caption, target_dur);
        std::string dit_lyric_txt  = format_dit_lyric(plan_meta.language, req.language, req.lyrics, req.instrumental);
        int n_prompt_toks = 0, n_lyric_toks = 0;
        std::vector<float> prompt_emb = encode_dit_text(dit_prompt_txt, 512,  false, n_prompt_toks);
        std::vector<float> lyric_emb  = encode_dit_text(dit_lyric_txt,  2048, true,  n_lyric_toks);
        res.dit_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_dit_cond0).count();

        if (cb.on_stage) cb.on_stage("music");
        std::vector<int32_t> m_prefix_ids = lm_tok_.encode(music_prefix_text);
        int music_budget = (int)std::floor((req.duration > 0.0 ? target_dur : 600.0) * 25.0);
        music_budget = std::clamp(music_budget, 25, std::min(15000, max_ctx_ - (int)m_prefix_ids.size() - 8));

        auto t_lm_mus0 = Clock::now();
        lm_prefill_ids(m_prefix_ids, depth, 1 /* restricted 32768+2 music head! */);
        res.lm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_lm0).count();

        std::mt19937_64 mus_rng((uint64_t)(res.seed + 1));
        std::vector<int32_t> music_codes;
        music_codes.reserve(music_budget);

        // Resolve sampler & steps
        std::string sampler_mode = req.sampler.empty() ? "ab3" : req.sampler;
        int dit_steps = req.dit_steps;
        if (sampler_mode == "euler16") { sampler_mode = "euler"; if (dit_steps <= 0) dit_steps = 16; }
        else if (sampler_mode == "euler50") { sampler_mode = "euler"; if (dit_steps <= 0) dit_steps = 50; }
        if (dit_steps <= 0) dit_steps = (sampler_mode == "ab3") ? 15 : 16;
        dit_steps = std::clamp(dit_steps, 1, 100);
        int redo = (req.redo == 12 || req.redo == 16 || req.redo == 32) ? req.redo : 16;

        StreamTimeline timeline;
        timeline.redo = redo;
        std::vector<float> full_pcm;
        int window_idx = 0;
        double lm_tok_sec_accum = 0.0;
        double last_rep = 0.0;

        auto render_ready_windows = [&](bool lm_done) {
            if (!req.streaming) return;
            while (true) {
                if (cancel_flag_.load()) return;
                StreamWindow win;
                if (!timeline.next_window((int)music_codes.size(), lm_done, win)) break;
                if (cb.on_stage) cb.on_stage("dit");

                std::vector<int32_t> slice(music_codes.begin() + win.start, music_codes.begin() + win.end);
                std::vector<float> ref = timeline.reference(win);
                auto td0 = Clock::now();
                std::vector<float> win_lat = run_dit_window(
                    slice, prompt_emb, n_prompt_toks, lyric_emb, n_lyric_toks,
                    ref, win.redo, res.seed + window_idx,
                    sampler_mode, dit_steps, req.cfg_scale, false /* streaming padded 768 */,
                    window_idx, cb);
                res.dit_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                if (cancel_flag_.load() || win_lat.empty()) return;

                if (cb.on_stage) cb.on_stage("decode");
                int64_t pcm_start = std::max<int64_t>(0, timeline.committed - (int64_t)win.start * w_.dec.samples_per_latent);
                auto tdec0 = Clock::now();
                std::vector<float> win_pcm = decode_audio_latents(win_lat, (int)slice.size(), pcm_start);
                res.dec_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdec0).count();

                std::vector<float> emitted = timeline.accept(win, win_lat, win_pcm, pcm_start);
                if (!emitted.empty()) {
                    size_t start_fr = full_pcm.size() / 2;
                    size_t n_fr = emitted.size() / 2;
                    full_pcm.insert(full_pcm.end(), emitted.begin(), emitted.end());
                    if (cb.on_audio_chunk) cb.on_audio_chunk(emitted.data(), n_fr, start_fr);
                }
                window_idx++;
                if (!lm_done && cb.on_stage) cb.on_stage("music");
            }
            if (lm_done) {
                std::vector<float> tail = timeline.finish();
                if (!tail.empty()) {
                    size_t start_fr = full_pcm.size() / 2;
                    size_t n_fr = tail.size() / 2;
                    full_pcm.insert(full_pcm.end(), tail.begin(), tail.end());
                    if (cb.on_audio_chunk) cb.on_audio_chunk(tail.data(), n_fr, start_fr);
                }
            }
        };

        // Autoregressive 25 Hz music token loop
        bool lm_hit_eos = false;
        for (int step = 0; step < music_budget; ++step) {
            if (cancel_flag_.load()) { res.cancelled = true; return res; }
            auto ts0 = Clock::now();
            float* lg = (float*)[lm_logits_ contents];
            int32_t local_idx = sample_logits_ace(lg, 32770, req.music_sampling, music_codes, mus_rng);
            if (local_idx >= 32768) {
                lm_hit_eos = true;
                break;
            }
            music_codes.push_back(local_idx);
            int32_t tok_id = w_.lm.cfg.music_first_id + local_idx;

            if (step + 1 < music_budget) {
                lm_forward(&tok_id, 1, depth, 1, true);
            }
            double dt = std::chrono::duration<double>(Clock::now() - ts0).count();
            lm_tok_sec_accum += dt;
            res.lm_ms += dt * 1000.0;

            if (cb.on_lm_progress && (lm_tok_sec_accum - last_rep >= 0.35)) {
                cb.on_lm_progress("music", (int)music_codes.size(), lm_tok_sec_accum,
                                  lm_tok_sec_accum > 0 ? music_codes.size() / lm_tok_sec_accum : 0.0);
                last_rep = lm_tok_sec_accum;
            }

            if (req.streaming) render_ready_windows(false);
        }
        (void)lm_hit_eos;
        (void)t_lm_mus0;

        if (cancel_flag_.load()) { res.cancelled = true; return res; }
        if (music_codes.empty()) {
            res.error = "LM emitted zero music tokens";
            return res;
        }
        res.music_frames = (int)music_codes.size();
        if (cb.on_lm_progress) {
            cb.on_lm_progress("music", res.music_frames, lm_tok_sec_accum,
                              lm_tok_sec_accum > 0 ? res.music_frames / lm_tok_sec_accum : 0.0);
        }

        if (req.streaming) {
            render_ready_windows(true);
        } else {
            // Whole-song full_context DiT + Audio Decoder
            if (cb.on_stage) cb.on_stage("dit");
            auto td0 = Clock::now();
            std::vector<float> full_lat = run_dit_window(
                music_codes, prompt_emb, n_prompt_toks, lyric_emb, n_lyric_toks,
                {}, 0, res.seed, sampler_mode, dit_steps, req.cfg_scale, true /* full_context */, 0, cb);
            res.dit_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            if (cancel_flag_.load() || full_lat.empty()) { res.cancelled = true; return res; }

            if (cb.on_stage) cb.on_stage("decode");
            auto tdec0 = Clock::now();
            full_pcm = decode_audio_latents(full_lat, res.music_frames, 0);
            res.dec_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdec0).count();
            if (!full_pcm.empty() && cb.on_audio_chunk) {
                cb.on_audio_chunk(full_pcm.data(), full_pcm.size() / 2, 0);
            }
        }

        if (cancel_flag_.load()) { res.cancelled = true; return res; }

        res.total_samples = (int)(full_pcm.size() / 2);
        res.duration_sec = (double)res.total_samples / 48000.0;
        res.stereo_pcm = std::move(full_pcm);

        if (!req.out_wav_path.empty() && !res.stereo_pcm.empty()) {
            float gain = write_mastered_wav24(req.out_wav_path, res.stereo_pcm.data(), (size_t)res.total_samples);
            if (gain <= 0.0f) {
                res.error = "Failed to write mastered WAV to " + req.out_wav_path;
                return res;
            }
            res.wav_path = req.out_wav_path;
        }

        res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.ok = true;
        return res;
    }
};

std::unique_ptr<baremetal::ModelEngine> create_acemusic_engine() {
    return std::make_unique<AceMusicEngineImpl>();
}

} // namespace baremetal::acemusic
