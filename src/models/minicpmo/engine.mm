#import "engine.hpp"
#import "omni.hpp"
#import "weights.hpp"
#include "../../core/residency.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

namespace baremetal::minicpmo {

namespace {

static double now_ms() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

static std::string read_file_str(const std::string& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct Multi3Params {
    uint32_t n0, n1, n2;
    uint32_t tg1, tg2;
};

struct Multi4Params {
    uint32_t n0, n1, n2, n3;
    uint32_t tg1, tg2, tg3;
    uint32_t a_log_is_f32;
};

struct PrefixCheckpoint {
    std::vector<int32_t> tokens;
    std::vector<id<MTLBuffer>> conv_states; // 30 DeltaNet layers
    std::vector<id<MTLBuffer>> rec_states;  // 30 DeltaNet layers
    int pos = 0;
    bool valid() const { return pos > 0 && !tokens.empty(); }
};

static int32_t sample_logits_cpu(const float* logits, int V, const SamplingParams& sp, std::mt19937_64& rng) {
    if (sp.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    float inv_t = 1.0f / sp.temperature;
    float mx = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > mx) mx = logits[i];

    std::vector<std::pair<float, int>> cand;
    cand.reserve(256);
    float thresh = (sp.min_p > 0.0f) ? (mx + logf(sp.min_p) / inv_t) : (mx - 20.0f / inv_t);
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= thresh) cand.push_back({logits[i], i});
    }
    if (cand.empty()) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)cand.size() > sp.top_k) cand.resize(sp.top_k);

    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = exp((double)(cand[i].first - mx) * inv_t);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        probs.resize(keep);
        cand.resize(keep);
        sum = 0.0;
        for (double p : probs) sum += p;
        for (double& p : probs) p /= sum;
    }

    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (acc >= r) return cand[i].second;
    }
    return cand.back().second;
}

class MiniCPMOEngineImpl final : public MiniCPMOEngine {
public:
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;

    ModelWeights W_;
    QwenTokenizer tok_;
    OmniModules omni_;
    MetalResidency residency_;

    int max_ctx_ = 8192;
    int cur_pos_ = 0;
    int prefill_chunk_ = 128;
    std::mt19937_64 rng_{42};

    // Metal PSOs
    id<MTLComputePipelineState> pso_embed_m1_ = nil;
    id<MTLComputePipelineState> pso_embed_batch_mm_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_m1_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_batch_ = nil;
    id<MTLComputePipelineState> pso_qgemv_ = nil;
    id<MTLComputePipelineState> pso_multi3_ = nil;
    id<MTLComputePipelineState> pso_multi4_lin_ = nil;
    id<MTLComputePipelineState> pso_dn_state_ = nil;
    id<MTLComputePipelineState> pso_dn_norm_ = nil;
    id<MTLComputePipelineState> pso_dn_conv_batch_ = nil;
    id<MTLComputePipelineState> pso_dn_scan_batch_ = nil;
    id<MTLComputePipelineState> pso_attn_prep_m1_ = nil;
    id<MTLComputePipelineState> pso_attn_sdpa_m1_ = nil;
    id<MTLComputePipelineState> pso_attn_prep_batch_ = nil;
    id<MTLComputePipelineState> pso_attn_sdpa_batch_ = nil;
    id<MTLComputePipelineState> pso_moe_router_q8_ = nil;
    id<MTLComputePipelineState> pso_moe_router_bf16_ = nil;
    id<MTLComputePipelineState> pso_moe_router_batch_q8_ = nil;
    id<MTLComputePipelineState> pso_moe_topk8_ = nil;
    id<MTLComputePipelineState> pso_moe_shared_gu_ = nil;
    id<MTLComputePipelineState> pso_moe_gate_up_ = nil;
    id<MTLComputePipelineState> pso_moe_down_res_ = nil;
    id<MTLComputePipelineState> pso_qgemm_prefill_ = nil;
    id<MTLComputePipelineState> pso_lm_stage1_ = nil;
    id<MTLComputePipelineState> pso_lm_stage2_ = nil;

    // Layer states (40 layers: 30 DeltaNet + 10 Full Attn)
    std::vector<int> lin_idx_;   // layer -> 0..29 or -1
    std::vector<int> full_idx_;  // layer -> 0..9 or -1
    int n_lin_ = 0, n_full_ = 0;

    std::vector<id<MTLBuffer>> conv_states_; // [n_lin] each [3, 8192] F32
    std::vector<id<MTLBuffer>> rec_states_;  // [n_lin] each [32, 128, 128] F32
    std::vector<id<MTLBuffer>> k_caches_;    // [n_full] each [2, max_ctx, 256] FP16
    std::vector<id<MTLBuffer>> v_caches_;    // [n_full] each [2, max_ctx, 256] FP16

    // Prefix cache (slot 0 = pinned system prompt, slot 1 = latest turn)
    PrefixCheckpoint ckpts_[2];

    // M=1 decode scratch buffers
    id<MTLBuffer> buf_x_ = nil;         // [2048] F32
    id<MTLBuffer> buf_norm_ = nil;      // [2048] F32
    id<MTLBuffer> buf_norm_h_ = nil;    // [2048] FP16
    id<MTLBuffer> buf_qkv_ = nil;       // [8192] F32
    id<MTLBuffer> buf_z_ = nil;         // [4096] F32
    id<MTLBuffer> buf_decay_ = nil;     // [32] F32
    id<MTLBuffer> buf_beta_ = nil;      // [32] F32
    id<MTLBuffer> buf_y_raw_ = nil;     // [4096] F32
    id<MTLBuffer> buf_attn_out_h_ = nil;// [4096] FP16
    id<MTLBuffer> buf_k_raw_ = nil;     // [512] F32
    id<MTLBuffer> buf_v_raw_ = nil;     // [512] F32
    id<MTLBuffer> buf_q_out_ = nil;     // [4096] F32
    id<MTLBuffer> buf_gate_out_ = nil;  // [4096] F32
    id<MTLBuffer> buf_router_ = nil;    // [256] F32
    id<MTLBuffer> buf_sh_w_ = nil;      // [1] F32
    id<MTLBuffer> buf_top_idx_ = nil;   // [8] U32
    id<MTLBuffer> buf_top_w_ = nil;     // [8] F32
    id<MTLBuffer> buf_moe_act_ = nil;   // [9, 512] FP16
    id<MTLBuffer> buf_logits_ = nil;    // [V] F32
    id<MTLBuffer> buf_blk_v_ = nil;     // [ceil(V/8)] F32
    id<MTLBuffer> buf_blk_i_ = nil;     // [ceil(V/8)] U32
    id<MTLBuffer> buf_out_tok_ = nil;   // [1] U32
    id<MTLBuffer> buf_out_val_ = nil;   // [1] F32

    // Batched prefill scratch (sized for prefill_chunk_ = 128)
    id<MTLBuffer> b_tok_ids_ = nil;
    id<MTLBuffer> b_mm_idx_ = nil;
    id<MTLBuffer> b_x_ = nil;           // [C, 2048]
    id<MTLBuffer> b_norm_ = nil;        // [C, 2048]
    id<MTLBuffer> b_qkv_ = nil;         // [C, 8192]
    id<MTLBuffer> b_conv_ = nil;        // [C, 8192]
    id<MTLBuffer> b_z_ = nil;           // [C, 4096]
    id<MTLBuffer> b_a_ = nil;           // [C, 32]
    id<MTLBuffer> b_b_ = nil;           // [C, 32]
    id<MTLBuffer> b_y_ = nil;           // [C, 4096]
    id<MTLBuffer> b_k_raw_ = nil;       // [C, 512]
    id<MTLBuffer> b_v_raw_ = nil;       // [C, 512]
    id<MTLBuffer> b_q_out_ = nil;       // [C, 4096]
    id<MTLBuffer> b_gate_out_ = nil;    // [C, 4096]
    id<MTLBuffer> b_router_ = nil;      // [C, 256]
    id<MTLBuffer> b_sh_w_ = nil;        // [C]
    id<MTLBuffer> b_top_idx_ = nil;     // [C, 8]
    id<MTLBuffer> b_top_w_ = nil;       // [C, 8]
    id<MTLBuffer> b_moe_act_ = nil;     // [C, 9, 512] FP16

    bool compile_kernels(const std::string& kernel_dir) {
        std::vector<std::string> candidates;
        if (!kernel_dir.empty()) candidates.push_back(kernel_dir + "/src/models/minicpmo/kernels.metal");
        candidates.push_back("src/models/minicpmo/kernels.metal");
        candidates.push_back(executable_dir() + "/src/models/minicpmo/kernels.metal");
        std::string src;
        for (const auto& p : candidates) {
            src = read_file_str(p);
            if (!src.empty()) break;
        }
        if (src.empty()) {
            fprintf(stderr, "[minicpmo] Failed to locate src/models/minicpmo/kernels.metal\n");
            return false;
        }
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        lib_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
        if (!lib_) {
            fprintf(stderr, "[minicpmo] Metal compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[minicpmo] Missing kernel %s\n", name); return nil; }
            NSError* pe = nil;
            id<MTLComputePipelineState> p = [dev_ newComputePipelineStateWithFunction:fn error:&pe];
            if (!p) fprintf(stderr, "[minicpmo] PSO error (%s): %s\n", name, pe ? [[pe localizedDescription] UTF8String] : "?");
            return p;
        };
        pso_embed_m1_           = mk("mc_embed_q8");
        pso_embed_batch_mm_     = mk("mc_embed_batch_mm_q8");
        pso_rmsnorm_m1_         = mk("mc_rmsnorm_m1");
        pso_rmsnorm_batch_      = mk("mc_rmsnorm_batch");
        pso_qgemv_              = mk("mc_qgemv_q8_g64");
        pso_multi3_             = mk("mc_qgemv_multi3_2048_q8");
        pso_multi4_lin_         = mk("mc_qgemv_multi4_lin_2048_q8");
        pso_dn_state_           = mk("mc_deltanet_rec_state_128tg");
        pso_dn_norm_            = mk("mc_deltanet_rec_norm_32tg");
        pso_dn_conv_batch_      = mk("mc_deltanet_conv1d_batch");
        pso_dn_scan_batch_      = mk("mc_deltanet_prefill_scan");
        pso_attn_prep_m1_       = mk("mc_attn_prep_m1");
        pso_attn_sdpa_m1_       = mk("mc_attn_gqa_sdpa_gated_m1");
        pso_attn_prep_batch_    = mk("mc_attn_prep_batch");
        pso_attn_sdpa_batch_    = mk("mc_attn_gqa_sdpa_gated_batch");
        pso_moe_router_q8_      = mk("mc_moe_router_q8_and_shared_gate");
        pso_moe_router_bf16_    = mk("mc_moe_router_bf16_and_shared_gate");
        pso_moe_router_batch_q8_= mk("mc_moe_router_batch_q8");
        pso_moe_topk8_          = mk("mc_moe_topk8_fast");
        pso_moe_shared_gu_      = mk("mc_moe_shared_gate_up_swiglu_q8");
        pso_moe_gate_up_        = mk("mc_moe_all9_gate_up_swiglu_q8");
        pso_moe_down_res_       = mk("mc_moe_down9_reduce_res_q8");
        pso_qgemm_prefill_      = mk("mc_qgemm_prefill_sgmm64_q8");
        pso_lm_stage1_          = mk("mc_lm_head_argmax_stage1_q8");
        pso_lm_stage2_          = mk("mc_lm_head_argmax_stage2");

        return pso_embed_m1_ && pso_embed_batch_mm_ && pso_rmsnorm_m1_ && pso_rmsnorm_batch_ &&
               pso_qgemv_ && pso_multi3_ && pso_multi4_lin_ && pso_dn_state_ && pso_dn_norm_ &&
               pso_dn_conv_batch_ && pso_dn_scan_batch_ && pso_attn_prep_m1_ && pso_attn_sdpa_m1_ &&
               pso_attn_prep_batch_ && pso_attn_sdpa_batch_ && pso_moe_router_q8_ && pso_moe_router_bf16_ &&
               pso_moe_router_batch_q8_ && pso_moe_topk8_ && pso_moe_shared_gu_ && pso_moe_gate_up_ && pso_moe_down_res_ &&
               pso_qgemm_prefill_ && pso_lm_stage1_ && pso_lm_stage2_;
    }

    bool load(const LoadOptions& opts) override {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { fprintf(stderr, "[minicpmo] No Metal device\n"); return false; }
        queue_ = [dev_ newCommandQueue];
        max_ctx_ = std::max(512, opts.max_ctx);

        if (!tok_.load(opts.model_dir)) {
            fprintf(stderr, "[minicpmo] Failed to load tokenizer from %s\n", opts.model_dir.c_str());
            return false;
        }
        if (!W_.load(opts.model_dir, dev_, opts.warm_pages)) return false;
        if (!compile_kernels(opts.kernel_dir)) return false;
        if (!omni_.init(dev_, queue_, lib_, &W_)) {
            fprintf(stderr, "[minicpmo] Failed to initialize Omni modules\n");
            return false;
        }

        // Index linear vs full layers
        lin_idx_.assign(W_.cfg.num_layers, -1);
        full_idx_.assign(W_.cfg.num_layers, -1);
        n_lin_ = 0; n_full_ = 0;
        for (int l = 0; l < W_.cfg.num_layers; ++l) {
            if (W_.cfg.is_linear[l]) lin_idx_[l] = n_lin_++;
            else full_idx_[l] = n_full_++;
        }

        // Allocate state buffers
        auto mkbuf = [&](size_t bytes) {
            return [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        conv_states_.resize(n_lin_);
        rec_states_.resize(n_lin_);
        for (int i = 0; i < n_lin_; ++i) {
            conv_states_[i] = mkbuf(3 * 8192 * sizeof(float));
            rec_states_[i]  = mkbuf(32 * 128 * 128 * sizeof(float));
        }
        k_caches_.resize(n_full_);
        v_caches_.resize(n_full_);
        for (int i = 0; i < n_full_; ++i) {
            k_caches_[i] = mkbuf((size_t)2 * max_ctx_ * 256 * sizeof(uint16_t));
            v_caches_[i] = mkbuf((size_t)2 * max_ctx_ * 256 * sizeof(uint16_t));
        }

        // M=1 scratch
        uint32_t V = W_.cfg.vocab_size;
        uint32_t n_blks = (V + 7) / 8;
        buf_x_          = mkbuf(2048 * sizeof(float));
        buf_norm_       = mkbuf(2048 * sizeof(float));
        buf_norm_h_     = mkbuf(2048 * sizeof(uint16_t));
        buf_qkv_        = mkbuf(8192 * sizeof(float));
        buf_z_          = mkbuf(4096 * sizeof(float));
        buf_decay_      = mkbuf(32 * sizeof(float));
        buf_beta_       = mkbuf(32 * sizeof(float));
        buf_y_raw_      = mkbuf(4096 * sizeof(float));
        buf_attn_out_h_ = mkbuf(4096 * sizeof(uint16_t));
        buf_k_raw_      = mkbuf(512 * sizeof(float));
        buf_v_raw_      = mkbuf(512 * sizeof(float));
        buf_q_out_      = mkbuf(4096 * sizeof(float));
        buf_gate_out_   = mkbuf(4096 * sizeof(float));
        buf_router_     = mkbuf(256 * sizeof(float));
        buf_sh_w_       = mkbuf(sizeof(float));
        buf_top_idx_    = mkbuf(8 * sizeof(uint32_t));
        buf_top_w_      = mkbuf(8 * sizeof(float));
        buf_moe_act_    = mkbuf(9 * 512 * sizeof(uint16_t));
        buf_logits_     = mkbuf((size_t)V * sizeof(float));
        buf_blk_v_      = mkbuf((size_t)n_blks * sizeof(float));
        buf_blk_i_      = mkbuf((size_t)n_blks * sizeof(uint32_t));
        buf_out_tok_    = mkbuf(sizeof(uint32_t));
        buf_out_val_    = mkbuf(sizeof(float));

        // Batched prefill scratch
        size_t C = (size_t)prefill_chunk_;
        b_tok_ids_  = mkbuf(C * sizeof(uint32_t));
        b_mm_idx_   = mkbuf(C * sizeof(int32_t));
        b_x_        = mkbuf(C * 2048 * sizeof(float));
        b_norm_     = mkbuf(C * 2048 * sizeof(float));
        b_qkv_      = mkbuf(C * 8192 * sizeof(float));
        b_conv_     = mkbuf(C * 8192 * sizeof(float));
        b_z_        = mkbuf(C * 4096 * sizeof(float));
        b_a_        = mkbuf(C * 32 * sizeof(float));
        b_b_        = mkbuf(C * 32 * sizeof(float));
        b_y_        = mkbuf(C * 4096 * sizeof(float));
        b_k_raw_    = mkbuf(C * 512 * sizeof(float));
        b_v_raw_    = mkbuf(C * 512 * sizeof(float));
        b_q_out_    = mkbuf(C * 4096 * sizeof(float));
        b_gate_out_ = mkbuf(C * 4096 * sizeof(float));
        b_router_   = mkbuf(C * 256 * sizeof(float));
        b_sh_w_     = mkbuf(C * sizeof(float));
        b_top_idx_  = mkbuf(C * 8 * sizeof(uint32_t));
        b_top_w_    = mkbuf(C * 8 * sizeof(float));
        b_moe_act_  = mkbuf(C * 9 * 512 * sizeof(uint16_t));

        // Residency set for zero page-faults on M1 Ultra
        residency_.init(dev_, queue_, opts.keep_alive_sec);
        residency_.add_buffers(W_.all_buffers());
        reset();
        return true;
    }

    void reset() override {
        for (int i = 0; i < n_lin_; ++i) {
            memset(conv_states_[i].contents, 0, conv_states_[i].length);
            memset(rec_states_[i].contents, 0, rec_states_[i].length);
        }
        cur_pos_ = 0;
    }

    void clear_prefix_cache() override {
        for (auto& ck : ckpts_) {
            ck.tokens.clear();
            ck.conv_states.clear();
            ck.rec_states.clear();
            ck.pos = 0;
        }
    }

    EngineInfo info() const override {
        EngineInfo ei;
        ei.arch = ModelArch::MiniCPMO;
        ei.spec_mode = "none";
        ei.num_layers = W_.cfg.num_layers;
        ei.hidden_size = W_.cfg.hidden_size;
        ei.num_experts = W_.cfg.num_experts;
        ei.top_k = W_.cfg.top_k;
        ei.max_ctx = max_ctx_;
        ei.eos_token_id = W_.cfg.eos_token_id;
        ei.im_end_token_id = W_.cfg.im_end_token_id;
        ei.core_weight_bytes = W_.core_weight_bytes;
        ei.residency_bytes = residency_.resident_bytes();
        ei.residency_active = residency_.active();
        ei.supports_vision = W_.cfg.has_vision;
        return ei;
    }

    const QwenTokenizer& tokenizer() const override { return tok_; }
    int current_pos() const override { return cur_pos_; }
    uint64_t aux_hits() const override { return 0; }
    uint64_t aux_misses() const override { return 0; }

    void save_checkpoint(int slot, const std::vector<int32_t>& tokens) {
        auto& ck = ckpts_[slot];
        if ((int)ck.conv_states.size() != n_lin_) {
            ck.conv_states.resize(n_lin_);
            ck.rec_states.resize(n_lin_);
            for (int i = 0; i < n_lin_; ++i) {
                ck.conv_states[i] = [dev_ newBufferWithLength:conv_states_[i].length options:MTLResourceStorageModePrivate];
                ck.rec_states[i]  = [dev_ newBufferWithLength:rec_states_[i].length options:MTLResourceStorageModePrivate];
            }
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < n_lin_; ++i) {
                [blit copyFromBuffer:conv_states_[i] sourceOffset:0 toBuffer:ck.conv_states[i] destinationOffset:0 size:conv_states_[i].length];
                [blit copyFromBuffer:rec_states_[i] sourceOffset:0 toBuffer:ck.rec_states[i] destinationOffset:0 size:rec_states_[i].length];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        ck.tokens = tokens;
        ck.pos = cur_pos_;
    }

    void restore_checkpoint(int slot) {
        const auto& ck = ckpts_[slot];
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < n_lin_; ++i) {
                [blit copyFromBuffer:ck.conv_states[i] sourceOffset:0 toBuffer:conv_states_[i] destinationOffset:0 size:conv_states_[i].length];
                [blit copyFromBuffer:ck.rec_states[i] sourceOffset:0 toBuffer:rec_states_[i] destinationOffset:0 size:rec_states_[i].length];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        cur_pos_ = ck.pos;
    }

    // Encode a single M=1 decode step (all 40 layers + final norm + LM head + argmax)
    int32_t step_m1(int32_t tok_id, const SamplingParams& sampling) {
        residency_.use();
        const uint32_t D = W_.cfg.hidden_size;
        const uint32_t V = W_.cfg.vocab_size;
        const uint32_t n_blks = (V + 7) / 8;
        const uint32_t u_tok = (uint32_t)tok_id;
        const uint32_t pos = (uint32_t)cur_pos_;
        const uint32_t seq_len = pos + 1;
        const uint32_t max_seq = (uint32_t)max_ctx_;
        const float eps = W_.cfg.rms_norm_eps;
        const float norm_off = W_.cfg.norm_offset;
        const float theta = W_.cfg.rope_theta;
        const uint32_t save_logits = (sampling.temperature > 0.0f) ? 1u : 0u;
        const uint32_t x_is_h = 1u;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Embedding
            [enc setComputePipelineState:pso_embed_m1_];
            [enc setBuffer:W_.embed_tokens.w_buf offset:W_.embed_tokens.w_off atIndex:0];
            [enc setBuffer:W_.embed_tokens.s_buf offset:W_.embed_tokens.s_off atIndex:1];
            [enc setBuffer:W_.embed_tokens.b_buf offset:W_.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_x_ offset:0 atIndex:3];
            [enc setBytes:&u_tok length:sizeof(u_tok) atIndex:4];
            [enc setBytes:&D length:sizeof(D) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. 40 Transformer Layers
            for (int l = 0; l < W_.cfg.num_layers; ++l) {
                const auto& ly = W_.layers[l];

                // Input RMSNorm -> buf_norm_ & buf_norm_h_
                [enc setComputePipelineState:pso_rmsnorm_m1_];
                [enc setBuffer:buf_x_ offset:0 atIndex:0];
                [enc setBuffer:ly.input_layernorm.buf offset:ly.input_layernorm.off atIndex:1];
                [enc setBuffer:buf_norm_ offset:0 atIndex:2];
                [enc setBuffer:buf_norm_h_ offset:0 atIndex:3];
                [enc setBytes:&D length:sizeof(D) atIndex:4];
                [enc setBytes:&eps length:sizeof(eps) atIndex:5];
                [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.is_linear) {
                    const auto& la = ly.linear_attn;
                    int li = lin_idx_[l];
                    Multi4Params mp{8192, 4096, 32, 32, 4096, 4096 + 2048, 4096 + 2048 + 16,
                                    la.A_log.is_f32 ? 1u : 0u};
                    uint32_t total_tgs = mp.tg3 + 16;

                    [enc setComputePipelineState:pso_multi4_lin_];
                    [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                    [enc setBuffer:la.in_proj_qkv.w_buf offset:la.in_proj_qkv.w_off atIndex:1];
                    [enc setBuffer:la.in_proj_qkv.s_buf offset:la.in_proj_qkv.s_off atIndex:2];
                    [enc setBuffer:la.in_proj_qkv.b_buf offset:la.in_proj_qkv.b_off atIndex:3];
                    [enc setBuffer:buf_qkv_ offset:0 atIndex:4];
                    [enc setBuffer:la.in_proj_z.w_buf offset:la.in_proj_z.w_off atIndex:5];
                    [enc setBuffer:la.in_proj_z.s_buf offset:la.in_proj_z.s_off atIndex:6];
                    [enc setBuffer:la.in_proj_z.b_buf offset:la.in_proj_z.b_off atIndex:7];
                    [enc setBuffer:buf_z_ offset:0 atIndex:8];
                    [enc setBuffer:la.in_proj_a.w_buf offset:la.in_proj_a.w_off atIndex:9];
                    [enc setBuffer:la.in_proj_a.s_buf offset:la.in_proj_a.s_off atIndex:10];
                    [enc setBuffer:la.in_proj_a.b_buf offset:la.in_proj_a.b_off atIndex:11];
                    [enc setBuffer:buf_decay_ offset:0 atIndex:12];
                    [enc setBuffer:la.in_proj_b.w_buf offset:la.in_proj_b.w_off atIndex:13];
                    [enc setBuffer:la.in_proj_b.s_buf offset:la.in_proj_b.s_off atIndex:14];
                    [enc setBuffer:la.in_proj_b.b_buf offset:la.in_proj_b.b_off atIndex:15];
                    [enc setBuffer:buf_beta_ offset:0 atIndex:16];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:17];
                    [enc setBuffer:conv_states_[li] offset:0 atIndex:18];
                    [enc setBuffer:la.conv1d_weight.buf offset:la.conv1d_weight.off atIndex:19];
                    [enc setBuffer:la.A_log.buf offset:la.A_log.off atIndex:20];
                    [enc setBuffer:la.dt_bias.buf offset:la.dt_bias.off atIndex:21];
                    [enc dispatchThreadgroups:MTLSizeMake(total_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_dn_state_];
                    [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                    [enc setBuffer:buf_decay_ offset:0 atIndex:1];
                    [enc setBuffer:buf_beta_ offset:0 atIndex:2];
                    [enc setBuffer:rec_states_[li] offset:0 atIndex:3];
                    [enc setBuffer:buf_y_raw_ offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_norm_];
                    [enc setBuffer:buf_y_raw_ offset:0 atIndex:0];
                    [enc setBuffer:buf_z_ offset:0 atIndex:1];
                    [enc setBuffer:la.norm_weight.buf offset:la.norm_weight.off atIndex:2];
                    [enc setBuffer:buf_attn_out_h_ offset:0 atIndex:3];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    uint32_t oN = 2048, oK = 4096, oMode = 1;
                    [enc setComputePipelineState:pso_qgemv_];
                    [enc setBuffer:buf_attn_out_h_ offset:0 atIndex:0];
                    [enc setBuffer:la.out_proj.w_buf offset:la.out_proj.w_off atIndex:1];
                    [enc setBuffer:la.out_proj.s_buf offset:la.out_proj.s_off atIndex:2];
                    [enc setBuffer:la.out_proj.b_buf offset:la.out_proj.b_off atIndex:3];
                    [enc setBuffer:buf_x_ offset:0 atIndex:4];
                    [enc setBytes:&oN length:sizeof(oN) atIndex:5];
                    [enc setBytes:&oK length:sizeof(oK) atIndex:6];
                    [enc setBytes:&oMode length:sizeof(oMode) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    const auto& sa = ly.self_attn;
                    int fi = full_idx_[l];
                    Multi3Params mp{8192, 512, 512, 4096, 4096 + 256};
                    uint32_t total_tgs = mp.tg2 + 256;

                    [enc setComputePipelineState:pso_multi3_];
                    [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                    [enc setBuffer:sa.q_proj.w_buf offset:sa.q_proj.w_off atIndex:1];
                    [enc setBuffer:sa.q_proj.s_buf offset:sa.q_proj.s_off atIndex:2];
                    [enc setBuffer:sa.q_proj.b_buf offset:sa.q_proj.b_off atIndex:3];
                    [enc setBuffer:buf_qkv_ offset:0 atIndex:4];
                    [enc setBuffer:sa.k_proj.w_buf offset:sa.k_proj.w_off atIndex:5];
                    [enc setBuffer:sa.k_proj.s_buf offset:sa.k_proj.s_off atIndex:6];
                    [enc setBuffer:sa.k_proj.b_buf offset:sa.k_proj.b_off atIndex:7];
                    [enc setBuffer:buf_k_raw_ offset:0 atIndex:8];
                    [enc setBuffer:sa.v_proj.w_buf offset:sa.v_proj.w_off atIndex:9];
                    [enc setBuffer:sa.v_proj.s_buf offset:sa.v_proj.s_off atIndex:10];
                    [enc setBuffer:sa.v_proj.b_buf offset:sa.v_proj.b_off atIndex:11];
                    [enc setBuffer:buf_v_raw_ offset:0 atIndex:12];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(total_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_attn_prep_m1_];
                    [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                    [enc setBuffer:buf_k_raw_ offset:0 atIndex:1];
                    [enc setBuffer:buf_v_raw_ offset:0 atIndex:2];
                    [enc setBuffer:sa.q_norm.buf offset:sa.q_norm.off atIndex:3];
                    [enc setBuffer:sa.k_norm.buf offset:sa.k_norm.off atIndex:4];
                    [enc setBuffer:buf_q_out_ offset:0 atIndex:5];
                    [enc setBuffer:buf_gate_out_ offset:0 atIndex:6];
                    [enc setBuffer:k_caches_[fi] offset:0 atIndex:7];
                    [enc setBuffer:v_caches_[fi] offset:0 atIndex:8];
                    [enc setBytes:&pos length:sizeof(pos) atIndex:9];
                    [enc setBytes:&max_seq length:sizeof(max_seq) atIndex:10];
                    [enc setBytes:&theta length:sizeof(theta) atIndex:11];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:12];
                    [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_attn_sdpa_m1_];
                    [enc setBuffer:buf_q_out_ offset:0 atIndex:0];
                    [enc setBuffer:buf_gate_out_ offset:0 atIndex:1];
                    [enc setBuffer:k_caches_[fi] offset:0 atIndex:2];
                    [enc setBuffer:v_caches_[fi] offset:0 atIndex:3];
                    [enc setBuffer:buf_attn_out_h_ offset:0 atIndex:4];
                    [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:5];
                    [enc setBytes:&max_seq length:sizeof(max_seq) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t oN = 2048, oK = 4096, oMode = 1;
                    [enc setComputePipelineState:pso_qgemv_];
                    [enc setBuffer:buf_attn_out_h_ offset:0 atIndex:0];
                    [enc setBuffer:sa.o_proj.w_buf offset:sa.o_proj.w_off atIndex:1];
                    [enc setBuffer:sa.o_proj.s_buf offset:sa.o_proj.s_off atIndex:2];
                    [enc setBuffer:sa.o_proj.b_buf offset:sa.o_proj.b_off atIndex:3];
                    [enc setBuffer:buf_x_ offset:0 atIndex:4];
                    [enc setBytes:&oN length:sizeof(oN) atIndex:5];
                    [enc setBytes:&oK length:sizeof(oK) atIndex:6];
                    [enc setBytes:&oMode length:sizeof(oMode) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }

                // Post-attention RMSNorm
                [enc setComputePipelineState:pso_rmsnorm_m1_];
                [enc setBuffer:buf_x_ offset:0 atIndex:0];
                [enc setBuffer:ly.post_attention_layernorm.buf offset:ly.post_attention_layernorm.off atIndex:1];
                [enc setBuffer:buf_norm_ offset:0 atIndex:2];
                [enc setBuffer:buf_norm_h_ offset:0 atIndex:3];
                [enc setBytes:&D length:sizeof(D) atIndex:4];
                [enc setBytes:&eps length:sizeof(eps) atIndex:5];
                [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const auto& moe = ly.mlp;
                if (moe.gate_q8.valid()) {
                    [enc setComputePipelineState:pso_moe_router_q8_];
                    [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                    [enc setBuffer:moe.gate_q8.w_buf offset:moe.gate_q8.w_off atIndex:1];
                    [enc setBuffer:moe.gate_q8.s_buf offset:moe.gate_q8.s_off atIndex:2];
                    [enc setBuffer:moe.gate_q8.b_buf offset:moe.gate_q8.b_off atIndex:3];
                    [enc setBuffer:moe.shared_expert_gate.w_buf offset:moe.shared_expert_gate.w_off atIndex:4];
                    [enc setBuffer:moe.shared_expert_gate.s_buf offset:moe.shared_expert_gate.s_off atIndex:5];
                    [enc setBuffer:moe.shared_expert_gate.b_buf offset:moe.shared_expert_gate.b_off atIndex:6];
                    [enc setBuffer:buf_router_ offset:0 atIndex:7];
                    [enc setBuffer:buf_sh_w_ offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_router_bf16_];
                    [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                    [enc setBuffer:moe.gate_bf16.buf offset:moe.gate_bf16.off atIndex:1];
                    [enc setBuffer:moe.shared_expert_gate.w_buf offset:moe.shared_expert_gate.w_off atIndex:2];
                    [enc setBuffer:moe.shared_expert_gate.s_buf offset:moe.shared_expert_gate.s_off atIndex:3];
                    [enc setBuffer:moe.shared_expert_gate.b_buf offset:moe.shared_expert_gate.b_off atIndex:4];
                    [enc setBuffer:buf_router_ offset:0 atIndex:5];
                    [enc setBuffer:buf_sh_w_ offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc setComputePipelineState:pso_moe_topk8_];
                [enc setBuffer:buf_router_ offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:buf_top_w_ offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_moe_gate_up_];
                [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:moe.switch_gate.w_buf offset:moe.switch_gate.w_off atIndex:2];
                [enc setBuffer:moe.switch_gate.s_buf offset:moe.switch_gate.s_off atIndex:3];
                [enc setBuffer:moe.switch_gate.b_buf offset:moe.switch_gate.b_off atIndex:4];
                [enc setBuffer:moe.switch_up.w_buf offset:moe.switch_up.w_off atIndex:5];
                [enc setBuffer:moe.switch_up.s_buf offset:moe.switch_up.s_off atIndex:6];
                [enc setBuffer:moe.switch_up.b_buf offset:moe.switch_up.b_off atIndex:7];
                [enc setBuffer:moe.shared_gate.w_buf offset:moe.shared_gate.w_off atIndex:8];
                [enc setBuffer:moe.shared_gate.s_buf offset:moe.shared_gate.s_off atIndex:9];
                [enc setBuffer:moe.shared_gate.b_buf offset:moe.shared_gate.b_off atIndex:10];
                [enc setBuffer:moe.shared_up.w_buf offset:moe.shared_up.w_off atIndex:11];
                [enc setBuffer:moe.shared_up.s_buf offset:moe.shared_up.s_off atIndex:12];
                [enc setBuffer:moe.shared_up.b_buf offset:moe.shared_up.b_off atIndex:13];
                [enc setBuffer:buf_moe_act_ offset:0 atIndex:14];
                [enc setBytes:&x_is_h length:sizeof(x_is_h) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(512, 9, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_moe_down_res_];
                [enc setBuffer:buf_moe_act_ offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:buf_top_w_ offset:0 atIndex:2];
                [enc setBuffer:buf_sh_w_ offset:0 atIndex:3];
                [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:4];
                [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:5];
                [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:6];
                [enc setBuffer:moe.shared_down.w_buf offset:moe.shared_down.w_off atIndex:7];
                [enc setBuffer:moe.shared_down.s_buf offset:moe.shared_down.s_off atIndex:8];
                [enc setBuffer:moe.shared_down.b_buf offset:moe.shared_down.b_off atIndex:9];
                [enc setBuffer:buf_x_ offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 3. Final Norm -> LM Head + Argmax
            [enc setComputePipelineState:pso_rmsnorm_m1_];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:W_.final_norm.buf offset:W_.final_norm.off atIndex:1];
            [enc setBuffer:buf_norm_ offset:0 atIndex:2];
            [enc setBuffer:buf_norm_h_ offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc setBytes:&eps length:sizeof(eps) atIndex:5];
            [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_lm_stage1_];
            [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
            [enc setBuffer:W_.lm_head.w_buf offset:W_.lm_head.w_off atIndex:1];
            [enc setBuffer:W_.lm_head.s_buf offset:W_.lm_head.s_off atIndex:2];
            [enc setBuffer:W_.lm_head.b_buf offset:W_.lm_head.b_off atIndex:3];
            [enc setBuffer:buf_logits_ offset:0 atIndex:4];
            [enc setBuffer:buf_blk_v_ offset:0 atIndex:5];
            [enc setBuffer:buf_blk_i_ offset:0 atIndex:6];
            [enc setBytes:&V length:sizeof(V) atIndex:7];
            [enc setBytes:&save_logits length:sizeof(save_logits) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_lm_stage2_];
            [enc setBuffer:buf_blk_v_ offset:0 atIndex:0];
            [enc setBuffer:buf_blk_i_ offset:0 atIndex:1];
            [enc setBuffer:buf_out_tok_ offset:0 atIndex:2];
            [enc setBuffer:buf_out_val_ offset:0 atIndex:3];
            [enc setBytes:&n_blks length:sizeof(n_blks) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        cur_pos_++;
        if (sampling.temperature <= 0.0f) {
            return (int32_t)(*(const uint32_t*)buf_out_tok_.contents);
        }
        return sample_logits_cpu((const float*)buf_logits_.contents, W_.cfg.vocab_size, sampling, rng_);
    }

    // Batched prefill for a chunk of M tokens (with optional multimodal embeddings)
    int32_t prefill_chunk_impl(const int32_t* tok_ids, const int32_t* mm_idx, int M,
                               id<MTLBuffer> mm_emb_buf, bool compute_logits,
                               const SamplingParams& sampling) {
        if (M == 1 && (!mm_idx || mm_idx[0] < 0) && compute_logits) {
            return step_m1(tok_ids[0], sampling);
        }
        residency_.use();
        const uint32_t D = W_.cfg.hidden_size;
        const uint32_t V = W_.cfg.vocab_size;
        const uint32_t uM = (uint32_t)M;
        const uint32_t start_pos = (uint32_t)cur_pos_;
        const uint32_t max_seq = (uint32_t)max_ctx_;
        const float eps = W_.cfg.rms_norm_eps;
        const float norm_off = W_.cfg.norm_offset;
        const float theta = W_.cfg.rope_theta;
        const uint32_t x_is_h = 0u;

        uint32_t* tp = (uint32_t*)b_tok_ids_.contents;
        int32_t* mp = (int32_t*)b_mm_idx_.contents;
        for (int i = 0; i < M; ++i) {
            tp[i] = (uint32_t)tok_ids[i];
            mp[i] = mm_idx ? mm_idx[i] : -1;
        }

        auto qgemm = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const QTensor& qt,
                         id<MTLBuffer> out, uint32_t N, uint32_t K, uint32_t op_mode) {
            [enc setComputePipelineState:pso_qgemm_prefill_];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&N length:sizeof(N) atIndex:5];
            [enc setBytes:&K length:sizeof(K) atIndex:6];
            [enc setBytes:&uM length:sizeof(uM) atIndex:7];
            [enc setBytes:&op_mode length:sizeof(op_mode) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (uM + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_embed_batch_mm_];
            [enc setBuffer:W_.embed_tokens.w_buf offset:W_.embed_tokens.w_off atIndex:0];
            [enc setBuffer:W_.embed_tokens.s_buf offset:W_.embed_tokens.s_off atIndex:1];
            [enc setBuffer:W_.embed_tokens.b_buf offset:W_.embed_tokens.b_off atIndex:2];
            [enc setBuffer:b_tok_ids_ offset:0 atIndex:3];
            [enc setBuffer:b_x_ offset:0 atIndex:4];
            [enc setBuffer:(mm_emb_buf ? mm_emb_buf : buf_x_) offset:0 atIndex:5];
            [enc setBuffer:b_mm_idx_ offset:0 atIndex:6];
            [enc setBytes:&D length:sizeof(D) atIndex:7];
            [enc setBytes:&uM length:sizeof(uM) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(D, uM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int l = 0; l < W_.cfg.num_layers; ++l) {
                const auto& ly = W_.layers[l];

                [enc setComputePipelineState:pso_rmsnorm_batch_];
                [enc setBuffer:b_x_ offset:0 atIndex:0];
                [enc setBuffer:ly.input_layernorm.buf offset:ly.input_layernorm.off atIndex:1];
                [enc setBuffer:b_norm_ offset:0 atIndex:2];
                [enc setBytes:&D length:sizeof(D) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(uM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.is_linear) {
                    const auto& la = ly.linear_attn;
                    int li = lin_idx_[l];
                    qgemm(enc, b_norm_, la.in_proj_qkv, b_qkv_, 8192, 2048, 0);
                    qgemm(enc, b_norm_, la.in_proj_z,   b_z_,   4096, 2048, 0);
                    qgemm(enc, b_norm_, la.in_proj_a,   b_a_,   32,   2048, 0);
                    qgemm(enc, b_norm_, la.in_proj_b,   b_b_,   32,   2048, 0);

                    [enc setComputePipelineState:pso_dn_conv_batch_];
                    [enc setBuffer:b_qkv_ offset:0 atIndex:0];
                    [enc setBuffer:conv_states_[li] offset:0 atIndex:1];
                    [enc setBuffer:la.conv1d_weight.buf offset:la.conv1d_weight.off atIndex:2];
                    [enc setBuffer:b_conv_ offset:0 atIndex:3];
                    [enc setBytes:&uM length:sizeof(uM) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t a_f32 = la.A_log.is_f32 ? 1u : 0u;
                    [enc setComputePipelineState:pso_dn_scan_batch_];
                    [enc setBuffer:b_conv_ offset:0 atIndex:0];
                    [enc setBuffer:b_z_ offset:0 atIndex:1];
                    [enc setBuffer:b_a_ offset:0 atIndex:2];
                    [enc setBuffer:b_b_ offset:0 atIndex:3];
                    [enc setBuffer:la.A_log.buf offset:la.A_log.off atIndex:4];
                    [enc setBuffer:la.dt_bias.buf offset:la.dt_bias.off atIndex:5];
                    [enc setBuffer:la.norm_weight.buf offset:la.norm_weight.off atIndex:6];
                    [enc setBuffer:rec_states_[li] offset:0 atIndex:7];
                    [enc setBuffer:b_y_ offset:0 atIndex:8];
                    [enc setBytes:&uM length:sizeof(uM) atIndex:9];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:10];
                    [enc setBytes:&a_f32 length:sizeof(a_f32) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    qgemm(enc, b_y_, la.out_proj, b_x_, 2048, 4096, 1);
                } else {
                    const auto& sa = ly.self_attn;
                    int fi = full_idx_[l];
                    qgemm(enc, b_norm_, sa.q_proj, b_qkv_,   8192, 2048, 0);
                    qgemm(enc, b_norm_, sa.k_proj, b_k_raw_, 512,  2048, 0);
                    qgemm(enc, b_norm_, sa.v_proj, b_v_raw_, 512,  2048, 0);

                    [enc setComputePipelineState:pso_attn_prep_batch_];
                    [enc setBuffer:b_qkv_ offset:0 atIndex:0];
                    [enc setBuffer:b_k_raw_ offset:0 atIndex:1];
                    [enc setBuffer:b_v_raw_ offset:0 atIndex:2];
                    [enc setBuffer:sa.q_norm.buf offset:sa.q_norm.off atIndex:3];
                    [enc setBuffer:sa.k_norm.buf offset:sa.k_norm.off atIndex:4];
                    [enc setBuffer:b_q_out_ offset:0 atIndex:5];
                    [enc setBuffer:b_gate_out_ offset:0 atIndex:6];
                    [enc setBuffer:k_caches_[fi] offset:0 atIndex:7];
                    [enc setBuffer:v_caches_[fi] offset:0 atIndex:8];
                    [enc setBytes:&start_pos length:sizeof(start_pos) atIndex:9];
                    [enc setBytes:&max_seq length:sizeof(max_seq) atIndex:10];
                    [enc setBytes:&theta length:sizeof(theta) atIndex:11];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:12];
                    [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(18, uM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_attn_sdpa_batch_];
                    [enc setBuffer:b_q_out_ offset:0 atIndex:0];
                    [enc setBuffer:b_gate_out_ offset:0 atIndex:1];
                    [enc setBuffer:k_caches_[fi] offset:0 atIndex:2];
                    [enc setBuffer:v_caches_[fi] offset:0 atIndex:3];
                    [enc setBuffer:b_y_ offset:0 atIndex:4];
                    [enc setBytes:&start_pos length:sizeof(start_pos) atIndex:5];
                    [enc setBytes:&max_seq length:sizeof(max_seq) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, uM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    qgemm(enc, b_y_, sa.o_proj, b_x_, 2048, 4096, 1);
                }

                // Post-attention RMSNorm
                [enc setComputePipelineState:pso_rmsnorm_batch_];
                [enc setBuffer:b_x_ offset:0 atIndex:0];
                [enc setBuffer:ly.post_attention_layernorm.buf offset:ly.post_attention_layernorm.off atIndex:1];
                [enc setBuffer:b_norm_ offset:0 atIndex:2];
                [enc setBytes:&D length:sizeof(D) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(uM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Batched MoE Router + Shared Gate
                const auto& moe = ly.mlp;
                [enc setComputePipelineState:pso_moe_router_batch_q8_];
                [enc setBuffer:b_norm_ offset:0 atIndex:0];
                [enc setBuffer:moe.gate_q8.w_buf offset:moe.gate_q8.w_off atIndex:1];
                [enc setBuffer:moe.gate_q8.s_buf offset:moe.gate_q8.s_off atIndex:2];
                [enc setBuffer:moe.gate_q8.b_buf offset:moe.gate_q8.b_off atIndex:3];
                [enc setBuffer:moe.shared_expert_gate.w_buf offset:moe.shared_expert_gate.w_off atIndex:4];
                [enc setBuffer:moe.shared_expert_gate.s_buf offset:moe.shared_expert_gate.s_off atIndex:5];
                [enc setBuffer:moe.shared_expert_gate.b_buf offset:moe.shared_expert_gate.b_off atIndex:6];
                [enc setBuffer:b_router_ offset:0 atIndex:7];
                [enc setBuffer:b_sh_w_ offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(257, uM, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_topk8_];
                [enc setBuffer:b_router_ offset:0 atIndex:0];
                [enc setBuffer:b_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:b_top_w_ offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(uM, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_moe_gate_up_];
                [enc setBuffer:b_norm_ offset:0 atIndex:0];
                [enc setBuffer:b_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:moe.switch_gate.w_buf offset:moe.switch_gate.w_off atIndex:2];
                [enc setBuffer:moe.switch_gate.s_buf offset:moe.switch_gate.s_off atIndex:3];
                [enc setBuffer:moe.switch_gate.b_buf offset:moe.switch_gate.b_off atIndex:4];
                [enc setBuffer:moe.switch_up.w_buf offset:moe.switch_up.w_off atIndex:5];
                [enc setBuffer:moe.switch_up.s_buf offset:moe.switch_up.s_off atIndex:6];
                [enc setBuffer:moe.switch_up.b_buf offset:moe.switch_up.b_off atIndex:7];
                [enc setBuffer:moe.shared_gate.w_buf offset:moe.shared_gate.w_off atIndex:8];
                [enc setBuffer:moe.shared_gate.s_buf offset:moe.shared_gate.s_off atIndex:9];
                [enc setBuffer:moe.shared_gate.b_buf offset:moe.shared_gate.b_off atIndex:10];
                [enc setBuffer:moe.shared_up.w_buf offset:moe.shared_up.w_off atIndex:11];
                [enc setBuffer:moe.shared_up.s_buf offset:moe.shared_up.s_off atIndex:12];
                [enc setBuffer:moe.shared_up.b_buf offset:moe.shared_up.b_off atIndex:13];
                [enc setBuffer:b_moe_act_ offset:0 atIndex:14];
                [enc setBytes:&x_is_h length:sizeof(x_is_h) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(512, 9, uM) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_moe_down_res_];
                [enc setBuffer:b_moe_act_ offset:0 atIndex:0];
                [enc setBuffer:b_top_idx_ offset:0 atIndex:1];
                [enc setBuffer:b_top_w_ offset:0 atIndex:2];
                [enc setBuffer:b_sh_w_ offset:0 atIndex:3];
                [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:4];
                [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:5];
                [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:6];
                [enc setBuffer:moe.shared_down.w_buf offset:moe.shared_down.w_off atIndex:7];
                [enc setBuffer:moe.shared_down.s_buf offset:moe.shared_down.s_off atIndex:8];
                [enc setBuffer:moe.shared_down.b_buf offset:moe.shared_down.b_off atIndex:9];
                [enc setBuffer:b_x_ offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1024, uM, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            if (compute_logits) {
                uint32_t n_blks = (V + 7) / 8;
                uint32_t save_logits = (sampling.temperature > 0.0f) ? 1u : 0u;
                uint64_t last_off = (uint64_t)(M - 1) * D * sizeof(float);

                [enc setComputePipelineState:pso_rmsnorm_m1_];
                [enc setBuffer:b_x_ offset:last_off atIndex:0];
                [enc setBuffer:W_.final_norm.buf offset:W_.final_norm.off atIndex:1];
                [enc setBuffer:buf_norm_ offset:0 atIndex:2];
                [enc setBuffer:buf_norm_h_ offset:0 atIndex:3];
                [enc setBytes:&D length:sizeof(D) atIndex:4];
                [enc setBytes:&eps length:sizeof(eps) atIndex:5];
                [enc setBytes:&norm_off length:sizeof(norm_off) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_lm_stage1_];
                [enc setBuffer:buf_norm_h_ offset:0 atIndex:0];
                [enc setBuffer:W_.lm_head.w_buf offset:W_.lm_head.w_off atIndex:1];
                [enc setBuffer:W_.lm_head.s_buf offset:W_.lm_head.s_off atIndex:2];
                [enc setBuffer:W_.lm_head.b_buf offset:W_.lm_head.b_off atIndex:3];
                [enc setBuffer:buf_logits_ offset:0 atIndex:4];
                [enc setBuffer:buf_blk_v_ offset:0 atIndex:5];
                [enc setBuffer:buf_blk_i_ offset:0 atIndex:6];
                [enc setBytes:&V length:sizeof(V) atIndex:7];
                [enc setBytes:&save_logits length:sizeof(save_logits) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_lm_stage2_];
                [enc setBuffer:buf_blk_v_ offset:0 atIndex:0];
                [enc setBuffer:buf_blk_i_ offset:0 atIndex:1];
                [enc setBuffer:buf_out_tok_ offset:0 atIndex:2];
                [enc setBuffer:buf_out_val_ offset:0 atIndex:3];
                [enc setBytes:&n_blks length:sizeof(n_blks) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        cur_pos_ += M;
        if (!compute_logits) return -1;
        if (sampling.temperature <= 0.0f) return (int32_t)(*(const uint32_t*)buf_out_tok_.contents);
        return sample_logits_cpu((const float*)buf_logits_.contents, W_.cfg.vocab_size, sampling, rng_);
    }

    PrefillResult prefill(const std::vector<int32_t>& tokens, const SamplingParams& sampling) override {
        double t0 = now_ms();
        reset();
        PrefillResult r;
        int n = (int)tokens.size();
        if (n == 0) return r;
        for (int off = 0; off < n; off += prefill_chunk_) {
            int m = std::min(prefill_chunk_, n - off);
            bool last = (off + m == n);
            r.first_token = prefill_chunk_impl(tokens.data() + off, nullptr, m, nil, last, sampling);
        }
        r.computed_tokens = n;
        r.expanded_prompt_tokens = n;
        r.prefill_ms = now_ms() - t0;
        return r;
    }

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints,
                                 const SamplingParams& sampling) override {
        double t0 = now_ms();
        PrefillResult r;
        int n = (int)tokens.size();
        if (n == 0) return r;

        // Find longest exact checkpoint match (need at least 1 token left to compute logits)
        int best_slot = -1, best_len = 0;
        for (int s = 0; s < 2; ++s) {
            if (!ckpts_[s].valid()) continue;
            int clen = (int)ckpts_[s].tokens.size();
            if (clen >= n) continue;
            if (std::equal(ckpts_[s].tokens.begin(), ckpts_[s].tokens.end(), tokens.begin())) {
                if (clen > best_len) { best_len = clen; best_slot = s; }
            }
        }

        if (best_slot >= 0) {
            restore_checkpoint(best_slot);
            r.cached_tokens = best_len;
        } else {
            reset();
        }

        int pin_pos = (!checkpoint_hints.empty() && checkpoint_hints[0] > best_len && checkpoint_hints[0] < n)
                          ? checkpoint_hints[0]
                          : -1;

        int pos = best_len;
        while (pos < n) {
            int next_stop = n;
            if (pin_pos > pos && pin_pos < next_stop) next_stop = pin_pos;
            int m = std::min(prefill_chunk_, next_stop - pos);
            bool last = (pos + m == n);
            r.first_token = prefill_chunk_impl(tokens.data() + pos, nullptr, m, nil, last, sampling);
            pos += m;
            if (pos == pin_pos) {
                save_checkpoint(0, std::vector<int32_t>(tokens.begin(), tokens.begin() + pos));
            }
        }
        if (n > 1) {
            // Save rolling turn checkpoint at n-1? Actually save at full prompt n (next turn extends it!)
            save_checkpoint(1, tokens);
        }

        r.computed_tokens = n - best_len;
        r.expanded_prompt_tokens = n;
        r.prefill_ms = now_ms() - t0;
        return r;
    }

    PrefillResult prefill_multimodal(const std::vector<int32_t>& tokens,
                                     const std::vector<ImageData>& images,
                                     const SamplingParams& sampling) override {
        PrefillResult out;
        prefill_omni(tokens, images, {}, sampling, out);
        return out;
    }

    bool prefill_omni(const std::vector<int32_t>& tokens,
                      const std::vector<ImageData>& images,
                      const std::vector<AudioData>& audios,
                      const SamplingParams& sampling,
                      PrefillResult& out) override {
        if (images.empty() && audios.empty()) {
            out = prefill_cached(tokens, {}, sampling);
            return true;
        }
        double t0 = now_ms();
        double mm_ms = 0.0;

        // Encode all images & audios into one contiguous mm_emb vector
        std::vector<float> all_mm_emb;
        std::vector<std::pair<int, int>> img_spans; // (start_row, count)
        std::vector<std::pair<int, int>> aud_spans;
        int total_rows = 0;

        for (const auto& img : images) {
            std::vector<float> emb;
            int n_tok = 0;
            double ms = 0.0;
            if (omni_.encode_image(img.bytes.data(), img.bytes.size(), emb, n_tok, &ms)) {
                img_spans.push_back({total_rows, n_tok});
                all_mm_emb.insert(all_mm_emb.end(), emb.begin(), emb.end());
                total_rows += n_tok;
                mm_ms += ms;
            }
        }
        for (const auto& aud : audios) {
            std::vector<float> emb;
            int n_tok = 0;
            double ms = 0.0;
            if (omni_.encode_audio(aud.bytes.data(), aud.bytes.size(), emb, n_tok, &ms)) {
                aud_spans.push_back({total_rows, n_tok});
                all_mm_emb.insert(all_mm_emb.end(), emb.begin(), emb.end());
                total_rows += n_tok;
                mm_ms += ms;
            }
        }

        // Expand MiniCPM-o placeholders (<image><unk></image> or <|image_pad|> and <|audio|>)
        int32_t img_start_id = tok_.token_to_id("<image>");
        int32_t img_pad_id = tok_.token_to_id("<|image_pad|>");
        int32_t unk_id = tok_.token_to_id("<unk>");
        int32_t aud_pad_id = tok_.token_to_id("<|audio|>");
        if (aud_pad_id < 0) aud_pad_id = tok_.token_to_id("<|audio_pad|>");

        std::vector<int32_t> exp_toks;
        std::vector<int32_t> exp_mm;
        exp_toks.reserve(tokens.size() + total_rows);
        exp_mm.reserve(tokens.size() + total_rows);

        size_t img_i = 0, aud_i = 0;
        for (size_t idx = 0; idx < tokens.size(); ++idx) {
            int32_t t = tokens[idx];
            bool is_img_slot = (img_pad_id >= 0 && t == img_pad_id) ||
                               (unk_id >= 0 && t == unk_id && idx > 0 && tokens[idx - 1] == img_start_id);
            if (is_img_slot && img_i < img_spans.size()) {
                auto [r0, cnt] = img_spans[img_i++];
                for (int k = 0; k < cnt; ++k) { exp_toks.push_back(unk_id >= 0 ? unk_id : t); exp_mm.push_back(r0 + k); }
            } else if (aud_pad_id >= 0 && t == aud_pad_id && aud_i < aud_spans.size()) {
                auto [r0, cnt] = aud_spans[aud_i++];
                for (int k = 0; k < cnt; ++k) { exp_toks.push_back(t); exp_mm.push_back(r0 + k); }
            } else {
                exp_toks.push_back(t);
                exp_mm.push_back(-1);
            }
        }
        // If placeholders were not present in prompt, prepend remaining embeddings after BOS/im_start
        if (img_i < img_spans.size() || aud_i < aud_spans.size()) {
            std::vector<int32_t> pref_t, pref_m;
            while (img_i < img_spans.size()) {
                auto [r0, cnt] = img_spans[img_i++];
                for (int k = 0; k < cnt; ++k) { pref_t.push_back(0); pref_m.push_back(r0 + k); }
            }
            while (aud_i < aud_spans.size()) {
                auto [r0, cnt] = aud_spans[aud_i++];
                for (int k = 0; k < cnt; ++k) { pref_t.push_back(0); pref_m.push_back(r0 + k); }
            }
            exp_toks.insert(exp_toks.begin(), pref_t.begin(), pref_t.end());
            exp_mm.insert(exp_mm.begin(), pref_m.begin(), pref_m.end());
        }

        id<MTLBuffer> mm_buf = nil;
        if (!all_mm_emb.empty()) {
            mm_buf = [dev_ newBufferWithBytes:all_mm_emb.data()
                                      length:all_mm_emb.size() * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        }

        reset();
        int n = (int)exp_toks.size();
        for (int off = 0; off < n; off += prefill_chunk_) {
            int m = std::min(prefill_chunk_, n - off);
            bool last = (off + m == n);
            out.first_token = prefill_chunk_impl(exp_toks.data() + off, exp_mm.data() + off,
                                                 m, mm_buf, last, sampling);
        }
        out.computed_tokens = n;
        out.expanded_prompt_tokens = n;
        out.vision_ms = mm_ms;
        out.prefill_ms = now_ms() - t0 - mm_ms;
        return true;
    }

    StreamStats generate_stream(int32_t first_token,
                                int max_new_tokens,
                                int32_t eos_id,
                                int32_t im_end_id,
                                const SamplingParams& sampling,
                                const std::function<bool(int32_t)>& on_token,
                                int /*mtp_k_override*/) override {
        StreamStats st;
        if (sampling.seed != 0) rng_.seed(sampling.seed);
        int32_t tok = first_token;
        for (int i = 0; i < max_new_tokens; ++i) {
            if (cur_pos_ >= max_ctx_ - 1) break;
            if (tok == eos_id || tok == im_end_id) {
                st.hit_eos = true;
                break;
            }
            tok = step_m1(tok, sampling);
            st.generated_tokens++;
            if (tok == eos_id || tok == im_end_id) {
                st.hit_eos = true;
                break;
            }
            if (!on_token(tok)) break;
        }
        return st;
    }

    bool synthesize_speech(const std::string& text,
                           int max_speech_tokens,
                           float temperature,
                           TTSResult& out) override {
        std::vector<int32_t> toks = tok_.encode(text);
        if (toks.empty()) return false;
        return omni_.synthesize_speech(toks, max_speech_tokens, temperature, out);
    }

    void warm_pipelines() override {
        std::vector<int32_t> dummy = {1, 2, 3, 4};
        prefill(dummy, {});
        step_m1(5, {});
        reset();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        prefill(prompt_ids, {});
        double t0 = now_ms();
        int N = 32;
        int32_t tok = 10;
        for (int i = 0; i < N; ++i) tok = step_m1(tok, {});
        double dt = now_ms() - t0;
        printf("[minicpmo/profile] %d M=1 decode steps in %.1f ms (%.2f ms/tok, %.2f tok/s)\n",
               N, dt, dt / N, N * 1000.0 / dt);
        reset();
    }
};

} // namespace

std::unique_ptr<ModelEngine> create_minicpmo_engine() {
    return std::make_unique<MiniCPMOEngineImpl>();
}

} // namespace baremetal::minicpmo
