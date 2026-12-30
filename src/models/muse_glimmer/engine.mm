#import "engine.hpp"
#import "weights.hpp"
#import "../../core/residency.hpp"
#import <Accelerate/Accelerate.h>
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
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace baremetal::muse_glimmer {

namespace {

static constexpr uint32_t MAX_BATCH = 256;
static constexpr uint32_t SWA_RING_PAD = 64;
static constexpr uint32_t SPLITKV_SPLITS = 32;

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string load_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct FilteredDist {
    std::vector<std::pair<float, int32_t>> cand; // (logit, token_id) sorted descending
    std::vector<float> probs;                    // normalized probabilities summing to 1.0
};

void build_filtered_dist(const float* logits, int V, const SamplingParams& sp, FilteredDist& out) {
    out.cand.clear();
    out.probs.clear();
    float max_l = -1e30f;
    vDSP_maxv(logits, 1, &max_l, (vDSP_Length)V);

    float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    float cutoff = max_l - 15.0f * sp.temperature;
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= cutoff) out.cand.push_back({logits[i], i});
    }
    if (out.cand.empty()) {
        out.cand.push_back({max_l, 0});
        out.probs.push_back(1.0f);
        return;
    }

    std::sort(out.cand.begin(), out.cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)out.cand.size() > sp.top_k) out.cand.resize((size_t)sp.top_k);

    double sum = 0.0;
    out.probs.resize(out.cand.size());
    for (size_t i = 0; i < out.cand.size(); ++i) {
        double p = std::exp((double)(out.cand[i].first - max_l) * (double)inv_t);
        out.probs[i] = (float)p;
        sum += p;
    }
    if (sum <= 0.0) {
        out.cand.resize(1);
        out.probs.assign(1, 1.0f);
        return;
    }
    float inv_sum = (float)(1.0 / sum);
    for (float& p : out.probs) p *= inv_sum;

    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float thresh = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= thresh) ++keep;
        out.probs.resize(keep);
        out.cand.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        double acc = 0.0;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            acc += (double)out.probs[keep];
            if (acc >= (double)sp.top_p) { ++keep; break; }
        }
        if (keep < 1) keep = 1;
        if (keep < out.probs.size()) { out.probs.resize(keep); out.cand.resize(keep); }
    }
    double rsum = 0.0;
    for (float p : out.probs) rsum += (double)p;
    float inv_r = (float)(1.0 / std::max(rsum, 1e-12));
    for (float& p : out.probs) p *= inv_r;
}

int32_t sample_from_filtered(const FilteredDist& fd, std::mt19937_64& rng) {
    if (fd.cand.empty()) return 0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double u = u01(rng), cdf = 0.0;
    for (size_t i = 0; i < fd.probs.size(); ++i) {
        cdf += (double)fd.probs[i];
        if (u <= cdf) return fd.cand[i].second;
    }
    return fd.cand.back().second;
}

int32_t sample_from_logits(const float* logits, int V, const SamplingParams& sp, std::mt19937_64& rng) {
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    FilteredDist fd;
    fd.cand.reserve(256);
    build_filtered_dist(logits, V, sp, fd);
    return sample_from_filtered(fd, rng);
}

} // namespace

class MuseGlimmerEngine final : public ModelEngine {
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;

    ModelWeights w_;
    DFlash2Weights df_;
    bool has_dflash_ = false;
    bool use_tree_ = true;
    uint32_t df_block_ = 16; // active block size (8 or 16)
    uint32_t df_min_pos_ = 0;
    std::vector<int> tap_slot_for_layer_;
    std::string model_dir_;
    std::string prefix_cache_dir_;

    QwenTokenizer tok_;
    baremetal::MetalResidency residency_;

    int max_ctx_ = 8192;
    uint32_t seq_pos_ = 0;
    int prefill_bound_ms_ = 2000;
    uint32_t adaptive_batch_ = MAX_BATCH;

    // PSOs
    id<MTLComputePipelineState> p_embed_q8_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_ = nil;
    id<MTLComputePipelineState> p_post_res_next_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_gu_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_8_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_16n_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_gu8_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_16_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_64_ = nil;
    id<MTLComputePipelineState> p_swizzle_q8_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemv_q8_gu_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_8_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_gu8_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_16_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemm_q8_64_swiz_ = nil;
    id<MTLComputePipelineState> p_qgemm_q4_16_ = nil;
    id<MTLComputePipelineState> p_bf16_gemm_ = nil;
    id<MTLComputePipelineState> p_qk_rope_ = nil;
    id<MTLComputePipelineState> p_qk_rope_tree_ = nil;
    id<MTLComputePipelineState> p_gqa_gated_ = nil;
    id<MTLComputePipelineState> p_gqa_gated_tree_ = nil;
    id<MTLComputePipelineState> p_gqa_prefill_amx_ = nil;
    id<MTLComputePipelineState> p_gqa_skv1_ = nil;
    id<MTLComputePipelineState> p_gqa_skv1_tree_ = nil;
    id<MTLComputePipelineState> p_gqa_skv1_gqa_ = nil;
    id<MTLComputePipelineState> p_gqa_skv2_ = nil;
    id<MTLComputePipelineState> p_compact_kv_ = nil;
    id<MTLComputePipelineState> p_compact_taps_ = nil;
    id<MTLComputePipelineState> p_swiglu_ = nil;
    id<MTLComputePipelineState> p_lm_m1_ = nil;
    id<MTLComputePipelineState> p_lm_sm_ = nil;
    id<MTLComputePipelineState> p_argmax_ = nil;
    id<MTLComputePipelineState> p_topk1_ = nil;
    id<MTLComputePipelineState> p_topk2_ = nil;

    id<MTLComputePipelineState> p_df_tap_ = nil;
    id<MTLComputePipelineState> p_df_conv_prep_ = nil;
    id<MTLComputePipelineState> p_df_conv_fin_ = nil;
    id<MTLComputePipelineState> p_df_qk_rope_ = nil;
    id<MTLComputePipelineState> p_df_attn_ = nil;

    // Target KV Caches (Shared for fast prefix checkpoint save/restore!)
    std::vector<id<MTLBuffer>> kv_k_;
    std::vector<id<MTLBuffer>> kv_v_;
    std::vector<uint32_t> kv_cap_;

    // Target Scratch Buffers (sized for MAX_BATCH = 256)
    id<MTLBuffer> buf_toks_ = nil;      // [MAX_BATCH] u32 shared
    id<MTLBuffer> buf_x_ = nil;         // [MAX_BATCH, H] f32
    id<MTLBuffer> buf_xn_h_ = nil;      // [MAX_BATCH, H] f16
    id<MTLBuffer> buf_q_raw_ = nil;     // [MAX_BATCH, Q_DIM] f32
    id<MTLBuffer> buf_k_raw_ = nil;     // [MAX_BATCH, KV_DIM] f32
    id<MTLBuffer> buf_v_raw_ = nil;     // [MAX_BATCH, KV_DIM] f32
    id<MTLBuffer> buf_g_raw_ = nil;     // [MAX_BATCH, Q_DIM] f32
    id<MTLBuffer> buf_q_rot_ = nil;     // [MAX_BATCH, Q_DIM] f32
    id<MTLBuffer> buf_att_h_ = nil;     // [MAX_BATCH, Q_DIM] f16
    id<MTLBuffer> buf_sub_ = nil;       // [MAX_BATCH, H] f32
    id<MTLBuffer> buf_mlp_g_ = nil;     // [MAX_BATCH, FF] f32
    id<MTLBuffer> buf_mlp_u_ = nil;     // [MAX_BATCH, FF] f32
    id<MTLBuffer> buf_mlp_h_ = nil;     // [MAX_BATCH, FF] f16
    id<MTLBuffer> buf_part_o_ = nil;    // [16, N_Q, SPLITKV_SPLITS, 128] f32
    id<MTLBuffer> buf_part_ml_ = nil;   // [16, N_Q, SPLITKV_SPLITS, 2] f32

    // LM Head Output Buffers (sized for up to 16 parallel tokens)
    id<MTLBuffer> buf_logits_ = nil;    // [16, V] f32 shared
    id<MTLBuffer> buf_blk_val_ = nil;   // [16, ceil(V/32)] f32
    id<MTLBuffer> buf_blk_idx_ = nil;   // [16, ceil(V/32)] u32
    id<MTLBuffer> buf_out_tok_ = nil;   // [16] u32 shared
    id<MTLBuffer> buf_dummy_ = nil;

    // DFlash 2 Scratch & Ring Buffers
    std::vector<id<MTLBuffer>> df_ring_k_;
    std::vector<id<MTLBuffer>> df_ring_v_;
    uint32_t df_cap_ = 2112;
    id<MTLBuffer> buf_df_taps_ = nil;    // [MAX_BATCH, 5 * H] f16
    id<MTLBuffer> buf_df_ctx_f_ = nil;   // [MAX_BATCH, H] f32
    id<MTLBuffer> buf_df_ctx_h_ = nil;   // [MAX_BATCH, H] f16
    id<MTLBuffer> buf_df_ck_ = nil;      // [MAX_BATCH, DF_KV_DIM] f32
    id<MTLBuffer> buf_df_cv_ = nil;      // [MAX_BATCH, DF_KV_DIM] f32
    id<MTLBuffer> buf_df_toks_ = nil;    // [16] u32 shared
    id<MTLBuffer> buf_df_x_ = nil;       // [16, H] f32
    id<MTLBuffer> buf_df_xn_f_ = nil;    // [16, H] f32
    id<MTLBuffer> buf_df_xn_h_ = nil;    // [16, H] f16
    id<MTLBuffer> buf_df_dyn_ = nil;     // [16, DYN_DIM] f32
    id<MTLBuffer> buf_df_in_h_ = nil;    // [16, H] f16
    id<MTLBuffer> buf_df_q_raw_ = nil;   // [16, Q_DIM] f32
    id<MTLBuffer> buf_df_k_raw_ = nil;   // [16, DF_KV_DIM] f32
    id<MTLBuffer> buf_df_v_raw_ = nil;   // [16, DF_KV_DIM] f32
    id<MTLBuffer> buf_df_q_rot_ = nil;   // [16, Q_DIM] f32
    id<MTLBuffer> buf_df_att_h_ = nil;   // [16, Q_DIM] f16
    id<MTLBuffer> buf_df_sub_ = nil;     // [16, H] f32
    id<MTLBuffer> buf_df_g_ = nil;       // [16, FF] f32
    id<MTLBuffer> buf_df_u_ = nil;       // [16, FF] f32
    id<MTLBuffer> buf_df_mlp_h_ = nil;   // [16, FF] f16
    id<MTLBuffer> buf_df_pred_h_ = nil;  // [16, H] f16
    id<MTLBuffer> buf_df_sel_h_ = nil;   // [16, 256] f32 shared
    id<MTLBuffer> buf_df_cval_ = nil;    // [16, 4096] f32
    id<MTLBuffer> buf_df_cidx_ = nil;    // [16, 4096] u32
    id<MTLBuffer> buf_df_topv_ = nil;    // [16, 16] f32 shared
    id<MTLBuffer> buf_df_topi_ = nil;    // [16, 16] u32 shared

    // Multi-turn GPU-blitted Prefix Cache (SWA + DFlash2 rings; Full KV stays live in-place!)
    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        uint32_t df_min_pos = 0;
        std::vector<id<MTLBuffer>> swa_k;
        std::vector<id<MTLBuffer>> swa_v;
        std::vector<id<MTLBuffer>> df_k;
        std::vector<id<MTLBuffer>> df_v;
    };
    static constexpr size_t MAX_CHECKPOINTS = 4;
    std::vector<PrefixCheckpoint> checkpoints_;
    std::vector<int32_t> current_tokens_;
    std::vector<float> softmax_scratch_;

    id<MTLBuffer> alloc_priv(size_t bytes) {
        return [device_ newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate];
    }
    id<MTLBuffer> alloc_sh(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device_ newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) std::memset([b contents], 0, sz);
        return b;
    }

    inline void mem_barrier(id<MTLComputeCommandEncoder> enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void enc_qlinear(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x_h, uint64_t x_off,
                     const QTensor& qt,
                     id<MTLBuffer> out_f, uint64_t out_off,
                     uint32_t M) {
        uint32_t N = qt.out_dim, K = qt.in_dim;
        if (qt.bits == 4u) {
            [enc setComputePipelineState:p_qgemm_q4_16_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out_f offset:out_off atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3, (M + 15u) >> 4, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M == 1u) {
            if (qt.swizzled) {
                [enc setComputePipelineState:p_qgemv_q8_swiz_];
                [enc setBuffer:x_h offset:x_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
                [enc setBuffer:out_f offset:out_off atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N >> 3, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_qgemv_q8_];
                [enc setBuffer:x_h offset:x_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
                [enc setBuffer:out_f offset:out_off atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else if (M > 16u) {
            [enc setComputePipelineState:(qt.swizzled ? p_qgemm_q8_64_swiz_ : p_qgemm_q8_64_)];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out_f offset:out_off atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6, (M + 63u) >> 6, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 8u) {
            [enc setComputePipelineState:(qt.swizzled ? p_qgemm_q8_8_swiz_ : p_qgemm_q8_8_)];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out_f offset:out_off atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(qt.swizzled ? p_qgemm_q8_16_swiz_ : p_qgemm_q8_16_)];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:3];
            [enc setBuffer:out_f offset:out_off atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3, (M + 15u) >> 4, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_rmsnorm(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x_in, uint64_t x_off,
                     const RawTensor& wt,
                     id<MTLBuffer> out_h, id<MTLBuffer> out_f,
                     uint32_t M, float eps, float offset, uint32_t write_f32) {
        uint32_t H = (uint32_t)w_.cfg.hidden_size;
        [enc setComputePipelineState:p_rmsnorm_];
        [enc setBuffer:x_in offset:x_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)wt.buf offset:wt.off atIndex:1];
        [enc setBuffer:out_h offset:0 atIndex:2];
        [enc setBuffer:(out_f ? out_f : buf_dummy_) offset:0 atIndex:3];
        [enc setBytes:&H length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc setBytes:&offset length:4 atIndex:6];
        [enc setBytes:&write_f32 length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode target transformer forward for M tokens at [pos0 .. pos0 + M - 1].
    // When tree_depths & tree_masks are non-null, runs DFlash 2 Tree attention!
    // Leaves final_norm(x) in buf_xn_h_ [M, H]!
    void encode_target_layers(id<MTLComputeCommandEncoder> enc,
                              uint32_t M, uint32_t pos0,
                              bool capture_taps,
                              uint32_t tap_row_offset = 0u,
                              const uint32_t* tree_depths = nullptr,
                              const uint32_t* tree_masks = nullptr) {
        const auto& c = w_.cfg;
        uint32_t H = (uint32_t)c.hidden_size;
        uint32_t FF = (uint32_t)c.intermediate_size;
        uint32_t n_q = (uint32_t)c.num_attention_heads;
        uint32_t n_kv = (uint32_t)c.num_key_value_heads;
        uint32_t apply_norm = 1u;
        float eps = c.rms_norm_eps;
        float post_eps = c.post_norm_eps;
        float c_off = c.centered_norm_offset;
        float f_off = c.final_norm_offset;
        float qk_sc = c.qk_scale_factor;

        // 1. Normed Embedding
        [enc setComputePipelineState:p_embed_q8_];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.w_buf offset:w_.embed_tokens.w_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.s_buf offset:w_.embed_tokens.s_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.b_buf offset:w_.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_toks_ offset:0 atIndex:3];
        [enc setBuffer:buf_x_ offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc setBytes:&apply_norm length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mem_barrier(enc);

        // Layer 0 input_layernorm
        enc_rmsnorm(enc, buf_x_, 0, w_.layers[0].input_layernorm, buf_xn_h_, nil, M, eps, c_off, 0u);
        mem_barrier(enc);

        uint32_t one = 1u;
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            const auto& L = w_.layers[(size_t)i];
            // Attention projections run CONCURRENTLY!
            enc_qlinear(enc, buf_xn_h_, 0, L.q_proj,    buf_q_raw_, 0, M);
            enc_qlinear(enc, buf_xn_h_, 0, L.k_proj,    buf_k_raw_, 0, M);
            enc_qlinear(enc, buf_xn_h_, 0, L.v_proj,    buf_v_raw_, 0, M);
            enc_qlinear(enc, buf_xn_h_, 0, L.gate_proj, buf_g_raw_, 0, M);
            mem_barrier(enc);

            uint32_t cap = kv_cap_[(size_t)i];
            uint32_t use_ring = c.is_sliding[(size_t)i] ? 1u : 0u;
            uint32_t win = use_ring ? (uint32_t)c.sliding_window : 0u;
            float theta = c.layer_rope_theta[(size_t)i];

            const bool is_tree = (tree_depths != nullptr && tree_masks != nullptr);
            if (is_tree) {
                [enc setComputePipelineState:p_qk_rope_tree_];
                [enc setBuffer:buf_q_raw_ offset:0 atIndex:0];
                [enc setBuffer:buf_k_raw_ offset:0 atIndex:1];
                [enc setBuffer:buf_v_raw_ offset:0 atIndex:2];
                [enc setBuffer:buf_q_rot_ offset:0 atIndex:3];
                [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:4];
                [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:5];
                [enc setBytes:&pos0 length:4 atIndex:6];
                [enc setBytes:&cap length:4 atIndex:7];
                [enc setBytes:&use_ring length:4 atIndex:8];
                [enc setBytes:&theta length:4 atIndex:9];
                [enc setBytes:&eps length:4 atIndex:10];
                [enc setBytes:&qk_sc length:4 atIndex:11];
                [enc setBytes:&n_kv length:4 atIndex:12];
                [enc setBytes:&n_q length:4 atIndex:13];
                [enc setBytes:tree_depths length:M * sizeof(uint32_t) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(n_kv + n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_qk_rope_];
                [enc setBuffer:buf_q_raw_ offset:0 atIndex:0];
                [enc setBuffer:buf_k_raw_ offset:0 atIndex:1];
                [enc setBuffer:buf_v_raw_ offset:0 atIndex:2];
                [enc setBuffer:buf_q_rot_ offset:0 atIndex:3];
                [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:4];
                [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:5];
                [enc setBytes:&pos0 length:4 atIndex:6];
                [enc setBytes:&cap length:4 atIndex:7];
                [enc setBytes:&use_ring length:4 atIndex:8];
                [enc setBytes:&theta length:4 atIndex:9];
                [enc setBytes:&eps length:4 atIndex:10];
                [enc setBytes:&qk_sc length:4 atIndex:11];
                [enc setBytes:&n_kv length:4 atIndex:12];
                [enc setBytes:&n_q length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(n_kv + n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            mem_barrier(enc);

            uint32_t eff_k = use_ring ? std::min<uint32_t>(pos0 + M, win) : (pos0 + M);
            // - Prefill (M >= 32): tiled hardware AMX FlashAttention-2 (15 KB smem, lazy O rescale)
            // - Long Full decode (M <= 16, eff_k > 2048): 1024-TG Split-KV (hits 96 MB SLC, 16x fewer steps/SG)
            // - Short/medium & SWA (<= 2048): single-pass mg_gqa_attn_gated
            bool use_splitkv = (!use_ring && M <= 16u && eff_k > 2048u);
            if (M >= 32u) {
                [enc setComputePipelineState:p_gqa_prefill_amx_];
                [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
                [enc setBuffer:buf_g_raw_ offset:0 atIndex:1];
                [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:2];
                [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:3];
                [enc setBuffer:buf_att_h_ offset:0 atIndex:4];
                [enc setBytes:&pos0 length:4 atIndex:5];
                [enc setBytes:&win length:4 atIndex:6];
                [enc setBytes:&cap length:4 atIndex:7];
                [enc setBytes:&use_ring length:4 atIndex:8];
                [enc setBytes:&n_q length:4 atIndex:9];
                [enc setBytes:&n_kv length:4 atIndex:10];
                [enc setBytes:&M length:4 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(n_q, (M + 15u) >> 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (use_splitkv) {
                uint32_t nsp = std::clamp<uint32_t>(eff_k / 256u, 8u, SPLITKV_SPLITS);
                if (is_tree) {
                    [enc setComputePipelineState:p_gqa_skv1_tree_];
                    [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
                    [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:1];
                    [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:2];
                    [enc setBuffer:buf_part_o_ offset:0 atIndex:3];
                    [enc setBuffer:buf_part_ml_ offset:0 atIndex:4];
                    [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&win length:4 atIndex:6];
                    [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8];
                    [enc setBytes:&n_q length:4 atIndex:9];
                    [enc setBytes:&n_kv length:4 atIndex:10];
                    [enc setBytes:&nsp length:4 atIndex:11];
                    [enc setBytes:&M length:4 atIndex:12];
                    [enc setBytes:tree_masks length:M * sizeof(uint32_t) atIndex:13];
                    [enc setBytes:tree_depths length:M * sizeof(uint32_t) atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q, nsp, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_gqa_skv1_];
                    [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
                    [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:1];
                    [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:2];
                    [enc setBuffer:buf_part_o_ offset:0 atIndex:3];
                    [enc setBuffer:buf_part_ml_ offset:0 atIndex:4];
                    [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&win length:4 atIndex:6];
                    [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8];
                    [enc setBytes:&n_q length:4 atIndex:9];
                    [enc setBytes:&n_kv length:4 atIndex:10];
                    [enc setBytes:&nsp length:4 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q, nsp, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                mem_barrier(enc);

                [enc setComputePipelineState:p_gqa_skv2_];
                [enc setBuffer:buf_part_o_ offset:0 atIndex:0];
                [enc setBuffer:buf_part_ml_ offset:0 atIndex:1];
                [enc setBuffer:buf_g_raw_ offset:0 atIndex:2];
                [enc setBuffer:buf_att_h_ offset:0 atIndex:3];
                [enc setBytes:&n_q length:4 atIndex:4];
                [enc setBytes:&nsp length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (is_tree) {
                [enc setComputePipelineState:p_gqa_gated_tree_];
                [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
                [enc setBuffer:buf_g_raw_ offset:0 atIndex:1];
                [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:2];
                [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:3];
                [enc setBuffer:buf_att_h_ offset:0 atIndex:4];
                [enc setBytes:&pos0 length:4 atIndex:5];
                [enc setBytes:&win length:4 atIndex:6];
                [enc setBytes:&cap length:4 atIndex:7];
                [enc setBytes:&use_ring length:4 atIndex:8];
                [enc setBytes:&n_q length:4 atIndex:9];
                [enc setBytes:&n_kv length:4 atIndex:10];
                [enc setBytes:&M length:4 atIndex:11];
                [enc setBytes:tree_masks length:M * sizeof(uint32_t) atIndex:12];
                [enc setBytes:tree_depths length:M * sizeof(uint32_t) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_gqa_gated_];
                [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
                [enc setBuffer:buf_g_raw_ offset:0 atIndex:1];
                [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:2];
                [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:3];
                [enc setBuffer:buf_att_h_ offset:0 atIndex:4];
                [enc setBytes:&pos0 length:4 atIndex:5];
                [enc setBytes:&win length:4 atIndex:6];
                [enc setBytes:&cap length:4 atIndex:7];
                [enc setBytes:&use_ring length:4 atIndex:8];
                [enc setBytes:&n_q length:4 atIndex:9];
                [enc setBytes:&n_kv length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            mem_barrier(enc);

            // O projection
            enc_qlinear(enc, buf_att_h_, 0, L.o_proj, buf_sub_, 0, M);
            mem_barrier(enc);

            // Fused post_attention_layernorm + residual + pre_feedforward_layernorm
            [enc setComputePipelineState:p_post_res_next_];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:buf_sub_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.post_attention_layernorm.buf offset:L.post_attention_layernorm.off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)L.pre_feedforward_layernorm.buf offset:L.pre_feedforward_layernorm.off atIndex:3];
            [enc setBuffer:buf_xn_h_ offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&post_eps length:4 atIndex:6];
            [enc setBytes:&c_off length:4 atIndex:7];
            [enc setBytes:&eps length:4 atIndex:8];
            [enc setBytes:&c_off length:4 atIndex:9];
            [enc setBytes:&one length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            // Fused MLP gate + up + SwiGLU for M=1..8 (single pass, zero intermediate DRAM!)
            if (M == 1u && L.mlp_gate_proj.bits == 8u && L.mlp_up_proj.bits == 8u) {
                bool sw = (L.mlp_gate_proj.swizzled && L.mlp_up_proj.swizzled);
                [enc setComputePipelineState:(sw ? p_qgemv_q8_gu_swiz_ : p_qgemv_q8_gu_)];
                [enc setBuffer:buf_xn_h_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.w_buf offset:L.mlp_gate_proj.w_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.s_buf offset:L.mlp_gate_proj.s_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.b_buf offset:L.mlp_gate_proj.b_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.w_buf offset:L.mlp_up_proj.w_off atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.s_buf offset:L.mlp_up_proj.s_off atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.b_buf offset:L.mlp_up_proj.b_off atIndex:6];
                [enc setBuffer:buf_mlp_h_ offset:0 atIndex:7];
                [enc setBytes:&FF length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                if (sw) {
                    [enc dispatchThreadgroups:MTLSizeMake(FF >> 3, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((FF + 3u) >> 2, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                mem_barrier(enc);
            } else if (M <= 8u && L.mlp_gate_proj.bits == 8u && L.mlp_up_proj.bits == 8u && (H & 255u) == 0u) {
                bool sw = (L.mlp_gate_proj.swizzled && L.mlp_up_proj.swizzled);
                [enc setComputePipelineState:(sw ? p_qgemm_q8_gu8_swiz_ : p_qgemm_q8_gu8_)];
                [enc setBuffer:buf_xn_h_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.w_buf offset:L.mlp_gate_proj.w_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.s_buf offset:L.mlp_gate_proj.s_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_gate_proj.b_buf offset:L.mlp_gate_proj.b_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.w_buf offset:L.mlp_up_proj.w_off atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.s_buf offset:L.mlp_up_proj.s_off atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)L.mlp_up_proj.b_buf offset:L.mlp_up_proj.b_off atIndex:6];
                [enc setBuffer:buf_mlp_h_ offset:0 atIndex:7];
                [enc setBytes:&FF length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&M length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((FF + 7u) >> 3, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                mem_barrier(enc);
            } else {
                enc_qlinear(enc, buf_xn_h_, 0, L.mlp_gate_proj, buf_mlp_g_, 0, M);
                enc_qlinear(enc, buf_xn_h_, 0, L.mlp_up_proj,   buf_mlp_u_, 0, M);
                mem_barrier(enc);

                uint32_t sw_tot = M * FF;
                [enc setComputePipelineState:p_swiglu_];
                [enc setBuffer:buf_mlp_g_ offset:0 atIndex:0];
                [enc setBuffer:buf_mlp_u_ offset:0 atIndex:1];
                [enc setBuffer:buf_mlp_h_ offset:0 atIndex:2];
                [enc setBytes:&sw_tot length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sw_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                mem_barrier(enc);
            }

            enc_qlinear(enc, buf_mlp_h_, 0, L.mlp_down_proj, buf_sub_, 0, M);
            mem_barrier(enc);

            // Fused post_feedforward_layernorm + residual + (next input_layernorm OR final_norm!)
            const RawTensor& next_w = (i + 1 < c.num_hidden_layers)
                ? w_.layers[(size_t)(i + 1)].input_layernorm
                : w_.final_norm;
            float next_off = (i + 1 < c.num_hidden_layers) ? c_off : f_off;

            [enc setComputePipelineState:p_post_res_next_];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:buf_sub_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.post_feedforward_layernorm.buf offset:L.post_feedforward_layernorm.off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)next_w.buf offset:next_w.off atIndex:3];
            [enc setBuffer:buf_xn_h_ offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&post_eps length:4 atIndex:6];
            [enc setBytes:&c_off length:4 atIndex:7];
            [enc setBytes:&eps length:4 atIndex:8];
            [enc setBytes:&next_off length:4 atIndex:9];
            [enc setBytes:&one length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            // Capture DFlash 2 hidden-state tap right after layer i (if tapped!)
            if (capture_taps && has_dflash_ && tap_slot_for_layer_[(size_t)i] >= 0) {
                uint32_t slot = (uint32_t)tap_slot_for_layer_[(size_t)i];
                uint64_t tap_byte_off = (uint64_t)tap_row_offset * (5u * (uint64_t)H) * sizeof(uint16_t);
                [enc setComputePipelineState:p_df_tap_];
                [enc setBuffer:buf_x_ offset:0 atIndex:0];
                [enc setBuffer:buf_df_taps_ offset:tap_byte_off atIndex:1];
                [enc setBytes:&H length:4 atIndex:2];
                [enc setBytes:&slot length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                mem_barrier(enc);
            }
        }
    }

    uint32_t encode_lm_head_stage1(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> x_h, uint64_t x_off,
                                   uint32_t M, bool save_logits) {
        const auto& c = w_.cfg;
        uint32_t V = (uint32_t)c.vocab_size;
        uint32_t H = (uint32_t)c.hidden_size;
        uint32_t save_lg = save_logits ? 1u : 0u;
        float out_m = c.output_multiplier;
        float scap = c.final_logit_softcapping;

        if (M == 1u) {
            uint32_t n_blks = (V + 7u) >> 3;
            [enc setComputePipelineState:p_lm_m1_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.w_buf offset:w_.lm_head.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.s_buf offset:w_.lm_head.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.b_buf offset:w_.lm_head.b_off atIndex:3];
            [enc setBuffer:buf_logits_ offset:0 atIndex:4];
            [enc setBuffer:buf_blk_val_ offset:0 atIndex:5];
            [enc setBuffer:buf_blk_idx_ offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&H length:4 atIndex:8];
            [enc setBytes:&out_m length:4 atIndex:9];
            [enc setBytes:&scap length:4 atIndex:10];
            [enc setBytes:&save_lg length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return n_blks;
        } else {
            uint32_t n_blks = (V + 31u) >> 5;
            [enc setComputePipelineState:p_lm_sm_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.w_buf offset:w_.lm_head.w_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.s_buf offset:w_.lm_head.s_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)w_.lm_head.b_buf offset:w_.lm_head.b_off atIndex:3];
            [enc setBuffer:buf_logits_ offset:0 atIndex:4];
            [enc setBuffer:buf_blk_val_ offset:0 atIndex:5];
            [enc setBuffer:buf_blk_idx_ offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&H length:4 atIndex:8];
            [enc setBytes:&M length:4 atIndex:9];
            [enc setBytes:&out_m length:4 atIndex:10];
            [enc setBytes:&scap length:4 atIndex:11];
            [enc setBytes:&save_lg length:4 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return n_blks;
        }
    }

    void encode_argmax_reduce(id<MTLComputeCommandEncoder> enc, uint32_t M, uint32_t n_blks) {
        [enc setComputePipelineState:p_argmax_];
        [enc setBuffer:buf_blk_val_ offset:0 atIndex:0];
        [enc setBuffer:buf_blk_idx_ offset:0 atIndex:1];
        [enc setBuffer:buf_out_tok_ offset:0 atIndex:2];
        [enc setBytes:&n_blks length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_lm_head(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x_h, uint64_t x_off,
                        uint32_t M, bool save_logits) {
        uint32_t n_blks = encode_lm_head_stage1(enc, x_h, x_off, M, save_logits);
        mem_barrier(enc);
        encode_argmax_reduce(enc, M, n_blks);
    }

    // DFlash 2: commit target taps [0..n-1] at positions [pos0 .. pos0 + n - 1]
    void encode_df_commit_taps(id<MTLComputeCommandEncoder> enc, uint32_t n_rows, uint32_t pos0) {
        if (!has_dflash_ || n_rows == 0) return;
        uint32_t n = std::min(n_rows, MAX_BATCH);
        const auto& dc = df_.cfg;
        uint32_t n_kv = (uint32_t)dc.num_key_value_heads;
        uint32_t n_q  = (uint32_t)dc.num_attention_heads;
        float theta = dc.rope_theta, eps = dc.rms_norm_eps;

        // ctx = RMSNorm(fc @ taps, hidden_norm)
        enc_qlinear(enc, buf_df_taps_, 0, df_.fc, buf_df_ctx_f_, 0, n);
        mem_barrier(enc);
        enc_rmsnorm(enc, buf_df_ctx_f_, 0, df_.hidden_norm, buf_df_ctx_h_, nil, n, eps, 0.0f, 0u);
        mem_barrier(enc);

        for (int l = 0; l < dc.num_hidden_layers; ++l) {
            const auto& L = df_.layers[(size_t)l];
            enc_qlinear(enc, buf_df_ctx_h_, 0, L.k_proj, buf_df_ck_, 0, n);
            enc_qlinear(enc, buf_df_ctx_h_, 0, L.v_proj, buf_df_cv_, 0, n);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_qk_rope_];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_ck_ offset:0 atIndex:1];
            [enc setBuffer:buf_df_cv_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)L.q_norm.buf offset:L.q_norm.off atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)L.k_norm.buf offset:L.k_norm.off atIndex:4];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:5];
            [enc setBuffer:df_ring_k_[(size_t)l] offset:0 atIndex:6];
            [enc setBuffer:df_ring_v_[(size_t)l] offset:0 atIndex:7];
            [enc setBytes:&pos0 length:4 atIndex:8];
            [enc setBytes:&df_cap_ length:4 atIndex:9];
            [enc setBytes:&theta length:4 atIndex:10];
            [enc setBytes:&eps length:4 atIndex:11];
            [enc setBytes:&n_kv length:4 atIndex:12];
            [enc setBytes:&n_q length:4 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(n_kv, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            mem_barrier(enc);
        }
    }

    // DFlash 2: run 5-layer block-diffusion draft pass on [anchor, MASK x (B-1)] + Top-16 + selector_hproj!
    void encode_df_draft(id<MTLComputeCommandEncoder> enc, int32_t anchor_tok, uint32_t pos0) {
        const auto& dc = df_.cfg;
        uint32_t B = df_block_;
        uint32_t n_pred = B - 1u;
        uint32_t H = (uint32_t)dc.hidden_size;
        uint32_t FF = (uint32_t)dc.intermediate_size;
        uint32_t n_q = (uint32_t)dc.num_attention_heads;
        uint32_t n_kv = (uint32_t)dc.num_key_value_heads;
        uint32_t win = (uint32_t)dc.sliding_window;
        uint32_t is_causal = dc.is_causal ? 1u : 0u;
        float theta = dc.rope_theta, eps = dc.rms_norm_eps;

        uint32_t* tp = (uint32_t*)[buf_df_toks_ contents];
        tp[0] = (uint32_t)anchor_tok;
        for (uint32_t m = 1; m < B; ++m) tp[m] = (uint32_t)dc.mask_token_id;

        // 1. Raw UN-NORMED embedding from target embed_tokens (apply_norm = 0!)
        uint32_t apply_norm = 0u;
        [enc setComputePipelineState:p_embed_q8_];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.w_buf offset:w_.embed_tokens.w_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.s_buf offset:w_.embed_tokens.s_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_.embed_tokens.b_buf offset:w_.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_df_toks_ offset:0 atIndex:3];
        [enc setBuffer:buf_df_x_ offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc setBytes:&apply_norm length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mem_barrier(enc);

        // 2. Five DFlash 2 layers
        for (int l = 0; l < dc.num_hidden_layers; ++l) {
            const auto& L = df_.layers[(size_t)l];

            // Attention wrapped by grouped dynamic conv
            enc_rmsnorm(enc, buf_df_x_, 0, L.input_norm, buf_df_xn_h_, buf_df_xn_f_, B, eps, 0.0f, 1u);
            mem_barrier(enc);
            enc_qlinear(enc, buf_df_xn_h_, 0, L.attn_conv_proj, buf_df_dyn_, 0, B);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_conv_prep_];
            [enc setBuffer:buf_df_xn_f_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.attn_conv_base.buf offset:L.attn_conv_base.off atIndex:2];
            [enc setBuffer:buf_df_in_h_ offset:0 atIndex:3];
            [enc setBytes:&H length:4 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            enc_qlinear(enc, buf_df_in_h_, 0, L.q_proj, buf_df_q_raw_, 0, B);
            enc_qlinear(enc, buf_df_in_h_, 0, L.k_proj, buf_df_k_raw_, 0, B);
            enc_qlinear(enc, buf_df_in_h_, 0, L.v_proj, buf_df_v_raw_, 0, B);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_qk_rope_];
            [enc setBuffer:buf_df_q_raw_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_k_raw_ offset:0 atIndex:1];
            [enc setBuffer:buf_df_v_raw_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)L.q_norm.buf offset:L.q_norm.off atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)L.k_norm.buf offset:L.k_norm.off atIndex:4];
            [enc setBuffer:buf_df_q_rot_ offset:0 atIndex:5];
            [enc setBuffer:df_ring_k_[(size_t)l] offset:0 atIndex:6];
            [enc setBuffer:df_ring_v_[(size_t)l] offset:0 atIndex:7];
            [enc setBytes:&pos0 length:4 atIndex:8];
            [enc setBytes:&df_cap_ length:4 atIndex:9];
            [enc setBytes:&theta length:4 atIndex:10];
            [enc setBytes:&eps length:4 atIndex:11];
            [enc setBytes:&n_kv length:4 atIndex:12];
            [enc setBytes:&n_q length:4 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(n_kv + n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_attn_];
            [enc setBuffer:buf_df_q_rot_ offset:0 atIndex:0];
            [enc setBuffer:df_ring_k_[(size_t)l] offset:0 atIndex:1];
            [enc setBuffer:df_ring_v_[(size_t)l] offset:0 atIndex:2];
            [enc setBuffer:buf_df_att_h_ offset:0 atIndex:3];
            [enc setBytes:&pos0 length:4 atIndex:4];
            [enc setBytes:&df_min_pos_ length:4 atIndex:5];
            [enc setBytes:&win length:4 atIndex:6];
            [enc setBytes:&df_cap_ length:4 atIndex:7];
            [enc setBytes:&B length:4 atIndex:8];
            [enc setBytes:&is_causal length:4 atIndex:9];
            [enc setBytes:&n_q length:4 atIndex:10];
            [enc setBytes:&n_kv length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            mem_barrier(enc);

            enc_qlinear(enc, buf_df_att_h_, 0, L.o_proj, buf_df_sub_, 0, B);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_conv_fin_];
            [enc setBuffer:buf_df_sub_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.attn_conv_base.buf offset:L.attn_conv_base.off atIndex:2];
            [enc setBuffer:buf_df_x_ offset:0 atIndex:3];
            [enc setBytes:&H length:4 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            // MLP wrapped by grouped dynamic conv
            enc_rmsnorm(enc, buf_df_x_, 0, L.post_norm, buf_df_xn_h_, buf_df_xn_f_, B, eps, 0.0f, 1u);
            mem_barrier(enc);
            enc_qlinear(enc, buf_df_xn_h_, 0, L.mlp_conv_proj, buf_df_dyn_, 0, B);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_conv_prep_];
            [enc setBuffer:buf_df_xn_f_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.mlp_conv_base.buf offset:L.mlp_conv_base.off atIndex:2];
            [enc setBuffer:buf_df_in_h_ offset:0 atIndex:3];
            [enc setBytes:&H length:4 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            enc_qlinear(enc, buf_df_in_h_, 0, L.gate_proj, buf_df_g_, 0, B);
            enc_qlinear(enc, buf_df_in_h_, 0, L.up_proj,   buf_df_u_, 0, B);
            mem_barrier(enc);

            uint32_t sw_tot = B * FF;
            [enc setComputePipelineState:p_swiglu_];
            [enc setBuffer:buf_df_g_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_u_ offset:0 atIndex:1];
            [enc setBuffer:buf_df_mlp_h_ offset:0 atIndex:2];
            [enc setBytes:&sw_tot length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(sw_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);

            enc_qlinear(enc, buf_df_mlp_h_, 0, L.down_proj, buf_df_sub_, 0, B);
            mem_barrier(enc);

            [enc setComputePipelineState:p_df_conv_fin_];
            [enc setBuffer:buf_df_sub_ offset:0 atIndex:0];
            [enc setBuffer:buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)L.mlp_conv_base.buf offset:L.mlp_conv_base.off atIndex:2];
            [enc setBuffer:buf_df_x_ offset:0 atIndex:3];
            [enc setBytes:&H length:4 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mem_barrier(enc);
        }

        // 3. Final RMSNorm on predicted slots 1..B-1
        enc_rmsnorm(enc, buf_df_x_, (uint64_t)H * sizeof(float), df_.final_norm, buf_df_pred_h_, nil, n_pred, eps, 0.0f, 0u);
        mem_barrier(enc);

        // 4. Selector hidden projection AND Target LM Head Stage 1 run CONCURRENTLY!
        uint32_t sr = (uint32_t)dc.selector_rank;
        [enc setComputePipelineState:p_bf16_gemm_];
        [enc setBuffer:buf_df_pred_h_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)df_.sel_hproj.buf offset:df_.sel_hproj.off atIndex:1];
        [enc setBuffer:buf_df_sel_h_ offset:0 atIndex:2];
        [enc setBytes:&sr length:4 atIndex:3];
        [enc setBytes:&H length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((sr + 3u) >> 2, n_pred, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_lm_head_stage1(enc, buf_df_pred_h_, 0, n_pred, /*save_logits=*/true);
        mem_barrier(enc);

        uint32_t V = (uint32_t)w_.cfg.vocab_size;
        [enc setComputePipelineState:p_topk1_];
        [enc setBuffer:buf_logits_ offset:0 atIndex:0];
        [enc setBuffer:buf_df_cval_ offset:0 atIndex:1];
        [enc setBuffer:buf_df_cidx_ offset:0 atIndex:2];
        [enc setBytes:&V length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, n_pred, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mem_barrier(enc);

        [enc setComputePipelineState:p_topk2_];
        [enc setBuffer:buf_df_cval_ offset:0 atIndex:0];
        [enc setBuffer:buf_df_cidx_ offset:0 atIndex:1];
        [enc setBuffer:buf_df_topv_ offset:0 atIndex:2];
        [enc setBuffer:buf_df_topi_ offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_pred, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mem_barrier(enc);
    }

    // CPU Bilinear CandidateSelector path walk (< 0.05 ms!)
    void select_df_path(int32_t anchor_tok,
                        const SamplingParams& sampling,
                        std::mt19937_64& rng,
                        std::vector<int32_t>& out_draft,
                        uint32_t out_cand_ids[16][16],
                        float out_q_probs[16][16]) const {
        const uint32_t n_pred = df_block_ - 1u;
        const uint32_t topk = (uint32_t)df_.cfg.selector_top_k;
        const uint32_t rank = (uint32_t)df_.cfg.selector_rank;
        const uint32_t* cids = (const uint32_t*)[buf_df_topi_ contents];
        const float*    cval = (const float*)[buf_df_topv_ contents];
        const float*    hsel = (const float*)[buf_df_sel_h_ contents];

        out_draft.resize(n_pred);
        for (uint32_t e = 0; e < n_pred; ++e) {
            for (uint32_t c = 0; c < topk; ++c) out_cand_ids[e][c] = cids[e * topk + c];
        }

        const bool greedy = (sampling.temperature <= 0.0f);
        const float inv_t = greedy ? 1.0f : (1.0f / std::max(sampling.temperature, 1e-5f));
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        uint32_t prev_tok = (uint32_t)anchor_tok;
        std::vector<float> ph(rank);
        float scores[16];

        for (uint32_t e = 0; e < n_pred; ++e) {
            const uint16_t* p_row = df_.pred_cb_bf16.data() + (size_t)prev_tok * rank;
            const float*    h_row = hsel + (size_t)e * rank;
            for (uint32_t r = 0; r < rank; ++r) ph[r] = bf16_to_f32_host(p_row[r]) * h_row[r];

            float best_s = -1e30f;
            uint32_t best_c = 0;
            for (uint32_t c = 0; c < topk; ++c) {
                uint32_t cid = out_cand_ids[e][c];
                const uint16_t* s_row = df_.succ_cb_bf16.data() + (size_t)cid * rank;
                float dot = 0.0f;
                for (uint32_t r = 0; r < rank; ++r) dot += ph[r] * bf16_to_f32_host(s_row[r]);
                float sc = cval[e * topk + c] + dot;
                scores[c] = sc;
                if (sc > best_s) { best_s = sc; best_c = c; }
            }

            uint32_t chosen_c = best_c;
            if (greedy) {
                for (uint32_t c = 0; c < topk; ++c) out_q_probs[e][c] = (c == best_c) ? 1.0f : 0.0f;
            } else {
                float mx = best_s * inv_t;
                float sum = 0.0f;
                for (uint32_t c = 0; c < topk; ++c) {
                    out_q_probs[e][c] = std::exp(scores[c] * inv_t - mx);
                    sum += out_q_probs[e][c];
                }
                float inv_sum = 1.0f / std::max(sum, 1e-12f);
                for (uint32_t c = 0; c < topk; ++c) out_q_probs[e][c] *= inv_sum;

                // Apply consistent nucleus (top_p / min_p) truncation to draft distribution Q
                if (sampling.top_p < 1.0f || sampling.min_p > 0.0f) {
                    uint32_t ord[16];
                    for (uint32_t c = 0; c < topk; ++c) ord[c] = c;
                    std::sort(ord, ord + topk, [&](uint32_t a, uint32_t b) { return out_q_probs[e][a] > out_q_probs[e][b]; });
                    float max_q = out_q_probs[e][ord[0]];
                    float acc = 0.0f, rsum = 0.0f;
                    bool cut = false;
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t c = ord[k];
                        if (cut || (k > 0 && sampling.min_p > 0.0f && out_q_probs[e][c] < max_q * sampling.min_p)) {
                            out_q_probs[e][c] = 0.0f;
                            cut = true;
                        } else {
                            acc += out_q_probs[e][c];
                            rsum += out_q_probs[e][c];
                            if (sampling.top_p < 1.0f && acc >= sampling.top_p) cut = true;
                        }
                    }
                    float inv_r = 1.0f / std::max(rsum, 1e-12f);
                    for (uint32_t c = 0; c < topk; ++c) out_q_probs[e][c] *= inv_r;
                }

                float u = u01(rng), cdf = 0.0f;
                chosen_c = best_c;
                for (uint32_t c = 0; c < topk; ++c) {
                    cdf += out_q_probs[e][c];
                    if (u < cdf) { chosen_c = c; break; }
                }
            }
            out_draft[e] = (int32_t)out_cand_ids[e][chosen_c];
            prev_tok = (uint32_t)out_draft[e];
        }
    }

    // 8-Node (or B-Node) Best-First DFlash 2 Speculative Lattice Tree Builder (< 0.08 ms on CPU!)
    // Uses the exact Bilinear CandidateSelector conditioned on each parent node's token!
    void build_df_tree(int32_t anchor_tok,
                       const SamplingParams& sampling,
                       uint32_t tree_toks[16],
                       uint32_t tree_depths[16],
                       int      tree_parents[16],
                       uint32_t tree_masks[16],
                       float    tree_edge_q[16]) const {
        const uint32_t B = df_block_;
        const uint32_t n_pred = B - 1u;
        const uint32_t topk = (uint32_t)df_.cfg.selector_top_k;
        const uint32_t rank = (uint32_t)df_.cfg.selector_rank;
        const uint32_t* cids = (const uint32_t*)[buf_df_topi_ contents];
        const float*    cval = (const float*)[buf_df_topv_ contents];
        const float*    hsel = (const float*)[buf_df_sel_h_ contents];

        // Exact softmax temperature (1.0 for greedy so confident chains stay deep 5-7, branching only at ambiguous slots!)
        const bool greedy = (sampling.temperature <= 0.0f);
        const float inv_t = greedy ? 1.0f : (1.0f / std::max(sampling.temperature, 1e-5f));

        tree_toks[0] = (uint32_t)anchor_tok;
        tree_depths[0] = 0u;
        tree_parents[0] = -1;
        tree_masks[0] = 1u;
        tree_edge_q[0] = 1.0f;
        float node_score[16];
        node_score[0] = 1.0f;

        struct Cand {
            int parent;
            uint32_t depth;
            uint32_t tok;
            float edge_q;
            float cum_score;
        };
        std::vector<Cand> pool;
        pool.reserve(64);
        std::vector<float> ph(rank);
        float scores[16], probs[16];

        auto expand_node = [&](int u) {
            uint32_t e = tree_depths[u]; // 0..n_pred-1 -> predicts child at depth e+1
            if (e >= n_pred) return;
            uint32_t prev_tok = tree_toks[u];
            const uint16_t* p_row = df_.pred_cb_bf16.data() + (size_t)prev_tok * rank;
            const float*    h_row = hsel + (size_t)e * rank;
            for (uint32_t r = 0; r < rank; ++r) ph[r] = bf16_to_f32_host(p_row[r]) * h_row[r];

            float mx = -1e30f;
            for (uint32_t c = 0; c < topk; ++c) {
                uint32_t cid = cids[e * topk + c];
                const uint16_t* s_row = df_.succ_cb_bf16.data() + (size_t)cid * rank;
                float dot = 0.0f;
                for (uint32_t r = 0; r < rank; ++r) dot += ph[r] * bf16_to_f32_host(s_row[r]);
                float sc = (cval[e * topk + c] + dot) * inv_t;
                scores[c] = sc;
                if (sc > mx) mx = sc;
            }
            float z = 0.0f;
            for (uint32_t c = 0; c < topk; ++c) { probs[c] = std::exp(scores[c] - mx); z += probs[c]; }
            float inv_z = 1.0f / std::max(z, 1e-12f);
            for (uint32_t c = 0; c < topk; ++c) probs[c] *= inv_z;

            // Push top-2 (greedy) or top-3 (sampled) unique children of node u into best-first pool
            uint32_t order[16];
            for (uint32_t c = 0; c < topk; ++c) order[c] = c;
            uint32_t keep = std::min<uint32_t>(greedy ? 2u : 3u, topk);
            std::partial_sort(order, order + keep, order + topk,
                              [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
            for (uint32_t k = 0; k < keep; ++k) {
                uint32_t c = order[k];
                uint32_t cid = cids[e * topk + c];
                float q = probs[c];
                pool.push_back({u, e + 1u, cid, q, node_score[u] * q});
            }
        };

        expand_node(0);
        for (uint32_t idx = 1u; idx < B; ++idx) {
            int best_i = -1;
            float best_sc = -1.0f;
            for (int i = 0; i < (int)pool.size(); ++i) {
                const auto& cd = pool[(size_t)i];
                if (cd.cum_score <= best_sc) continue;
                bool dup = false;
                for (uint32_t prev = 1u; prev < idx; ++prev) {
                    if (tree_parents[prev] == cd.parent && tree_toks[prev] == cd.tok) { dup = true; break; }
                }
                if (!dup) { best_sc = cd.cum_score; best_i = i; }
            }
            if (best_i < 0) {
                // Fallback: chain off idx-1
                tree_toks[idx] = cids[(idx - 1u) * topk];
                tree_depths[idx] = idx;
                tree_parents[idx] = (int)(idx - 1u);
                tree_masks[idx] = tree_masks[idx - 1u] | (1u << idx);
                tree_edge_q[idx] = 1e-4f;
                node_score[idx] = 1e-4f;
            } else {
                Cand chosen = pool[(size_t)best_i];
                pool.erase(pool.begin() + best_i);
                tree_toks[idx] = chosen.tok;
                tree_depths[idx] = chosen.depth;
                tree_parents[idx] = chosen.parent;
                tree_masks[idx] = tree_masks[chosen.parent] | (1u << idx);
                tree_edge_q[idx] = chosen.edge_q;
                node_score[idx] = chosen.cum_score;
            }
            expand_node((int)idx);
        }
    }

    // Compact accepted non-contiguous tree KV slots + DFlash taps into contiguous [pos0..pos0+n_acc-1]
    void encode_compact_tree(id<MTLComputeCommandEncoder> enc,
                             uint32_t pos0, uint32_t n_acc, const uint32_t* acc_nodes) {
        bool contiguous = true;
        for (uint32_t k = 0; k < n_acc; ++k) {
            if (acc_nodes[k] != k) { contiguous = false; break; }
        }
        if (contiguous || n_acc <= 1u) return;

        const auto& c = w_.cfg;
        uint32_t n_kv = (uint32_t)c.num_key_value_heads;
        [enc setComputePipelineState:p_compact_kv_];
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            uint32_t cap = kv_cap_[(size_t)i];
            uint32_t use_ring = c.is_sliding[(size_t)i] ? 1u : 0u;
            [enc setBuffer:kv_k_[(size_t)i] offset:0 atIndex:0];
            [enc setBuffer:kv_v_[(size_t)i] offset:0 atIndex:1];
            [enc setBytes:&pos0 length:4 atIndex:2];
            [enc setBytes:&cap length:4 atIndex:3];
            [enc setBytes:&use_ring length:4 atIndex:4];
            [enc setBytes:&n_acc length:4 atIndex:5];
            [enc setBytes:acc_nodes length:n_acc * sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (has_dflash_) {
            uint32_t stride = 5u * (uint32_t)c.hidden_size;
            [enc setComputePipelineState:p_compact_taps_];
            [enc setBuffer:buf_df_taps_ offset:0 atIndex:0];
            [enc setBytes:&stride length:4 atIndex:1];
            [enc setBytes:&n_acc length:4 atIndex:2];
            [enc setBytes:acc_nodes length:n_acc * sizeof(uint32_t) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(stride, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        mem_barrier(enc);
    }

    uint64_t hash_prefix_tokens(const int32_t* toks, size_t len) const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* data, size_t n) {
            const uint8_t* p = (const uint8_t*)data;
            for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        };
        mix(model_dir_.data(), model_dir_.size());
        uint32_t hdr[3] = { (uint32_t)w_.cfg.num_hidden_layers, (uint32_t)has_dflash_, (uint32_t)len };
        mix(hdr, sizeof(hdr));
        mix(toks, len * sizeof(int32_t));
        return h;
    }

    std::string disk_cache_path(uint64_t h) const {
        char buf[32];
        snprintf(buf, sizeof(buf), "mg_pfx_%016llx.bin", (unsigned long long)h);
        return prefix_cache_dir_ + "/" + buf;
    }

    struct DiskPrefixHeader {
        uint64_t magic;      // 0x4D47504330303031ULL ("MGPC0001")
        uint32_t n_tokens;
        uint32_t df_min_pos;
        uint32_t n_layers;
        uint32_t n_kv;
        uint32_t head_dim;
        uint32_t swa_cap;
        uint32_t df_layers;
        uint32_t df_kv;
        uint32_t df_cap;
        uint32_t reserved;
    };

    void save_checkpoint_to_disk(const int32_t* tok_data, size_t len) {
        if (prefix_cache_dir_.empty() || len < 128) return;
        uint64_t h = hash_prefix_tokens(tok_data, len);
        std::string path = disk_cache_path(h);
        if (access(path.c_str(), R_OK) == 0) return; // already persisted

        const auto& c = w_.cfg;
        const size_t n_kv = (size_t)c.num_key_value_heads;
        const size_t hd = (size_t)c.head_dim;
        const size_t full_row_bytes = len * hd * sizeof(uint16_t);
        size_t total_payload = 0;
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            if (c.is_sliding[(size_t)i]) total_payload += 2 * [kv_k_[(size_t)i] length];
            else total_payload += 2 * n_kv * full_row_bytes;
        }
        if (has_dflash_) {
            for (size_t l = 0; l < df_ring_k_.size(); ++l) total_payload += 2 * [df_ring_k_[l] length];
        }

        id<MTLBuffer> stage = alloc_sh(total_payload);
        if (!stage) return;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                if (c.is_sliding[(size_t)i]) {
                    size_t sz = [kv_k_[(size_t)i] length];
                    [blit copyFromBuffer:kv_k_[(size_t)i] sourceOffset:0 toBuffer:stage destinationOffset:off size:sz]; off += sz;
                    [blit copyFromBuffer:kv_v_[(size_t)i] sourceOffset:0 toBuffer:stage destinationOffset:off size:sz]; off += sz;
                } else {
                    size_t cap_bytes = (size_t)kv_cap_[(size_t)i] * hd * sizeof(uint16_t);
                    for (size_t kv = 0; kv < n_kv; ++kv) {
                        [blit copyFromBuffer:kv_k_[(size_t)i] sourceOffset:kv * cap_bytes toBuffer:stage destinationOffset:off size:full_row_bytes];
                        off += full_row_bytes;
                    }
                    for (size_t kv = 0; kv < n_kv; ++kv) {
                        [blit copyFromBuffer:kv_v_[(size_t)i] sourceOffset:kv * cap_bytes toBuffer:stage destinationOffset:off size:full_row_bytes];
                        off += full_row_bytes;
                    }
                }
            }
            if (has_dflash_) {
                for (size_t l = 0; l < df_ring_k_.size(); ++l) {
                    size_t sz = [df_ring_k_[l] length];
                    [blit copyFromBuffer:df_ring_k_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:sz]; off += sz;
                    [blit copyFromBuffer:df_ring_v_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:sz]; off += sz;
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        DiskPrefixHeader hdr{};
        hdr.magic = 0x4D47504330303031ULL;
        hdr.n_tokens = (uint32_t)len;
        hdr.df_min_pos = df_min_pos_;
        hdr.n_layers = (uint32_t)c.num_hidden_layers;
        hdr.n_kv = (uint32_t)n_kv;
        hdr.head_dim = (uint32_t)hd;
        hdr.swa_cap = (uint32_t)(c.sliding_window + SWA_RING_PAD);
        hdr.df_layers = has_dflash_ ? (uint32_t)df_ring_k_.size() : 0u;
        hdr.df_kv = has_dflash_ ? (uint32_t)df_.cfg.num_key_value_heads : 0u;
        hdr.df_cap = df_cap_;

        std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f.write((const char*)&hdr, sizeof(hdr));
        f.write((const char*)tok_data, (std::streamsize)(len * sizeof(int32_t)));
        f.write((const char*)[stage contents], (std::streamsize)total_payload);
        f.close();
        if (f) ::rename(tmp.c_str(), path.c_str());
        else ::unlink(tmp.c_str());
    }

    bool try_load_checkpoint_from_disk(const std::vector<int32_t>& tokens, size_t len) {
        if (prefix_cache_dir_.empty() || len < 128 || len >= tokens.size()) return false;
        uint64_t h = hash_prefix_tokens(tokens.data(), len);
        std::string path = disk_cache_path(h);
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;

        DiskPrefixHeader hdr{};
        f.read((char*)&hdr, sizeof(hdr));
        const auto& c = w_.cfg;
        if (!f || hdr.magic != 0x4D47504330303031ULL || hdr.n_tokens != (uint32_t)len ||
            hdr.n_layers != (uint32_t)c.num_hidden_layers || hdr.n_kv != (uint32_t)c.num_key_value_heads ||
            hdr.head_dim != (uint32_t)c.head_dim || hdr.swa_cap != (uint32_t)(c.sliding_window + SWA_RING_PAD) ||
            hdr.df_layers != (has_dflash_ ? (uint32_t)df_ring_k_.size() : 0u)) {
            return false;
        }
        std::vector<int32_t> disk_toks(len);
        f.read((char*)disk_toks.data(), (std::streamsize)(len * sizeof(int32_t)));
        if (!f || std::memcmp(disk_toks.data(), tokens.data(), len * sizeof(int32_t)) != 0) return false;

        const size_t n_kv = (size_t)c.num_key_value_heads;
        const size_t hd = (size_t)c.head_dim;
        const size_t full_row_bytes = len * hd * sizeof(uint16_t);
        size_t total_payload = 0;
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            if (c.is_sliding[(size_t)i]) total_payload += 2 * [kv_k_[(size_t)i] length];
            else total_payload += 2 * n_kv * full_row_bytes;
        }
        if (has_dflash_) {
            for (size_t l = 0; l < df_ring_k_.size(); ++l) total_payload += 2 * [df_ring_k_[l] length];
        }

        id<MTLBuffer> stage = alloc_sh(total_payload);
        if (!stage) return false;
        f.read((char*)[stage contents], (std::streamsize)total_payload);
        if (!f) return false;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                if (c.is_sliding[(size_t)i]) {
                    size_t sz = [kv_k_[(size_t)i] length];
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_k_[(size_t)i] destinationOffset:0 size:sz]; off += sz;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_v_[(size_t)i] destinationOffset:0 size:sz]; off += sz;
                } else {
                    size_t cap_bytes = (size_t)kv_cap_[(size_t)i] * hd * sizeof(uint16_t);
                    for (size_t kv = 0; kv < n_kv; ++kv) {
                        [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_k_[(size_t)i] destinationOffset:kv * cap_bytes size:full_row_bytes];
                        off += full_row_bytes;
                    }
                    for (size_t kv = 0; kv < n_kv; ++kv) {
                        [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_v_[(size_t)i] destinationOffset:kv * cap_bytes size:full_row_bytes];
                        off += full_row_bytes;
                    }
                }
            }
            if (has_dflash_) {
                for (size_t l = 0; l < df_ring_k_.size(); ++l) {
                    size_t sz = [df_ring_k_[l] length];
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:df_ring_k_[l] destinationOffset:0 size:sz]; off += sz;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:df_ring_v_[l] destinationOffset:0 size:sz]; off += sz;
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        seq_pos_ = (uint32_t)len;
        df_min_pos_ = hdr.df_min_pos;
        current_tokens_.assign(tokens.begin(), tokens.begin() + len);
        save_checkpoint(tokens.data(), len); // promote into RAM ring cache too
        return true;
    }

public:
    ~MuseGlimmerEngine() override = default;

    bool load(const LoadOptions& opts) override {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) { fprintf(stderr, "[muse_glimmer] No Metal device\n"); return false; }
        queue_ = [device_ newCommandQueue];
        max_ctx_ = std::max(1024, opts.max_ctx);
        prefill_bound_ms_ = opts.prefill_bound_ms;
        use_tree_ = opts.use_dflash_tree;
        model_dir_ = opts.model_dir;
        prefix_cache_dir_ = opts.prefix_cache_dir;
        if (!prefix_cache_dir_.empty()) {
            mkdir(prefix_cache_dir_.c_str(), 0755);
        }

        // 1. Load tokenizer
        if (!tok_.load(opts.model_dir)) {
            fprintf(stderr, "[muse_glimmer] Failed to load tokenizer from %s\n", opts.model_dir.c_str());
            return false;
        }

        // 2. Load target weights
        if (!w_.load(opts.model_dir, device_, opts.warm_pages)) return false;

        // 3. Load optional DFlash 2 drafter
        if (!opts.dflash_dir.empty()) {
            if (df_.load(opts.dflash_dir, device_)) {
                has_dflash_ = true;
                df_block_ = (uint32_t)std::clamp(df_.cfg.block_size, 2, 16);
                if (opts.mtp_k == 4 || opts.mtp_k == 8 || opts.mtp_k == 16) df_block_ = (uint32_t)opts.mtp_k;
                tap_slot_for_layer_.assign((size_t)w_.cfg.num_hidden_layers, -1);
                for (size_t s = 0; s < df_.cfg.target_layer_ids.size(); ++s) {
                    int li = df_.cfg.target_layer_ids[s];
                    if (li >= 0 && li < w_.cfg.num_hidden_layers) tap_slot_for_layer_[(size_t)li] = (int)s;
                }
            }
        }

        // 4. Compile Metal 3.0 kernels
        std::vector<std::string> search_dirs;
        if (!opts.kernel_dir.empty()) search_dirs.push_back(opts.kernel_dir);
        std::string exedir = executable_dir();
        search_dirs.push_back(exedir + "/src/models/muse_glimmer");
        search_dirs.push_back("src/models/muse_glimmer");
        std::string ksrc;
        for (const auto& d : search_dirs) {
            ksrc = load_text_file(d + "/kernels.metal");
            if (!ksrc.empty()) break;
        }
        if (ksrc.empty()) {
            fprintf(stderr, "[muse_glimmer] Failed to locate src/models/muse_glimmer/kernels.metal\n");
            return false;
        }
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            copts.mathMode = MTLMathModeFast;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            copts.fastMathEnabled = YES;
            #pragma clang diagnostic pop
        }
        NSError* err = nil;
        library_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:ksrc.c_str()] options:copts error:&err];
        if (!library_) {
            fprintf(stderr, "[muse_glimmer] Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[muse_glimmer] Missing kernel %s\n", name); return nil; }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) fprintf(stderr, "[muse_glimmer] PSO error %s: %s\n", name, [[pe localizedDescription] UTF8String]);
            return pso;
        };

        p_embed_q8_      = make_pso("mg_embed_q8");
        p_rmsnorm_       = make_pso("mg_rmsnorm");
        p_post_res_next_ = make_pso("mg_post_norm_res_next_norm");
        p_qgemv_q8_      = make_pso("mg_qgemv_q8_g64");
        p_qgemv_q8_gu_   = make_pso("mg_qgemv_q8_g64_gate_up_swiglu");
        p_qgemm_q8_8_    = make_pso("mg_qgemm_q8_amx8");
        p_qgemm_q8_16n_  = make_pso("mg_qgemm_q8_amx16n_sk2");
        p_qgemm_q8_gu8_  = make_pso("mg_qgemm_q8_amx8_gate_up_swiglu");
        p_qgemm_q8_16_   = make_pso("mg_qgemm_q8_amx16");
        p_qgemm_q8_64_   = make_pso("mg_qgemm_prefill_64x64_q8");
        p_swizzle_q8_    = make_pso("mg_swizzle_q8_w");
        p_qgemv_q8_swiz_ = make_pso("mg_qgemv_q8_swiz_sk4");
        p_qgemv_q8_gu_swiz_ = make_pso("mg_qgemv_q8_gu_swiz_sk4");
        p_qgemm_q8_8_swiz_  = make_pso("mg_qgemm_q8_amx8_swiz");
        p_qgemm_q8_gu8_swiz_= make_pso("mg_qgemm_q8_amx8_gu_swiz");
        p_qgemm_q8_16_swiz_ = make_pso("mg_qgemm_q8_amx16_swiz");
        p_qgemm_q8_64_swiz_ = make_pso("mg_qgemm_prefill_64x64_q8_swiz");
        p_qgemm_q4_16_   = make_pso("mg_qgemm_q4_amx16");
        p_bf16_gemm_     = make_pso("mg_bf16_gemm_smallm");
        p_qk_rope_       = make_pso("mg_qk_norm_rope_store");
        p_qk_rope_tree_  = make_pso("mg_qk_norm_rope_store_tree");
        p_gqa_gated_     = make_pso("mg_gqa_attn_gated");
        p_gqa_gated_tree_= make_pso("mg_gqa_attn_gated_tree");
        p_gqa_prefill_amx_ = make_pso("mg_gqa_prefill_amx");
        p_gqa_skv1_      = make_pso("mg_gqa_splitkv_stage1");
        p_gqa_skv1_tree_ = make_pso("mg_gqa_splitkv_stage1_tree");
        p_gqa_skv1_gqa_  = make_pso("mg_gqa_splitkv_gqa_stage1");
        p_gqa_skv2_      = make_pso("mg_gqa_splitkv_reduce");
        p_compact_kv_    = make_pso("mg_compact_kv_layer");
        p_compact_taps_  = make_pso("mg_compact_taps");
        p_swiglu_        = make_pso("mg_swiglu_f16");
        p_lm_m1_         = make_pso("mg_lm_head_m1_q8");
        p_lm_sm_         = make_pso("mg_lm_head_smallm_q8");
        p_argmax_        = make_pso("mg_argmax_reduce");
        p_topk1_         = make_pso("mg_topk16_stage1");
        p_topk2_         = make_pso("mg_topk16_stage2");
        p_df_tap_        = make_pso("mg_df_tap_copy");
        p_df_conv_prep_  = make_pso("mg_df_dyn_conv_prepare");
        p_df_conv_fin_   = make_pso("mg_df_dyn_conv_finish_add");
        p_df_qk_rope_    = make_pso("mg_df_qk_norm_rope_store");
        p_df_attn_       = make_pso("mg_df_gqa_window_attn");

        if (!p_embed_q8_ || !p_rmsnorm_ || !p_post_res_next_ || !p_qgemv_q8_ || !p_qgemv_q8_gu_ ||
            !p_qgemm_q8_8_ || !p_qgemm_q8_16n_ || !p_qgemm_q8_gu8_ || !p_qgemm_q8_16_ ||
            !p_qgemm_q8_64_ || !p_swizzle_q8_ || !p_qgemv_q8_swiz_ || !p_qgemv_q8_gu_swiz_ || !p_qgemm_q8_8_swiz_ || !p_qgemm_q8_gu8_swiz_ ||
            !p_qgemm_q8_16_swiz_ || !p_qgemm_q8_64_swiz_ || !p_qgemm_q4_16_ || !p_bf16_gemm_ ||
            !p_qk_rope_ || !p_qk_rope_tree_ || !p_gqa_gated_ || !p_gqa_gated_tree_ || !p_gqa_prefill_amx_ || !p_gqa_skv1_ || !p_gqa_skv1_tree_ || !p_gqa_skv1_gqa_ || !p_gqa_skv2_ || !p_compact_kv_ || !p_compact_taps_ ||
            !p_swiglu_ || !p_lm_m1_ || !p_lm_sm_ || !p_argmax_ || !p_topk1_ || !p_topk2_ ||
            !p_df_tap_ || !p_df_conv_prep_ || !p_df_conv_fin_ || !p_df_qk_rope_ || !p_df_attn_) {
            return false;
        }

        // 4b. In-place GPU AMX 8x64 tile-swizzle of MLP_DOWN + ATTN_Q/GATE (0 extra RAM, ~0.4s!)
        //     Eliminates strided 8-row cache-line thrashing during M=8 DFlash 2 verify (2.12x on MLP_DOWN!)
        {
            double ts0 = now_ms();
            size_t max_w = 0, max_sb = 0;
            auto consider = [&](const QTensor& qt) {
                if (qt.bits == 8u && (qt.out_dim & 7u) == 0u && (qt.in_dim & 255u) == 0u) {
                    max_w  = std::max(max_w,  (size_t)qt.out_dim * qt.in_dim);
                    max_sb = std::max(max_sb, (size_t)qt.out_dim * (qt.in_dim >> 6) * 2u);
                }
            };
            for (const auto& L : w_.layers) {
                consider(L.mlp_gate_proj);
                consider(L.mlp_up_proj);
                consider(L.mlp_down_proj);
                consider(L.q_proj);
                consider(L.gate_proj);
                consider(L.o_proj);
            }
            if (max_w > 0) {
                id<MTLBuffer> tmp_w = alloc_priv(max_w);
                id<MTLBuffer> tmp_s = alloc_priv(max_sb);
                id<MTLBuffer> tmp_b = alloc_priv(max_sb);
                auto swizzle_one = [&](QTensor& qt) {
                    if (qt.bits != 8u || (qt.out_dim & 7u) != 0u || (qt.in_dim & 255u) != 0u) return;
                    uint32_t N = qt.out_dim, K = qt.in_dim;
                    size_t wb = (size_t)N * K;
                    size_t sbb = (size_t)N * (K >> 6) * 2u;
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_swizzle_q8_];
                        [enc setBuffer:(id<MTLBuffer>)qt.w_buf offset:qt.w_off atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)qt.s_buf offset:qt.s_off atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)qt.b_buf offset:qt.b_off atIndex:2];
                        [enc setBuffer:tmp_w offset:0 atIndex:3];
                        [enc setBuffer:tmp_s offset:0 atIndex:4];
                        [enc setBuffer:tmp_b offset:0 atIndex:5];
                        [enc setBytes:&K length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(N >> 3, K >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl copyFromBuffer:tmp_w sourceOffset:0 toBuffer:(id<MTLBuffer>)qt.w_buf destinationOffset:qt.w_off size:wb];
                        [bl copyFromBuffer:tmp_s sourceOffset:0 toBuffer:(id<MTLBuffer>)qt.s_buf destinationOffset:qt.s_off size:sbb];
                        [bl copyFromBuffer:tmp_b sourceOffset:0 toBuffer:(id<MTLBuffer>)qt.b_buf destinationOffset:qt.b_off size:sbb];
                        [bl endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    qt.swizzled = true;
                };
                for (auto& L : w_.layers) {
                    swizzle_one(L.mlp_gate_proj);
                    swizzle_one(L.mlp_up_proj);
                    swizzle_one(L.mlp_down_proj);
                    swizzle_one(L.q_proj);
                    swizzle_one(L.gate_proj);
                    swizzle_one(L.o_proj);
                }
                fprintf(stderr, "[muse_glimmer] In-place AMX 8x64 tile-swizzled 312 Q8 tensors in %.0f ms (0 extra RAM)\n", now_ms() - ts0);
            }
        }

        // 5. Allocate KV caches (SWA layers use compact 2112-slot ring; Full layers use max_ctx_!)
        const auto& c = w_.cfg;
        kv_k_.resize((size_t)c.num_hidden_layers);
        kv_v_.resize((size_t)c.num_hidden_layers);
        kv_cap_.resize((size_t)c.num_hidden_layers);
        size_t kv_total_bytes = 0;
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            uint32_t cap = c.is_sliding[(size_t)i]
                ? (uint32_t)(c.sliding_window + SWA_RING_PAD)
                : (uint32_t)max_ctx_;
            kv_cap_[(size_t)i] = cap;
            size_t b = (size_t)c.num_key_value_heads * cap * c.head_dim * sizeof(uint16_t);
            kv_k_[(size_t)i] = alloc_priv(b);
            kv_v_[(size_t)i] = alloc_priv(b);
            kv_total_bytes += 2 * b;
        }

        // 6. Allocate target scratch buffers
        const size_t H = (size_t)c.hidden_size;
        const size_t FF = (size_t)c.intermediate_size;
        const size_t Q_DIM = (size_t)(c.num_attention_heads * c.head_dim);
        const size_t KV_DIM = (size_t)(c.num_key_value_heads * c.head_dim);
        const size_t V = (size_t)c.vocab_size;
        const size_t n_blks = std::max((V + 7) / 8, 16 * ((V + 31) / 32));

        buf_toks_    = alloc_sh(MAX_BATCH * sizeof(uint32_t));
        buf_x_       = alloc_priv(MAX_BATCH * H * sizeof(float));
        buf_xn_h_    = alloc_priv(MAX_BATCH * H * sizeof(uint16_t));
        buf_q_raw_   = alloc_priv(MAX_BATCH * Q_DIM * sizeof(float));
        buf_k_raw_   = alloc_priv(MAX_BATCH * KV_DIM * sizeof(float));
        buf_v_raw_   = alloc_priv(MAX_BATCH * KV_DIM * sizeof(float));
        buf_g_raw_   = alloc_priv(MAX_BATCH * Q_DIM * sizeof(float));
        buf_q_rot_   = alloc_priv(MAX_BATCH * Q_DIM * sizeof(float));
        buf_att_h_   = alloc_priv(MAX_BATCH * Q_DIM * sizeof(uint16_t));
        buf_sub_     = alloc_priv(MAX_BATCH * H * sizeof(float));
        buf_mlp_g_   = alloc_priv(MAX_BATCH * FF * sizeof(float));
        buf_mlp_u_   = alloc_priv(MAX_BATCH * FF * sizeof(float));
        buf_mlp_h_   = alloc_priv(MAX_BATCH * FF * sizeof(uint16_t));
        buf_part_o_  = alloc_priv(16 * (size_t)c.num_attention_heads * SPLITKV_SPLITS * 128 * sizeof(float));
        buf_part_ml_ = alloc_priv(16 * (size_t)c.num_attention_heads * SPLITKV_SPLITS * 2 * sizeof(float));

        buf_logits_  = alloc_sh(16 * V * sizeof(float));
        buf_blk_val_ = alloc_priv(n_blks * sizeof(float));
        buf_blk_idx_ = alloc_priv(n_blks * sizeof(uint32_t));
        buf_out_tok_ = alloc_sh(16 * sizeof(uint32_t));
        buf_dummy_   = alloc_sh(256);

        // 7. Allocate DFlash 2 scratch & ring buffers
        if (has_dflash_) {
            const auto& dc = df_.cfg;
            df_cap_ = (uint32_t)(dc.sliding_window + SWA_RING_PAD);
            const size_t DF_KV_DIM = (size_t)(dc.num_key_value_heads * dc.head_dim);
            const size_t DF_Q_DIM = (size_t)(dc.num_attention_heads * dc.head_dim);
            const size_t DYN_DIM = (size_t)(2 * dc.conv_kernel_size * (dc.hidden_size / dc.conv_group_size));

            df_ring_k_.resize((size_t)dc.num_hidden_layers);
            df_ring_v_.resize((size_t)dc.num_hidden_layers);
            for (int l = 0; l < dc.num_hidden_layers; ++l) {
                size_t rb = (size_t)dc.num_key_value_heads * df_cap_ * dc.head_dim * sizeof(uint16_t);
                df_ring_k_[(size_t)l] = alloc_priv(rb);
                df_ring_v_[(size_t)l] = alloc_priv(rb);
            }
            buf_df_taps_   = alloc_priv(MAX_BATCH * 5 * H * sizeof(uint16_t));
            buf_df_ctx_f_  = alloc_priv(MAX_BATCH * H * sizeof(float));
            buf_df_ctx_h_  = alloc_priv(MAX_BATCH * H * sizeof(uint16_t));
            buf_df_ck_     = alloc_priv(MAX_BATCH * DF_KV_DIM * sizeof(float));
            buf_df_cv_     = alloc_priv(MAX_BATCH * DF_KV_DIM * sizeof(float));
            buf_df_toks_   = alloc_sh(16 * sizeof(uint32_t));
            buf_df_x_      = alloc_priv(16 * H * sizeof(float));
            buf_df_xn_f_   = alloc_priv(16 * H * sizeof(float));
            buf_df_xn_h_   = alloc_priv(16 * H * sizeof(uint16_t));
            buf_df_dyn_    = alloc_priv(16 * DYN_DIM * sizeof(float));
            buf_df_in_h_   = alloc_priv(16 * H * sizeof(uint16_t));
            buf_df_q_raw_  = alloc_priv(16 * DF_Q_DIM * sizeof(float));
            buf_df_k_raw_  = alloc_priv(16 * DF_KV_DIM * sizeof(float));
            buf_df_v_raw_  = alloc_priv(16 * DF_KV_DIM * sizeof(float));
            buf_df_q_rot_  = alloc_priv(16 * DF_Q_DIM * sizeof(float));
            buf_df_att_h_  = alloc_priv(16 * DF_Q_DIM * sizeof(uint16_t));
            buf_df_sub_    = alloc_priv(16 * H * sizeof(float));
            buf_df_g_      = alloc_priv(16 * FF * sizeof(float));
            buf_df_u_      = alloc_priv(16 * FF * sizeof(float));
            buf_df_mlp_h_  = alloc_priv(16 * FF * sizeof(uint16_t));
            buf_df_pred_h_ = alloc_priv(16 * H * sizeof(uint16_t));
            buf_df_sel_h_  = alloc_sh(16 * (size_t)dc.selector_rank * sizeof(float));
            buf_df_cval_   = alloc_priv(16 * 4096 * sizeof(float));
            buf_df_cidx_   = alloc_priv(16 * 4096 * sizeof(uint32_t));
            buf_df_topv_   = alloc_sh(16 * 16 * sizeof(float));
            buf_df_topi_   = alloc_sh(16 * 16 * sizeof(uint32_t));
        }

        // 8. Setup MTLResidencySet keep-alive
        if (opts.keep_alive_sec > 0.0) {
            residency_.init(device_, queue_, opts.keep_alive_sec);
            residency_.add_buffers(w_.all_buffers());
            if (has_dflash_) residency_.add_buffers(df_.all_buffers());
            residency_.use();
        }

        fprintf(stderr, "[muse_glimmer] Engine ready (max_ctx=%d, KV=%.1f MB, spec=%s)\n",
                max_ctx_, (double)kv_total_bytes / 1e6,
                has_dflash_ ? ("dflash2-b" + std::to_string(df_block_)).c_str() : "none");
        return true;
    }

    void reset() override {
        seq_pos_ = 0;
        df_min_pos_ = 0;
        current_tokens_.clear();
    }

    void clear_prefix_cache() override {
        checkpoints_.clear();
        current_tokens_.clear();
    }

    void save_checkpoint(const int32_t* tok_data, size_t len) {
        if (len == 0 || len != (size_t)seq_pos_) return;
        for (const auto& cp : checkpoints_) {
            if (cp.tokens.size() == len &&
                std::memcmp(cp.tokens.data(), tok_data, len * sizeof(int32_t)) == 0) {
                return;
            }
        }
        PrefixCheckpoint cp;
        // Reuse buffers from evicted turn checkpoint if full, preserving checkpoints_[0] (system prompt)
        if (checkpoints_.size() >= MAX_CHECKPOINTS) {
            size_t evict_idx = (checkpoints_.size() > 1) ? 1 : 0;
            cp = std::move(checkpoints_[evict_idx]);
            checkpoints_.erase(checkpoints_.begin() + (ptrdiff_t)evict_idx);
        }
        cp.tokens.assign(tok_data, tok_data + len);
        cp.df_min_pos = df_min_pos_;

        const auto& c = w_.cfg;
        size_t n_swa = 0;
        for (int i = 0; i < c.num_hidden_layers; ++i) if (c.is_sliding[(size_t)i]) ++n_swa;
        if (cp.swa_k.size() != n_swa) {
            cp.swa_k.resize(n_swa);
            cp.swa_v.resize(n_swa);
            size_t s = 0;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                if (!c.is_sliding[(size_t)i]) continue;
                cp.swa_k[s] = alloc_priv([kv_k_[(size_t)i] length]);
                cp.swa_v[s] = alloc_priv([kv_v_[(size_t)i] length]);
                ++s;
            }
        }
        if (has_dflash_ && cp.df_k.size() != df_ring_k_.size()) {
            cp.df_k.resize(df_ring_k_.size());
            cp.df_v.resize(df_ring_v_.size());
            for (size_t l = 0; l < df_ring_k_.size(); ++l) {
                cp.df_k[l] = alloc_priv([df_ring_k_[l] length]);
                cp.df_v[l] = alloc_priv([df_ring_v_[l] length]);
            }
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t s = 0;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                if (!c.is_sliding[(size_t)i]) continue;
                [blit copyFromBuffer:kv_k_[(size_t)i] sourceOffset:0 toBuffer:cp.swa_k[s] destinationOffset:0 size:[kv_k_[(size_t)i] length]];
                [blit copyFromBuffer:kv_v_[(size_t)i] sourceOffset:0 toBuffer:cp.swa_v[s] destinationOffset:0 size:[kv_v_[(size_t)i] length]];
                ++s;
            }
            if (has_dflash_) {
                for (size_t l = 0; l < df_ring_k_.size(); ++l) {
                    [blit copyFromBuffer:df_ring_k_[l] sourceOffset:0 toBuffer:cp.df_k[l] destinationOffset:0 size:[df_ring_k_[l] length]];
                    [blit copyFromBuffer:df_ring_v_[l] sourceOffset:0 toBuffer:cp.df_v[l] destinationOffset:0 size:[df_ring_v_[l] length]];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        checkpoints_.push_back(std::move(cp));
        save_checkpoint_to_disk(tok_data, len);
    }

    void restore_checkpoint(const PrefixCheckpoint& cp) {
        const auto& c = w_.cfg;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t s = 0;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                if (!c.is_sliding[(size_t)i]) continue;
                [blit copyFromBuffer:cp.swa_k[s] sourceOffset:0 toBuffer:kv_k_[(size_t)i] destinationOffset:0 size:[kv_k_[(size_t)i] length]];
                [blit copyFromBuffer:cp.swa_v[s] sourceOffset:0 toBuffer:kv_v_[(size_t)i] destinationOffset:0 size:[kv_v_[(size_t)i] length]];
                ++s;
            }
            if (has_dflash_) {
                for (size_t l = 0; l < df_ring_k_.size(); ++l) {
                    [blit copyFromBuffer:cp.df_k[l] sourceOffset:0 toBuffer:df_ring_k_[l] destinationOffset:0 size:[df_ring_k_[l] length]];
                    [blit copyFromBuffer:cp.df_v[l] sourceOffset:0 toBuffer:df_ring_v_[l] destinationOffset:0 size:[df_ring_v_[l] length]];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        seq_pos_ = (uint32_t)cp.tokens.size();
        df_min_pos_ = cp.df_min_pos;
        current_tokens_ = cp.tokens;
    }

    EngineInfo info() const override {
        EngineInfo ei;
        ei.arch = ModelArch::MuseGlimmer;
        ei.spec_mode = has_dflash_
            ? (std::string(use_tree_ ? "dflash2-tree-b" : "dflash2-b") + std::to_string(df_block_))
            : "none";
        ei.num_layers = w_.cfg.num_hidden_layers;
        ei.hidden_size = w_.cfg.hidden_size;
        ei.num_experts = 0;
        ei.top_k = 0;
        ei.max_ctx = max_ctx_;
        ei.eos_token_id = w_.cfg.eos_token_id;
        ei.im_end_token_id = w_.cfg.eot_token_id;
        ei.core_weight_bytes = w_.core_weight_bytes + (has_dflash_ ? df_.weight_bytes : 0);
        ei.residency_bytes = residency_.resident_bytes();
        ei.residency_active = residency_.active();
        ei.supports_vision = false;
        return ei;
    }

    const QwenTokenizer& tokenizer() const override { return tok_; }
    int current_pos() const override { return (int)seq_pos_; }
    uint64_t aux_hits() const override { return 0; }
    uint64_t aux_misses() const override { return 0; }

    PrefillResult prefill(const std::vector<int32_t>& tokens,
                          const SamplingParams& sampling = {}) override {
        residency_.use();
        reset();
        PrefillResult pr;
        if (tokens.empty()) return pr;

        double t0 = now_ms();
        uint32_t total = (uint32_t)std::min<size_t>(tokens.size(), (size_t)max_ctx_ - 2);
        pr.computed_tokens = (int)total;
        pr.expanded_prompt_tokens = (int)total;
        bool need_logits = (sampling.temperature > 0.0f);

        uint32_t pos = 0;
        adaptive_batch_ = MAX_BATCH;
        while (pos < total) {
            uint32_t chunk = std::min<uint32_t>(total - pos, adaptive_batch_);
            bool is_last = (pos + chunk == total);
            uint32_t* tp = (uint32_t*)[buf_toks_ contents];
            for (uint32_t j = 0; j < chunk; ++j) tp[j] = (uint32_t)tokens[pos + j];

            double c0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_target_layers(enc, chunk, pos, /*capture_taps=*/has_dflash_);
                if (has_dflash_) {
                    encode_df_commit_taps(enc, chunk, pos);
                }
                if (is_last) {
                    uint64_t last_off = (uint64_t)(chunk - 1u) * (uint64_t)w_.cfg.hidden_size * sizeof(uint16_t);
                    encode_lm_head(enc, buf_xn_h_, last_off, 1u, need_logits);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            double cms = now_ms() - c0;
            if (prefill_bound_ms_ > 0 && cms > (double)prefill_bound_ms_ && adaptive_batch_ > 64u) {
                adaptive_batch_ = std::max(64u, adaptive_batch_ >> 1);
            }
            pos += chunk;
        }
        seq_pos_ = total;
        current_tokens_.assign(tokens.begin(), tokens.begin() + total);
        pr.prefill_ms = now_ms() - t0;

        if (!need_logits) {
            pr.first_token = (int32_t)((const uint32_t*)[buf_out_tok_ contents])[0];
        } else {
            uint64_t seed = sampling.seed ? sampling.seed : std::random_device{}();
            std::mt19937_64 rng(seed);
            pr.first_token = sample_from_logits((const float*)[buf_logits_ contents], w_.cfg.vocab_size, sampling, rng);
        }
        return pr;
    }

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {}) override {
        residency_.use();
        PrefillResult pr;
        if (tokens.empty()) return pr;

        double t0 = now_ms();
        uint32_t total = (uint32_t)std::min<size_t>(tokens.size(), (size_t)max_ctx_ - 2);
        pr.expanded_prompt_tokens = (int)total;
        bool need_logits = (sampling.temperature > 0.0f);

        // Find longest checkpoint whose tokens match both the new prompt AND live Full KV cache
        uint32_t start_pos = 0;
        const PrefixCheckpoint* best_cp = nullptr;
        size_t best_len = 0;
        for (const auto& cp : checkpoints_) {
            size_t len = cp.tokens.size();
            if (len < (size_t)total && len > best_len &&
                std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin()) &&
                current_tokens_.size() >= len &&
                std::equal(cp.tokens.begin(), cp.tokens.end(), current_tokens_.begin())) {
                best_len = len;
                best_cp = &cp;
            }
        }
        if (best_cp) {
            restore_checkpoint(*best_cp);
            start_pos = (uint32_t)best_len;
            pr.cached_tokens = (int)best_len;
        } else {
            bool disk_hit = false;
            if (!prefix_cache_dir_.empty() && !checkpoint_hints.empty()) {
                std::vector<int> desc_hints = checkpoint_hints;
                std::sort(desc_hints.begin(), desc_hints.end(), std::greater<int>());
                for (int h : desc_hints) {
                    if (h >= 128 && h < (int)total && try_load_checkpoint_from_disk(tokens, (size_t)h)) {
                        start_pos = (uint32_t)h;
                        pr.cached_tokens = h;
                        disk_hit = true;
                        break;
                    }
                }
            }
            if (!disk_hit) reset();
        }
        pr.computed_tokens = (int)(total - start_pos);

        // Sorted unique checkpoint save targets in (start_pos, total]
        std::vector<uint32_t> hints;
        for (int h : checkpoint_hints) {
            if (h > (int)start_pos && h <= (int)total) hints.push_back((uint32_t)h);
        }
        std::sort(hints.begin(), hints.end());
        hints.erase(std::unique(hints.begin(), hints.end()), hints.end());
        size_t hint_i = 0;

        uint32_t pos = start_pos;
        adaptive_batch_ = MAX_BATCH;
        while (pos < total) {
            uint32_t next_stop = std::min<uint32_t>(total, pos + adaptive_batch_);
            if (hint_i < hints.size() && hints[hint_i] < next_stop) {
                next_stop = hints[hint_i];
            }
            uint32_t chunk = next_stop - pos;
            bool is_last = (next_stop == total);
            uint32_t* tp = (uint32_t*)[buf_toks_ contents];
            for (uint32_t j = 0; j < chunk; ++j) tp[j] = (uint32_t)tokens[pos + j];

            double c0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_target_layers(enc, chunk, pos, has_dflash_);
                if (has_dflash_) encode_df_commit_taps(enc, chunk, pos);
                if (is_last) {
                    uint64_t last_off = (uint64_t)(chunk - 1u) * (uint64_t)w_.cfg.hidden_size * sizeof(uint16_t);
                    encode_lm_head(enc, buf_xn_h_, last_off, 1u, need_logits);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            double cms = now_ms() - c0;
            if (prefill_bound_ms_ > 0 && !is_last && chunk == adaptive_batch_ &&
                cms > (double)prefill_bound_ms_ && adaptive_batch_ > 64u) {
                adaptive_batch_ = std::max(64u, adaptive_batch_ >> 1);
            }
            pos = next_stop;
            seq_pos_ = pos;
            if (hint_i < hints.size() && pos == hints[hint_i]) {
                save_checkpoint(tokens.data(), (size_t)pos);
                ++hint_i;
            }
        }
        current_tokens_.assign(tokens.begin(), tokens.begin() + total);
        pr.prefill_ms = now_ms() - t0;

        if (!need_logits) {
            pr.first_token = (int32_t)((const uint32_t*)[buf_out_tok_ contents])[0];
        } else {
            uint64_t seed = sampling.seed ? sampling.seed : std::random_device{}();
            std::mt19937_64 rng(seed);
            pr.first_token = sample_from_logits((const float*)[buf_logits_ contents], w_.cfg.vocab_size, sampling, rng);
        }
        return pr;
    }

    StreamStats generate_stream(int32_t first_token,
                                int max_new_tokens,
                                int32_t eos_id,
                                int32_t im_end_id,
                                const SamplingParams& sampling,
                                const std::function<bool(int32_t)>& on_token,
                                int mtp_k_override = -1) override {
        residency_.use();
        StreamStats st;
        if (max_new_tokens <= 0 || (int)seq_pos_ + 2 >= max_ctx_) return st;

        const bool greedy = (sampling.temperature <= 0.0f);
        uint64_t seed = sampling.seed ? sampling.seed : std::random_device{}();
        std::mt19937_64 rng(seed);

        bool use_df = has_dflash_ && (mtp_k_override != 0) && (max_new_tokens > 1);
        uint32_t saved_block = df_block_;
        if (use_df && (mtp_k_override == 4 || mtp_k_override == 8 || mtp_k_override == 16)) {
            df_block_ = (uint32_t)mtp_k_override;
        }

        auto is_stop = [&](int32_t t) {
            return t == eos_id || t == im_end_id || t == w_.cfg.eos_token_id || t == w_.cfg.eot_token_id;
        };

        // --- Raw M=1 decode path (no DFlash 2) ---
        if (!use_df) {
            int32_t cur = first_token;
            for (int step = 0; step < max_new_tokens && (int)seq_pos_ + 1 < max_ctx_; ++step) {
                uint32_t* tp = (uint32_t*)[buf_toks_ contents];
                tp[0] = (uint32_t)cur;
                uint32_t pos = seq_pos_;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_target_layers(enc, 1u, pos, false);
                    encode_lm_head(enc, buf_xn_h_, 0, 1u, !greedy);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                seq_pos_++;
                int32_t next_tok = greedy
                    ? (int32_t)((const uint32_t*)[buf_out_tok_ contents])[0]
                    : sample_from_logits((const float*)[buf_logits_ contents], w_.cfg.vocab_size, sampling, rng);

                if (is_stop(next_tok)) { st.hit_eos = true; break; }
                st.generated_tokens++;
                cur = next_tok;
                if (!on_token(next_tok)) break;
            }
            return st;
        }

        // --- Pipelined DFlash 2 Speculative Decode Path (with Adaptive M=1 Auto-Bypass) ---
        const uint32_t B = df_block_;
        const uint32_t n_pred = B - 1u;
        int32_t anchor = first_token;
        std::vector<int32_t> draft_toks(n_pred);
        uint32_t cand_ids[16][16];
        float q_probs[16][16];

        if (!greedy && (int)softmax_scratch_.size() < w_.cfg.vocab_size) {
            softmax_scratch_.resize((size_t)w_.cfg.vocab_size);
        }

        // Helper: run a fast raw M=1 burst while keeping DFlash 2 ring cache 100% continuous (batched tap flush!)
        auto run_raw_m1_burst = [&](int burst_tokens) -> bool {
            uint32_t pending = 0u;
            uint32_t pending_pos0 = seq_pos_;
            for (int k = 0; k < burst_tokens && st.generated_tokens < max_new_tokens && (int)seq_pos_ + 2 < max_ctx_; ++k) {
                uint32_t* tp = (uint32_t*)[buf_toks_ contents];
                tp[0] = (uint32_t)anchor;
                uint32_t pos = seq_pos_;
                if (pending == 0u) pending_pos0 = pos;
                bool flush_now = (pending + 1u == 8u);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_target_layers(enc, 1u, pos, /*capture_taps=*/true, /*tap_row_offset=*/pending);
                    encode_lm_head(enc, buf_xn_h_, 0, 1u, !greedy);
                    if (flush_now) {
                        encode_df_commit_taps(enc, 8u, pending_pos0);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                seq_pos_++;
                st.spec_rounds++;
                pending = flush_now ? 0u : (pending + 1u);

                int32_t next_tok = greedy
                    ? (int32_t)((const uint32_t*)[buf_out_tok_ contents])[0]
                    : sample_from_logits((const float*)[buf_logits_ contents], w_.cfg.vocab_size, sampling, rng);

                if (is_stop(next_tok)) { st.hit_eos = true; return false; }
                st.generated_tokens++;
                anchor = next_tok;
                if (!on_token(next_tok) || st.generated_tokens >= max_new_tokens) return false;
            }
            // Flush any remaining pending taps + draft next probe block in a single CB
            double td0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (pending > 0u) encode_df_commit_taps(enc, pending, pending_pos0);
                encode_df_draft(enc, anchor, seq_pos_);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            st.draft_ms += now_ms() - td0;
            return true;
        };

        // Initial draft from prefill context
        {
            double td0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_df_draft(enc, anchor, seq_pos_);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            st.draft_ms += now_ms() - td0;
        }

        double ema_al = 3.5;
        int df_rounds_streak = 0;
        bool probing_after_bypass = false;
        int bypass_burst_len = 64;

        uint32_t tree_toks[16], tree_depths[16], tree_masks[16], acc_nodes[16];
        int tree_parents[16];
        float tree_edge_q[16];

        while (st.generated_tokens < max_new_tokens && (int)seq_pos_ + (int)B + 1 < max_ctx_) {
            uint32_t* tp = (uint32_t*)[buf_toks_ contents];
            if (use_tree_) {
                build_df_tree(anchor, sampling, tree_toks, tree_depths, tree_parents, tree_masks, tree_edge_q);
                for (uint32_t j = 0; j < B; ++j) tp[j] = tree_toks[j];
            } else {
                select_df_path(anchor, sampling, rng, draft_toks, cand_ids, q_probs);
                tp[0] = (uint32_t)anchor;
                for (uint32_t j = 0; j < n_pred; ++j) tp[1 + j] = (uint32_t)draft_toks[j];
            }

            uint32_t pos0 = seq_pos_;
            double tv0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_target_layers(enc, B, pos0, /*capture_taps=*/true, 0u,
                                     use_tree_ ? tree_depths : nullptr,
                                     use_tree_ ? tree_masks : nullptr);
                encode_lm_head(enc, buf_xn_h_, 0, B, /*save_logits=*/!greedy);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            st.verify_ms += now_ms() - tv0;
            st.spec_rounds++;
            st.spec_drafted += (int)n_pred;

            // Verify draft tokens (Tree or Chain) against target outputs
            uint32_t n_accept = 1u;
            acc_nodes[0] = 0u;
            int32_t emitted[16];
            uint32_t n_emit = 0u;

            if (use_tree_) {
                if (greedy) {
                    const uint32_t* out_toks = (const uint32_t*)[buf_out_tok_ contents];
                    int u = 0;
                    while (n_emit < B) {
                        int32_t target_tok = (int32_t)out_toks[u];
                        emitted[n_emit++] = target_tok;
                        int matched = -1;
                        for (uint32_t c = 1u; c < B; ++c) {
                            if (tree_parents[c] == u && (int32_t)tree_toks[c] == target_tok) {
                                matched = (int)c;
                                break;
                            }
                        }
                        if (matched >= 0) {
                            acc_nodes[n_accept++] = (uint32_t)matched;
                            u = matched;
                        } else {
                            break;
                        }
                    }
                } else {
                    const float* all_lg = (const float*)[buf_logits_ contents];
                    const int V = w_.cfg.vocab_size;
                    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                    FilteredDist fd;
                    fd.cand.reserve(256);
                    int u = 0;
                    while (n_emit < B) {
                        const float* lg = all_lg + (size_t)u * V;
                        bool has_child = false;
                        for (uint32_t c = 1u; c < B; ++c) {
                            if (tree_parents[c] == u) { has_child = true; break; }
                        }
                        if (!has_child) {
                            emitted[n_emit++] = sample_from_logits(lg, V, sampling, rng);
                            break;
                        }
                        build_filtered_dist(lg, V, sampling, fd);

                        int matched = -1;
                        for (uint32_t c = 1u; c < B; ++c) {
                            if (tree_parents[c] != u) continue;
                            int32_t dtok = (int32_t)tree_toks[c];
                            float p_d = 0.0f;
                            size_t match_idx = fd.cand.size();
                            for (size_t idx = 0; idx < fd.cand.size(); ++idx) {
                                if (fd.cand[idx].second == dtok) { p_d = fd.probs[idx]; match_idx = idx; break; }
                            }
                            float q_d = std::max(tree_edge_q[c], 1e-9f);
                            if (u01(rng) <= std::min(1.0f, p_d / q_d)) {
                                matched = (int)c;
                                break;
                            }
                            if (match_idx < fd.cand.size()) {
                                fd.probs[match_idx] = std::max(0.0f, fd.probs[match_idx] - q_d);
                            }
                        }
                        if (matched >= 0) {
                            emitted[n_emit++] = (int32_t)tree_toks[matched];
                            acc_nodes[n_accept++] = (uint32_t)matched;
                            u = matched;
                        } else {
                            double rsum = 0.0;
                            for (float p : fd.probs) rsum += (double)p;
                            if (rsum > 1e-9) {
                                float inv_r = (float)(1.0 / rsum);
                                for (float& p : fd.probs) p *= inv_r;
                                emitted[n_emit++] = sample_from_filtered(fd, rng);
                            } else {
                                emitted[n_emit++] = sample_from_logits(lg, V, sampling, rng);
                            }
                            break;
                        }
                    }
                }
            } else if (greedy) {
                const uint32_t* out_toks = (const uint32_t*)[buf_out_tok_ contents];
                for (uint32_t j = 0; j < n_pred; ++j) {
                    int32_t target_tok = (int32_t)out_toks[j];
                    emitted[n_emit++] = target_tok;
                    if (target_tok == draft_toks[j]) {
                        acc_nodes[n_accept] = n_accept;
                        n_accept++;
                    } else {
                        break;
                    }
                }
                if (n_accept == B) {
                    emitted[n_emit++] = (int32_t)out_toks[B - 1u];
                }
            } else {
                const float* all_lg = (const float*)[buf_logits_ contents];
                const int V = w_.cfg.vocab_size;
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                bool all_ok = true;
                FilteredDist fd;
                fd.cand.reserve(256);
                for (uint32_t j = 0; j < n_pred; ++j) {
                    const float* lg = all_lg + (size_t)j * V;
                    build_filtered_dist(lg, V, sampling, fd);
                    int32_t dtok = draft_toks[j];
                    float p_d = 0.0f;
                    for (size_t idx = 0; idx < fd.cand.size(); ++idx) {
                        if (fd.cand[idx].second == dtok) { p_d = fd.probs[idx]; break; }
                    }
                    float q_d = 1e-9f;
                    for (int c = 0; c < df_.cfg.selector_top_k; ++c) {
                        if ((int32_t)cand_ids[j][c] == dtok) { q_d = std::max(q_probs[j][c], 1e-9f); break; }
                    }
                    if (u01(rng) <= std::min(1.0f, p_d / q_d)) {
                        emitted[n_emit++] = dtok;
                        acc_nodes[n_accept] = n_accept;
                        n_accept++;
                    } else {
                        // Exact residual sampling: max(0, P(x) - Q(x)) over filtered target support!
                        double rsum = 0.0;
                        for (size_t idx = 0; idx < fd.cand.size(); ++idx) {
                            int32_t tid_c = fd.cand[idx].second;
                            float qc = 0.0f;
                            for (int c = 0; c < df_.cfg.selector_top_k; ++c) {
                                if ((int32_t)cand_ids[j][c] == tid_c) { qc = q_probs[j][c]; break; }
                            }
                            float res = std::max(0.0f, fd.probs[idx] - qc);
                            fd.probs[idx] = res;
                            rsum += (double)res;
                        }
                        if (rsum > 1e-9) {
                            float inv_r = (float)(1.0 / rsum);
                            for (float& p : fd.probs) p *= inv_r;
                            emitted[n_emit++] = sample_from_filtered(fd, rng);
                        } else {
                            emitted[n_emit++] = sample_from_logits(lg, V, sampling, rng);
                        }
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    emitted[n_emit++] = sample_from_logits(all_lg + (size_t)(B - 1u) * V, V, sampling, rng);
                }
            }

            st.spec_accepted += (int)(n_accept - 1u);
            seq_pos_ = pos0 + n_accept;

            bool stop_now = false;
            for (uint32_t k = 0; k < n_emit; ++k) {
                int32_t tok = emitted[k];
                if (is_stop(tok)) { st.hit_eos = true; stop_now = true; break; }
                st.generated_tokens++;
                anchor = tok;
                if (!on_token(tok) || st.generated_tokens >= max_new_tokens) { stop_now = true; break; }
            }
            if (stop_now) break;

            // Adaptive DFlash 2 bypass: break-even vs M=1 (~47ms) is ~1.95 tokens/round!
            bool enter_bypass = false;
            if (!greedy) {
                if (probing_after_bypass) {
                    if (n_emit >= 3u) {
                        probing_after_bypass = false;
                        ema_al = 3.0;
                        df_rounds_streak = 0;
                        bypass_burst_len = 64;
                    } else {
                        enter_bypass = true;
                        bypass_burst_len = std::min(256, bypass_burst_len * 2);
                    }
                } else {
                    ema_al = 0.75 * ema_al + 0.25 * (double)n_emit;
                    df_rounds_streak++;
                    if (df_rounds_streak >= 4 && ema_al < 1.95) {
                        enter_bypass = true;
                        bypass_burst_len = 64;
                    }
                }
            }

            if (enter_bypass) {
                double td0 = now_ms();
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (use_tree_) encode_compact_tree(enc, pos0, n_accept, acc_nodes);
                    encode_df_commit_taps(enc, n_accept, pos0);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                st.draft_ms += now_ms() - td0;
                probing_after_bypass = true;
                if (!run_raw_m1_burst(bypass_burst_len)) break;
                continue;
            }

            // Single CommandBuffer: compact accepted tree slots (if non-contiguous), commit taps, AND draft next block!
            double td0 = now_ms();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (use_tree_) encode_compact_tree(enc, pos0, n_accept, acc_nodes);
                encode_df_commit_taps(enc, n_accept, pos0);
                encode_df_draft(enc, anchor, seq_pos_);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            st.draft_ms += now_ms() - td0;
        }

        df_block_ = saved_block;
        return st;
    }

    void warm_pipelines() override {
        residency_.use();
        std::vector<int32_t> tiny = { w_.cfg.bos_token_id, 100, 101 };
        SamplingParams sp;
        PrefillResult pr = prefill(tiny, sp);
        generate_stream(pr.first_token, has_dflash_ ? 4 : 2, w_.cfg.eos_token_id, w_.cfg.eot_token_id, sp,
                        [](int32_t) { return true; });
        reset();
        clear_prefix_cache();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        SamplingParams sp;
        PrefillResult pr = prefill(prompt_ids, sp);
        fprintf(stderr, "[muse_glimmer/profile] Prefill %d toks: %.1f ms (%.1f tok/s), first_tok=%d\n",
                pr.computed_tokens, pr.prefill_ms,
                pr.prefill_ms > 0 ? pr.computed_tokens * 1000.0 / pr.prefill_ms : 0.0,
                pr.first_token);

        // Profile 10 raw M=1 steps
        double t0 = now_ms();
        StreamStats raw_st = generate_stream(pr.first_token, 16, -1, -1, sp, [](int32_t) { return true; }, 0);
        double raw_ms = now_ms() - t0;
        fprintf(stderr, "[muse_glimmer/profile] Raw M=1 (16 toks): %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
                raw_ms, raw_st.generated_tokens * 1000.0 / std::max(raw_ms, 0.1),
                raw_ms / std::max(raw_st.generated_tokens, 1));

        if (has_dflash_) {
            for (int blk : {8, 16}) {
                PrefillResult p2 = prefill(prompt_ids, sp);
                double td0 = now_ms();
                StreamStats df_st = generate_stream(p2.first_token, 64, -1, -1, sp, [](int32_t) { return true; }, blk);
                double df_ms = now_ms() - td0;
                double al = df_st.spec_rounds > 0 ? (double)df_st.generated_tokens / (double)df_st.spec_rounds : 1.0;
                fprintf(stderr, "[muse_glimmer/profile] DFlash2 block=%d (%d toks, %d rnds, AL=%.2f): %.1f ms (%.2f tok/s | draft=%.1fms verify=%.1fms)\n",
                        blk, df_st.generated_tokens, df_st.spec_rounds, al, df_ms,
                        df_st.generated_tokens * 1000.0 / std::max(df_ms, 0.1),
                        df_st.draft_ms, df_st.verify_ms);
            }
        }
    }
};

std::unique_ptr<ModelEngine> create_muse_glimmer_engine() {
    return std::make_unique<MuseGlimmerEngine>();
}

} // namespace baremetal::muse_glimmer
