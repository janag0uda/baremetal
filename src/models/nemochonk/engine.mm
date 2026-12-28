#import "engine.hpp"
#import "weights.hpp"
#import "../../core/residency.hpp"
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
#include <string>
#include <vector>

namespace baremetal::nemochonk {
using baremetal::EngineInfo;
using baremetal::LoadOptions;
using baremetal::ModelArch;
using baremetal::ModelEngine;
using baremetal::PrefillResult;
using baremetal::QwenTokenizer;
using baremetal::SamplingParams;
using baremetal::StreamStats;

namespace {

static constexpr int MAX_BATCH = 256;
static constexpr int MAX_MTP_M = 8; // supports up to mtp_k=7 (default 2)

struct GDPLayerState {
    id<MTLBuffer> conv_state;  // [3, 16896] FP32
    id<MTLBuffer> ssm_state;   // [24, 64, 128] FP32
    id<MTLBuffer> conv_snaps;  // [MAX_MTP_M, 3, 16896] FP32
    id<MTLBuffer> ssm_snaps;   // [MAX_MTP_M, 24, 64, 128] FP32
};

struct DSALayerState {
    id<MTLBuffer> k_cache;     // [max_seq, 256] FP16
    id<MTLBuffer> v_cache;     // [max_seq, 256] FP16
    id<MTLBuffer> idx_k_cache; // [max_seq, 128] FP16
};

struct PrefixCheckpoint {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> conv_states;
    std::vector<std::vector<float>> ssm_states;
    std::vector<float> last_h; // [3072] for MTP continuity
};

struct SampleOutcome {
    int32_t token = 0;
    float probe_prob = 0.0f;
};

static SampleOutcome sample_from_logits(const float* logits,
                                        int V,
                                        const SamplingParams& sp,
                                        std::mt19937_64& rng,
                                        int32_t exclude_tok = -1,
                                        int32_t probe_tok = -1)
{
    SampleOutcome out;
    if (V <= 0) return out;
    float max_l = -1e30f;
    int best_id = 0;
    for (int i = 0; i < V; ++i) {
        if (i == exclude_tok) continue;
        float v = logits[i];
        if (v > max_l) { max_l = v; best_id = i; }
    }
    if (sp.temperature <= 0.0f) {
        out.token = best_id;
        out.probe_prob = (probe_tok == best_id) ? 1.0f : 0.0f;
        return out;
    }

    float inv_t = 1.0f / sp.temperature;
    float cutoff = max_l - 18.0f * sp.temperature;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        float min_p_cut = max_l + std::log(sp.min_p) * sp.temperature;
        if (min_p_cut > cutoff) cutoff = min_p_cut;
    }

    struct Cand { int32_t id; float val; };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (i == exclude_tok) continue;
        float v = logits[i];
        if (v >= cutoff) cands.push_back({i, v});
    }
    if (cands.empty()) {
        out.token = best_id;
        out.probe_prob = (probe_tok == best_id) ? 1.0f : 0.0f;
        return out;
    }

    int k_limit = (sp.top_k > 0 && sp.top_k < (int)cands.size()) ? sp.top_k : (int)cands.size();
    if (k_limit < (int)cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + k_limit, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.val > b.val; });
        cands.resize((size_t)k_limit);
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.val > b.val; });

    double sum = 0.0;
    for (auto& c : cands) {
        double p = std::exp((double)(c.val - max_l) * (double)inv_t);
        c.val = (float)p;
        sum += p;
    }
    if (sum <= 0.0) {
        out.token = cands[0].id;
        out.probe_prob = (probe_tok == out.token) ? 1.0f : 0.0f;
        return out;
    }

    size_t keep = cands.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        double thresh = (double)sp.top_p * sum;
        keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += (double)cands[i].val;
            keep = i + 1;
            if (cum >= thresh) break;
        }
        sum = cum;
    }

    if (probe_tok >= 0) {
        for (size_t i = 0; i < keep; ++i) {
            if (cands[i].id == probe_tok) {
                out.probe_prob = (float)((double)cands[i].val / sum);
                break;
            }
        }
    }

    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    double acc = 0.0;
    out.token = cands[keep - 1].id;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double)cands[i].val;
        if (r <= acc) { out.token = cands[i].id; break; }
    }
    return out;
}

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

class NemoChonkEngine final : public ModelEngine {
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed_wide_ = nil;
    id<MTLComputePipelineState> pso_embed_single_ = nil;
    id<MTLComputePipelineState> pso_wide_read_norm_ = nil;
    id<MTLComputePipelineState> pso_wide_write_ = nil;
    id<MTLComputePipelineState> pso_rms_norm_ = nil;
    id<MTLComputePipelineState> pso_layer_norm_ = nil;
    id<MTLComputePipelineState> pso_qgemv_q8_ = nil;
    id<MTLComputePipelineState> pso_qgemv_q8_4r_ = nil;
    id<MTLComputePipelineState> pso_qgemv_q8_smallm_ = nil;
    id<MTLComputePipelineState> pso_qgemm_q8_ = nil;
    id<MTLComputePipelineState> pso_qgemm_gdp_qkvg_ = nil;
    id<MTLComputePipelineState> pso_qgemm_dsa_qkv_ = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_ = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_smallm_ = nil;
    id<MTLComputePipelineState> pso_gdp_conv1d_ = nil;
    id<MTLComputePipelineState> pso_gdp_prep_ = nil;
    id<MTLComputePipelineState> pso_gdp_scan_ = nil;
    id<MTLComputePipelineState> pso_gdp_gate_norm_ = nil;
    id<MTLComputePipelineState> pso_dsa_cache_write_ = nil;
    id<MTLComputePipelineState> pso_dsa_attn_dense_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_clear_ = nil;
    id<MTLComputePipelineState> pso_dsa_idx_scores_hist1_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_scan1_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_hist2_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_scan2_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_hist3_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_scan3_ = nil;
    id<MTLComputePipelineState> pso_dsa_topk_collect_ = nil;
    id<MTLComputePipelineState> pso_dsa_attn_sparse_ = nil;
    id<MTLComputePipelineState> pso_moe_router_ = nil;
    id<MTLComputePipelineState> pso_moe_w1_ = nil;
    id<MTLComputePipelineState> pso_moe_w2_ = nil;
    id<MTLComputePipelineState> pso_moe_group_unique_ = nil;
    id<MTLComputePipelineState> pso_moe_w1_grouped_ = nil;
    id<MTLComputePipelineState> pso_moe_w2_grouped_ = nil;
    id<MTLComputePipelineState> pso_moe_w2_reduce_norm_ = nil;
    id<MTLComputePipelineState> pso_mtp_concat_ = nil;
    id<MTLComputePipelineState> pso_vec_add_ = nil;
    id<MTLComputePipelineState> pso_argmax1_ = nil;
    id<MTLComputePipelineState> pso_argmax2_ = nil;
    id<MTLComputePipelineState> pso_lm_head_m1_ = nil;
    id<MTLComputePipelineState> pso_lm_head_smallm_ = nil;
    id<MTLComputePipelineState> pso_lm_head_stage2_ = nil;

    ModelWeights w_;
    QwenTokenizer tok_;
    MetalResidency residency_;

    int max_ctx_ = 8192;
    int pos_ = 0;
    int mtp_pos_ = 0;
    int mtp_k_ = 2;
    int prefill_bound_ms_ = 2000;
    bool mtp_enabled_ = false;

    // Per-layer persistent states
    std::vector<int> gdp_idx_for_layer_; // -1 if DSA
    std::vector<int> dsa_idx_for_layer_; // -1 if GDP
    std::vector<GDPLayerState> gdp_states_;
    std::vector<DSALayerState> dsa_states_;
    DSALayerState mtp_dsa_state_{};

    // Scratch buffers (sized for MAX_BATCH)
    id<MTLBuffer> tok_ids_buf_ = nil;       // [MAX_BATCH] int
    id<MTLBuffer> streams_buf_ = nil;       // [MAX_BATCH, 3, 3072] f32
    id<MTLBuffer> x_h_buf_ = nil;           // [MAX_BATCH, 3072] f16
    id<MTLBuffer> x_f_buf_ = nil;           // [MAX_BATCH, 3072] f32
    id<MTLBuffer> shortcut_h_buf_ = nil;    // [MAX_BATCH, 3072] f16
    id<MTLBuffer> delta_f_buf_ = nil;       // [MAX_BATCH, 3072] f32

    // GDP scratch
    id<MTLBuffer> qkv_raw_buf_ = nil;       // [MAX_BATCH, 16896] f32
    id<MTLBuffer> gdp_mixed_buf_ = nil;     // [MAX_BATCH, 16896] f32
    id<MTLBuffer> gdp_gate_buf_ = nil;      // [MAX_BATCH, 1536] f32
    id<MTLBuffer> gdp_decay_buf_ = nil;     // [MAX_BATCH, 24] f32
    id<MTLBuffer> gdp_beta_raw_buf_ = nil;  // [MAX_BATCH, 72] f32
    id<MTLBuffer> gdp_g_buf_ = nil;         // [MAX_BATCH, 24] f32
    id<MTLBuffer> gdp_beta_buf_ = nil;      // [MAX_BATCH, 72] f32
    id<MTLBuffer> gdp_y_buf_ = nil;         // [MAX_BATCH, 1536] f32
    id<MTLBuffer> gdp_norm_h_buf_ = nil;    // [MAX_BATCH, 1536] f16

    // DSA scratch
    id<MTLBuffer> dsa_q_h_buf_ = nil;       // [MAX_BATCH, 4096] f16
    id<MTLBuffer> dsa_k_h_buf_ = nil;       // [MAX_BATCH, 256] f16
    id<MTLBuffer> dsa_v_h_buf_ = nil;       // [MAX_BATCH, 256] f16
    id<MTLBuffer> dsa_out_h_buf_ = nil;     // [MAX_BATCH, 4096] f16
    id<MTLBuffer> idx_k_raw_buf_ = nil;     // [MAX_BATCH, 128] f32
    id<MTLBuffer> idx_k_h_buf_ = nil;       // [MAX_BATCH, 128] f16
    id<MTLBuffer> idx_qn_h_buf_ = nil;      // [MAX_BATCH, 3072] f16
    id<MTLBuffer> idx_q_h_buf_ = nil;       // [MAX_BATCH, 512] f16
    id<MTLBuffer> idx_w_f_buf_ = nil;       // [MAX_BATCH, 4] f32
    id<MTLBuffer> idx_keys_buf_ = nil;      // [MAX_BATCH, max_ctx] uint32 (lazy allocated when > 2048!)
    id<MTLBuffer> idx_hist1_buf_ = nil;     // [MAX_BATCH, 2048] uint32
    id<MTLBuffer> idx_hist2_buf_ = nil;     // [MAX_BATCH, 2048] uint32
    id<MTLBuffer> idx_hist3_buf_ = nil;     // [MAX_BATCH, 1024] uint32
    id<MTLBuffer> idx_state_buf_ = nil;     // [MAX_BATCH, 64B] DsaTopkState
    id<MTLBuffer> idx_topk_buf_ = nil;      // [MAX_BATCH, 2048] uint32

    // Dense / LatentMoE scratch
    id<MTLBuffer> dense_mid_h_buf_ = nil;   // [MAX_BATCH, 12288] f16
    id<MTLBuffer> shared_mid_h_buf_ = nil;  // [MAX_BATCH, 4096] f16
    id<MTLBuffer> router_logits_buf_ = nil; // [MAX_BATCH, 512] f32
    id<MTLBuffer> exp_idx_buf_ = nil;       // [MAX_BATCH, 10] uint32
    id<MTLBuffer> exp_scores_buf_ = nil;    // [MAX_BATCH, 10] f32
    id<MTLBuffer> latent_h_buf_ = nil;      // [MAX_BATCH, 768] f16
    id<MTLBuffer> moe_mid_h_buf_ = nil;     // [MAX_BATCH, 10, 4096] f16
    id<MTLBuffer> moe_tiles_buf_ = nil;     // [80] NcUniqueExp8
    id<MTLBuffer> moe_ind_w1_buf_ = nil;    // [3] uint32 indirect args
    id<MTLBuffer> moe_ind_w2_buf_ = nil;    // [3] uint32 indirect args
    id<MTLBuffer> moe_w2_part_buf_ = nil;   // [8, 10, 768] f32
    id<MTLBuffer> routed_lat_f_buf_ = nil;  // [MAX_BATCH, 768] f32
    id<MTLBuffer> routed_lat_h_buf_ = nil;  // [MAX_BATCH, 768] f16

    // MTP scratch
    id<MTLBuffer> mtp_emb_f_buf_ = nil;     // [MAX_BATCH, 3072] f32
    id<MTLBuffer> mtp_hid_f_buf_ = nil;     // [MAX_BATCH, 3072] f32
    id<MTLBuffer> mtp_cat_h_buf_ = nil;     // [MAX_BATCH, 6144] f16
    id<MTLBuffer> mtp_x_f_buf_ = nil;       // [MAX_BATCH, 3072] f32
    id<MTLBuffer> mtp_out_f_buf_ = nil;     // [MAX_BATCH, 3072] f32
    id<MTLBuffer> mtp_out_h_buf_ = nil;     // [MAX_BATCH, 3072] f16
    id<MTLBuffer> last_h_buf_ = nil;        // [3072] f32 (last committed main hidden state)
    id<MTLBuffer> verify_toks_buf_ = nil;   // [MAX_MTP_M] int32 (cur_tok + GPU-written draft_toks!)
    id<MTLBuffer> prev_draft_toks_buf_ = nil; // [MAX_MTP_M] int32 (for deferred MTP catch-up)
    id<MTLBuffer> verify_h_save_buf_ = nil; // [MAX_MTP_M, 3072] f32 (saved main hidden states for next round)

    // Logits & argmax
    id<MTLBuffer> logits_buf_ = nil;        // [MAX_MTP_M, vocab_size] f32
    id<MTLBuffer> argmax_v_buf_ = nil;      // [MAX_MTP_M, 256] f32
    id<MTLBuffer> argmax_i_buf_ = nil;      // [MAX_MTP_M, 256] int
    id<MTLBuffer> argmax_out_buf_ = nil;    // [MAX_MTP_M] int
    id<MTLBuffer> lm_blk_v_buf_ = nil;      // max(ceil(V/8), MAX_MTP_M * ceil(V/32)) f32
    id<MTLBuffer> lm_blk_i_buf_ = nil;      // max(ceil(V/8), MAX_MTP_M * ceil(V/32)) int

    // Prefix cache (up to 4 checkpoints for multi-turn chat)
    std::vector<int32_t> current_tokens_;
    std::vector<PrefixCheckpoint> checkpoints_;

    id<MTLBuffer> alloc_shared(size_t bytes) {
        return [device_ newBufferWithLength:std::max<size_t>(bytes, 256)
                                    options:MTLResourceStorageModeShared];
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "[nemochonk] Missing Metal kernel function: %s\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> p = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "[nemochonk] PSO compile failed for %s: %s\n", name,
                    [[err localizedDescription] UTF8String]);
        }
        return p;
    }

    void ensure_indexer_buffers() {
        if (!idx_keys_buf_) {
            idx_keys_buf_  = alloc_shared((size_t)MAX_BATCH * (size_t)max_ctx_ * sizeof(uint32_t));
            idx_hist1_buf_ = alloc_shared((size_t)MAX_BATCH * 2048 * sizeof(uint32_t));
            idx_hist2_buf_ = alloc_shared((size_t)MAX_BATCH * 2048 * sizeof(uint32_t));
            idx_hist3_buf_ = alloc_shared((size_t)MAX_BATCH * 1024 * sizeof(uint32_t));
            idx_state_buf_ = alloc_shared((size_t)MAX_BATCH * 64);
        }
    }

    // Dispatch Q8 linear projection: [M, K] half -> [M, N] (f32 / f16 / f32+= / f16 clamped_sq_relu)
    // safe_h4=true uses peak-BW 4-row/SG half4 inner dot on M=1 (safe for RMSNorm/LayerNorm inputs);
    // set safe_h4=false for clamped-squared-ReLU (0..256) inputs (shared_w2, dense_mlp.w2).
    void enc_q8(id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> x_h, uint64_t x_off,
                const QTensor& q,
                id<MTLBuffer> out_buf, uint64_t out_off,
                uint32_t M, uint32_t op_mode,
                uint32_t out_stride = 0, uint32_t out_col0 = 0,
                bool safe_h4 = true)
    {
        uint32_t N = (uint32_t)q.out_dim;
        uint32_t K = (uint32_t)q.in_dim;
        float clamp_l = w_.cfg.clamp_limit;

        if (M == 1 && out_stride == 0 && out_col0 == 0) {
            // 2-row/SG nc_qgemv_q8_g64 gives 2x higher TG occupancy on M1 Ultra for N<=16384;
            // 4-row/SG nc_qgemv_q8_g64_4r is reserved for huge N (lm_head V=262144).
            if (safe_h4 && N >= 32768) {
                [enc setComputePipelineState:pso_qgemv_q8_4r_];
                [enc setBuffer:x_h offset:x_off atIndex:0];
                [enc setBuffer:q.w_buf offset:q.w_off atIndex:1];
                [enc setBuffer:q.s_buf offset:q.s_off atIndex:2];
                [enc setBuffer:q.b_buf offset:q.b_off atIndex:3];
                [enc setBuffer:out_buf offset:out_off atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc setBytes:&op_mode length:4 atIndex:7];
                [enc setBytes:&clamp_l length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_qgemv_q8_];
                [enc setBuffer:x_h offset:x_off atIndex:0];
                [enc setBuffer:q.w_buf offset:q.w_off atIndex:1];
                [enc setBuffer:q.s_buf offset:q.s_off atIndex:2];
                [enc setBuffer:q.b_buf offset:q.b_off atIndex:3];
                [enc setBuffer:out_buf offset:out_off atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc setBytes:&op_mode length:4 atIndex:7];
                [enc setBytes:&clamp_l length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else {
            uint32_t os = out_stride ? out_stride : N;
            [enc setComputePipelineState:pso_qgemm_q8_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:q.w_buf offset:q.w_off atIndex:1];
            [enc setBuffer:q.s_buf offset:q.s_off atIndex:2];
            [enc setBuffer:q.b_buf offset:q.b_off atIndex:3];
            [enc setBuffer:out_buf offset:out_off atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc setBytes:&op_mode length:4 atIndex:8];
            [enc setBytes:&clamp_l length:4 atIndex:9];
            [enc setBytes:&os length:4 atIndex:10];
            [enc setBytes:&out_col0 length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (M + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_bf16(id<MTLComputeCommandEncoder> enc,
                  id<MTLBuffer> x_h, const RawTensor& W,
                  id<MTLBuffer> out_f, uint32_t N, uint32_t K, uint32_t M)
    {
        if (M <= 4) {
            [enc setComputePipelineState:pso_bf16_gemm_smallm_];
            [enc setBuffer:x_h offset:0 atIndex:0];
            [enc setBuffer:W.buf offset:W.off atIndex:1];
            [enc setBuffer:out_f offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc setBytes:&K length:4 atIndex:4];
            [enc setBytes:&M length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_bf16_gemm_];
            [enc setBuffer:x_h offset:0 atIndex:0];
            [enc setBuffer:W.buf offset:W.off atIndex:1];
            [enc setBuffer:out_f offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc setBytes:&K length:4 atIndex:4];
            [enc setBytes:&M length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N, M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void enc_wide_read_norm(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> streams, const RawTensor& norm_w,
                            id<MTLBuffer> out_h, id<MTLBuffer> out_f,
                            const float rw[4], uint32_t M, uint32_t write_f)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;
        float eps = w_.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_wide_read_norm_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:norm_w.buf offset:norm_w.off atIndex:1];
        [enc setBuffer:out_h offset:0 atIndex:2];
        [enc setBuffer:(out_f ? out_f : x_f_buf_) offset:0 atIndex:3];
        [enc setBytes:rw length:16 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc setBytes:&write_f length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_wide_write(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> streams, id<MTLBuffer> update,
                        const float retain_w[4], const float write_w[4], uint32_t M)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;
        [enc setComputePipelineState:pso_wide_write_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:update offset:0 atIndex:1];
        [enc setBytes:retain_w length:16 atIndex:2];
        [enc setBytes:write_w length:16 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D / 4, M, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_rms_norm(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> in_f, const RawTensor& norm_w,
                      id<MTLBuffer> out_h, id<MTLBuffer> out_f,
                      uint32_t D, uint32_t M, uint32_t write_f)
    {
        float eps = w_.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_rms_norm_];
        [enc setBuffer:in_f offset:0 atIndex:0];
        [enc setBuffer:norm_w.buf offset:norm_w.off atIndex:1];
        [enc setBuffer:out_h offset:0 atIndex:2];
        [enc setBuffer:(out_f ? out_f : x_f_buf_) offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc setBytes:&write_f length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_layer_norm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> in_buf, const RawTensor& w, const RawTensor& b,
                        id<MTLBuffer> out_h, uint32_t D, float eps, uint32_t M, uint32_t in_is_h)
    {
        [enc setComputePipelineState:pso_layer_norm_];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:w.buf offset:w.off atIndex:1];
        [enc setBuffer:b.buf offset:b.off atIndex:2];
        [enc setBuffer:out_h offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc setBytes:&in_is_h length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode LatentMoE (shared_in = x_h_buf_, shortcut_in = shortcut_h_buf_) -> delta_f_buf_ [M, 3072]
    void enc_latent_moe(id<MTLComputeCommandEncoder> enc,
                        const LatentMoEWeights& moe, uint32_t M)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;
        uint32_t L = (uint32_t)w_.cfg.expert_latent_dim;  // 768
        uint32_t H = (uint32_t)w_.cfg.expert_hidden_dim;  // 4096

        // 1. Shared FFN: w1(x_h) + clamped_sq_relu -> w2 (float4 safe for 0..256!) -> delta_f_buf_
        enc_q8(enc, x_h_buf_, 0, moe.shared_w1, shared_mid_h_buf_, 0, M, 3);
        enc_q8(enc, shared_mid_h_buf_, 0, moe.shared_w2, delta_f_buf_, 0, M, 0, 0, 0, /*safe_h4=*/false);

        // 2. Router on shortcut_h: gate [512, 3072] BF16 -> top-10 normalized sigmoid
        enc_bf16(enc, shortcut_h_buf_, moe.gate, router_logits_buf_, (uint32_t)w_.cfg.num_experts, D, M);
        {
            float rscale = w_.cfg.routed_scale;
            uint32_t norm_w = w_.cfg.moe_norm_weights ? 1u : 0u;
            uint32_t bias_l = w_.cfg.moe_bias_on_logits ? 1u : 0u;
            [enc setComputePipelineState:pso_moe_router_];
            [enc setBuffer:router_logits_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe.router_biases.buf offset:moe.router_biases.off atIndex:1];
            [enc setBuffer:exp_idx_buf_ offset:0 atIndex:2];
            [enc setBuffer:exp_scores_buf_ offset:0 atIndex:3];
            [enc setBytes:&rscale length:4 atIndex:4];
            [enc setBytes:&norm_w length:4 atIndex:5];
            [enc setBytes:&bias_l length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // 3. Latent down projection: shortcut_h [M, 3072] -> latent_h [M, 768]
        enc_q8(enc, shortcut_h_buf_, 0, moe.routed_expert_down_proj, latent_h_buf_, 0, M, 1);

        // 4-6. Native MXFP4 Switch MLP (Unique-Expert Grouped for M=2..8; direct zero-overhead for M=1 & M>8)
        if (M >= 2 && M <= 8) {
            [enc setComputePipelineState:pso_moe_group_unique_];
            [enc setBuffer:exp_idx_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe_tiles_buf_ offset:0 atIndex:1];
            [enc setBuffer:moe_ind_w1_buf_ offset:0 atIndex:2];
            [enc setBuffer:moe_ind_w2_buf_ offset:0 atIndex:3];
            [enc setBytes:&M length:4 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&L length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            float clamp_l = w_.cfg.clamp_limit;
            [enc setComputePipelineState:pso_moe_w1_grouped_];
            [enc setBuffer:latent_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe.switch_w1.w_buf offset:moe.switch_w1.w_off atIndex:1];
            [enc setBuffer:moe.switch_w1.s_buf offset:moe.switch_w1.s_off atIndex:2];
            [enc setBuffer:moe_tiles_buf_ offset:0 atIndex:3];
            [enc setBuffer:moe_mid_h_buf_ offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&L length:4 atIndex:6];
            [enc setBytes:&clamp_l length:4 atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_ind_w1_buf_
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_moe_w2_grouped_];
            [enc setBuffer:moe_mid_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe.switch_w2.w_buf offset:moe.switch_w2.w_off atIndex:1];
            [enc setBuffer:moe.switch_w2.s_buf offset:moe.switch_w2.s_off atIndex:2];
            [enc setBuffer:moe_tiles_buf_ offset:0 atIndex:3];
            [enc setBuffer:moe_w2_part_buf_ offset:0 atIndex:4];
            [enc setBytes:&L length:4 atIndex:5];
            [enc setBytes:&H length:4 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_ind_w2_buf_
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            float eps = w_.cfg.rms_norm_eps;
            [enc setComputePipelineState:pso_moe_w2_reduce_norm_];
            [enc setBuffer:moe_w2_part_buf_ offset:0 atIndex:0];
            [enc setBuffer:exp_scores_buf_ offset:0 atIndex:1];
            [enc setBuffer:moe.routed_expert_norm.buf offset:moe.routed_expert_norm.off atIndex:2];
            [enc setBuffer:routed_lat_h_buf_ offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4];
            [enc setBytes:&eps length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Prefill path (M > 8)
            float clamp_l = w_.cfg.clamp_limit;
            [enc setComputePipelineState:pso_moe_w1_];
            [enc setBuffer:latent_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe.switch_w1.w_buf offset:moe.switch_w1.w_off atIndex:1];
            [enc setBuffer:moe.switch_w1.s_buf offset:moe.switch_w1.s_off atIndex:2];
            [enc setBuffer:exp_idx_buf_ offset:0 atIndex:3];
            [enc setBuffer:moe_mid_h_buf_ offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&L length:4 atIndex:6];
            [enc setBytes:&clamp_l length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((H + 1) / 2, 10, M)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_moe_w2_];
            [enc setBuffer:moe_mid_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:moe.switch_w2.w_buf offset:moe.switch_w2.w_off atIndex:1];
            [enc setBuffer:moe.switch_w2.s_buf offset:moe.switch_w2.s_off atIndex:2];
            [enc setBuffer:exp_idx_buf_ offset:0 atIndex:3];
            [enc setBuffer:exp_scores_buf_ offset:0 atIndex:4];
            [enc setBuffer:routed_lat_f_buf_ offset:0 atIndex:5];
            [enc setBytes:&L length:4 atIndex:6];
            [enc setBytes:&H length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((L + 1) / 2, M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            enc_rms_norm(enc, routed_lat_f_buf_, moe.routed_expert_norm, routed_lat_h_buf_, nil, L, M, 0);
        }

        // 7. Latent up projection accumulated onto shared_out in delta_f_buf_ (op_mode=2 -> +=)!
        enc_q8(enc, routed_lat_h_buf_, 0, moe.routed_expert_up_proj, delta_f_buf_, 0, M, 2);
    }

    // Encode DSA attention (100% GPU — BOTH dense <=2048 AND sparse LightningIndexer >2048, ZERO CPU sync!)
    void enc_dsa_attn(id<MTLComputeCommandEncoder> enc,
                      const DSAWeights& dsa,
                      const DSALayerState& st,
                      uint32_t pos_base, uint32_t M)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;
        uint32_t idx_d = (uint32_t)w_.cfg.dsa_head_dim; // 128

        // Q, K, V projections (fused 3-matrix AMX8 for M=2..8 -> eliminates 50%-idle GPU on N=256!)
        if (M >= 2 && M <= 8) {
            uint32_t Ns[4] = {(uint32_t)dsa.q_proj.out_dim, (uint32_t)dsa.k_proj.out_dim,
                              (uint32_t)dsa.v_proj.out_dim, 0u};
            uint32_t tot_n = Ns[0] + Ns[1] + Ns[2];
            [enc setComputePipelineState:pso_qgemm_dsa_qkv_];
            [enc setBuffer:x_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:dsa.q_proj.w_buf offset:dsa.q_proj.w_off atIndex:1];
            [enc setBuffer:dsa.q_proj.s_buf offset:dsa.q_proj.s_off atIndex:2];
            [enc setBuffer:dsa.q_proj.b_buf offset:dsa.q_proj.b_off atIndex:3];
            [enc setBuffer:dsa_q_h_buf_ offset:0 atIndex:4];
            [enc setBuffer:dsa.k_proj.w_buf offset:dsa.k_proj.w_off atIndex:5];
            [enc setBuffer:dsa.k_proj.s_buf offset:dsa.k_proj.s_off atIndex:6];
            [enc setBuffer:dsa.k_proj.b_buf offset:dsa.k_proj.b_off atIndex:7];
            [enc setBuffer:dsa_k_h_buf_ offset:0 atIndex:8];
            [enc setBuffer:dsa.v_proj.w_buf offset:dsa.v_proj.w_off atIndex:9];
            [enc setBuffer:dsa.v_proj.s_buf offset:dsa.v_proj.s_off atIndex:10];
            [enc setBuffer:dsa.v_proj.b_buf offset:dsa.v_proj.b_off atIndex:11];
            [enc setBuffer:dsa_v_h_buf_ offset:0 atIndex:12];
            [enc setBytes:Ns length:16 atIndex:13];
            [enc setBytes:&D length:4 atIndex:14];
            [enc setBytes:&M length:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(tot_n / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            enc_q8(enc, x_h_buf_, 0, dsa.q_proj, dsa_q_h_buf_, 0, M, 1);
            enc_q8(enc, x_h_buf_, 0, dsa.k_proj, dsa_k_h_buf_, 0, M, 1);
            enc_q8(enc, x_h_buf_, 0, dsa.v_proj, dsa_v_h_buf_, 0, M, 1);
        }

        // Indexer K: LayerNorm(wk(x_h), eps=1e-6)
        enc_bf16(enc, x_h_buf_, dsa.idx_wk, idx_k_raw_buf_, idx_d, D, M);
        enc_layer_norm(enc, idx_k_raw_buf_, dsa.idx_k_norm_w, dsa.idx_k_norm_b,
                       idx_k_h_buf_, idx_d, w_.cfg.dsa_norm_eps, M, 0);

        // Append K, V, idx_K into KV caches
        {
            [enc setComputePipelineState:pso_dsa_cache_write_];
            [enc setBuffer:dsa_k_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:dsa_v_h_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_k_h_buf_ offset:0 atIndex:2];
            [enc setBuffer:st.k_cache offset:0 atIndex:3];
            [enc setBuffer:st.v_cache offset:0 atIndex:4];
            [enc setBuffer:st.idx_k_cache offset:0 atIndex:5];
            [enc setBytes:&pos_base length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(256, M, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        uint32_t topk = (uint32_t)w_.cfg.dsa_topk; // 2048
        if (pos_base + M <= topk) {
            // Fast path: exact dense MQA
            [enc setComputePipelineState:pso_dsa_attn_dense_];
            [enc setBuffer:dsa_q_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:st.k_cache offset:0 atIndex:1];
            [enc setBuffer:st.v_cache offset:0 atIndex:2];
            [enc setBuffer:dsa_out_h_buf_ offset:0 atIndex:3];
            [enc setBytes:&pos_base length:4 atIndex:4];
            [enc setBytes:&M length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(16, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // 100% GPU Sparse DSA path (>2048 context): Fused LightningIndexer + 3-pass exact Radix Top-2048!
            ensure_indexer_buffers();
            uint32_t kv_stride = pos_base + M;
            uint32_t G = std::clamp((kv_stride + 255u) / 256u, 1u, 64u);

            enc_layer_norm(enc, x_h_buf_, dsa.idx_q_norm_w, dsa.idx_q_norm_b,
                           idx_qn_h_buf_, D, w_.cfg.dsa_norm_eps, M, 1);
            enc_q8(enc, idx_qn_h_buf_, 0, dsa.idx_wq_b, idx_q_h_buf_, 0, M, 1);
            enc_bf16(enc, x_h_buf_, dsa.idx_weights_proj, idx_w_f_buf_, (uint32_t)w_.cfg.dsa_n_heads, D, M);

            // Clear hist1
            [enc setComputePipelineState:pso_dsa_topk_clear_];
            [enc setBuffer:idx_hist1_buf_ offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Fused LightningIndexer scores + Pass-1 11-bit histogram
            [enc setComputePipelineState:pso_dsa_idx_scores_hist1_];
            [enc setBuffer:idx_q_h_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_w_f_buf_ offset:0 atIndex:1];
            [enc setBuffer:st.idx_k_cache offset:0 atIndex:2];
            [enc setBuffer:idx_keys_buf_ offset:0 atIndex:3];
            [enc setBuffer:idx_hist1_buf_ offset:0 atIndex:4];
            [enc setBytes:&pos_base length:4 atIndex:5];
            [enc setBytes:&kv_stride length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc setBytes:&G length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(G, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Pass-1 scan + clear hist2
            [enc setComputePipelineState:pso_dsa_topk_scan1_];
            [enc setBuffer:idx_hist1_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_hist2_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:2];
            [enc setBytes:&pos_base length:4 atIndex:3];
            [enc setBytes:&topk length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Pass-2 11-bit histogram
            [enc setComputePipelineState:pso_dsa_topk_hist2_];
            [enc setBuffer:idx_keys_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_hist2_buf_ offset:0 atIndex:2];
            [enc setBytes:&pos_base length:4 atIndex:3];
            [enc setBytes:&kv_stride length:4 atIndex:4];
            [enc setBytes:&topk length:4 atIndex:5];
            [enc setBytes:&G length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(G, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Pass-2 scan + clear hist3
            [enc setComputePipelineState:pso_dsa_topk_scan2_];
            [enc setBuffer:idx_hist2_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_hist3_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:2];
            [enc setBytes:&pos_base length:4 atIndex:3];
            [enc setBytes:&topk length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Pass-3 10-bit histogram
            [enc setComputePipelineState:pso_dsa_topk_hist3_];
            [enc setBuffer:idx_keys_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_hist3_buf_ offset:0 atIndex:2];
            [enc setBytes:&pos_base length:4 atIndex:3];
            [enc setBytes:&kv_stride length:4 atIndex:4];
            [enc setBytes:&topk length:4 atIndex:5];
            [enc setBytes:&G length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(G, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Pass-3 scan -> exact 32-bit threshold + reset cursors
            [enc setComputePipelineState:pso_dsa_topk_scan3_];
            [enc setBuffer:idx_hist3_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:1];
            [enc setBytes:&pos_base length:4 atIndex:2];
            [enc setBytes:&topk length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Collect exact top-2048 indices
            [enc setComputePipelineState:pso_dsa_topk_collect_];
            [enc setBuffer:idx_keys_buf_ offset:0 atIndex:0];
            [enc setBuffer:idx_state_buf_ offset:0 atIndex:1];
            [enc setBuffer:idx_topk_buf_ offset:0 atIndex:2];
            [enc setBytes:&pos_base length:4 atIndex:3];
            [enc setBytes:&kv_stride length:4 atIndex:4];
            [enc setBytes:&topk length:4 atIndex:5];
            [enc setBytes:&G length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(G, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (pos_base + 1 <= topk) {
                uint32_t n_dense = topk - pos_base;
                uint32_t n_sparse = M - n_dense;
                [enc setComputePipelineState:pso_dsa_attn_dense_];
                [enc setBuffer:dsa_q_h_buf_ offset:0 atIndex:0];
                [enc setBuffer:st.k_cache offset:0 atIndex:1];
                [enc setBuffer:st.v_cache offset:0 atIndex:2];
                [enc setBuffer:dsa_out_h_buf_ offset:0 atIndex:3];
                [enc setBytes:&pos_base length:4 atIndex:4];
                [enc setBytes:&n_dense length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(16, n_dense, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (n_sparse > 0) {
                    [enc setComputePipelineState:pso_dsa_attn_sparse_];
                    [enc setBuffer:dsa_q_h_buf_ offset:(size_t)n_dense * 4096 * 2 atIndex:0];
                    [enc setBuffer:st.k_cache offset:0 atIndex:1];
                    [enc setBuffer:st.v_cache offset:0 atIndex:2];
                    [enc setBuffer:idx_topk_buf_ offset:(size_t)n_dense * topk * 4 atIndex:3];
                    [enc setBuffer:dsa_out_h_buf_ offset:(size_t)n_dense * 4096 * 2 atIndex:4];
                    [enc setBytes:&topk length:4 atIndex:5];
                    [enc setBytes:&n_sparse length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, n_sparse, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                [enc setComputePipelineState:pso_dsa_attn_sparse_];
                [enc setBuffer:dsa_q_h_buf_ offset:0 atIndex:0];
                [enc setBuffer:st.k_cache offset:0 atIndex:1];
                [enc setBuffer:st.v_cache offset:0 atIndex:2];
                [enc setBuffer:idx_topk_buf_ offset:0 atIndex:3];
                [enc setBuffer:dsa_out_h_buf_ offset:0 atIndex:4];
                [enc setBytes:&topk length:4 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(16, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Output projection -> delta_f_buf_ [M, 3072]
        enc_q8(enc, dsa_out_h_buf_, 0, dsa.o_proj, delta_f_buf_, 0, M, 0);
    }

    // Encode 40-layer forward pass into an open compute encoder (ZERO internal GPU syncs!).
    //   tok_buf/tok_off: [M] int32 token IDs on GPU
    //   snap_mode=0: live GDP update; snap_mode=1: zero-copy GDP snapshot (for MTP verify!)
    //   lm_mode=0: no lm_head; lm_mode=1: last token only; lm_mode=2: all M tokens (for MTP verify!)
    void enc_main_forward(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> tok_buf, uint64_t tok_off,
                          uint32_t M, uint32_t pos_base,
                          uint32_t snap_mode, uint32_t lm_mode, bool gpu_argmax)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;
        uint32_t conv_dim = (uint32_t)(w_.cfg.gdp_n_heads * w_.cfg.gdp_dk * (1 + w_.cfg.gdp_num_householder) +
                                       w_.cfg.gdp_n_heads * w_.cfg.gdp_dv * w_.cfg.gdp_num_householder); // 16896
        uint32_t gdp_H = (uint32_t)w_.cfg.gdp_n_heads; // 24
        uint32_t gdp_Dk = (uint32_t)w_.cfg.gdp_dk;     // 128

        // 1. Embed & broadcast to 3-stream WideResidual [M, 3, 3072]
        {
            [enc setComputePipelineState:pso_embed_wide_];
            [enc setBuffer:w_.embed_tokens.w_buf offset:w_.embed_tokens.w_off atIndex:0];
            [enc setBuffer:w_.embed_tokens.s_buf offset:w_.embed_tokens.s_off atIndex:1];
            [enc setBuffer:w_.embed_tokens.b_buf offset:w_.embed_tokens.b_off atIndex:2];
            [enc setBuffer:tok_buf offset:tok_off atIndex:3];
            [enc setBuffer:streams_buf_ offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, M, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. 40 Decoder blocks
        for (int li = 0; li < w_.cfg.num_blocks; ++li) {
            const auto& L = w_.layers[(size_t)li];

            // Pre-attention WideResidual read + RMSNorm
            enc_wide_read_norm(enc, streams_buf_, L.input_layernorm, x_h_buf_, nil, L.attn_conn.read_w, M, 0);

            // Pre-attention shortcut read for LatentMoE (read BEFORE attention updates streams!)
            if (L.has_moe) {
                enc_wide_read_norm(enc, streams_buf_, L.shortcut_pre_norm, shortcut_h_buf_, nil, L.shortcut_read_w, M, 0);
            }

            if (L.is_linear) {
                const auto& g = L.linear_attn;
                const auto& st = gdp_states_[(size_t)gdp_idx_for_layer_[(size_t)li]];

                if (M == 1) {
                    enc_q8(enc, x_h_buf_, 0, g.q_proj, qkv_raw_buf_, 0, 1, 0);
                    enc_q8(enc, x_h_buf_, 0, g.k_proj, qkv_raw_buf_, 3072 * 4, 1, 0);
                    enc_q8(enc, x_h_buf_, 0, g.v_proj, qkv_raw_buf_, (3072 + 9216) * 4, 1, 0);
                    enc_q8(enc, x_h_buf_, 0, g.o_gate, gdp_gate_buf_, 0, 1, 0);
                } else if (M <= 8) {
                    // Fused 4-matrix AMX8: q + k + v + o_gate in ONE single dispatch!
                    uint32_t Ns[4] = {(uint32_t)g.q_proj.out_dim, (uint32_t)g.k_proj.out_dim,
                                      (uint32_t)g.v_proj.out_dim, (uint32_t)g.o_gate.out_dim};
                    uint32_t tot_n = Ns[0] + Ns[1] + Ns[2] + Ns[3];
                    [enc setComputePipelineState:pso_qgemm_gdp_qkvg_];
                    [enc setBuffer:x_h_buf_ offset:0 atIndex:0];
                    [enc setBuffer:g.q_proj.w_buf offset:g.q_proj.w_off atIndex:1];
                    [enc setBuffer:g.q_proj.s_buf offset:g.q_proj.s_off atIndex:2];
                    [enc setBuffer:g.q_proj.b_buf offset:g.q_proj.b_off atIndex:3];
                    [enc setBuffer:g.k_proj.w_buf offset:g.k_proj.w_off atIndex:4];
                    [enc setBuffer:g.k_proj.s_buf offset:g.k_proj.s_off atIndex:5];
                    [enc setBuffer:g.k_proj.b_buf offset:g.k_proj.b_off atIndex:6];
                    [enc setBuffer:g.v_proj.w_buf offset:g.v_proj.w_off atIndex:7];
                    [enc setBuffer:g.v_proj.s_buf offset:g.v_proj.s_off atIndex:8];
                    [enc setBuffer:g.v_proj.b_buf offset:g.v_proj.b_off atIndex:9];
                    [enc setBuffer:g.o_gate.w_buf offset:g.o_gate.w_off atIndex:10];
                    [enc setBuffer:g.o_gate.s_buf offset:g.o_gate.s_off atIndex:11];
                    [enc setBuffer:g.o_gate.b_buf offset:g.o_gate.b_off atIndex:12];
                    [enc setBuffer:qkv_raw_buf_ offset:0 atIndex:13];
                    [enc setBuffer:gdp_gate_buf_ offset:0 atIndex:14];
                    [enc setBytes:Ns length:16 atIndex:15];
                    [enc setBytes:&D length:4 atIndex:16];
                    [enc setBytes:&M length:4 atIndex:17];
                    [enc dispatchThreadgroups:MTLSizeMake(tot_n / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    enc_q8(enc, x_h_buf_, 0, g.q_proj, qkv_raw_buf_, 0, M, 0, conv_dim, 0);
                    enc_q8(enc, x_h_buf_, 0, g.k_proj, qkv_raw_buf_, 0, M, 0, conv_dim, 3072);
                    enc_q8(enc, x_h_buf_, 0, g.v_proj, qkv_raw_buf_, 0, M, 0, conv_dim, 3072 + 9216);
                    enc_q8(enc, x_h_buf_, 0, g.o_gate, gdp_gate_buf_, 0, M, 0);
                }
                enc_bf16(enc, x_h_buf_, g.decay_proj, gdp_decay_buf_, gdp_H, D, M);
                enc_bf16(enc, x_h_buf_, g.beta_proj, gdp_beta_raw_buf_, gdp_H * 3, D, M);

                // Causal conv1d + SiLU
                [enc setComputePipelineState:pso_gdp_conv1d_];
                [enc setBuffer:qkv_raw_buf_ offset:0 atIndex:0];
                [enc setBuffer:g.conv1d_weight.buf offset:g.conv1d_weight.off atIndex:1];
                [enc setBuffer:st.conv_state offset:0 atIndex:2];
                [enc setBuffer:st.conv_snaps offset:0 atIndex:3];
                [enc setBuffer:gdp_mixed_buf_ offset:0 atIndex:4];
                [enc setBytes:&conv_dim length:4 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
                [enc setBytes:&snap_mode length:4 atIndex:7];
                [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // L2 normalize Q & K + compute decay g & beta
                [enc setComputePipelineState:pso_gdp_prep_];
                [enc setBuffer:gdp_mixed_buf_ offset:0 atIndex:0];
                [enc setBuffer:gdp_decay_buf_ offset:0 atIndex:1];
                [enc setBuffer:gdp_beta_raw_buf_ offset:0 atIndex:2];
                [enc setBuffer:g.A_log.buf offset:g.A_log.off atIndex:3];
                [enc setBuffer:g.dt_bias.buf offset:g.dt_bias.off atIndex:4];
                [enc setBuffer:gdp_g_buf_ offset:0 atIndex:5];
                [enc setBuffer:gdp_beta_buf_ offset:0 atIndex:6];
                [enc setBytes:&gdp_H length:4 atIndex:7];
                [enc setBytes:&gdp_Dk length:4 atIndex:8];
                [enc setBytes:&conv_dim length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(4 * gdp_H, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // Fused 3-Householder recurrent scan
                [enc setComputePipelineState:pso_gdp_scan_];
                [enc setBuffer:gdp_mixed_buf_ offset:0 atIndex:0];
                [enc setBuffer:gdp_g_buf_ offset:0 atIndex:1];
                [enc setBuffer:gdp_beta_buf_ offset:0 atIndex:2];
                [enc setBuffer:st.ssm_state offset:0 atIndex:3];
                [enc setBuffer:st.ssm_snaps offset:0 atIndex:4];
                [enc setBuffer:gdp_y_buf_ offset:0 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
                [enc setBytes:&snap_mode length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(w_.cfg.gdp_dv / 4, gdp_H, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                // Output gate + per-head RMSNorm * o_norm -> gdp_norm_h_buf_
                float eps = w_.cfg.rms_norm_eps;
                [enc setComputePipelineState:pso_gdp_gate_norm_];
                [enc setBuffer:gdp_y_buf_ offset:0 atIndex:0];
                [enc setBuffer:gdp_gate_buf_ offset:0 atIndex:1];
                [enc setBuffer:g.o_norm.buf offset:g.o_norm.off atIndex:2];
                [enc setBuffer:gdp_norm_h_buf_ offset:0 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(gdp_H, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // o_proj -> delta_f_buf_ [M, 3072]
                enc_q8(enc, gdp_norm_h_buf_, 0, g.o_proj, delta_f_buf_, 0, M, 0);
            } else {
                const auto& st = dsa_states_[(size_t)dsa_idx_for_layer_[(size_t)li]];
                enc_dsa_attn(enc, L.self_attn, st, pos_base, M);
            }

            // Write attention update into WideResidual streams
            enc_wide_write(enc, streams_buf_, delta_f_buf_, L.attn_conn.retain_w, L.attn_conn.write_w, M);

            // FFN (Dense or LatentMoE)
            if (L.has_dense) {
                enc_wide_read_norm(enc, streams_buf_, L.post_attention_layernorm, x_h_buf_, nil, L.ffn_conn.read_w, M, 0);
                enc_q8(enc, x_h_buf_, 0, L.dense_mlp.w1, dense_mid_h_buf_, 0, M, 3);
                enc_q8(enc, dense_mid_h_buf_, 0, L.dense_mlp.w2, delta_f_buf_, 0, M, 0, 0, 0, /*safe_h4=*/false);
                enc_wide_write(enc, streams_buf_, delta_f_buf_, L.ffn_conn.retain_w, L.ffn_conn.write_w, M);
            } else if (L.has_moe) {
                enc_wide_read_norm(enc, streams_buf_, L.post_attention_layernorm, x_h_buf_, nil, L.ffn_conn.read_w, M, 0);
                enc_latent_moe(enc, L.moe_mlp, M);
                enc_wide_write(enc, streams_buf_, delta_f_buf_, L.ffn_conn.retain_w, L.ffn_conn.write_w, M);
            }
        }

        // 3. Final WideResidual readout + model.norm -> writes BOTH x_h_buf_ [M, 3072] AND x_f_buf_ [M, 3072]
        enc_wide_read_norm(enc, streams_buf_, w_.final_norm, x_h_buf_, x_f_buf_, w_.head_read_w, M, 1);

        // 4. Optional fused peak-BW lm_head + inline GPU argmax
        if (lm_mode == 1) {
            enc_lm_head(enc, x_h_buf_, (uint64_t)(M - 1) * D * 2, 1, gpu_argmax, argmax_out_buf_, 0);
        } else if (lm_mode == 2) {
            enc_lm_head(enc, x_h_buf_, 0, M, gpu_argmax, argmax_out_buf_, 0);
        }
    }

    void run_main_forward(const int32_t* tokens, uint32_t M, uint32_t pos_base,
                          uint32_t snap_mode, uint32_t lm_mode, bool gpu_argmax)
    {
        residency_.use();
        std::memcpy([tok_ids_buf_ contents], tokens, M * sizeof(int32_t));
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        enc_main_forward(enc, tok_ids_buf_, 0, M, pos_base, snap_mode, lm_mode, gpu_argmax);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // Encode 1-layer native MTP module into an open compute encoder (ZERO GPU syncs, chainable!).
    void enc_mtp_forward(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> tok_buf, uint64_t tok_off,
                         id<MTLBuffer> hid_buf, uint64_t hid_off,
                         uint32_t M, uint32_t mtp_pos_base,
                         bool run_lm_head,
                         id<MTLBuffer> argmax_dst = nil, uint64_t argmax_dst_off = 0)
    {
        uint32_t D = (uint32_t)w_.cfg.hidden_size;

        // 1. Embed next_tokens -> mtp_emb_f_buf_ [M, 3072]
        {
            [enc setComputePipelineState:pso_embed_single_];
            [enc setBuffer:w_.embed_tokens.w_buf offset:w_.embed_tokens.w_off atIndex:0];
            [enc setBuffer:w_.embed_tokens.s_buf offset:w_.embed_tokens.s_off atIndex:1];
            [enc setBuffer:w_.embed_tokens.b_buf offset:w_.embed_tokens.b_off atIndex:2];
            [enc setBuffer:tok_buf offset:tok_off atIndex:3];
            [enc setBuffer:mtp_emb_f_buf_ offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, M, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Concat(RMSNorm(embed, norm_e), RMSNorm(h, norm_h)) -> mtp_cat_h_buf_ [M, 6144]
        {
            float eps = w_.cfg.rms_norm_eps;
            [enc setComputePipelineState:pso_mtp_concat_];
            [enc setBuffer:mtp_emb_f_buf_ offset:0 atIndex:0];
            [enc setBuffer:hid_buf offset:hid_off atIndex:1];
            [enc setBuffer:w_.mtp.norm_e.buf offset:w_.mtp.norm_e.off atIndex:2];
            [enc setBuffer:w_.mtp.norm_h.buf offset:w_.mtp.norm_h.off atIndex:3];
            [enc setBuffer:mtp_cat_h_buf_ offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&eps length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 3. mtp.linear [3072, 6144] -> mtp_x_f_buf_ [M, 3072]
        enc_q8(enc, mtp_cat_h_buf_, 0, w_.mtp.linear, mtp_x_f_buf_, 0, M, 0);

        // 4. MTP Layer: standard single-stream residual with shortcut MoE + DSA
        enc_rms_norm(enc, mtp_x_f_buf_, w_.mtp.shortcut_pre_norm, shortcut_h_buf_, nil, D, M, 0);
        enc_rms_norm(enc, mtp_x_f_buf_, w_.mtp.input_layernorm, x_h_buf_, nil, D, M, 0);
        enc_dsa_attn(enc, w_.mtp.self_attn, mtp_dsa_state_, mtp_pos_base, M);

        // x += attn_out
        {
            uint32_t tot = M * D;
            [enc setComputePipelineState:pso_vec_add_];
            [enc setBuffer:mtp_x_f_buf_ offset:0 atIndex:0];
            [enc setBuffer:delta_f_buf_ offset:0 atIndex:1];
            [enc setBytes:&tot length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(tot / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // x += mlp(post_attention_layernorm(x), shortcut)
        enc_rms_norm(enc, mtp_x_f_buf_, w_.mtp.post_attention_layernorm, x_h_buf_, nil, D, M, 0);
        enc_latent_moe(enc, w_.mtp.mlp, M);
        {
            uint32_t tot = M * D;
            [enc setComputePipelineState:pso_vec_add_];
            [enc setBuffer:mtp_x_f_buf_ offset:0 atIndex:0];
            [enc setBuffer:delta_f_buf_ offset:0 atIndex:1];
            [enc setBytes:&tot length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(tot / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5. mtp.out_norm -> mtp_out_h_buf_ & mtp_out_f_buf_
        enc_rms_norm(enc, mtp_x_f_buf_, w_.mtp.out_norm, mtp_out_h_buf_, mtp_out_f_buf_, D, M, 1);

        if (run_lm_head) {
            enc_lm_head(enc, mtp_out_h_buf_, (uint64_t)(M - 1) * D * 2, 1, /*gpu_argmax=*/true,
                        argmax_dst ? argmax_dst : argmax_out_buf_, argmax_dst_off);
        }
    }

    // Fused peak-BW LM-head + inline GPU argmax (zero logit DRAM round-trip on drafts & greedy verify!)
    void enc_lm_head(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x_h, uint64_t x_off,
                     uint32_t M, bool gpu_argmax,
                     id<MTLBuffer> dst_buf, uint64_t dst_off)
    {
        uint32_t V = (uint32_t)w_.cfg.vocab_size;
        uint32_t K = (uint32_t)w_.cfg.hidden_size;
        uint32_t save_logits = gpu_argmax ? 0u : 1u;

        if (M == 1 && gpu_argmax) {
            uint32_t n_blks = (V + 7u) >> 3;
            [enc setComputePipelineState:pso_lm_head_m1_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:w_.lm_head.w_buf offset:w_.lm_head.w_off atIndex:1];
            [enc setBuffer:w_.lm_head.s_buf offset:w_.lm_head.s_off atIndex:2];
            [enc setBuffer:w_.lm_head.b_buf offset:w_.lm_head.b_off atIndex:3];
            [enc setBuffer:logits_buf_ offset:0 atIndex:4];
            [enc setBuffer:lm_blk_v_buf_ offset:0 atIndex:5];
            [enc setBuffer:lm_blk_i_buf_ offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&K length:4 atIndex:8];
            [enc setBytes:&save_logits length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_lm_head_stage2_];
            [enc setBuffer:lm_blk_v_buf_ offset:0 atIndex:0];
            [enc setBuffer:lm_blk_i_buf_ offset:0 atIndex:1];
            [enc setBuffer:dst_buf offset:dst_off atIndex:2];
            [enc setBytes:&n_blks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M == 1) {
            enc_q8(enc, x_h, x_off, w_.lm_head, logits_buf_, 0, 1, 0);
        } else {
            // M = 2..8: AMX32 (32 rows/TG, NO SplitK4 barrier!) + inline argmax if greedy!
            uint32_t n_blks = (V + 31u) >> 5;
            [enc setComputePipelineState:pso_lm_head_smallm_];
            [enc setBuffer:x_h offset:x_off atIndex:0];
            [enc setBuffer:w_.lm_head.w_buf offset:w_.lm_head.w_off atIndex:1];
            [enc setBuffer:w_.lm_head.s_buf offset:w_.lm_head.s_off atIndex:2];
            [enc setBuffer:w_.lm_head.b_buf offset:w_.lm_head.b_off atIndex:3];
            [enc setBuffer:logits_buf_ offset:0 atIndex:4];
            [enc setBuffer:lm_blk_v_buf_ offset:0 atIndex:5];
            [enc setBuffer:lm_blk_i_buf_ offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&K length:4 atIndex:8];
            [enc setBytes:&M length:4 atIndex:9];
            [enc setBytes:&save_logits length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (gpu_argmax) {
                [enc setComputePipelineState:pso_lm_head_stage2_];
                [enc setBuffer:lm_blk_v_buf_ offset:0 atIndex:0];
                [enc setBuffer:lm_blk_i_buf_ offset:0 atIndex:1];
                [enc setBuffer:dst_buf offset:dst_off atIndex:2];
                [enc setBytes:&n_blks length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    }

    void run_mtp_forward(const int32_t* next_tokens, uint32_t M, uint32_t mtp_pos_base, bool run_lm_head)
    {
        std::memcpy([tok_ids_buf_ contents], next_tokens, M * sizeof(int32_t));
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        enc_mtp_forward(enc, tok_ids_buf_, 0, mtp_hid_f_buf_, 0, M, mtp_pos_base, run_lm_head);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    void enc_argmax(id<MTLComputeCommandEncoder> enc, uint32_t M,
                    id<MTLBuffer> dst_buf, uint64_t dst_off) {
        uint32_t V = (uint32_t)w_.cfg.vocab_size;
        [enc setComputePipelineState:pso_argmax1_];
        [enc setBuffer:logits_buf_ offset:0 atIndex:0];
        [enc setBuffer:argmax_v_buf_ offset:0 atIndex:1];
        [enc setBuffer:argmax_i_buf_ offset:0 atIndex:2];
        [enc setBytes:&V length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_argmax2_];
        [enc setBuffer:argmax_v_buf_ offset:0 atIndex:0];
        [enc setBuffer:argmax_i_buf_ offset:0 atIndex:1];
        [enc setBuffer:dst_buf offset:dst_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode Blit-copy of GDP snapshot slot `snap_idx` -> live state onto an open command buffer
    void enc_commit_gdp_snapshot(id<MTLCommandBuffer> cmd, uint32_t snap_idx) {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        size_t conv_bytes = (size_t)3 * 16896 * sizeof(float);
        size_t ssm_bytes  = (size_t)24 * 64 * 128 * sizeof(float);
        for (const auto& st : gdp_states_) {
            [blit copyFromBuffer:st.conv_snaps sourceOffset:(size_t)snap_idx * conv_bytes
                        toBuffer:st.conv_state destinationOffset:0 size:conv_bytes];
            [blit copyFromBuffer:st.ssm_snaps  sourceOffset:(size_t)snap_idx * ssm_bytes
                        toBuffer:st.ssm_state  destinationOffset:0 size:ssm_bytes];
        }
        [blit endEncoding];
    }

    void commit_gdp_snapshot(uint32_t snap_idx) {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        enc_commit_gdp_snapshot(cmd, snap_idx);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    void save_checkpoint(const std::vector<int32_t>& toks) {
        PrefixCheckpoint cp;
        cp.tokens = toks;
        cp.conv_states.resize(gdp_states_.size());
        cp.ssm_states.resize(gdp_states_.size());
        size_t conv_cnt = (size_t)3 * 16896;
        size_t ssm_cnt  = (size_t)24 * 64 * 128;
        for (size_t i = 0; i < gdp_states_.size(); ++i) {
            cp.conv_states[i].resize(conv_cnt);
            cp.ssm_states[i].resize(ssm_cnt);
            std::memcpy(cp.conv_states[i].data(), [gdp_states_[i].conv_state contents], conv_cnt * sizeof(float));
            std::memcpy(cp.ssm_states[i].data(),  [gdp_states_[i].ssm_state contents],  ssm_cnt  * sizeof(float));
        }
        cp.last_h.resize((size_t)w_.cfg.hidden_size);
        std::memcpy(cp.last_h.data(), [last_h_buf_ contents], (size_t)w_.cfg.hidden_size * sizeof(float));

        for (auto& existing : checkpoints_) {
            if (existing.tokens.size() == toks.size() && existing.tokens == toks) {
                existing = std::move(cp);
                return;
            }
        }
        // Preserve checkpoints_[0] (system prompt) and evict oldest turn checkpoint when full
        if (checkpoints_.size() >= 4) checkpoints_.erase(checkpoints_.begin() + 1);
        checkpoints_.push_back(std::move(cp));
    }

    void restore_checkpoint(const PrefixCheckpoint& cp) {
        size_t conv_bytes = (size_t)3 * 16896 * sizeof(float);
        size_t ssm_bytes  = (size_t)24 * 64 * 128 * sizeof(float);
        for (size_t i = 0; i < gdp_states_.size(); ++i) {
            std::memcpy([gdp_states_[i].conv_state contents], cp.conv_states[i].data(), conv_bytes);
            std::memcpy([gdp_states_[i].ssm_state contents],  cp.ssm_states[i].data(),  ssm_bytes);
        }
        std::memcpy([last_h_buf_ contents], cp.last_h.data(), (size_t)w_.cfg.hidden_size * sizeof(float));
        pos_ = (int)cp.tokens.size();
        mtp_pos_ = std::max(0, pos_ - 1);
        current_tokens_ = cp.tokens;
    }

public:
    bool load(const LoadOptions& opts) override {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            fprintf(stderr, "[nemochonk] No Metal GPU device found\n");
            return false;
        }
        queue_ = [device_ newCommandQueue];
        max_ctx_ = std::max(512, opts.max_ctx);
        prefill_bound_ms_ = opts.prefill_bound_ms;
        // Default MTP depth=2 for NemoChonk (or user --mtp K override, clamped to [0, 3])
        mtp_k_ = std::clamp(opts.mtp_k, 0, 3);

        if (!tok_.load(opts.model_dir)) {
            fprintf(stderr, "[nemochonk] Failed to load Tekken tokenizer from %s\n", opts.model_dir.c_str());
            return false;
        }
        if (!w_.load(opts.model_dir, device_, opts.warm_pages)) {
            fprintf(stderr, "[nemochonk] Failed to load weights from %s\n", opts.model_dir.c_str());
            return false;
        }

        // Locate and compile kernels.metal
        std::string kpath;
        if (!opts.kernel_dir.empty()) {
            kpath = opts.kernel_dir + "/kernels.metal";
        } else {
            std::string cand1 = executable_dir() + "/src/models/nemochonk/kernels.metal";
            std::string cand2 = "src/models/nemochonk/kernels.metal";
            kpath = !read_text_file(cand1).empty() ? cand1 : cand2;
        }
        std::string ksrc = read_text_file(kpath);
        if (ksrc.empty()) {
            fprintf(stderr, "[nemochonk] Failed to read %s\n", kpath.c_str());
            return false;
        }

        NSError* err = nil;
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        lib_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:ksrc.c_str()]
                                     options:copts error:&err];
        if (!lib_) {
            fprintf(stderr, "[nemochonk] Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return false;
        }

        pso_embed_wide_      = make_pso("nc_embed_wide_batch_q8");
        pso_embed_single_    = make_pso("nc_embed_single_q8");
        pso_wide_read_norm_  = make_pso("nc_wide_read_rms_norm");
        pso_wide_write_      = make_pso("nc_wide_write");
        pso_rms_norm_        = make_pso("nc_rms_norm");
        pso_layer_norm_      = make_pso("nc_layer_norm");
        pso_qgemv_q8_        = make_pso("nc_qgemv_q8_g64");
        pso_qgemv_q8_4r_     = make_pso("nc_qgemv_q8_g64_4r");
        pso_qgemv_q8_smallm_ = make_pso("nc_qgemv_q8_smallm");
        pso_qgemm_q8_        = make_pso("nc_qgemm_q8_amx");
        pso_qgemm_gdp_qkvg_  = make_pso("nc_qgemm_gdp_qkvg_amx");
        pso_qgemm_dsa_qkv_   = make_pso("nc_qgemm_dsa_qkv_amx");
        pso_bf16_gemm_       = make_pso("nc_bf16_gemm");
        pso_bf16_gemm_smallm_= make_pso("nc_bf16_gemm_smallm");
        pso_gdp_conv1d_      = make_pso("nc_gdp_conv1d_silu");
        pso_gdp_prep_        = make_pso("nc_gdp_prep_qkgb");
        pso_gdp_scan_        = make_pso("nc_gdp_householder_scan");
        pso_gdp_gate_norm_   = make_pso("nc_gdp_gate_norm");
        pso_dsa_cache_write_ = make_pso("nc_dsa_cache_write");
        pso_dsa_attn_dense_  = make_pso("nc_dsa_attn_dense");
        pso_dsa_topk_clear_       = make_pso("nc_dsa_topk_clear");
        pso_dsa_idx_scores_hist1_ = make_pso("nc_dsa_indexer_scores_hist1");
        pso_dsa_topk_scan1_       = make_pso("nc_dsa_topk_scan1");
        pso_dsa_topk_hist2_       = make_pso("nc_dsa_topk_hist2");
        pso_dsa_topk_scan2_       = make_pso("nc_dsa_topk_scan2");
        pso_dsa_topk_hist3_       = make_pso("nc_dsa_topk_hist3");
        pso_dsa_topk_scan3_       = make_pso("nc_dsa_topk_scan3");
        pso_dsa_topk_collect_     = make_pso("nc_dsa_topk_collect");
        pso_dsa_attn_sparse_ = make_pso("nc_dsa_attn_sparse");
        pso_moe_router_      = make_pso("nc_moe_router_topk10");
        pso_moe_w1_          = make_pso("nc_moe_mxfp4_w1_act");
        pso_moe_w2_          = make_pso("nc_moe_mxfp4_w2_reduce");
        pso_moe_group_unique_   = make_pso("nc_moe_group_unique");
        pso_moe_w1_grouped_     = make_pso("nc_moe_mxfp4_w1_grouped");
        pso_moe_w2_grouped_     = make_pso("nc_moe_mxfp4_w2_grouped");
        pso_moe_w2_reduce_norm_ = make_pso("nc_moe_w2_reduce_norm");
        pso_mtp_concat_      = make_pso("nc_mtp_concat_norm");
        pso_vec_add_         = make_pso("nc_vec_add");
        pso_argmax1_         = make_pso("nc_argmax_stage1");
        pso_argmax2_         = make_pso("nc_argmax_stage2");
        pso_lm_head_m1_      = make_pso("nc_lm_head_argmax_m1_q8");
        pso_lm_head_smallm_  = make_pso("nc_lm_head_smallm_q8");
        pso_lm_head_stage2_  = make_pso("nc_lm_head_argmax_stage2");

        if (!pso_embed_wide_ || !pso_qgemv_q8_ || !pso_qgemv_q8_4r_ || !pso_qgemm_q8_ ||
            !pso_qgemm_gdp_qkvg_ || !pso_qgemm_dsa_qkv_ || !pso_bf16_gemm_smallm_ ||
            !pso_gdp_scan_ || !pso_dsa_attn_dense_ || !pso_dsa_idx_scores_hist1_ ||
            !pso_dsa_topk_collect_ || !pso_moe_group_unique_ || !pso_moe_w1_grouped_ ||
            !pso_moe_w2_grouped_ || !pso_moe_w2_reduce_norm_ || !pso_lm_head_m1_ ||
            !pso_lm_head_smallm_ || !pso_lm_head_stage2_) {
            return false;
        }

        // Allocate per-layer states
        gdp_idx_for_layer_.assign((size_t)w_.cfg.num_blocks, -1);
        dsa_idx_for_layer_.assign((size_t)w_.cfg.num_blocks, -1);
        for (int i = 0; i < w_.cfg.num_blocks; ++i) {
            if (w_.layers[(size_t)i].is_linear) {
                gdp_idx_for_layer_[(size_t)i] = (int)gdp_states_.size();
                GDPLayerState st;
                st.conv_state = alloc_shared((size_t)3 * 16896 * sizeof(float));
                st.ssm_state  = alloc_shared((size_t)24 * 64 * 128 * sizeof(float));
                st.conv_snaps = alloc_shared((size_t)MAX_MTP_M * 3 * 16896 * sizeof(float));
                st.ssm_snaps  = alloc_shared((size_t)MAX_MTP_M * 24 * 64 * 128 * sizeof(float));
                gdp_states_.push_back(st);
            } else {
                dsa_idx_for_layer_[(size_t)i] = (int)dsa_states_.size();
                DSALayerState st;
                st.k_cache     = alloc_shared((size_t)max_ctx_ * 256 * sizeof(uint16_t));
                st.v_cache     = alloc_shared((size_t)max_ctx_ * 256 * sizeof(uint16_t));
                st.idx_k_cache = alloc_shared((size_t)max_ctx_ * 128 * sizeof(uint16_t));
                dsa_states_.push_back(st);
            }
        }

        mtp_enabled_ = (w_.mtp.present && mtp_k_ > 0);
        if (w_.mtp.present) {
            mtp_dsa_state_.k_cache     = alloc_shared((size_t)max_ctx_ * 256 * sizeof(uint16_t));
            mtp_dsa_state_.v_cache     = alloc_shared((size_t)max_ctx_ * 256 * sizeof(uint16_t));
            mtp_dsa_state_.idx_k_cache = alloc_shared((size_t)max_ctx_ * 128 * sizeof(uint16_t));
        }

        // Scratch buffers
        size_t D = (size_t)w_.cfg.hidden_size;
        tok_ids_buf_      = alloc_shared(MAX_BATCH * sizeof(int32_t));
        streams_buf_      = alloc_shared(MAX_BATCH * 3 * D * sizeof(float));
        x_h_buf_          = alloc_shared(MAX_BATCH * D * sizeof(uint16_t));
        x_f_buf_          = alloc_shared(MAX_BATCH * D * sizeof(float));
        shortcut_h_buf_   = alloc_shared(MAX_BATCH * D * sizeof(uint16_t));
        delta_f_buf_      = alloc_shared(MAX_BATCH * D * sizeof(float));

        qkv_raw_buf_      = alloc_shared(MAX_BATCH * 16896 * sizeof(float));
        gdp_mixed_buf_    = alloc_shared(MAX_BATCH * 16896 * sizeof(float));
        gdp_gate_buf_     = alloc_shared(MAX_BATCH * 1536 * sizeof(float));
        gdp_decay_buf_    = alloc_shared(MAX_BATCH * 24 * sizeof(float));
        gdp_beta_raw_buf_ = alloc_shared(MAX_BATCH * 72 * sizeof(float));
        gdp_g_buf_        = alloc_shared(MAX_BATCH * 24 * sizeof(float));
        gdp_beta_buf_     = alloc_shared(MAX_BATCH * 72 * sizeof(float));
        gdp_y_buf_        = alloc_shared(MAX_BATCH * 1536 * sizeof(float));
        gdp_norm_h_buf_   = alloc_shared(MAX_BATCH * 1536 * sizeof(uint16_t));

        dsa_q_h_buf_      = alloc_shared(MAX_BATCH * 4096 * sizeof(uint16_t));
        dsa_k_h_buf_      = alloc_shared(MAX_BATCH * 256 * sizeof(uint16_t));
        dsa_v_h_buf_      = alloc_shared(MAX_BATCH * 256 * sizeof(uint16_t));
        dsa_out_h_buf_    = alloc_shared(MAX_BATCH * 4096 * sizeof(uint16_t));
        idx_k_raw_buf_    = alloc_shared(MAX_BATCH * 128 * sizeof(float));
        idx_k_h_buf_      = alloc_shared(MAX_BATCH * 128 * sizeof(uint16_t));
        idx_qn_h_buf_     = alloc_shared(MAX_BATCH * D * sizeof(uint16_t));
        idx_q_h_buf_      = alloc_shared(MAX_BATCH * 512 * sizeof(uint16_t));
        idx_w_f_buf_      = alloc_shared(MAX_BATCH * 4 * sizeof(float));
        idx_topk_buf_     = alloc_shared(MAX_BATCH * 2048 * sizeof(uint32_t));

        dense_mid_h_buf_  = alloc_shared(MAX_BATCH * 12288 * sizeof(uint16_t));
        shared_mid_h_buf_ = alloc_shared(MAX_BATCH * 4096 * sizeof(uint16_t));
        router_logits_buf_= alloc_shared(MAX_BATCH * 512 * sizeof(float));
        exp_idx_buf_      = alloc_shared(MAX_BATCH * 10 * sizeof(uint32_t));
        exp_scores_buf_   = alloc_shared(MAX_BATCH * 10 * sizeof(float));
        latent_h_buf_     = alloc_shared(MAX_BATCH * 768 * sizeof(uint16_t));
        moe_mid_h_buf_    = alloc_shared(MAX_BATCH * 10 * 4096 * sizeof(uint16_t));
        moe_tiles_buf_    = alloc_shared(80 * 72); // sizeof(NcUniqueExp8) = 72
        moe_ind_w1_buf_   = alloc_shared(3 * sizeof(uint32_t));
        moe_ind_w2_buf_   = alloc_shared(3 * sizeof(uint32_t));
        moe_w2_part_buf_  = alloc_shared(8 * 10 * 768 * sizeof(float));
        routed_lat_f_buf_ = alloc_shared(MAX_BATCH * 768 * sizeof(float));
        routed_lat_h_buf_ = alloc_shared(MAX_BATCH * 768 * sizeof(uint16_t));

        mtp_emb_f_buf_    = alloc_shared(MAX_BATCH * D * sizeof(float));
        mtp_hid_f_buf_    = alloc_shared(MAX_BATCH * D * sizeof(float));
        mtp_cat_h_buf_    = alloc_shared(MAX_BATCH * 2 * D * sizeof(uint16_t));
        mtp_x_f_buf_      = alloc_shared(MAX_BATCH * D * sizeof(float));
        mtp_out_f_buf_    = alloc_shared(MAX_BATCH * D * sizeof(float));
        mtp_out_h_buf_    = alloc_shared(MAX_BATCH * D * sizeof(uint16_t));
        last_h_buf_       = alloc_shared(D * sizeof(float));
        verify_toks_buf_     = alloc_shared(MAX_MTP_M * sizeof(int32_t));
        prev_draft_toks_buf_ = alloc_shared(MAX_MTP_M * sizeof(int32_t));
        verify_h_save_buf_   = alloc_shared(MAX_MTP_M * D * sizeof(float));

        logits_buf_       = alloc_shared(MAX_MTP_M * (size_t)w_.cfg.vocab_size * sizeof(float));
        argmax_v_buf_     = alloc_shared(MAX_MTP_M * 256 * sizeof(float));
        argmax_i_buf_     = alloc_shared(MAX_MTP_M * 256 * sizeof(int32_t));
        argmax_out_buf_   = alloc_shared(MAX_MTP_M * sizeof(int32_t));
        size_t max_lm_blks = std::max<size_t>(((size_t)w_.cfg.vocab_size + 7) / 8,
                                              (size_t)MAX_MTP_M * (((size_t)w_.cfg.vocab_size + 31) / 32));
        lm_blk_v_buf_     = alloc_shared(max_lm_blks * sizeof(float));
        lm_blk_i_buf_     = alloc_shared(max_lm_blks * sizeof(int32_t));

        // Register all weight shards into MTLResidencySet keep-alive
        if (opts.keep_alive_sec > 0.0 && residency_.init(device_, queue_, opts.keep_alive_sec)) {
            std::vector<id<MTLBuffer>> wbufs;
            wbufs.reserve(w_.shards.size() + w_.extra_bufs.size());
            for (const auto& s : w_.shards) if (s.mtl_buf) wbufs.push_back(s.mtl_buf);
            for (id<MTLBuffer> b : w_.extra_bufs) if (b) wbufs.push_back(b);
            residency_.add_buffers(wbufs);
        }

        reset();
        return true;
    }

    void reset() override {
        pos_ = 0;
        mtp_pos_ = 0;
        current_tokens_.clear();
        for (const auto& st : gdp_states_) {
            std::memset([st.conv_state contents], 0, (size_t)3 * 16896 * sizeof(float));
            std::memset([st.ssm_state contents],  0, (size_t)24 * 64 * 128 * sizeof(float));
        }
    }

    void clear_prefix_cache() override {
        checkpoints_.clear();
    }

    EngineInfo info() const override {
        EngineInfo ei;
        ei.arch = ModelArch::NemoChonk;
        ei.spec_mode = mtp_enabled_ ? ("mtp(K=" + std::to_string(mtp_k_) + ")") : "none";
        ei.num_layers = w_.cfg.num_blocks;
        ei.hidden_size = w_.cfg.hidden_size;
        ei.num_experts = w_.cfg.num_experts;
        ei.top_k = w_.cfg.top_k;
        ei.max_ctx = max_ctx_;
        ei.eos_token_id = w_.cfg.eos_token_id;
        ei.im_end_token_id = w_.cfg.eos_token_id;
        ei.core_weight_bytes = w_.total_mapped_bytes;
        ei.residency_bytes = residency_.resident_bytes();
        ei.residency_active = residency_.active();
        ei.supports_vision = false;
        return ei;
    }

    const QwenTokenizer& tokenizer() const override { return tok_; }
    int current_pos() const override { return pos_; }
    uint64_t aux_hits() const override { return 0; }
    uint64_t aux_misses() const override { return 0; }

    PrefillResult prefill_impl(const std::vector<int32_t>& tokens,
                               const std::vector<int>& checkpoint_hints,
                               const SamplingParams& sampling,
                               bool use_cache)
    {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        PrefillResult pr;
        if (tokens.empty()) return pr;

        int start_idx = 0;
        if (use_cache && !checkpoints_.empty()) {
            const PrefixCheckpoint* best_cp = nullptr;
            int best_len = 0;
            for (const auto& cp : checkpoints_) {
                int len = (int)cp.tokens.size();
                if (len < (int)tokens.size() && len > best_len &&
                    std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin())) {
                    // Verify DSA KV cache still matches this exact prefix!
                    if ((int)current_tokens_.size() >= len &&
                        std::equal(cp.tokens.begin(), cp.tokens.end(), current_tokens_.begin())) {
                        best_len = len;
                        best_cp = &cp;
                    }
                }
            }
            if (best_cp) {
                restore_checkpoint(*best_cp);
                start_idx = best_len;
                pr.cached_tokens = best_len;
            } else {
                reset();
            }
        } else {
            reset();
        }

        int total = (int)tokens.size();
        int rem_tokens = total - start_idx;
        pr.computed_tokens = rem_tokens;

        // Adaptive chunk sizing bounded by prefill_bound_ms_
        int chunk_sz = std::min(MAX_BATCH, 128);
        size_t D = (size_t)w_.cfg.hidden_size;

        // Collect checkpoint positions we should save along the way
        std::vector<int> sorted_hints;
        if (use_cache) {
            for (int h : checkpoint_hints) {
                if (h > start_idx && h <= total) sorted_hints.push_back(h);
            }
            std::sort(sorted_hints.begin(), sorted_hints.end());
            sorted_hints.erase(std::unique(sorted_hints.begin(), sorted_hints.end()), sorted_hints.end());
        }
        size_t hint_i = 0;

        bool greedy = (sampling.temperature <= 0.0f);
        int cur = start_idx;
        while (cur < total) {
            int next_stop = std::min(total, cur + chunk_sz);
            if (hint_i < sorted_hints.size() && sorted_hints[hint_i] < next_stop) {
                next_stop = sorted_hints[hint_i];
            }
            uint32_t M = (uint32_t)(next_stop - cur);
            bool is_last = (next_stop == total);

            auto tc0 = Clock::now();
            run_main_forward(tokens.data() + cur, M, (uint32_t)cur,
                             /*snap_mode=*/0,
                             /*lm_mode=*/is_last ? 1u : 0u,
                             /*gpu_argmax=*/is_last && greedy);
            auto tc1 = Clock::now();

            // Prime MTP KV cache for positions [cur-1 .. next_stop-2] if MTP is present!
            if (w_.mtp.present && next_stop >= 2) {
                // First, if cur > 0, we have saved last_h_buf_ (hidden state of token cur-1)
                // paired with tokens[cur], which fills MTP slot cur-1!
                if (cur > 0) {
                    std::memcpy([mtp_hid_f_buf_ contents], [last_h_buf_ contents], D * sizeof(float));
                    run_mtp_forward(&tokens[cur], 1, (uint32_t)(cur - 1), false);
                }
                // Next, hidden states of tokens[cur .. next_stop-2] in x_f_buf_[0 .. M-2]
                // paired with tokens[cur+1 .. next_stop-1] fill MTP slots [cur .. next_stop-2]!
                if (M > 1) {
                    std::memcpy([mtp_hid_f_buf_ contents], [x_f_buf_ contents], (size_t)(M - 1) * D * sizeof(float));
                    run_mtp_forward(tokens.data() + cur + 1, M - 1, (uint32_t)cur, false);
                }
                mtp_pos_ = next_stop - 1;
            }

            // Always save last token's post-norm hidden state into last_h_buf_
            std::memcpy([last_h_buf_ contents],
                        (const float*)[x_f_buf_ contents] + (size_t)(M - 1) * D,
                        D * sizeof(float));

            pos_ = next_stop;
            current_tokens_.assign(tokens.begin(), tokens.begin() + pos_);

            if (hint_i < sorted_hints.size() && next_stop == sorted_hints[hint_i]) {
                save_checkpoint(current_tokens_);
                ++hint_i;
            }

            // Adaptive bounded-prefill chunk size adjustment
            if (prefill_bound_ms_ > 0 && !is_last && M == (uint32_t)chunk_sz) {
                double ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                if (ms > (double)prefill_bound_ms_ && chunk_sz > 16) {
                    chunk_sz = std::max(16, chunk_sz / 2);
                } else if (ms < (double)prefill_bound_ms_ * 0.35 && chunk_sz < MAX_BATCH) {
                    chunk_sz = std::min(MAX_BATCH, chunk_sz * 2);
                }
            }
            cur = next_stop;
        }

        if (greedy) {
            pr.first_token = ((const int32_t*)[argmax_out_buf_ contents])[0];
        } else {
            std::mt19937_64 rng(sampling.seed ? sampling.seed : std::random_device{}());
            pr.first_token = sample_from_logits((const float*)[logits_buf_ contents],
                                                w_.cfg.vocab_size, sampling, rng).token;
        }

        auto t1 = Clock::now();
        pr.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return pr;
    }

    PrefillResult prefill(const std::vector<int32_t>& tokens,
                          const SamplingParams& sampling = {}) override {
        return prefill_impl(tokens, {}, sampling, false);
    }

    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {}) override {
        return prefill_impl(tokens, checkpoint_hints, sampling, true);
    }

    StreamStats generate_stream(int32_t first_token,
                                int max_new_tokens,
                                int32_t eos_id,
                                int32_t im_end_id,
                                const SamplingParams& sampling,
                                const std::function<bool(int32_t)>& on_token,
                                int mtp_k_override = -1) override
    {
        using Clock = std::chrono::steady_clock;
        StreamStats ss{};
        if (max_new_tokens <= 0) return ss;

        int eff_k = (mtp_k_override >= 0) ? mtp_k_override : mtp_k_;
        eff_k = std::clamp(eff_k, 0, MAX_MTP_M - 1);
        bool use_mtp = (w_.mtp.present && eff_k > 0);
        bool greedy = (sampling.temperature <= 0.0f);
        std::mt19937_64 rng(sampling.seed ? sampling.seed : std::random_device{}());
        size_t D = (size_t)w_.cfg.hidden_size;

        int32_t cur_tok = first_token;

        // Plain autoregressive decode when MTP disabled
        if (!use_mtp) {
            for (int step = 0; step < max_new_tokens && pos_ < max_ctx_ - 1; ++step) {
                run_main_forward(&cur_tok, 1, (uint32_t)pos_, 0, 1, greedy);
                ++pos_;
                current_tokens_.push_back(cur_tok);
                std::memcpy([last_h_buf_ contents], [x_f_buf_ contents], D * sizeof(float));

                int32_t next_tok = greedy
                    ? ((const int32_t*)[argmax_out_buf_ contents])[0]
                    : sample_from_logits((const float*)[logits_buf_ contents], w_.cfg.vocab_size, sampling, rng).token;

                ss.spec_rounds++;
                if (next_tok == eos_id || next_tok == im_end_id) {
                    ss.hit_eos = true;
                    break;
                }
                ss.generated_tokens++;
                if (!on_token(next_tok)) break;
                cur_tok = next_tok;
            }
            return ss;
        }

        // Native chained MTP speculative decoding (depth K = eff_k) with ZERO-SYNC single-CommandBuffer rounds!
        // Each round fuses: [deferred GDP snapshot commit + MTP catch-up] + [all k chained drafts] + [M=k+1 verify]
        // into ONE single Metal command buffer (1 GPU sync per entire speculative round at ANY context length!).
        int32_t draft_toks[MAX_MTP_M];
        bool pending_commit = false;
        int  pending_accepted = 0;
        int  pending_mtp_pos = 0;

        while (ss.generated_tokens < max_new_tokens && pos_ + eff_k + 1 < max_ctx_) {
            int k = std::min(eff_k, max_new_tokens - ss.generated_tokens);
            if (k < 1) break;
            uint32_t M = (uint32_t)(k + 1);

            residency_.use();
            ((int32_t*)[verify_toks_buf_ contents])[0] = cur_tok;

            auto tr0 = Clock::now();
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];

            // 1. Deferred GDP snapshot commit from previous round (Blit on the SAME command buffer!)
            if (pending_commit) {
                enc_commit_gdp_snapshot(cmd, (uint32_t)pending_accepted);
            }

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            // 2. Deferred MTP KV catch-up from previous round (if accepted > 0)
            if (pending_commit && pending_accepted > 0) {
                enc_mtp_forward(enc, prev_draft_toks_buf_, 0,
                                verify_h_save_buf_, 0,
                                (uint32_t)pending_accepted,
                                (uint32_t)(pending_mtp_pos + 1),
                                /*run_lm_head=*/false);
            }

            // 3. Chain ALL k draft steps on GPU with zero CPU syncs!
            //    Draft step d writes its drafted token directly into verify_toks_buf_[d + 1]!
            for (int d = 0; d < k; ++d) {
                id<MTLBuffer> hid_buf = (d == 0)
                    ? (pending_commit ? verify_h_save_buf_ : last_h_buf_)
                    : mtp_out_f_buf_;
                uint64_t hid_off = (d == 0 && pending_commit)
                    ? (uint64_t)pending_accepted * D * sizeof(float)
                    : 0;
                enc_mtp_forward(enc, verify_toks_buf_, (uint64_t)d * sizeof(int32_t),
                                hid_buf, hid_off,
                                1, (uint32_t)(mtp_pos_ + d),
                                /*run_lm_head=*/true,
                                verify_toks_buf_, (uint64_t)(d + 1) * sizeof(int32_t));
            }

            // 4. Batched main-model verify for M = k + 1 tokens directly from verify_toks_buf_[0..k]!
            enc_main_forward(enc, verify_toks_buf_, 0, M, (uint32_t)pos_,
                             /*snap_mode=*/1,
                             /*lm_mode=*/2,
                             /*gpu_argmax=*/greedy);

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            auto tr1 = Clock::now();

            double round_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            ss.verify_ms += round_ms;
            ss.spec_drafted += k;
            ss.spec_rounds++;

            // Read GPU-drafted tokens [1..k] and save main hidden states [0..k]
            const int32_t* vtoks_in = (const int32_t*)[verify_toks_buf_ contents];
            for (int d = 0; d < k; ++d) draft_toks[d] = vtoks_in[d + 1];
            std::memcpy([verify_h_save_buf_ contents], [x_f_buf_ contents], (size_t)M * D * sizeof(float));

            // 5. Accept prefix + exact rejection / bonus token
            int accepted = 0;
            int32_t next_tok = 0;
            if (greedy) {
                const int32_t* vtoks = (const int32_t*)[argmax_out_buf_ contents];
                while (accepted < k && vtoks[accepted] == draft_toks[accepted]) {
                    ++accepted;
                }
                next_tok = vtoks[accepted];
            } else {
                const float* all_logits = (const float*)[logits_buf_ contents];
                int V = w_.cfg.vocab_size;
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                bool rejected = false;
                for (int d = 0; d < k; ++d) {
                    auto so = sample_from_logits(all_logits + (size_t)d * V, V, sampling, rng, -1, draft_toks[d]);
                    if (u01(rng) < so.probe_prob) {
                        ++accepted;
                    } else {
                        next_tok = sample_from_logits(all_logits + (size_t)d * V, V, sampling, rng, draft_toks[d]).token;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    next_tok = sample_from_logits(all_logits + (size_t)k * V, V, sampling, rng).token;
                }
            }
            ss.spec_accepted += accepted;

            // Advance logical state & defer physical GDP commit + MTP catch-up to start of next round!
            pending_commit = true;
            pending_accepted = accepted;
            pending_mtp_pos = mtp_pos_;
            if (accepted > 0) {
                std::memcpy([prev_draft_toks_buf_ contents], draft_toks, (size_t)accepted * sizeof(int32_t));
            }
            pos_ += (accepted + 1);
            current_tokens_.push_back(cur_tok);
            for (int d = 0; d < accepted; ++d) current_tokens_.push_back(draft_toks[d]);
            mtp_pos_ += (accepted + 1); // preserves invariant mtp_pos_ == pos_ - 1!

            // 6. Emit accepted draft tokens + final bonus/correction token
            bool stop_now = false;
            for (int d = 0; d < accepted; ++d) {
                int32_t t = draft_toks[d];
                if (t == eos_id || t == im_end_id) { ss.hit_eos = true; stop_now = true; break; }
                ss.generated_tokens++;
                if (!on_token(t) || ss.generated_tokens >= max_new_tokens) { stop_now = true; break; }
            }
            if (stop_now) break;

            if (next_tok == eos_id || next_tok == im_end_id) {
                ss.hit_eos = true;
                break;
            }
            ss.generated_tokens++;
            if (!on_token(next_tok)) break;
            cur_tok = next_tok;
        }

        // Flush final deferred GDP snapshot commit + MTP KV catch-up so engine state is 100% consistent on exit!
        if (pending_commit) {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            enc_commit_gdp_snapshot(cmd, (uint32_t)pending_accepted);
            if (pending_accepted > 0) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                enc_mtp_forward(enc, prev_draft_toks_buf_, 0,
                                verify_h_save_buf_, 0,
                                (uint32_t)pending_accepted,
                                (uint32_t)(pending_mtp_pos + 1),
                                /*run_lm_head=*/false);
                [enc endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            std::memcpy([last_h_buf_ contents],
                        (const float*)[verify_h_save_buf_ contents] + (size_t)pending_accepted * D,
                        D * sizeof(float));
        }
        return ss;
    }

    void warm_pipelines() override {
        reset();
        std::vector<int32_t> dummy = {w_.cfg.bos_token_id, 1000, 1001};
        prefill(dummy);
        reset();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        using Clock = std::chrono::steady_clock;
        reset();
        auto pf = prefill(prompt_ids);
        int32_t tok = pf.first_token;
        // Warmup 1 step then measure M=1
        run_main_forward(&tok, 1, (uint32_t)pos_, 0, 1, true);
        ++pos_;
        auto t0 = Clock::now();
        run_main_forward(&tok, 1, (uint32_t)pos_, 0, 1, true);
        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("[nemochonk/profile] M=1 full 40-block forward + lm_head (pos=%d): %.2f ms (%.1f tok/s raw)\n",
               pos_, ms, 1000.0 / ms);

        int32_t m3[3] = {tok, tok, tok};
        auto t3a = Clock::now();
        run_main_forward(m3, 3, (uint32_t)pos_, 1, 2, true);
        auto t3b = Clock::now();
        double ms3 = std::chrono::duration<double, std::milli>(t3b - t3a).count();
        printf("[nemochonk/profile] M=3 full 40-block verify + lm_head (pos=%d): %.2f ms\n", pos_, ms3);

        // Synthetic steady-state long-context timing at pos=8192, 32768, 65536 (if max_ctx allows!)
        if (max_ctx_ > 8196) {
            ensure_indexer_buffers();
            run_main_forward(m3, 3, 4096u, 1, 2, true); // warm sparse pipelines & buffers
        }
        for (uint32_t test_pos : {8192u, 32768u, 65536u}) {
            if ((int)(test_pos + 4) < max_ctx_) {
                auto tl0 = Clock::now();
                run_main_forward(m3, 3, test_pos, 1, 2, true);
                auto tl1 = Clock::now();
                double msl = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
                printf("[nemochonk/profile] M=3 full 40-block verify + GPU-DSA-Top2048 (pos=%u): %.2f ms\n", test_pos, msl);
            }
        }
        if (w_.mtp.present) {
            auto m0 = Clock::now();
            run_mtp_forward(&tok, 1, (uint32_t)mtp_pos_, true);
            auto m1 = Clock::now();
            double mms = std::chrono::duration<double, std::milli>(m1 - m0).count();
            printf("[nemochonk/profile] M=1 MTP 1-layer draft + lm_head: %.2f ms\n", mms);
        }
    }
};

} // namespace baremetal::nemochonk

namespace baremetal {
std::unique_ptr<ModelEngine> create_nemochonk_engine() {
    return std::make_unique<nemochonk::NemoChonkEngine>();
}
} // namespace baremetal
