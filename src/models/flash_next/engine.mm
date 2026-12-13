#import "engine.hpp"
#import "../../core/residency.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace baremetal::flash_next {
using baremetal::JsonValue;
using baremetal::JsonParser;
using baremetal::QwenTokenizer;
using baremetal::SamplingParams;
using baremetal::PrefillResult;

struct Multi4Params {
    uint32_t n0, n1, n2, n3;
    uint32_t tg1, tg2, tg3;
    uint32_t bits;
};

struct Multi4BatchParams {
    uint32_t n0, n1, n2, n3;
    uint32_t tg1, tg2, tg3;
    uint32_t bits;
    uint32_t M;
};

struct DedupTile {
    uint32_t cnt;
    uint32_t eid[40];
    uint32_t mask[40];
    uint32_t slot[40 * 4];
    float    w[40 * 4];
};

struct LinearLayerState {
    id<MTLBuffer> conv_state;        // [3, 10240] FP32
    id<MTLBuffer> ssm_state;         // [48, 128, 128] FP32
    id<MTLBuffer> conv_backup;       // [3, 10240] FP32 (for lossless MTP rollback)
    id<MTLBuffer> ssm_backup;        // [48, 128, 128] FP32
    id<MTLBuffer> mtp_qkv_save;      // [MAX_MTP_M, 10240] FP32
    id<MTLBuffer> mtp_a_save;        // [MAX_MTP_M, 48] FP32
    id<MTLBuffer> mtp_b_save;        // [MAX_MTP_M, 48] FP32
};

struct FullAttnLayerState {
    id<MTLBuffer> k_cache;     // [2, max_seq, 256] FP16
    id<MTLBuffer> v_cache;     // [2, max_seq, 256] FP16
    id<MTLBuffer> raw_k_cache; // [max_seq, 128] FP16
    id<MTLBuffer> blk_k_cache; // [max_seq/4, 128] FP16
};

static constexpr int MAX_BATCH = 512;
static constexpr int MAX_MTP_M = 8; // up to K=7 draft tokens -> M=8 verify!

// Exact fast CPU sampler over unified-memory FP32 logits (supports temperature, top_k, top_p,
// and exact residual resampling excluding a rejected MTP draft token!).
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
    // Prune logits whose exp((v - max_l)/T) < ~1.5e-8 (zero practical probability mass)
    float cutoff = max_l - 18.0f * sp.temperature;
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

    // Apply top_p nucleus truncation if < 1.0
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
        if (r <= acc) {
            out.token = cands[i].id;
            break;
        }
    }
    return out;
}

struct QFlashEngine::Impl {
    baremetal::MetalResidency residency;
    int prefill_bound_ms = 2000;
    int adaptive_batch = MAX_BATCH;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Single-token pipelines
    id<MTLComputePipelineState> pso_embed_q4 = nil;
    id<MTLComputePipelineState> pso_embed_q8 = nil;
    id<MTLComputePipelineState> pso_hc_norm = nil;
    id<MTLComputePipelineState> pso_hc_mix_down_q8 = nil;
    id<MTLComputePipelineState> pso_hc_mix_down_q4 = nil;
    id<MTLComputePipelineState> pso_hc_mix_up_q8 = nil;
    id<MTLComputePipelineState> pso_hc_mix_up_q4 = nil;
    id<MTLComputePipelineState> pso_qgemv_q8 = nil;
    id<MTLComputePipelineState> pso_qgemv_q4 = nil;
    id<MTLComputePipelineState> pso_qgemv_multi4 = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_ple_gate_conv = nil;
    id<MTLComputePipelineState> pso_dn_conv1d = nil;
    id<MTLComputePipelineState> pso_dn_rec_fused = nil;
    id<MTLComputePipelineState> pso_attn_prep_q = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv = nil;
    id<MTLComputePipelineState> pso_qsa_update = nil;
    id<MTLComputePipelineState> pso_qsa_score = nil;
    id<MTLComputePipelineState> pso_qsa_top512 = nil;
    id<MTLComputePipelineState> pso_attn_sdpa = nil;
    id<MTLComputePipelineState> pso_moe_topk10 = nil;
    id<MTLComputePipelineState> pso_moe_all11_gu = nil;
    id<MTLComputePipelineState> pso_moe_down_hc = nil;
    id<MTLComputePipelineState> pso_lm_stage1_q8 = nil;
    id<MTLComputePipelineState> pso_lm_stage2 = nil;
    id<MTLComputePipelineState> pso_rms_single = nil;
    id<MTLComputePipelineState> pso_mtp_add = nil;

    // Batched M-token pipelines (prefill + MTP verify + 1-CB MTP draft!)
    id<MTLComputePipelineState> pso_embed_from_buf_q4 = nil;
    id<MTLComputePipelineState> pso_embed_from_buf_q8 = nil;
    id<MTLComputePipelineState> pso_embed_1x_batch_q4 = nil;
    id<MTLComputePipelineState> pso_embed_1x_batch_q8 = nil;
    id<MTLComputePipelineState> pso_rms_norm_batch = nil;
    id<MTLComputePipelineState> pso_mtp_add_batch = nil;
    id<MTLComputePipelineState> pso_embed_batch_q4 = nil;
    id<MTLComputePipelineState> pso_embed_batch_q8 = nil;
    id<MTLComputePipelineState> pso_hc_norm_batch = nil;
    id<MTLComputePipelineState> pso_hc_mix_down_batch = nil;
    id<MTLComputePipelineState> pso_hc_mix_up_batch = nil;
    id<MTLComputePipelineState> pso_hc_inj_only_batch = nil;
    id<MTLComputePipelineState> pso_hc_up_reduce_epilogue = nil;
    id<MTLComputePipelineState> pso_qgemm_batch = nil;
    id<MTLComputePipelineState> pso_qgemm_prefill_sgmm = nil;
    id<MTLComputePipelineState> pso_qgemm_prefill_sgmm64 = nil;
    id<MTLComputePipelineState> pso_qgemm_multi4_batch = nil;
    id<MTLComputePipelineState> pso_ple_batch = nil;
    id<MTLComputePipelineState> pso_dn_conv1d_batch = nil;
    id<MTLComputePipelineState> pso_dn_rec_batch = nil;
    id<MTLComputePipelineState> pso_dn_prefill_prep = nil;
    id<MTLComputePipelineState> pso_dn_prefill_scan = nil;
    id<MTLComputePipelineState> pso_dn_prefill_norm_gate = nil;
    id<MTLComputePipelineState> pso_attn_prep_q_batch = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv_batch = nil;
    id<MTLComputePipelineState> pso_qsa_batch = nil;
    id<MTLComputePipelineState> pso_qsa_score_batch = nil;
    id<MTLComputePipelineState> pso_qsa_top512_batch = nil;
    id<MTLComputePipelineState> pso_attn_sdpa_batch = nil;
    id<MTLComputePipelineState> pso_moe_router_batch = nil;
    id<MTLComputePipelineState> pso_moe_topk10_batch = nil;
    id<MTLComputePipelineState> pso_moe_shared_gu_batch = nil;
    id<MTLComputePipelineState> pso_moe_shared_gu_f32_batch = nil;
    id<MTLComputePipelineState> pso_swiglu_batch = nil;
    id<MTLComputePipelineState> pso_moe_group_experts = nil;
    id<MTLComputePipelineState> pso_moe_group_experts8 = nil;
    id<MTLComputePipelineState> pso_moe_group_experts16 = nil;
    id<MTLComputePipelineState> pso_moe_routed_grouped_gu = nil;
    id<MTLComputePipelineState> pso_moe_routed_grouped_down = nil;
    id<MTLComputePipelineState> pso_moe_routed_amx_gu = nil;
    id<MTLComputePipelineState> pso_moe_routed_amx_down = nil;
    id<MTLComputePipelineState> pso_moe_routed_amx16_gu = nil;
    id<MTLComputePipelineState> pso_moe_routed_amx16_down = nil;
    id<MTLComputePipelineState> pso_moe_reduce_hc_batch = nil;
    id<MTLComputePipelineState> pso_moe_routed10_gu_batch = nil;
    id<MTLComputePipelineState> pso_moe_down_hc_batch = nil;
    id<MTLComputePipelineState> pso_lm_batch_s1_q8 = nil;
    id<MTLComputePipelineState> pso_lm_batch_s2 = nil;

    ModelWeights weights;
    EngramStreamer engram;
    bool use_engram = true;
    int max_seq = 16384;
    int pos = 0;

    std::vector<LinearLayerState> dn_states;
    std::vector<FullAttnLayerState> fa_states;
    FullAttnLayerState mtp_fa_state;
    id<MTLBuffer> ple_conv_state = nil;
    id<MTLBuffer> ple_conv_backup = nil;

    // Saved PLE inputs for MTP rollback (only 1 layer!)
    id<MTLBuffer> buf_ple_hc_save = nil;   // [MAX_MTP_M, 10240] FP32
    id<MTLBuffer> buf_ple_keys_save = nil; // [MAX_MTP_M, 10240] FP32
    id<MTLBuffer> buf_ple_vals_save = nil; // [MAX_MTP_M, 2560] FP32

    // Batched scratch buffers (sized for MAX_BATCH = 32 -> total ~16 MB!)
    id<MTLBuffer> buf_tok_ids = nil;     // [MAX_BATCH] U32
    id<MTLBuffer> buf_hc_state = nil;    // [MAX_BATCH, 10240] FP32
    id<MTLBuffer> buf_hc_normed = nil;   // [MAX_BATCH, 10240] FP32
    id<MTLBuffer> buf_hc_lowrank = nil;  // [MAX_BATCH, 320] FP32
    id<MTLBuffer> buf_hc_mixed = nil;    // [MAX_BATCH, 2560] FP32
    id<MTLBuffer> buf_hc_inj_part = nil; // [MAX_BATCH, 4] FP32 (single-tok uses first 4 floats too!)

    id<MTLBuffer> buf_mtp_emb = nil;     // [2560] FP32
    id<MTLBuffer> buf_mtp_norm_e = nil;  // [2560] FP32
    id<MTLBuffer> buf_mtp_eproj = nil;   // [2560] FP32

    id<MTLBuffer> buf_ple_emb = nil;     // [MAX_BATCH, 2560] FP32
    id<MTLBuffer> buf_ple_keys = nil;    // [MAX_BATCH, 10240] FP32
    id<MTLBuffer> buf_ple_vals = nil;    // [MAX_BATCH, 2560] FP32

    id<MTLBuffer> buf_dn_qkv = nil;      // [MAX_BATCH, 10240] FP32
    id<MTLBuffer> buf_dn_conv = nil;     // [MAX_BATCH, 10240] FP32
    id<MTLBuffer> buf_dn_z = nil;        // [MAX_BATCH, 6144] FP32
    id<MTLBuffer> buf_dn_a = nil;        // [MAX_BATCH, 48] FP32
    id<MTLBuffer> buf_dn_b = nil;        // [MAX_BATCH, 48] FP32
    id<MTLBuffer> buf_dn_out = nil;      // [MAX_BATCH, 6144] FP32

    id<MTLBuffer> buf_fa_qraw = nil;     // [MAX_BATCH, 12288] FP32
    id<MTLBuffer> buf_fa_q = nil;        // [MAX_BATCH, 6144] FP32
    id<MTLBuffer> buf_fa_gate = nil;     // [MAX_BATCH, 6144] FP32
    id<MTLBuffer> buf_fa_k = nil;        // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_fa_v = nil;        // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_fa_out = nil;      // [MAX_BATCH, 6144] FP32
    id<MTLBuffer> buf_qsa_qk = nil;      // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_qsa_iq = nil;      // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_qsa_scores = nil;  // [max_seq/4] FP32
    id<MTLBuffer> buf_qsa_sel = nil;     // [MAX_BATCH, 512] U32

    id<MTLBuffer> buf_moe_logits = nil;  // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_moe_top_idx = nil; // [MAX_BATCH, 10] U32
    id<MTLBuffer> buf_moe_top_w = nil;   // [MAX_BATCH, 10] FP32
    id<MTLBuffer> buf_moe_sh_w = nil;    // [MAX_BATCH] FP32
    id<MTLBuffer> buf_moe_act = nil;      // [MAX_BATCH, 11 * 640] FP16
    id<MTLBuffer> buf_moe_sh_gate = nil;  // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_moe_sh_up = nil;    // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_moe_sh_act = nil;   // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_moe_sh_out = nil;   // [MAX_BATCH, 2560] FP32
    id<MTLBuffer> buf_moe_slot_out = nil; // [MAX_BATCH, 10 * 2560] FP32
    id<MTLBuffer> buf_moe_tiles = nil;    // [MAX_BATCH * 10] ExpertTile (40 B each)
    id<MTLBuffer> buf_moe_ind_gu = nil;   // 12 B MTLDispatchThreadgroupsIndirectArguments
    id<MTLBuffer> buf_moe_ind_dn = nil;   // 12 B MTLDispatchThreadgroupsIndirectArguments
    id<MTLBuffer> buf_moe_dedup = nil;    // [MAX_BATCH / 4] DedupTile

    id<MTLBuffer> buf_lm_logits = nil;
    id<MTLBuffer> buf_lm_logits_batch = nil; // [MAX_MTP_M, vocab_size] FP32 (only written when sampling!)
    id<MTLBuffer> buf_lm_blk_val = nil;  // [MAX_MTP_M, ceil(V/16)] FP32
    id<MTLBuffer> buf_lm_blk_idx = nil;  // [MAX_MTP_M, ceil(V/16)] U32
    id<MTLBuffer> buf_lm_out_tok = nil;  // [MAX_MTP_M] U32
    id<MTLBuffer> buf_lm_out_val = nil;  // [MAX_MTP_M] FP32

    // Exact multi-checkpoint prefix state cache (~112 MB per checkpoint, up to 8 checkpoints)
    struct PrefixCheckpoint {
        int pos = 0;
        int64_t engram_hist[2] = {0, 0};
        std::vector<float> hc_state_last;             // [10240] Layer-47 HC state of token (pos - 1)
        std::vector<uint8_t> ple_conv;                // [3, 2560] FP32
        std::vector<int> linear_layers;               // layer indices
        std::vector<std::vector<uint8_t>> dn_conv;    // per linear layer
        std::vector<std::vector<uint8_t>> dn_ssm;     // per linear layer
    };
    static constexpr size_t MAX_PREFIX_CHECKPOINTS = 8;
    std::vector<int32_t> cached_tokens;
    std::vector<PrefixCheckpoint> checkpoints;

    void save_prefix_checkpoint(int cp_pos, const float* hc_last_10240) {
        if (cp_pos <= 0) return;
        // Avoid duplicating an existing checkpoint at the exact same position
        for (const auto& c : checkpoints) {
            if (c.pos == cp_pos) return;
        }
        // Evict oldest intermediate checkpoint if full (preserve checkpoints[0] = system+tools root!)
        if (checkpoints.size() >= MAX_PREFIX_CHECKPOINTS) {
            checkpoints.erase(checkpoints.begin() + 1);
        }

        PrefixCheckpoint cp;
        cp.pos = cp_pos;
        engram.save_state(cp.engram_hist);
        cp.hc_state_last.assign(hc_last_10240, hc_last_10240 + 10240);
        cp.ple_conv.resize(ple_conv_state.length);
        std::memcpy(cp.ple_conv.data(), ple_conv_state.contents, ple_conv_state.length);

        for (int li = 0; li < weights.cfg.num_layers; ++li) {
            if (weights.layers[li].is_linear) cp.linear_layers.push_back(li);
        }
        size_t nlin = cp.linear_layers.size();
        cp.dn_conv.resize(nlin);
        cp.dn_ssm.resize(nlin);
        for (size_t i = 0; i < nlin; ++i) {
            int li = cp.linear_layers[i];
            cp.dn_conv[i].resize(dn_states[li].conv_state.length);
            cp.dn_ssm[i].resize(dn_states[li].ssm_state.length);
        }
        PrefixCheckpoint* cp_ptr = &cp;
        const auto* dn_ptr = &dn_states;
        dispatch_apply(nlin, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            int li = cp_ptr->linear_layers[i];
            std::memcpy(cp_ptr->dn_conv[i].data(), (*dn_ptr)[li].conv_state.contents, (*dn_ptr)[li].conv_state.length);
            std::memcpy(cp_ptr->dn_ssm[i].data(),  (*dn_ptr)[li].ssm_state.contents,  (*dn_ptr)[li].ssm_state.length);
        });
        checkpoints.push_back(std::move(cp));
    }

    void restore_prefix_checkpoint(size_t idx) {
        const PrefixCheckpoint& cp = checkpoints[idx];
        pos = cp.pos;
        engram.restore_state(cp.engram_hist);
        std::memcpy(ple_conv_state.contents, cp.ple_conv.data(), cp.ple_conv.size());

        const PrefixCheckpoint* cp_ptr = &cp;
        auto* dn_ptr = &dn_states;
        size_t nlin = cp.linear_layers.size();
        dispatch_apply(nlin, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            int li = cp_ptr->linear_layers[i];
            std::memcpy((*dn_ptr)[li].conv_state.contents, cp_ptr->dn_conv[i].data(), cp_ptr->dn_conv[i].size());
            std::memcpy((*dn_ptr)[li].ssm_state.contents,  cp_ptr->dn_ssm[i].data(),  cp_ptr->dn_ssm[i].size());
        });

        std::memcpy(buf_hc_state.contents, cp.hc_state_last.data(), 10240 * sizeof(float));
        checkpoints.resize(idx + 1);
        cached_tokens.resize((size_t)cp.pos);
    }

    id<MTLComputePipelineState> make_pso(NSString* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) { fprintf(stderr, "Metal function not found: %s\n", name.UTF8String); return nil; }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Pipeline error for %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); return nil; }
        return pso;
    }

    id<MTLBuffer> make_buf(size_t bytes) {
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) std::memset(b.contents, 0, bytes);
        return b;
    }

    // ---- Single-token helpers ----
    void enc_qgemv(id<MTLComputeCommandEncoder> enc,
                   id<MTLBuffer> x,
                   const QTensor& w,
                   id<MTLBuffer> out,
                   id<MTLBuffer> inj_part,
                   uint32_t op_mode,
                   uint64_t x_off = 0,
                   uint64_t out_off = 0)
    {
        id<MTLComputePipelineState> pso = (w.bits == 8) ? pso_qgemv_q8 : pso_qgemv_q4;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:w.w_buf offset:w.w_off atIndex:1];
        [enc setBuffer:w.s_buf offset:w.s_off atIndex:2];
        [enc setBuffer:w.b_buf offset:w.b_off atIndex:3];
        [enc setBuffer:out offset:out_off atIndex:4];
        [enc setBuffer:(inj_part ? inj_part : buf_hc_inj_part) offset:0 atIndex:5];
        uint32_t N = (uint32_t)w.out_dim, K = (uint32_t)w.in_dim;
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&op_mode length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_multi4_2560(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x,
                         const QTensor& w0, id<MTLBuffer> o0,
                         const QTensor& w1, id<MTLBuffer> o1,
                         const QTensor& w2, id<MTLBuffer> o2,
                         const QTensor& w3, id<MTLBuffer> o3)
    {
        if (w0.bits == w1.bits && w0.bits == w2.bits && w0.bits == w3.bits) {
            uint32_t t0 = ((uint32_t)w0.out_dim + 31) / 32;
            uint32_t t1 = ((uint32_t)w1.out_dim + 31) / 32;
            uint32_t t2 = ((uint32_t)w2.out_dim + 31) / 32;
            uint32_t t3 = ((uint32_t)w3.out_dim + 31) / 32;
            Multi4Params P{(uint32_t)w0.out_dim, (uint32_t)w1.out_dim, (uint32_t)w2.out_dim, (uint32_t)w3.out_dim,
                           t0, t0 + t1, t0 + t1 + t2, (uint32_t)w0.bits};
            [enc setComputePipelineState:pso_qgemv_multi4];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w0.w_buf offset:w0.w_off atIndex:1]; [enc setBuffer:w0.s_buf offset:w0.s_off atIndex:2]; [enc setBuffer:w0.b_buf offset:w0.b_off atIndex:3]; [enc setBuffer:o0 offset:0 atIndex:4];
            [enc setBuffer:w1.w_buf offset:w1.w_off atIndex:5]; [enc setBuffer:w1.s_buf offset:w1.s_off atIndex:6]; [enc setBuffer:w1.b_buf offset:w1.b_off atIndex:7]; [enc setBuffer:o1 offset:0 atIndex:8];
            [enc setBuffer:w2.w_buf offset:w2.w_off atIndex:9]; [enc setBuffer:w2.s_buf offset:w2.s_off atIndex:10];[enc setBuffer:w2.b_buf offset:w2.b_off atIndex:11];[enc setBuffer:o2 offset:0 atIndex:12];
            [enc setBuffer:w3.w_buf offset:w3.w_off atIndex:13];[enc setBuffer:w3.s_buf offset:w3.s_off atIndex:14];[enc setBuffer:w3.b_buf offset:w3.b_off atIndex:15];[enc setBuffer:o3 offset:0 atIndex:16];
            [enc setBytes:&P length:sizeof(P) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            enc_qgemv(enc, x, w0, o0, nil, 0); enc_qgemv(enc, x, w1, o1, nil, 0);
            enc_qgemv(enc, x, w2, o2, nil, 0); enc_qgemv(enc, x, w3, o3, nil, 0);
        }
    }

    void enc_hc_pre(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, bool has_inj) {
        uint32_t D = (uint32_t)weights.cfg.hidden_size;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_hc_norm];
        [enc setBuffer:buf_hc_state offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:(hc.input_mix_down.bits == 8 ? pso_hc_mix_down_q8 : pso_hc_mix_down_q4)];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
        [enc setBuffer:(has_inj ? hc.block_inject_weight.buf : hc.hc_norm.buf) offset:(has_inj ? hc.block_inject_weight.off : hc.hc_norm.off) atIndex:4];
        [enc setBuffer:buf_hc_lowrank offset:0 atIndex:5];
        [enc setBuffer:buf_hc_inj_part offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(has_inj ? 162 : 160, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:(hc.input_mix_up.bits == 8 ? pso_hc_mix_up_q8 : pso_hc_mix_up_q4)];
        [enc setBuffer:buf_hc_lowrank offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:4];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:5];
        [enc setBytes:&D length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ---- Batched M-token helpers ----
    void enc_qgemm_batch(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x,
                         const QTensor& w,
                         id<MTLBuffer> out,
                         id<MTLBuffer> inject_w,
                         uint32_t M,
                         uint32_t op_mode)
    {
        uint32_t N = (uint32_t)w.out_dim, K = (uint32_t)w.in_dim, bits = (uint32_t)w.bits;
        if (M >= 48 && N >= 256 && (K % 64) == 0) {
            [enc setComputePipelineState:pso_qgemm_prefill_sgmm64];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w.w_buf offset:w.w_off atIndex:1];
            [enc setBuffer:w.s_buf offset:w.s_off atIndex:2];
            [enc setBuffer:w.b_buf offset:w.b_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBuffer:(inject_w ? inject_w : buf_hc_inj_part) offset:0 atIndex:5];
            [enc setBytes:&N length:4 atIndex:6];
            [enc setBytes:&K length:4 atIndex:7];
            [enc setBytes:&M length:4 atIndex:8];
            [enc setBytes:&bits length:4 atIndex:9];
            [enc setBytes:&op_mode length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (M >= 16 && N >= 256 && (K % 64) == 0) {
            [enc setComputePipelineState:pso_qgemm_prefill_sgmm];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w.w_buf offset:w.w_off atIndex:1];
            [enc setBuffer:w.s_buf offset:w.s_off atIndex:2];
            [enc setBuffer:w.b_buf offset:w.b_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBuffer:(inject_w ? inject_w : buf_hc_inj_part) offset:0 atIndex:5];
            [enc setBytes:&N length:4 atIndex:6];
            [enc setBytes:&K length:4 atIndex:7];
            [enc setBytes:&M length:4 atIndex:8];
            [enc setBytes:&bits length:4 atIndex:9];
            [enc setBytes:&op_mode length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_qgemm_batch];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w.w_buf offset:w.w_off atIndex:1];
        [enc setBuffer:w.s_buf offset:w.s_off atIndex:2];
        [enc setBuffer:w.b_buf offset:w.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:(inject_w ? inject_w : buf_hc_inj_part) offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&M length:4 atIndex:8];
        [enc setBytes:&bits length:4 atIndex:9];
        [enc setBytes:&op_mode length:4 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_multi4_batch(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> x,
                          const QTensor& w0, id<MTLBuffer> o0,
                          const QTensor& w1, id<MTLBuffer> o1,
                          const QTensor& w2, id<MTLBuffer> o2,
                          const QTensor& w3, id<MTLBuffer> o3,
                          uint32_t M)
    {
        if (M >= 16) {
            // Hardware AMX simdgroup_matrix BM=32 prefill (reads every dense weight ONCE per 32 tokens!)
            enc_qgemm_batch(enc, x, w0, o0, nil, M, 0);
            enc_qgemm_batch(enc, x, w1, o1, nil, M, 0);
            enc_qgemm_batch(enc, x, w2, o2, nil, M, 0);
            enc_qgemm_batch(enc, x, w3, o3, nil, M, 0);
            return;
        }
        if (w0.bits == w1.bits && w0.bits == w2.bits && w0.bits == w3.bits) {
            uint32_t t0 = ((uint32_t)w0.out_dim + 15) / 16;
            uint32_t t1 = ((uint32_t)w1.out_dim + 15) / 16;
            uint32_t t2 = ((uint32_t)w2.out_dim + 15) / 16;
            uint32_t t3 = ((uint32_t)w3.out_dim + 15) / 16;
            Multi4BatchParams P{(uint32_t)w0.out_dim, (uint32_t)w1.out_dim, (uint32_t)w2.out_dim, (uint32_t)w3.out_dim,
                                t0, t0 + t1, t0 + t1 + t2, (uint32_t)w0.bits, M};
            [enc setComputePipelineState:pso_qgemm_multi4_batch];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w0.w_buf offset:w0.w_off atIndex:1]; [enc setBuffer:w0.s_buf offset:w0.s_off atIndex:2]; [enc setBuffer:w0.b_buf offset:w0.b_off atIndex:3]; [enc setBuffer:o0 offset:0 atIndex:4];
            [enc setBuffer:w1.w_buf offset:w1.w_off atIndex:5]; [enc setBuffer:w1.s_buf offset:w1.s_off atIndex:6]; [enc setBuffer:w1.b_buf offset:w1.b_off atIndex:7]; [enc setBuffer:o1 offset:0 atIndex:8];
            [enc setBuffer:w2.w_buf offset:w2.w_off atIndex:9]; [enc setBuffer:w2.s_buf offset:w2.s_off atIndex:10];[enc setBuffer:w2.b_buf offset:w2.b_off atIndex:11];[enc setBuffer:o2 offset:0 atIndex:12];
            [enc setBuffer:w3.w_buf offset:w3.w_off atIndex:13];[enc setBuffer:w3.s_buf offset:w3.s_off atIndex:14];[enc setBuffer:w3.b_buf offset:w3.b_off atIndex:15];[enc setBuffer:o3 offset:0 atIndex:16];
            [enc setBytes:&P length:sizeof(P) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            enc_qgemm_batch(enc, x, w0, o0, nil, M, 0);
            enc_qgemm_batch(enc, x, w1, o1, nil, M, 0);
            enc_qgemm_batch(enc, x, w2, o2, nil, M, 0);
            enc_qgemm_batch(enc, x, w3, o3, nil, M, 0);
        }
    }

    void enc_hc_pre_batch(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, uint32_t M, bool has_inj) {
        uint32_t D = (uint32_t)weights.cfg.hidden_size;
        float eps = weights.cfg.rms_norm_eps;
        uint32_t y_tiles = (M + 3) / 4;

        [enc setComputePipelineState:pso_hc_norm_batch];
        [enc setBuffer:buf_hc_state offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (M >= 16) {
            // AMX simdgroup_matrix BM=32 Hyper-Connections (8x fewer weight reads!)
            enc_qgemm_batch(enc, buf_hc_normed, hc.input_mix_down, buf_hc_lowrank, nil, M, 3);
            if (has_inj) {
                [enc setComputePipelineState:pso_hc_inj_only_batch];
                [enc setBuffer:buf_hc_normed offset:0 atIndex:0];
                [enc setBuffer:hc.block_inject_weight.buf offset:hc.block_inject_weight.off atIndex:1];
                [enc setBuffer:buf_hc_inj_part offset:0 atIndex:2];
                [enc setBytes:&M length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_qgemm_batch(enc, buf_hc_lowrank, hc.input_mix_up, buf_dn_qkv, nil, M, 0);
            [enc setComputePipelineState:pso_hc_up_reduce_epilogue];
            [enc setBuffer:buf_dn_qkv offset:0 atIndex:0];
            [enc setBuffer:buf_hc_normed offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(10, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        uint32_t bits_dn = (uint32_t)hc.input_mix_down.bits;
        [enc setComputePipelineState:pso_hc_mix_down_batch];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
        [enc setBuffer:(has_inj ? hc.block_inject_weight.buf : hc.hc_norm.buf) offset:(has_inj ? hc.block_inject_weight.off : hc.hc_norm.off) atIndex:4];
        [enc setBuffer:buf_hc_lowrank offset:0 atIndex:5];
        [enc setBuffer:buf_hc_inj_part offset:0 atIndex:6];
        [enc setBytes:&M length:4 atIndex:7];
        [enc setBytes:&bits_dn length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(has_inj ? 162 : 160, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t bits_up = (uint32_t)hc.input_mix_up.bits;
        [enc setComputePipelineState:pso_hc_mix_up_batch];
        [enc setBuffer:buf_hc_lowrank offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:4];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:5];
        [enc setBytes:&D length:4 atIndex:6];
        [enc setBytes:&M length:4 atIndex:7];
        [enc setBytes:&bits_up length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(D / 8, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode 1-token forward pass
    void encode_token_forward(id<MTLComputeCommandEncoder> enc,
                              int32_t token_id,
                              uint32_t cur_pos,
                              bool compute_logits,
                              bool save_logits)
    {
        const auto& cfg = weights.cfg;
        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t hc_cnt = (uint32_t)cfg.hc_count;
        uint32_t tok_u = (uint32_t)token_id;
        float eps = cfg.rms_norm_eps;
        float theta = cfg.rope_theta;

        [enc setComputePipelineState:(weights.embed_tokens.bits == 8 ? pso_embed_q8 : pso_embed_q4)];
        [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
        [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
        [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_hc_state offset:0 atIndex:3];
        [enc setBytes:&tok_u length:4 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&hc_cnt length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int li = 0; li < cfg.num_layers; ++li) {
            const auto& L = weights.layers[li];

            if (L.ple.present && use_engram) {
                enc_qgemv(enc, buf_ple_emb, L.ple.key_proj, buf_ple_keys, nil, 0);
                enc_qgemv(enc, buf_ple_emb, L.ple.value_proj, buf_ple_vals, nil, 0);

                [enc setComputePipelineState:pso_ple_gate_conv];
                [enc setBuffer:buf_hc_state offset:0 atIndex:0];
                [enc setBuffer:buf_ple_keys offset:0 atIndex:1];
                [enc setBuffer:buf_ple_vals offset:0 atIndex:2];
                [enc setBuffer:L.ple.norm_key.buf offset:L.ple.norm_key.off atIndex:3];
                [enc setBuffer:L.ple.norm_query.buf offset:L.ple.norm_query.off atIndex:4];
                [enc setBuffer:L.ple.norm_conv.buf offset:L.ple.norm_conv.off atIndex:5];
                [enc setBuffer:L.ple.conv1d_weight.buf offset:L.ple.conv1d_weight.off atIndex:6];
                [enc setBuffer:ple_conv_state offset:0 atIndex:7];
                [enc setBytes:&D length:4 atIndex:8];
                [enc setBytes:&eps length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            enc_hc_pre(enc, L.attn_hc, true);

            if (L.is_linear) {
                const auto& dn = L.linear_attn;
                const auto& st = dn_states[li];

                enc_multi4_2560(enc, buf_hc_mixed,
                                dn.in_proj_qkv, buf_dn_qkv,
                                dn.in_proj_z,   buf_dn_z,
                                dn.in_proj_a,   buf_dn_a,
                                dn.in_proj_b,   buf_dn_b);

                uint32_t C = 10240;
                [enc setComputePipelineState:pso_dn_conv1d];
                [enc setBuffer:buf_dn_qkv offset:0 atIndex:0];
                [enc setBuffer:st.conv_state offset:0 atIndex:1];
                [enc setBuffer:dn.conv1d_weight.buf offset:dn.conv1d_weight.off atIndex:2];
                [enc setBuffer:buf_dn_conv offset:0 atIndex:3];
                [enc setBytes:&C length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(C / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_dn_rec_fused];
                [enc setBuffer:buf_dn_conv offset:0 atIndex:0];
                [enc setBuffer:buf_dn_z offset:0 atIndex:1];
                [enc setBuffer:buf_dn_a offset:0 atIndex:2];
                [enc setBuffer:buf_dn_b offset:0 atIndex:3];
                [enc setBuffer:dn.A_log.buf offset:dn.A_log.off atIndex:4];
                [enc setBuffer:dn.dt_bias.buf offset:dn.dt_bias.off atIndex:5];
                [enc setBuffer:dn.norm_weight.buf offset:dn.norm_weight.off atIndex:6];
                [enc setBuffer:st.ssm_state offset:0 atIndex:7];
                [enc setBuffer:buf_dn_out offset:0 atIndex:8];
                [enc setBytes:&eps length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(48, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                enc_qgemv(enc, buf_dn_out, dn.out_proj, buf_hc_state, buf_hc_inj_part, 2);
            } else {
                const auto& fa = L.self_attn;
                const auto& st = fa_states[li];

                enc_multi4_2560(enc, buf_hc_mixed,
                                fa.q_proj, buf_fa_qraw, fa.k_proj, buf_fa_k,
                                fa.v_proj, buf_fa_v, fa.indexer_qk_proj, buf_qsa_qk);

                [enc setComputePipelineState:pso_attn_prep_q];
                [enc setBuffer:buf_fa_qraw offset:0 atIndex:0];
                [enc setBuffer:fa.q_norm.buf offset:fa.q_norm.off atIndex:1];
                [enc setBuffer:buf_fa_q offset:0 atIndex:2];
                [enc setBuffer:buf_fa_gate offset:0 atIndex:3];
                [enc setBytes:&cur_pos length:4 atIndex:4];
                [enc setBytes:&theta length:4 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t mseq = (uint32_t)max_seq;
                [enc setComputePipelineState:pso_attn_prep_kv];
                [enc setBuffer:buf_fa_k offset:0 atIndex:0];
                [enc setBuffer:buf_fa_v offset:0 atIndex:1];
                [enc setBuffer:fa.k_norm.buf offset:fa.k_norm.off atIndex:2];
                [enc setBuffer:st.k_cache offset:0 atIndex:3];
                [enc setBuffer:st.v_cache offset:0 atIndex:4];
                [enc setBytes:&cur_pos length:4 atIndex:5];
                [enc setBytes:&mseq length:4 atIndex:6];
                [enc setBytes:&theta length:4 atIndex:7];
                [enc setBytes:&eps length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_qsa_update];
                [enc setBuffer:buf_qsa_qk offset:0 atIndex:0];
                [enc setBuffer:fa.indexer_q_norm.buf offset:fa.indexer_q_norm.off atIndex:1];
                [enc setBuffer:fa.indexer_k_norm.buf offset:fa.indexer_k_norm.off atIndex:2];
                [enc setBuffer:buf_qsa_iq offset:0 atIndex:3];
                [enc setBuffer:st.raw_k_cache offset:0 atIndex:4];
                [enc setBuffer:st.blk_k_cache offset:0 atIndex:5];
                [enc setBytes:&cur_pos length:4 atIndex:6];
                [enc setBytes:&theta length:4 atIndex:7];
                [enc setBytes:&eps length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t seq_len = cur_pos + 1;
                uint32_t num_blocks = seq_len >> 2;
                uint32_t use_sparse = (num_blocks > 512u) ? 1u : 0u;
                if (use_sparse) {
                    [enc setComputePipelineState:pso_qsa_score];
                    [enc setBuffer:buf_qsa_iq offset:0 atIndex:0];
                    [enc setBuffer:st.blk_k_cache offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
                    [enc setBytes:&num_blocks length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_qsa_top512];
                    [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
                    [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                    [enc setBytes:&num_blocks length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc setComputePipelineState:pso_attn_sdpa];
                [enc setBuffer:buf_fa_q offset:0 atIndex:0];
                [enc setBuffer:buf_fa_gate offset:0 atIndex:1];
                [enc setBuffer:st.k_cache offset:0 atIndex:2];
                [enc setBuffer:st.v_cache offset:0 atIndex:3];
                [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                [enc setBuffer:buf_fa_out offset:0 atIndex:5];
                [enc setBytes:&seq_len length:4 atIndex:6];
                [enc setBytes:&mseq length:4 atIndex:7];
                [enc setBytes:&use_sparse length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_qgemv(enc, buf_fa_out, fa.o_proj, buf_hc_state, buf_hc_inj_part, 2);
            }

            enc_hc_pre(enc, L.mlp_hc, true);
            const auto& moe = L.mlp;
            uint32_t rtr_bits = (uint32_t)moe.gate.bits;
            [enc setComputePipelineState:pso_moe_router];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:moe.gate.w_buf offset:moe.gate.w_off atIndex:1];
            [enc setBuffer:moe.gate.s_buf offset:moe.gate.s_off atIndex:2];
            [enc setBuffer:moe.gate.b_buf offset:moe.gate.b_off atIndex:3];
            [enc setBuffer:moe.shared_expert_gate.buf offset:moe.shared_expert_gate.off atIndex:4];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:5];
            [enc setBuffer:buf_moe_sh_w offset:0 atIndex:6];
            [enc setBytes:&rtr_bits length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_moe_topk10];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:0];
            [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            uint32_t sh_bits = (uint32_t)moe.shared_gate.bits;
            [enc setComputePipelineState:pso_moe_all11_gu];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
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
            [enc setBuffer:buf_moe_act offset:0 atIndex:14];
            [enc setBytes:&sh_bits length:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(40, 11, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t shd_bits = (uint32_t)moe.shared_down.bits;
            [enc setComputePipelineState:pso_moe_down_hc];
            [enc setBuffer:buf_moe_act offset:0 atIndex:0];
            [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sh_w offset:0 atIndex:3];
            [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:4];
            [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:5];
            [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:6];
            [enc setBuffer:moe.shared_down.w_buf offset:moe.shared_down.w_off atIndex:7];
            [enc setBuffer:moe.shared_down.s_buf offset:moe.shared_down.s_off atIndex:8];
            [enc setBuffer:moe.shared_down.b_buf offset:moe.shared_down.b_off atIndex:9];
            [enc setBuffer:buf_hc_inj_part offset:0 atIndex:10];
            [enc setBuffer:buf_hc_state offset:0 atIndex:11];
            [enc setBytes:&shd_bits length:4 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (!compute_logits) return;

        enc_hc_pre(enc, weights.final_hc_mixer, false);
        uint32_t V = (uint32_t)cfg.vocab_size;
        uint32_t n_blks = (V + 31) / 32;
        uint32_t save_l = save_logits ? 1u : 0u;

        [enc setComputePipelineState:pso_lm_stage1_q8];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
        [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
        [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
        [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
        [enc setBuffer:buf_lm_logits offset:0 atIndex:4];
        [enc setBuffer:buf_lm_blk_val offset:0 atIndex:5];
        [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:6];
        [enc setBytes:&V length:4 atIndex:7];
        [enc setBytes:&save_l length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_lm_stage2];
        [enc setBuffer:buf_lm_blk_val offset:0 atIndex:0];
        [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:1];
        [enc setBuffer:buf_lm_out_tok offset:0 atIndex:2];
        [enc setBuffer:buf_lm_out_val offset:0 atIndex:3];
        [enc setBytes:&n_blks length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Batched M-token forward pass (M <= 32 for prefill; M <= 8 for MTP verify!)
    // logits_mode: 0 = none, 1 = last token only (prefill end), 2 = ALL M tokens (MTP verify, M <= 8)
    void run_batch_forward(const int32_t* tokens, uint32_t M, uint32_t start_pos, int logits_mode, bool save_for_mtp_rollback) {
        const auto& cfg = weights.cfg;
        uint32_t D = (uint32_t)cfg.hidden_size;
        float eps = cfg.rms_norm_eps;
        float theta = cfg.rope_theta;

        // 1. Parallel batched Engram lookups on CPU for all M tokens into buf_ple_emb[M, 2560]
        if (use_engram) {
            engram.lookup_batch(tokens, M, (float*)buf_ple_emb.contents);
        }
        uint32_t* tid_ptr = (uint32_t*)buf_tok_ids.contents;
        for (uint32_t m = 0; m < M; ++m) tid_ptr[m] = (uint32_t)tokens[m];

        id<MTLCommandBuffer> cmd = [queue commandBuffer];

        // Optional fast GPU blit backup of conv/ssm states before MTP verify (~0.28 ms on M1 Ultra!)
        if (save_for_mtp_rollback) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:ple_conv_state sourceOffset:0 toBuffer:ple_conv_backup destinationOffset:0 size:ple_conv_state.length];
            for (int li = 0; li < cfg.num_layers; ++li) {
                if (weights.layers[li].is_linear) {
                    [blit copyFromBuffer:dn_states[li].conv_state sourceOffset:0 toBuffer:dn_states[li].conv_backup destinationOffset:0 size:dn_states[li].conv_state.length];
                    [blit copyFromBuffer:dn_states[li].ssm_state  sourceOffset:0 toBuffer:dn_states[li].ssm_backup  destinationOffset:0 size:dn_states[li].ssm_state.length];
                }
            }
            [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // 0. Embed + tile 4x
        [enc setComputePipelineState:(weights.embed_tokens.bits == 8 ? pso_embed_batch_q8 : pso_embed_batch_q4)];
        [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
        [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
        [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
        [enc setBuffer:buf_hc_state offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&M length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int li = 0; li < cfg.num_layers; ++li) {
            const auto& L = weights.layers[li];

            if (L.ple.present && use_engram) {
                enc_qgemm_batch(enc, buf_ple_emb, L.ple.key_proj,   buf_ple_keys, nil, M, 0);
                enc_qgemm_batch(enc, buf_ple_emb, L.ple.value_proj, buf_ple_vals, nil, M, 0);

                if (save_for_mtp_rollback) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                    [blit copyFromBuffer:buf_hc_state sourceOffset:0 toBuffer:buf_ple_hc_save destinationOffset:0 size:(size_t)M * 10240 * sizeof(float)];
                    [blit copyFromBuffer:buf_ple_keys sourceOffset:0 toBuffer:buf_ple_keys_save destinationOffset:0 size:(size_t)M * 10240 * sizeof(float)];
                    [blit copyFromBuffer:buf_ple_vals sourceOffset:0 toBuffer:buf_ple_vals_save destinationOffset:0 size:(size_t)M * 2560 * sizeof(float)];
                    [blit endEncoding];
                    enc = [cmd computeCommandEncoder];
                }

                [enc setComputePipelineState:pso_ple_batch];
                [enc setBuffer:buf_hc_state offset:0 atIndex:0];
                [enc setBuffer:buf_ple_keys offset:0 atIndex:1];
                [enc setBuffer:buf_ple_vals offset:0 atIndex:2];
                [enc setBuffer:L.ple.norm_key.buf offset:L.ple.norm_key.off atIndex:3];
                [enc setBuffer:L.ple.norm_query.buf offset:L.ple.norm_query.off atIndex:4];
                [enc setBuffer:L.ple.norm_conv.buf offset:L.ple.norm_conv.off atIndex:5];
                [enc setBuffer:L.ple.conv1d_weight.buf offset:L.ple.conv1d_weight.off atIndex:6];
                [enc setBuffer:ple_conv_state offset:0 atIndex:7];
                [enc setBytes:&D length:4 atIndex:8];
                [enc setBytes:&eps length:4 atIndex:9];
                [enc setBytes:&M length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            enc_hc_pre_batch(enc, L.attn_hc, M, true);

            if (L.is_linear) {
                const auto& dn = L.linear_attn;
                const auto& st = dn_states[li];

                id<MTLBuffer> qkv_dst = save_for_mtp_rollback ? st.mtp_qkv_save : buf_dn_qkv;
                id<MTLBuffer> a_dst   = save_for_mtp_rollback ? st.mtp_a_save   : buf_dn_a;
                id<MTLBuffer> b_dst   = save_for_mtp_rollback ? st.mtp_b_save   : buf_dn_b;

                enc_multi4_batch(enc, buf_hc_mixed,
                                 dn.in_proj_qkv, qkv_dst,
                                 dn.in_proj_z,   buf_dn_z,
                                 dn.in_proj_a,   a_dst,
                                 dn.in_proj_b,   b_dst, M);

                uint32_t C = 10240;
                [enc setComputePipelineState:pso_dn_conv1d_batch];
                [enc setBuffer:qkv_dst offset:0 atIndex:0];
                [enc setBuffer:st.conv_state offset:0 atIndex:1];
                [enc setBuffer:dn.conv1d_weight.buf offset:dn.conv1d_weight.off atIndex:2];
                [enc setBuffer:buf_dn_conv offset:0 atIndex:3];
                [enc setBytes:&C length:4 atIndex:4];
                [enc setBytes:&M length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(C / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (M >= 16 && !save_for_mtp_rollback) {
                    // Splash-inspired multi-TG (384 TGs) register-resident GDN prefill scan!
                    [enc setComputePipelineState:pso_dn_prefill_prep];
                    [enc setBuffer:buf_dn_conv offset:0 atIndex:0];
                    [enc setBuffer:a_dst offset:0 atIndex:1];
                    [enc setBuffer:b_dst offset:0 atIndex:2];
                    [enc setBuffer:dn.A_log.buf offset:dn.A_log.off atIndex:3];
                    [enc setBuffer:dn.dt_bias.buf offset:dn.dt_bias.off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_prefill_scan];
                    [enc setBuffer:buf_dn_conv offset:0 atIndex:0];
                    [enc setBuffer:a_dst offset:0 atIndex:1];
                    [enc setBuffer:b_dst offset:0 atIndex:2];
                    [enc setBuffer:st.ssm_state offset:0 atIndex:3];
                    [enc setBuffer:buf_dn_out offset:0 atIndex:4];
                    [enc setBytes:&M length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(48 * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_prefill_norm_gate];
                    [enc setBuffer:buf_dn_out offset:0 atIndex:0];
                    [enc setBuffer:buf_dn_z offset:0 atIndex:1];
                    [enc setBuffer:dn.norm_weight.buf offset:dn.norm_weight.off atIndex:2];
                    [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t replay_only = 0;
                    [enc setComputePipelineState:pso_dn_rec_batch];
                    [enc setBuffer:buf_dn_conv offset:0 atIndex:0];
                    [enc setBuffer:buf_dn_z offset:0 atIndex:1];
                    [enc setBuffer:a_dst offset:0 atIndex:2];
                    [enc setBuffer:b_dst offset:0 atIndex:3];
                    [enc setBuffer:dn.A_log.buf offset:dn.A_log.off atIndex:4];
                    [enc setBuffer:dn.dt_bias.buf offset:dn.dt_bias.off atIndex:5];
                    [enc setBuffer:dn.norm_weight.buf offset:dn.norm_weight.off atIndex:6];
                    [enc setBuffer:st.ssm_state offset:0 atIndex:7];
                    [enc setBuffer:buf_dn_out offset:0 atIndex:8];
                    [enc setBytes:&eps length:4 atIndex:9];
                    [enc setBytes:&M length:4 atIndex:10];
                    [enc setBytes:&replay_only length:4 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(48, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                enc_qgemm_batch(enc, buf_dn_out, dn.out_proj, buf_hc_state, buf_hc_inj_part, M, 2);
            } else {
                const auto& fa = L.self_attn;
                const auto& st = fa_states[li];

                enc_multi4_batch(enc, buf_hc_mixed,
                                 fa.q_proj, buf_fa_qraw, fa.k_proj, buf_fa_k,
                                 fa.v_proj, buf_fa_v, fa.indexer_qk_proj, buf_qsa_qk, M);

                [enc setComputePipelineState:pso_attn_prep_q_batch];
                [enc setBuffer:buf_fa_qraw offset:0 atIndex:0];
                [enc setBuffer:fa.q_norm.buf offset:fa.q_norm.off atIndex:1];
                [enc setBuffer:buf_fa_q offset:0 atIndex:2];
                [enc setBuffer:buf_fa_gate offset:0 atIndex:3];
                [enc setBytes:&start_pos length:4 atIndex:4];
                [enc setBytes:&theta length:4 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t mseq = (uint32_t)max_seq;
                [enc setComputePipelineState:pso_attn_prep_kv_batch];
                [enc setBuffer:buf_fa_k offset:0 atIndex:0];
                [enc setBuffer:buf_fa_v offset:0 atIndex:1];
                [enc setBuffer:fa.k_norm.buf offset:fa.k_norm.off atIndex:2];
                [enc setBuffer:st.k_cache offset:0 atIndex:3];
                [enc setBuffer:st.v_cache offset:0 atIndex:4];
                [enc setBytes:&start_pos length:4 atIndex:5];
                [enc setBytes:&mseq length:4 atIndex:6];
                [enc setBytes:&theta length:4 atIndex:7];
                [enc setBytes:&eps length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_qsa_batch];
                [enc setBuffer:buf_qsa_qk offset:0 atIndex:0];
                [enc setBuffer:fa.indexer_q_norm.buf offset:fa.indexer_q_norm.off atIndex:1];
                [enc setBuffer:fa.indexer_k_norm.buf offset:fa.indexer_k_norm.off atIndex:2];
                [enc setBuffer:buf_qsa_iq offset:0 atIndex:3];
                [enc setBuffer:st.raw_k_cache offset:0 atIndex:4];
                [enc setBuffer:st.blk_k_cache offset:0 atIndex:5];
                [enc setBytes:&start_pos length:4 atIndex:6];
                [enc setBytes:&theta length:4 atIndex:7];
                [enc setBytes:&eps length:4 atIndex:8];
                [enc setBytes:&M length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Batched parallel QSA across all M tokens when any token crosses >2051!
                uint32_t max_num_blocks = (start_pos + M) >> 2;
                if (max_num_blocks > 512u) {
                    uint32_t score_stride = (uint32_t)(max_seq / 4 + 1);
                    [enc setComputePipelineState:pso_qsa_score_batch];
                    [enc setBuffer:buf_qsa_iq offset:0 atIndex:0];
                    [enc setBuffer:st.blk_k_cache offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
                    [enc setBytes:&start_pos length:4 atIndex:3];
                    [enc setBytes:&score_stride length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(max_num_blocks, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_qsa_top512_batch];
                    [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
                    [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                    [enc setBytes:&start_pos length:4 atIndex:2];
                    [enc setBytes:&score_stride length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc setComputePipelineState:pso_attn_sdpa_batch];
                [enc setBuffer:buf_fa_q offset:0 atIndex:0];
                [enc setBuffer:buf_fa_gate offset:0 atIndex:1];
                [enc setBuffer:st.k_cache offset:0 atIndex:2];
                [enc setBuffer:st.v_cache offset:0 atIndex:3];
                [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                [enc setBuffer:buf_fa_out offset:0 atIndex:5];
                [enc setBytes:&start_pos length:4 atIndex:6];
                [enc setBytes:&mseq length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_qgemm_batch(enc, buf_fa_out, fa.o_proj, buf_hc_state, buf_hc_inj_part, M, 2);
            }

            // MLP Hyper-Connection + MoE
            enc_hc_pre_batch(enc, L.mlp_hc, M, true);
            const auto& moe = L.mlp;
            uint32_t rtr_bits = (uint32_t)moe.gate.bits;
            [enc setComputePipelineState:pso_moe_router_batch];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:moe.gate.w_buf offset:moe.gate.w_off atIndex:1];
            [enc setBuffer:moe.gate.s_buf offset:moe.gate.s_off atIndex:2];
            [enc setBuffer:moe.gate.b_buf offset:moe.gate.b_off atIndex:3];
            [enc setBuffer:moe.shared_expert_gate.buf offset:moe.shared_expert_gate.off atIndex:4];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:5];
            [enc setBuffer:buf_moe_sh_w offset:0 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc setBytes:&rtr_bits length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(65, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_moe_topk10_batch];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:0];
            [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // MoE Execution:
            // - Prefill (M >= 16): AMX Shared Expert + GPU Expert-Sorted Grouped Routed GU & Down (~2.5x fewer expert reads!)
            // - MTP Verify (M < 16): Zero-spill Deduplicated Routed GU + Fused Zero-Intermediate MoE Down+Shared+HC!
            if (M >= 16) {
                enc_qgemm_batch(enc, buf_hc_mixed, moe.shared_gate, buf_moe_sh_gate, nil, M, 0);
                enc_qgemm_batch(enc, buf_hc_mixed, moe.shared_up,   buf_moe_sh_up,   nil, M, 0);
                uint32_t n_sh = M * 640u;
                [enc setComputePipelineState:pso_swiglu_batch];
                [enc setBuffer:buf_moe_sh_gate offset:0 atIndex:0];
                [enc setBuffer:buf_moe_sh_up   offset:0 atIndex:1];
                [enc setBuffer:buf_moe_sh_act  offset:0 atIndex:2];
                [enc setBytes:&n_sh length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n_sh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_qgemm_batch(enc, buf_moe_sh_act, moe.shared_down, buf_moe_sh_out, nil, M, 0);

                [enc setComputePipelineState:pso_moe_group_experts16];
                [enc setBuffer:buf_moe_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles   offset:0 atIndex:1];
                [enc setBuffer:buf_moe_ind_gu  offset:0 atIndex:2];
                [enc setBuffer:buf_moe_ind_dn  offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_moe_routed_amx16_gu];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:moe.switch_gate.w_buf offset:moe.switch_gate.w_off atIndex:2];
                [enc setBuffer:moe.switch_gate.s_buf offset:moe.switch_gate.s_off atIndex:3];
                [enc setBuffer:moe.switch_gate.b_buf offset:moe.switch_gate.b_off atIndex:4];
                [enc setBuffer:moe.switch_up.w_buf offset:moe.switch_up.w_off atIndex:5];
                [enc setBuffer:moe.switch_up.s_buf offset:moe.switch_up.s_off atIndex:6];
                [enc setBuffer:moe.switch_up.b_buf offset:moe.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_routed_amx16_down];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
                [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:3];
                [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:4];
                [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:5];
                [enc setBuffer:buf_moe_slot_out offset:0 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_reduce_hc_batch];
                [enc setBuffer:buf_moe_slot_out offset:0 atIndex:0];
                [enc setBuffer:buf_moe_sh_out   offset:0 atIndex:1];
                [enc setBuffer:buf_moe_sh_w     offset:0 atIndex:2];
                [enc setBuffer:buf_hc_inj_part  offset:0 atIndex:3];
                [enc setBuffer:buf_hc_state     offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(10, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t y_tiles = (M + 3) / 4;
                uint32_t sh_bits = (uint32_t)moe.shared_gate.bits;
                [enc setComputePipelineState:pso_moe_shared_gu_batch];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
                [enc setBuffer:moe.shared_gate.w_buf offset:moe.shared_gate.w_off atIndex:1];
                [enc setBuffer:moe.shared_gate.s_buf offset:moe.shared_gate.s_off atIndex:2];
                [enc setBuffer:moe.shared_gate.b_buf offset:moe.shared_gate.b_off atIndex:3];
                [enc setBuffer:moe.shared_up.w_buf offset:moe.shared_up.w_off atIndex:4];
                [enc setBuffer:moe.shared_up.s_buf offset:moe.shared_up.s_off atIndex:5];
                [enc setBuffer:moe.shared_up.b_buf offset:moe.shared_up.b_off atIndex:6];
                [enc setBuffer:buf_moe_act offset:0 atIndex:7];
                [enc setBytes:&M length:4 atIndex:8];
                [enc setBytes:&sh_bits length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(80, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_moe_group_experts];
                [enc setBuffer:buf_moe_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles   offset:0 atIndex:1];
                [enc setBuffer:buf_moe_ind_gu  offset:0 atIndex:2];
                [enc setBuffer:buf_moe_ind_dn  offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_moe_routed_grouped_gu];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:moe.switch_gate.w_buf offset:moe.switch_gate.w_off atIndex:2];
                [enc setBuffer:moe.switch_gate.s_buf offset:moe.switch_gate.s_off atIndex:3];
                [enc setBuffer:moe.switch_gate.b_buf offset:moe.switch_gate.b_off atIndex:4];
                [enc setBuffer:moe.switch_up.w_buf offset:moe.switch_up.w_off atIndex:5];
                [enc setBuffer:moe.switch_up.s_buf offset:moe.switch_up.s_off atIndex:6];
                [enc setBuffer:moe.switch_up.b_buf offset:moe.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t shd_bits = (uint32_t)moe.shared_down.bits;
                [enc setComputePipelineState:pso_moe_down_hc_batch];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sh_w offset:0 atIndex:3];
                [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:4];
                [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:5];
                [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:6];
                [enc setBuffer:moe.shared_down.w_buf offset:moe.shared_down.w_off atIndex:7];
                [enc setBuffer:moe.shared_down.s_buf offset:moe.shared_down.s_off atIndex:8];
                [enc setBuffer:moe.shared_down.b_buf offset:moe.shared_down.b_off atIndex:9];
                [enc setBuffer:buf_hc_inj_part offset:0 atIndex:10];
                [enc setBuffer:buf_hc_state offset:0 atIndex:11];
                [enc setBytes:&shd_bits length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(320, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        if (logits_mode == 1 || logits_mode == 4) {
            // Prefill end: final HC + LM-head on ONLY last token (M - 1)
            // logits_mode == 4 also saves full FP32 logits for temperature/top_p/top_k sampling!
            enc_hc_pre_batch(enc, weights.final_hc_mixer, M, false);
            uint32_t V = (uint32_t)cfg.vocab_size;
            uint32_t n_blks = (V + 31) / 32;
            uint32_t save_l = (logits_mode == 4) ? 1u : 0u;
            uint64_t last_off = (uint64_t)(M - 1) * D * sizeof(float);

            [enc setComputePipelineState:pso_lm_stage1_q8];
            [enc setBuffer:buf_hc_mixed offset:last_off atIndex:0];
            [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
            [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
            [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
            [enc setBuffer:buf_lm_logits offset:0 atIndex:4];
            [enc setBuffer:buf_lm_blk_val offset:0 atIndex:5];
            [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&save_l length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_lm_stage2];
            [enc setBuffer:buf_lm_blk_val offset:0 atIndex:0];
            [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:1];
            [enc setBuffer:buf_lm_out_tok offset:0 atIndex:2];
            [enc setBuffer:buf_lm_out_val offset:0 atIndex:3];
            [enc setBytes:&n_blks length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (logits_mode == 2 || logits_mode == 3) {
            // MTP verify (M <= 8): final HC + batched LM-head (reads 675 MB ONCE for all M tokens!)
            // logits_mode == 3 also writes full FP32 logits for exact MTP rejection sampling!
            enc_hc_pre_batch(enc, weights.final_hc_mixer, M, false);
            uint32_t V = (uint32_t)cfg.vocab_size;
            uint32_t n_blks = (V + 15) / 16;
            uint32_t save_l = (logits_mode == 3) ? 1u : 0u;

            [enc setComputePipelineState:pso_lm_batch_s1_q8];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
            [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
            [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
            [enc setBuffer:buf_lm_blk_val offset:0 atIndex:4];
            [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:5];
            [enc setBytes:&V length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc setBytes:&n_blks length:4 atIndex:8];
            [enc setBuffer:buf_lm_logits_batch offset:0 atIndex:9];
            [enc setBytes:&save_l length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_lm_batch_s2];
            [enc setBuffer:buf_lm_blk_val offset:0 atIndex:0];
            [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:1];
            [enc setBuffer:buf_lm_out_tok offset:0 atIndex:2];
            [enc setBytes:&n_blks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // Exact bit-accurate rollback of DeltaNet + PLE states to `keep_steps` (1 <= keep_steps < M)
    void rollback_states(uint32_t keep_steps) {
        const auto& cfg = weights.cfg;
        uint32_t D = (uint32_t)cfg.hidden_size;
        float eps = cfg.rms_norm_eps;

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:ple_conv_backup sourceOffset:0 toBuffer:ple_conv_state destinationOffset:0 size:ple_conv_state.length];
        for (int li = 0; li < cfg.num_layers; ++li) {
            if (weights.layers[li].is_linear) {
                [blit copyFromBuffer:dn_states[li].conv_backup sourceOffset:0 toBuffer:dn_states[li].conv_state destinationOffset:0 size:dn_states[li].conv_state.length];
                [blit copyFromBuffer:dn_states[li].ssm_backup  sourceOffset:0 toBuffer:dn_states[li].ssm_state  destinationOffset:0 size:dn_states[li].ssm_state.length];
            }
        }
        [blit endEncoding];

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        // Replay PLE conv state for keep_steps
        if (use_engram && cfg.ple_layer_idx >= 0 && weights.layers[cfg.ple_layer_idx].ple.present) {
            const auto& ple = weights.layers[cfg.ple_layer_idx].ple;
            [enc setComputePipelineState:pso_ple_batch];
            [enc setBuffer:buf_ple_hc_save offset:0 atIndex:0];
            [enc setBuffer:buf_ple_keys_save offset:0 atIndex:1];
            [enc setBuffer:buf_ple_vals_save offset:0 atIndex:2];
            [enc setBuffer:ple.norm_key.buf offset:ple.norm_key.off atIndex:3];
            [enc setBuffer:ple.norm_query.buf offset:ple.norm_query.off atIndex:4];
            [enc setBuffer:ple.norm_conv.buf offset:ple.norm_conv.off atIndex:5];
            [enc setBuffer:ple.conv1d_weight.buf offset:ple.conv1d_weight.off atIndex:6];
            [enc setBuffer:ple_conv_state offset:0 atIndex:7];
            [enc setBytes:&D length:4 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc setBytes:&keep_steps length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // Replay DeltaNet conv + SSM states for keep_steps (ZERO GEMVs!)
        for (int li = 0; li < cfg.num_layers; ++li) {
            if (!weights.layers[li].is_linear) continue;
            const auto& dn = weights.layers[li].linear_attn;
            const auto& st = dn_states[li];
            uint32_t C = 10240;
            [enc setComputePipelineState:pso_dn_conv1d_batch];
            [enc setBuffer:st.mtp_qkv_save offset:0 atIndex:0];
            [enc setBuffer:st.conv_state offset:0 atIndex:1];
            [enc setBuffer:dn.conv1d_weight.buf offset:dn.conv1d_weight.off atIndex:2];
            [enc setBuffer:buf_dn_conv offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4];
            [enc setBytes:&keep_steps length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(C / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t replay_only = 1;
            [enc setComputePipelineState:pso_dn_rec_batch];
            [enc setBuffer:buf_dn_conv offset:0 atIndex:0];
            [enc setBuffer:buf_dn_z offset:0 atIndex:1];
            [enc setBuffer:st.mtp_a_save offset:0 atIndex:2];
            [enc setBuffer:st.mtp_b_save offset:0 atIndex:3];
            [enc setBuffer:dn.A_log.buf offset:dn.A_log.off atIndex:4];
            [enc setBuffer:dn.dt_bias.buf offset:dn.dt_bias.off atIndex:5];
            [enc setBuffer:dn.norm_weight.buf offset:dn.norm_weight.off atIndex:6];
            [enc setBuffer:st.ssm_state offset:0 atIndex:7];
            [enc setBuffer:buf_dn_out offset:0 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc setBytes:&keep_steps length:4 atIndex:10];
            [enc setBytes:&replay_only length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(48, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // Encode 1 GPU-autonomous MTP draft step reading buf_tok_ids[tok_slot] and writing buf_tok_ids[tok_slot + 1]
    void encode_mtp_step(id<MTLComputeCommandEncoder> enc, uint32_t tok_slot, uint32_t cur_pos) {
        const auto& cfg = weights.cfg;
        const auto& mtp = weights.mtp;
        uint32_t D = (uint32_t)cfg.hidden_size;
        float eps = cfg.rms_norm_eps;
        float theta = cfg.rope_theta;

        [enc setComputePipelineState:(weights.embed_tokens.bits == 8 ? pso_embed_from_buf_q8 : pso_embed_from_buf_q4)];
        [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
        [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
        [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
        [enc setBuffer:buf_mtp_emb offset:0 atIndex:4];
        [enc setBytes:&tok_slot length:4 atIndex:5];
        [enc setBytes:&D length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_rms_single];
        [enc setBuffer:buf_mtp_emb offset:0 atIndex:0];
        [enc setBuffer:mtp.pre_fc_norm_embedding.buf offset:mtp.pre_fc_norm_embedding.off atIndex:1];
        [enc setBuffer:buf_mtp_norm_e offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemv(enc, buf_mtp_norm_e, mtp.fc_embedding, buf_mtp_eproj, nil, 0);

        [enc setComputePipelineState:pso_hc_norm];
        [enc setBuffer:buf_hc_state offset:0 atIndex:0];
        [enc setBuffer:mtp.pre_fc_norm_hidden.buf offset:mtp.pre_fc_norm_hidden.off atIndex:1];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Batched 4-stream fc_hidden in ONE weight read!
        enc_qgemm_batch(enc, buf_hc_normed, mtp.fc_hidden, buf_hc_state, nil, 4, 0);
        [enc setComputePipelineState:pso_mtp_add];
        [enc setBuffer:buf_hc_state offset:0 atIndex:0];
        [enc setBuffer:buf_mtp_eproj offset:0 atIndex:1];
        [enc setBytes:&D length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const auto& L = mtp.layer;
        const auto& fa = L.self_attn;
        const auto& st = mtp_fa_state;

        enc_hc_pre(enc, L.attn_hc, true);
        enc_multi4_2560(enc, buf_hc_mixed,
            fa.q_proj, buf_fa_qraw, fa.k_proj, buf_fa_k,
            fa.v_proj, buf_fa_v, fa.indexer_qk_proj, buf_qsa_qk);

        [enc setComputePipelineState:pso_attn_prep_q];
        [enc setBuffer:buf_fa_qraw offset:0 atIndex:0];
        [enc setBuffer:fa.q_norm.buf offset:fa.q_norm.off atIndex:1];
        [enc setBuffer:buf_fa_q offset:0 atIndex:2];
        [enc setBuffer:buf_fa_gate offset:0 atIndex:3];
        [enc setBytes:&cur_pos length:4 atIndex:4];
        [enc setBytes:&theta length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t mseq = (uint32_t)max_seq;
        [enc setComputePipelineState:pso_attn_prep_kv];
        [enc setBuffer:buf_fa_k offset:0 atIndex:0];
        [enc setBuffer:buf_fa_v offset:0 atIndex:1];
        [enc setBuffer:fa.k_norm.buf offset:fa.k_norm.off atIndex:2];
        [enc setBuffer:st.k_cache offset:0 atIndex:3];
        [enc setBuffer:st.v_cache offset:0 atIndex:4];
        [enc setBytes:&cur_pos length:4 atIndex:5];
        [enc setBytes:&mseq length:4 atIndex:6];
        [enc setBytes:&theta length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_qsa_update];
        [enc setBuffer:buf_qsa_qk offset:0 atIndex:0];
        [enc setBuffer:fa.indexer_q_norm.buf offset:fa.indexer_q_norm.off atIndex:1];
        [enc setBuffer:fa.indexer_k_norm.buf offset:fa.indexer_k_norm.off atIndex:2];
        [enc setBuffer:buf_qsa_iq offset:0 atIndex:3];
        [enc setBuffer:st.raw_k_cache offset:0 atIndex:4];
        [enc setBuffer:st.blk_k_cache offset:0 atIndex:5];
        [enc setBytes:&cur_pos length:4 atIndex:6];
        [enc setBytes:&theta length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t seq_len = cur_pos + 1;
        uint32_t num_blocks = seq_len >> 2;
        uint32_t use_sparse = (num_blocks > 512u) ? 1u : 0u;
        if (use_sparse) {
            [enc setComputePipelineState:pso_qsa_score];
            [enc setBuffer:buf_qsa_iq offset:0 atIndex:0];
            [enc setBuffer:st.blk_k_cache offset:0 atIndex:1];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
            [enc setBytes:&num_blocks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_qsa_top512];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
            [enc setBytes:&num_blocks length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:pso_attn_sdpa];
        [enc setBuffer:buf_fa_q offset:0 atIndex:0];
        [enc setBuffer:buf_fa_gate offset:0 atIndex:1];
        [enc setBuffer:st.k_cache offset:0 atIndex:2];
        [enc setBuffer:st.v_cache offset:0 atIndex:3];
        [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
        [enc setBuffer:buf_fa_out offset:0 atIndex:5];
        [enc setBytes:&seq_len length:4 atIndex:6];
        [enc setBytes:&mseq length:4 atIndex:7];
        [enc setBytes:&use_sparse length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemv(enc, buf_fa_out, fa.o_proj, buf_hc_state, buf_hc_inj_part, 2);

        enc_hc_pre(enc, L.mlp_hc, true);
        const auto& moe = L.mlp;
        uint32_t rtr_bits = (uint32_t)moe.gate.bits;
        [enc setComputePipelineState:pso_moe_router];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
        [enc setBuffer:moe.gate.w_buf offset:moe.gate.w_off atIndex:1];
        [enc setBuffer:moe.gate.s_buf offset:moe.gate.s_off atIndex:2];
        [enc setBuffer:moe.gate.b_buf offset:moe.gate.b_off atIndex:3];
        [enc setBuffer:moe.shared_expert_gate.buf offset:moe.shared_expert_gate.off atIndex:4];
        [enc setBuffer:buf_moe_logits offset:0 atIndex:5];
        [enc setBuffer:buf_moe_sh_w offset:0 atIndex:6];
        [enc setBytes:&rtr_bits length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_moe_topk10];
        [enc setBuffer:buf_moe_logits offset:0 atIndex:0];
        [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        uint32_t sh_bits = (uint32_t)moe.shared_gate.bits;
        [enc setComputePipelineState:pso_moe_all11_gu];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
        [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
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
        [enc setBuffer:buf_moe_act offset:0 atIndex:14];
        [enc setBytes:&sh_bits length:4 atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(40, 11, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t shd_bits = (uint32_t)moe.shared_down.bits;
        [enc setComputePipelineState:pso_moe_down_hc];
        [enc setBuffer:buf_moe_act offset:0 atIndex:0];
        [enc setBuffer:buf_moe_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_moe_top_w offset:0 atIndex:2];
        [enc setBuffer:buf_moe_sh_w offset:0 atIndex:3];
        [enc setBuffer:moe.switch_down.w_buf offset:moe.switch_down.w_off atIndex:4];
        [enc setBuffer:moe.switch_down.s_buf offset:moe.switch_down.s_off atIndex:5];
        [enc setBuffer:moe.switch_down.b_buf offset:moe.switch_down.b_off atIndex:6];
        [enc setBuffer:moe.shared_down.w_buf offset:moe.shared_down.w_off atIndex:7];
        [enc setBuffer:moe.shared_down.s_buf offset:moe.shared_down.s_off atIndex:8];
        [enc setBuffer:moe.shared_down.b_buf offset:moe.shared_down.b_off atIndex:9];
        [enc setBuffer:buf_hc_inj_part offset:0 atIndex:10];
        [enc setBuffer:buf_hc_state offset:0 atIndex:11];
        [enc setBytes:&shd_bits length:4 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        enc_hc_pre(enc, mtp.final_hc, false);

        uint32_t V = (uint32_t)cfg.vocab_size;
        uint32_t n_blks = (V + 31) / 32;
        uint32_t save_l = 0;
        [enc setComputePipelineState:pso_lm_stage1_q8];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:0];
        [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
        [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
        [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
        [enc setBuffer:buf_lm_logits offset:0 atIndex:4];
        [enc setBuffer:buf_lm_blk_val offset:0 atIndex:5];
        [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:6];
        [enc setBytes:&V length:4 atIndex:7];
        [enc setBytes:&save_l length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_lm_stage2];
        [enc setBuffer:buf_lm_blk_val offset:0 atIndex:0];
        [enc setBuffer:buf_lm_blk_idx offset:0 atIndex:1];
        [enc setBuffer:buf_tok_ids offset:(size_t)(tok_slot + 1) * sizeof(uint32_t) atIndex:2];
        [enc setBuffer:buf_lm_out_val offset:0 atIndex:3];
        [enc setBytes:&n_blks length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Populate mtp_fa_state KV/QSA caches at [start_pos .. start_pos+count-1] from TRUE Layer-47 states
    // in buf_hc_state[0..count-1] and TRUE next tokens next_toks[0..count-1] (without modifying buf_hc_state!).
    void fill_mtp_kv(const int32_t* next_toks, uint32_t count, uint32_t start_pos) {
        if (!weights.mtp.present || count == 0) return;
        const auto& cfg = weights.cfg;
        const auto& mtp = weights.mtp;
        uint32_t D = (uint32_t)cfg.hidden_size;
        float eps = cfg.rms_norm_eps;
        float theta = cfg.rope_theta;
        uint32_t y_tiles = (count + 3) / 4;

        uint32_t* tids = (uint32_t*)buf_tok_ids.contents;
        for (uint32_t m = 0; m < count; ++m) tids[m] = (uint32_t)next_toks[m];

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // 1. Embed next_toks -> buf_ple_emb -> rms_norm -> buf_ple_vals -> fc_embedding -> buf_hc_mixed
        [enc setComputePipelineState:(weights.embed_tokens.bits == 8 ? pso_embed_1x_batch_q8 : pso_embed_1x_batch_q4)];
        [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
        [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
        [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
        [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
        [enc setBuffer:buf_ple_emb offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&count length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(D, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_rms_norm_batch];
        [enc setBuffer:buf_ple_emb offset:0 atIndex:0];
        [enc setBuffer:mtp.pre_fc_norm_embedding.buf offset:mtp.pre_fc_norm_embedding.off atIndex:1];
        [enc setBuffer:buf_ple_vals offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemm_batch(enc, buf_ple_vals, mtp.fc_embedding, buf_hc_mixed, nil, count, 0);

        // 2. hc_norm(buf_hc_state) -> fc_hidden -> buf_ple_keys += buf_hc_mixed
        [enc setComputePipelineState:pso_hc_norm_batch];
        [enc setBuffer:buf_hc_state offset:0 atIndex:0];
        [enc setBuffer:mtp.pre_fc_norm_hidden.buf offset:mtp.pre_fc_norm_hidden.off atIndex:1];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemm_batch(enc, buf_hc_normed, mtp.fc_hidden, buf_ple_keys, nil, count * 4, 0);

        [enc setComputePipelineState:pso_mtp_add_batch];
        [enc setBuffer:buf_ple_keys offset:0 atIndex:0];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:1];
        [enc setBytes:&D length:4 atIndex:2];
        [enc setBytes:&count length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. mtp.layer.attn_hc on buf_ple_keys -> buf_hc_mixed
        const auto& hc = mtp.layer.attn_hc;
        [enc setComputePipelineState:pso_hc_norm_batch];
        [enc setBuffer:buf_ple_keys offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_normed offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (count >= 16) {
            enc_qgemm_batch(enc, buf_hc_normed, hc.input_mix_down, buf_hc_lowrank, nil, count, 3);
            enc_qgemm_batch(enc, buf_hc_lowrank, hc.input_mix_up, buf_dn_qkv, nil, count, 0);
            [enc setComputePipelineState:pso_hc_up_reduce_epilogue];
            [enc setBuffer:buf_dn_qkv offset:0 atIndex:0];
            [enc setBuffer:buf_hc_normed offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(10, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            uint32_t bits_dn = (uint32_t)hc.input_mix_down.bits;
            [enc setComputePipelineState:pso_hc_mix_down_batch];
            [enc setBuffer:buf_hc_normed offset:0 atIndex:0];
            [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
            [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
            [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
            [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:4];
            [enc setBuffer:buf_hc_lowrank offset:0 atIndex:5];
            [enc setBuffer:buf_hc_inj_part offset:0 atIndex:6];
            [enc setBytes:&count length:4 atIndex:7];
            [enc setBytes:&bits_dn length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(160, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t bits_up = (uint32_t)hc.input_mix_up.bits;
            [enc setComputePipelineState:pso_hc_mix_up_batch];
            [enc setBuffer:buf_hc_lowrank offset:0 atIndex:0];
            [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
            [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
            [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
            [enc setBuffer:buf_hc_normed offset:0 atIndex:4];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:5];
            [enc setBytes:&D length:4 atIndex:6];
            [enc setBytes:&count length:4 atIndex:7];
            [enc setBytes:&bits_up length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, y_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 4. Project ONLY K, V, and QSA Indexer K -> write mtp_fa_state caches!
        const auto& fa = mtp.layer.self_attn;
        const auto& st = mtp_fa_state;
        enc_qgemm_batch(enc, buf_hc_mixed, fa.k_proj, buf_fa_k, nil, count, 0);
        enc_qgemm_batch(enc, buf_hc_mixed, fa.v_proj, buf_fa_v, nil, count, 0);
        enc_qgemm_batch(enc, buf_hc_mixed, fa.indexer_qk_proj, buf_qsa_qk, nil, count, 0);

        uint32_t mseq = (uint32_t)max_seq;
        [enc setComputePipelineState:pso_attn_prep_kv_batch];
        [enc setBuffer:buf_fa_k offset:0 atIndex:0];
        [enc setBuffer:buf_fa_v offset:0 atIndex:1];
        [enc setBuffer:fa.k_norm.buf offset:fa.k_norm.off atIndex:2];
        [enc setBuffer:st.k_cache offset:0 atIndex:3];
        [enc setBuffer:st.v_cache offset:0 atIndex:4];
        [enc setBytes:&start_pos length:4 atIndex:5];
        [enc setBytes:&mseq length:4 atIndex:6];
        [enc setBytes:&theta length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_qsa_batch];
        [enc setBuffer:buf_qsa_qk offset:0 atIndex:0];
        [enc setBuffer:fa.indexer_q_norm.buf offset:fa.indexer_q_norm.off atIndex:1];
        [enc setBuffer:fa.indexer_k_norm.buf offset:fa.indexer_k_norm.off atIndex:2];
        [enc setBuffer:buf_qsa_iq offset:0 atIndex:3];
        [enc setBuffer:st.raw_k_cache offset:0 atIndex:4];
        [enc setBuffer:st.blk_k_cache offset:0 atIndex:5];
        [enc setBytes:&start_pos length:4 atIndex:6];
        [enc setBytes:&theta length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc setBytes:&count length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // Draft K tokens completely on GPU inside ONE command buffer (zero mid-draft CPU sync!)
    void draft_k_mtp(int32_t cur_tok, int K, int mtp_base_pos, int32_t* out_batch_toks) {
        uint32_t* tids = (uint32_t*)buf_tok_ids.contents;
        tids[0] = (uint32_t)cur_tok;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int k = 0; k < K; ++k) {
            encode_mtp_step(enc, (uint32_t)k, (uint32_t)(mtp_base_pos + k));
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        for (int k = 0; k <= K; ++k) out_batch_toks[k] = (int32_t)tids[k];
    }
};

QFlashEngine::QFlashEngine() : impl_(new Impl()) {}
QFlashEngine::~QFlashEngine() { delete impl_; }

bool QFlashEngine::init(const std::string& model_dir,
                        const std::string& kernel_dir,
                        int max_seq,
                        bool warm_pages,
                        bool disable_engram,
                        int prefill_bound_ms,
                        double keep_alive_sec)
{
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) return false;
        impl_->queue = [impl_->device newCommandQueue];
        impl_->max_seq = max_seq;
        impl_->use_engram = !disable_engram;
        impl_->prefill_bound_ms = prefill_bound_ms;
        impl_->adaptive_batch = MAX_BATCH;

        // Concatenate kernels.metal + kernels_batch.metal
        std::ifstream kf1(kernel_dir + "/kernels.metal");
        std::ifstream kf2(kernel_dir + "/kernels_batch.metal");
        if (!kf1 || !kf2) {
            fprintf(stderr, "Failed to open Metal shaders in %s\n", kernel_dir.c_str());
            return false;
        }
        std::string ksrc((std::istreambuf_iterator<char>(kf1)), std::istreambuf_iterator<char>());
        ksrc += "\n";
        ksrc.append((std::istreambuf_iterator<char>(kf2)), std::istreambuf_iterator<char>());

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithSource:[NSString stringWithUTF8String:ksrc.c_str()]
                                                     options:opts
                                                       error:&err];
        if (!impl_->library) {
            fprintf(stderr, "Metal shader compilation failed:\n%s\n", err.localizedDescription.UTF8String);
            return false;
        }

        impl_->pso_embed_q4       = impl_->make_pso(@"embed_tile_hc_q4");
        impl_->pso_embed_q8       = impl_->make_pso(@"embed_tile_hc_q8");
        impl_->pso_hc_norm        = impl_->make_pso(@"hc_norm_only");
        impl_->pso_hc_mix_down_q8 = impl_->make_pso(@"hc_mix_down_and_inj_q8");
        impl_->pso_hc_mix_down_q4 = impl_->make_pso(@"hc_mix_down_and_inj_q4");
        impl_->pso_hc_mix_up_q8   = impl_->make_pso(@"hc_mix_up_reduce_q8");
        impl_->pso_hc_mix_up_q4   = impl_->make_pso(@"hc_mix_up_reduce_q4");
        impl_->pso_qgemv_q8       = impl_->make_pso(@"qgemv_q8_g64");
        impl_->pso_qgemv_q4       = impl_->make_pso(@"qgemv_q4_g64");
        impl_->pso_qgemv_multi4   = impl_->make_pso(@"qgemv_multi4_2560");
        impl_->pso_moe_router     = impl_->make_pso(@"moe_router_gemv");
        impl_->pso_ple_gate_conv  = impl_->make_pso(@"ple_gate_conv_add");
        impl_->pso_dn_conv1d      = impl_->make_pso(@"deltanet_conv1d_silu");
        impl_->pso_dn_rec_fused   = impl_->make_pso(@"deltanet_recurrent_fused");
        impl_->pso_attn_prep_q    = impl_->make_pso(@"attn_prep_q_norm_rope");
        impl_->pso_attn_prep_kv   = impl_->make_pso(@"attn_prep_kv_cache");
        impl_->pso_qsa_update     = impl_->make_pso(@"qsa_indexer_update");
        impl_->pso_qsa_score      = impl_->make_pso(@"qsa_score_blocks");
        impl_->pso_qsa_top512     = impl_->make_pso(@"qsa_select_top512");
        impl_->pso_attn_sdpa      = impl_->make_pso(@"attn_gqa_sdpa_gated");
        impl_->pso_moe_topk10     = impl_->make_pso(@"moe_topk10_fast");
        impl_->pso_moe_all11_gu   = impl_->make_pso(@"moe_all11_gate_up_swiglu");
        impl_->pso_moe_down_hc    = impl_->make_pso(@"moe_down_reduce_hc_inject");
        impl_->pso_lm_stage1_q8   = impl_->make_pso(@"lm_head_argmax_stage1_q8");
        impl_->pso_lm_stage2      = impl_->make_pso(@"lm_head_argmax_stage2");
        impl_->pso_rms_single     = impl_->make_pso(@"rms_norm_single");
        impl_->pso_mtp_add        = impl_->make_pso(@"mtp_combine_add");

        impl_->pso_embed_from_buf_q4  = impl_->make_pso(@"embed_from_buf_q4");
        impl_->pso_embed_from_buf_q8  = impl_->make_pso(@"embed_from_buf_q8");
        impl_->pso_embed_1x_batch_q4  = impl_->make_pso(@"embed_1x_batch_q4");
        impl_->pso_embed_1x_batch_q8  = impl_->make_pso(@"embed_1x_batch_q8");
        impl_->pso_rms_norm_batch     = impl_->make_pso(@"rms_norm_batch");
        impl_->pso_mtp_add_batch      = impl_->make_pso(@"mtp_combine_add_batch");
        impl_->pso_embed_batch_q4     = impl_->make_pso(@"embed_tile_hc_batch_q4");
        impl_->pso_embed_batch_q8     = impl_->make_pso(@"embed_tile_hc_batch_q8");
        impl_->pso_hc_norm_batch      = impl_->make_pso(@"hc_norm_batch");
        impl_->pso_hc_mix_down_batch  = impl_->make_pso(@"hc_mix_down_and_inj_batch");
        impl_->pso_hc_mix_up_batch    = impl_->make_pso(@"hc_mix_up_reduce_batch");
        impl_->pso_hc_inj_only_batch  = impl_->make_pso(@"hc_inj_only_batch");
        impl_->pso_hc_up_reduce_epilogue = impl_->make_pso(@"hc_up_reduce_epilogue");
        impl_->pso_qgemm_batch        = impl_->make_pso(@"qgemm_g64_batch");
        impl_->pso_qgemm_prefill_sgmm = impl_->make_pso(@"qgemm_prefill_sgmm");
        impl_->pso_qgemm_prefill_sgmm64 = impl_->make_pso(@"qgemm_prefill_sgmm64");
        impl_->pso_qgemm_multi4_batch = impl_->make_pso(@"qgemm_multi4_2560_batch");
        impl_->pso_ple_batch          = impl_->make_pso(@"ple_gate_conv_add_batch");
        impl_->pso_dn_conv1d_batch    = impl_->make_pso(@"deltanet_conv1d_batch");
        impl_->pso_dn_rec_batch       = impl_->make_pso(@"deltanet_recurrent_batch");
        impl_->pso_dn_prefill_prep      = impl_->make_pso(@"deltanet_prefill_prep");
        impl_->pso_dn_prefill_scan      = impl_->make_pso(@"deltanet_prefill_scan");
        impl_->pso_dn_prefill_norm_gate = impl_->make_pso(@"deltanet_prefill_norm_gate");
        impl_->pso_attn_prep_q_batch  = impl_->make_pso(@"attn_prep_q_batch");
        impl_->pso_attn_prep_kv_batch = impl_->make_pso(@"attn_prep_kv_batch");
        impl_->pso_qsa_batch          = impl_->make_pso(@"qsa_indexer_batch");
        impl_->pso_qsa_score_batch    = impl_->make_pso(@"qsa_score_blocks_batch");
        impl_->pso_qsa_top512_batch   = impl_->make_pso(@"qsa_select_top512_batch");
        impl_->pso_attn_sdpa_batch    = impl_->make_pso(@"attn_gqa_sdpa_batch");
        impl_->pso_moe_router_batch      = impl_->make_pso(@"moe_router_batch");
        impl_->pso_moe_topk10_batch      = impl_->make_pso(@"moe_topk10_batch");
        impl_->pso_moe_shared_gu_batch   = impl_->make_pso(@"moe_shared_gu_batch");
        impl_->pso_moe_shared_gu_f32_batch = impl_->make_pso(@"moe_shared_gu_f32_batch");
        impl_->pso_swiglu_batch          = impl_->make_pso(@"swiglu_batch");
        impl_->pso_moe_group_experts     = impl_->make_pso(@"moe_group_experts");
        impl_->pso_moe_group_experts8    = impl_->make_pso(@"moe_group_experts8");
        impl_->pso_moe_group_experts16   = impl_->make_pso(@"moe_group_experts16");
        impl_->pso_moe_routed_grouped_gu = impl_->make_pso(@"moe_routed_grouped_gu");
        impl_->pso_moe_routed_grouped_down = impl_->make_pso(@"moe_routed_grouped_down");
        impl_->pso_moe_routed_amx_gu     = impl_->make_pso(@"moe_routed_amx_gu");
        impl_->pso_moe_routed_amx_down   = impl_->make_pso(@"moe_routed_amx_down");
        impl_->pso_moe_routed_amx16_gu   = impl_->make_pso(@"moe_routed_amx16_gu");
        impl_->pso_moe_routed_amx16_down = impl_->make_pso(@"moe_routed_amx16_down");
        impl_->pso_moe_reduce_hc_batch   = impl_->make_pso(@"moe_reduce_hc_batch");
        impl_->pso_moe_routed10_gu_batch = impl_->make_pso(@"moe_routed10_gu_batch");
        impl_->pso_moe_down_hc_batch     = impl_->make_pso(@"moe_down_hc_batch");
        impl_->pso_lm_batch_s1_q8     = impl_->make_pso(@"lm_head_argmax_batch_stage1_q8");
        impl_->pso_lm_batch_s2        = impl_->make_pso(@"lm_head_argmax_batch_stage2");

        if (!impl_->pso_lm_batch_s2 || !impl_->pso_dn_rec_batch || !impl_->pso_dn_prefill_scan ||
            !impl_->pso_qgemm_prefill_sgmm64 || !impl_->pso_moe_routed_amx16_down ||
            !impl_->pso_moe_reduce_hc_batch || !impl_->pso_qsa_top512_batch) return false;

        if (!impl_->weights.load(model_dir, impl_->device, warm_pages)) return false;

        if (keep_alive_sec > 0.0 && impl_->residency.init(impl_->device, impl_->queue, keep_alive_sec)) {
            std::vector<id<MTLBuffer>> rbufs;
            rbufs.reserve(impl_->weights.shards.size());
            for (const auto& s : impl_->weights.shards) {
                if (s.mtl_buf) rbufs.push_back(s.mtl_buf);
            }
            impl_->residency.add_buffers(rbufs);
        }

        const auto& cfg = impl_->weights.cfg;
        if (impl_->use_engram && cfg.ple_layer_idx >= 0 && cfg.ple_layer_idx < cfg.num_layers) {
            const auto& ple = impl_->weights.layers[cfg.ple_layer_idx].ple;
            if (ple.present) {
                impl_->engram.set_constants(ple.layer_multipliers, ple.head_vocab_sizes, ple.head_offsets, cfg.eos_token_id);
                if (!impl_->engram.open_table(model_dir + "/ngram_table.bin")) impl_->use_engram = false;
            }
        }

        impl_->dn_states.resize(cfg.num_layers);
        impl_->fa_states.resize(cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (impl_->weights.layers[i].is_linear) {
                impl_->dn_states[i].conv_state   = impl_->make_buf(3ULL * 10240 * sizeof(float));
                impl_->dn_states[i].ssm_state    = impl_->make_buf(48ULL * 128 * 128 * sizeof(float));
                impl_->dn_states[i].conv_backup  = impl_->make_buf(3ULL * 10240 * sizeof(float));
                impl_->dn_states[i].ssm_backup   = impl_->make_buf(48ULL * 128 * 128 * sizeof(float));
                impl_->dn_states[i].mtp_qkv_save = impl_->make_buf((size_t)MAX_MTP_M * 10240 * sizeof(float));
                impl_->dn_states[i].mtp_a_save   = impl_->make_buf((size_t)MAX_MTP_M * 48 * sizeof(float));
                impl_->dn_states[i].mtp_b_save   = impl_->make_buf((size_t)MAX_MTP_M * 48 * sizeof(float));
            } else {
                impl_->fa_states[i].k_cache     = impl_->make_buf(2ULL * max_seq * 256 * sizeof(uint16_t));
                impl_->fa_states[i].v_cache     = impl_->make_buf(2ULL * max_seq * 256 * sizeof(uint16_t));
                impl_->fa_states[i].raw_k_cache = impl_->make_buf((size_t)max_seq * 128 * sizeof(uint16_t));
                impl_->fa_states[i].blk_k_cache = impl_->make_buf((size_t)(max_seq / 4 + 1) * 128 * sizeof(uint16_t));
            }
        }
        impl_->ple_conv_state    = impl_->make_buf(9ULL * 10240 * sizeof(float));
        impl_->ple_conv_backup   = impl_->make_buf(9ULL * 10240 * sizeof(float));
        impl_->buf_ple_hc_save   = impl_->make_buf((size_t)MAX_MTP_M * 10240 * sizeof(float));
        impl_->buf_ple_keys_save = impl_->make_buf((size_t)MAX_MTP_M * 10240 * sizeof(float));
        impl_->buf_ple_vals_save = impl_->make_buf((size_t)MAX_MTP_M * 2560 * sizeof(float));

        if (impl_->weights.mtp.present) {
            impl_->mtp_fa_state.k_cache     = impl_->make_buf(2ULL * max_seq * 256 * sizeof(uint16_t));
            impl_->mtp_fa_state.v_cache     = impl_->make_buf(2ULL * max_seq * 256 * sizeof(uint16_t));
            impl_->mtp_fa_state.raw_k_cache = impl_->make_buf((size_t)max_seq * 128 * sizeof(uint16_t));
            impl_->mtp_fa_state.blk_k_cache = impl_->make_buf((size_t)(max_seq / 4 + 1) * 128 * sizeof(uint16_t));
        }

        impl_->buf_tok_ids     = impl_->make_buf((size_t)MAX_BATCH * sizeof(uint32_t));
        impl_->buf_hc_state    = impl_->make_buf((size_t)MAX_BATCH * 10240 * sizeof(float));
        impl_->buf_hc_normed   = impl_->make_buf((size_t)MAX_BATCH * 10240 * sizeof(float));
        impl_->buf_hc_lowrank  = impl_->make_buf((size_t)MAX_BATCH * 320 * sizeof(float));
        impl_->buf_hc_mixed    = impl_->make_buf((size_t)MAX_BATCH * 2560 * sizeof(float));
        impl_->buf_hc_inj_part = impl_->make_buf((size_t)MAX_BATCH * 4 * sizeof(float));

        impl_->buf_mtp_emb     = impl_->make_buf(2560 * sizeof(float));
        impl_->buf_mtp_norm_e  = impl_->make_buf(2560 * sizeof(float));
        impl_->buf_mtp_eproj   = impl_->make_buf(2560 * sizeof(float));

        impl_->buf_ple_emb     = impl_->make_buf((size_t)MAX_BATCH * 2560 * sizeof(float));
        impl_->buf_ple_keys    = impl_->make_buf((size_t)MAX_BATCH * 10240 * sizeof(float));
        impl_->buf_ple_vals    = impl_->make_buf((size_t)MAX_BATCH * 2560 * sizeof(float));

        impl_->buf_dn_qkv      = impl_->make_buf((size_t)MAX_BATCH * 10240 * sizeof(float));
        impl_->buf_dn_conv     = impl_->make_buf((size_t)MAX_BATCH * 10240 * sizeof(float));
        impl_->buf_dn_z        = impl_->make_buf((size_t)MAX_BATCH * 6144 * sizeof(float));
        impl_->buf_dn_a        = impl_->make_buf((size_t)MAX_BATCH * 48 * sizeof(float));
        impl_->buf_dn_b        = impl_->make_buf((size_t)MAX_BATCH * 48 * sizeof(float));
        impl_->buf_dn_out      = impl_->make_buf((size_t)MAX_BATCH * 6144 * sizeof(float));

        impl_->buf_fa_qraw     = impl_->make_buf((size_t)MAX_BATCH * 12288 * sizeof(float));
        impl_->buf_fa_q        = impl_->make_buf((size_t)MAX_BATCH * 6144 * sizeof(float));
        impl_->buf_fa_gate     = impl_->make_buf((size_t)MAX_BATCH * 6144 * sizeof(float));
        impl_->buf_fa_k        = impl_->make_buf((size_t)MAX_BATCH * 512 * sizeof(float));
        impl_->buf_fa_v        = impl_->make_buf((size_t)MAX_BATCH * 512 * sizeof(float));
        impl_->buf_fa_out      = impl_->make_buf((size_t)MAX_BATCH * 6144 * sizeof(float));
        impl_->buf_qsa_qk      = impl_->make_buf((size_t)MAX_BATCH * 640 * sizeof(float));
        impl_->buf_qsa_iq      = impl_->make_buf((size_t)MAX_BATCH * 512 * sizeof(float));
        impl_->buf_qsa_scores  = impl_->make_buf((size_t)MAX_BATCH * (max_seq / 4 + 1) * sizeof(float));
        impl_->buf_qsa_sel     = impl_->make_buf((size_t)MAX_BATCH * 512 * sizeof(uint32_t));

        impl_->buf_moe_logits  = impl_->make_buf((size_t)MAX_BATCH * 512 * sizeof(float));
        impl_->buf_moe_top_idx = impl_->make_buf((size_t)MAX_BATCH * 10 * sizeof(uint32_t));
        impl_->buf_moe_top_w   = impl_->make_buf((size_t)MAX_BATCH * 10 * sizeof(float));
        impl_->buf_moe_sh_w    = impl_->make_buf((size_t)MAX_BATCH * sizeof(float));
        impl_->buf_moe_act     = impl_->make_buf((size_t)MAX_BATCH * 11 * 640 * sizeof(uint16_t));
        impl_->buf_moe_sh_gate = impl_->make_buf((size_t)MAX_BATCH * 640 * sizeof(float));
        impl_->buf_moe_sh_up   = impl_->make_buf((size_t)MAX_BATCH * 640 * sizeof(float));
        impl_->buf_moe_sh_act  = impl_->make_buf((size_t)MAX_BATCH * 640 * sizeof(float));
        impl_->buf_moe_sh_out  = impl_->make_buf((size_t)MAX_BATCH * 2560 * sizeof(float));
        impl_->buf_moe_slot_out= impl_->make_buf((size_t)MAX_BATCH * 10 * 2560 * sizeof(float));
        impl_->buf_moe_tiles   = impl_->make_buf((size_t)MAX_BATCH * 10 * 144);
        impl_->buf_moe_ind_gu  = impl_->make_buf(sizeof(MTLDispatchThreadgroupsIndirectArguments));
        impl_->buf_moe_ind_dn  = impl_->make_buf(sizeof(MTLDispatchThreadgroupsIndirectArguments));
        impl_->buf_moe_dedup   = impl_->make_buf((size_t)((MAX_BATCH + 3) / 4) * sizeof(DedupTile));

        uint32_t n_blks_b = ((uint32_t)cfg.vocab_size + 15) / 16;
        impl_->buf_lm_logits       = impl_->make_buf((size_t)cfg.vocab_size * sizeof(float));
        impl_->buf_lm_logits_batch = impl_->make_buf((size_t)MAX_MTP_M * cfg.vocab_size * sizeof(float));
        impl_->buf_lm_blk_val  = impl_->make_buf((size_t)MAX_MTP_M * n_blks_b * sizeof(float));
        impl_->buf_lm_blk_idx  = impl_->make_buf((size_t)MAX_MTP_M * n_blks_b * sizeof(uint32_t));
        impl_->buf_lm_out_tok  = impl_->make_buf((size_t)MAX_MTP_M * sizeof(uint32_t));
        impl_->buf_lm_out_val  = impl_->make_buf((size_t)MAX_MTP_M * sizeof(float));

        return true;
    }
}

void QFlashEngine::reset_state() {
    impl_->pos = 0;
    impl_->engram.reset();
    impl_->cached_tokens.clear();
    impl_->checkpoints.clear();
    for (int i = 0; i < impl_->weights.cfg.num_layers; ++i) {
        if (impl_->weights.layers[i].is_linear) {
            std::memset(impl_->dn_states[i].conv_state.contents, 0, impl_->dn_states[i].conv_state.length);
            std::memset(impl_->dn_states[i].ssm_state.contents,  0, impl_->dn_states[i].ssm_state.length);
        }
    }
    std::memset(impl_->ple_conv_state.contents, 0, impl_->ple_conv_state.length);
}

int32_t QFlashEngine::step(int32_t token_id, bool compute_logits, float* out_logits) {
    @autoreleasepool {
        if (impl_->use_engram) {
            impl_->engram.lookup_token(token_id, (float*)impl_->buf_ple_emb.contents);
        }
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        impl_->encode_token_forward(enc, token_id, (uint32_t)impl_->pos, compute_logits, out_logits != nullptr);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        impl_->pos++;
        impl_->cached_tokens.push_back(token_id);
        if (!compute_logits) return -1;
        if (out_logits) {
            std::memcpy(out_logits, impl_->buf_lm_logits.contents, (size_t)impl_->weights.cfg.vocab_size * sizeof(float));
        }
        return (int32_t)(*(uint32_t*)impl_->buf_lm_out_tok.contents);
    }
}

int32_t QFlashEngine::prefill(const std::vector<int32_t>& tokens) {
    return prefill_cached(tokens, {}).first_token;
}

PrefillResult QFlashEngine::prefill_cached(const std::vector<int32_t>& tokens,
                                           const std::vector<int>& checkpoint_hints,
                                           const SamplingParams& sampling) {
    @autoreleasepool {
        PrefillResult res;
        if (tokens.empty()) return res;

        size_t total = tokens.size();
        size_t lcp = 0;
        size_t max_lcp = std::min(impl_->cached_tokens.size(), total);
        while (lcp < max_lcp && impl_->cached_tokens[lcp] == tokens[lcp]) ++lcp;
        // Always compute at least the final token so LM-head produces first_token
        if (lcp >= total) lcp = total - 1;

        int best_idx = -1;
        for (size_t i = 0; i < impl_->checkpoints.size(); ++i) {
            int p = impl_->checkpoints[i].pos;
            if (p >= 1 && (size_t)p <= lcp) best_idx = (int)i;
        }

        size_t off = 0;
        if (best_idx >= 0) {
            impl_->restore_prefix_checkpoint((size_t)best_idx);
            off = (size_t)impl_->pos;
            res.cached_tokens = (int)off;
            // Fill the single missing MTP KV entry at (off - 1) using restored hc_state_last + tokens[off]
            impl_->fill_mtp_kv(&tokens[off], 1, (uint32_t)(off - 1));
        } else {
            reset_state();
            off = 0;
            res.cached_tokens = 0;
        }

        res.computed_tokens = (int)(total - off);
        bool do_sample = (sampling.temperature > 0.0f);
        if (total == 1 && off == 0) {
            if (do_sample) {
                std::vector<float> logits(impl_->weights.cfg.vocab_size);
                step(tokens[0], true, logits.data());
                std::mt19937_64 rng(sampling.seed ? sampling.seed : std::random_device{}());
                res.first_token = sample_from_logits(logits.data(), impl_->weights.cfg.vocab_size, sampling, rng).token;
            } else {
                res.first_token = step(tokens[0], true, nullptr);
            }
            return res;
        }

        // Build sorted unique list of checkpoint positions strictly in (off, total]
        std::vector<int> targets;
        for (int h : checkpoint_hints) {
            if (h > (int)off && h <= (int)total) targets.push_back(h);
        }
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

        size_t t_idx = 0;
        impl_->residency.use();
        while (off < total) {
            size_t cap = (impl_->prefill_bound_ms > 0) ? (size_t)impl_->adaptive_batch : (size_t)MAX_BATCH;
            size_t limit = std::min<size_t>(total, off + cap);
            if (t_idx < targets.size() && (size_t)targets[t_idx] < limit) {
                limit = (size_t)targets[t_idx];
            }
            uint32_t chunk = (uint32_t)(limit - off);
            bool is_last = (off + chunk == total);
            uint32_t chunk_start_pos = (uint32_t)impl_->pos;
            int lmode = is_last ? (do_sample ? 4 : 1) : 0;
            auto tc0 = std::chrono::steady_clock::now();
            impl_->run_batch_forward(tokens.data() + off, chunk, chunk_start_pos, lmode, false);
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            if (impl_->prefill_bound_ms > 0 && chunk >= 64) {
                if (cms > impl_->prefill_bound_ms && impl_->adaptive_batch > 64) {
                    impl_->adaptive_batch = std::max<int>(64, (int)chunk / 2);
                } else if (cms < impl_->prefill_bound_ms * 0.4 && (int)chunk == impl_->adaptive_batch && impl_->adaptive_batch < MAX_BATCH) {
                    impl_->adaptive_batch = std::min<int>(MAX_BATCH, impl_->adaptive_batch * 2);
                }
            }
            impl_->pos += (int)chunk;
            impl_->cached_tokens.insert(impl_->cached_tokens.end(), tokens.begin() + off, tokens.begin() + off + chunk);

            // Populate exact MTP KV cache for all positions in this chunk that have a known next token!
            uint32_t mtp_cnt = is_last ? (chunk - 1) : chunk;
            if (mtp_cnt > 0) {
                impl_->fill_mtp_kv(tokens.data() + off + 1, mtp_cnt, chunk_start_pos);
            }

            off += chunk;

            if (t_idx < targets.size() && off == (size_t)targets[t_idx]) {
                const float* hc_last = (const float*)impl_->buf_hc_state.contents + (size_t)(chunk - 1) * 10240;
                impl_->save_prefix_checkpoint((int)off, hc_last);
                t_idx++;
            }

            if (is_last && chunk > 1) {
                // Move last token's Layer-47 HC state to slot 0 of buf_hc_state so MTP can draft immediately!
                float* hc = (float*)impl_->buf_hc_state.contents;
                std::memcpy(hc, hc + (size_t)(chunk - 1) * 10240, 10240 * sizeof(float));
            }
        }
        if (do_sample) {
            std::mt19937_64 rng(sampling.seed ? sampling.seed : std::random_device{}());
            res.first_token = sample_from_logits(
                (const float*)impl_->buf_lm_logits.contents,
                impl_->weights.cfg.vocab_size,
                sampling, rng).token;
        } else {
            res.first_token = (int32_t)(*(uint32_t*)impl_->buf_lm_out_tok.contents);
        }
        return res;
    }
}

int32_t QFlashEngine::mtp_step(int32_t next_tok_id, int mtp_pos) {
    @autoreleasepool {
        if (!impl_->weights.mtp.present) return -1;
        int32_t toks[2];
        impl_->draft_k_mtp(next_tok_id, 1, mtp_pos, toks);
        return toks[1];
    }
}

MTPStats QFlashEngine::generate_mtp(int32_t first_token,
                                    int max_new_tokens,
                                    int mtp_k,
                                    int32_t eos_id,
                                    int32_t im_end_id,
                                    const std::function<bool(int32_t)>& on_token,
                                    const SamplingParams& sampling)
{
    MTPStats stats;
    impl_->residency.use();
    int32_t cur_tok = first_token;
    int generated = 0;
    bool do_sample = (sampling.temperature > 0.0f);
    std::mt19937_64 rng(sampling.seed ? (sampling.seed ^ 0x9E3779B97F4A7C15ULL) : std::random_device{}());
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    int V = impl_->weights.cfg.vocab_size;

    if (mtp_k <= 0 || !impl_->weights.mtp.present) {
        std::vector<float> logits_buf;
        if (do_sample) logits_buf.resize((size_t)V);
        while (generated < max_new_tokens) {
            if (cur_tok == eos_id || cur_tok == im_end_id) { stats.hit_eos = true; break; }
            if (do_sample) {
                step(cur_tok, true, logits_buf.data());
                cur_tok = sample_from_logits(logits_buf.data(), V, sampling, rng).token;
            } else {
                cur_tok = step(cur_tok, true, nullptr);
            }
            generated++;
            stats.total_generated++;
            if (cur_tok == eos_id || cur_tok == im_end_id) { stats.hit_eos = true; break; }
            if (!on_token(cur_tok)) break;
        }
        return stats;
    }

    mtp_k = std::min(mtp_k, MAX_MTP_M - 1);
    using Clock = std::chrono::steady_clock;
    bool used_single_step = false;
    // Adaptive speculation depth (1..mtp_k): avoids wasting verify/draft work during low-acceptance prose
    // while immediately scaling back up to full mtp_k during high-acceptance code & tool calls!
    double ema_acc = 0.78;
    int dyn_k = mtp_k;

    while (generated < max_new_tokens) {
        if (cur_tok == eos_id || cur_tok == im_end_id) { stats.hit_eos = true; break; }
        int remain = max_new_tokens - generated;
        int K = std::min(dyn_k, std::max(1, remain - 1));
        if (remain == 1) {
            used_single_step = true;
            if (do_sample) {
                std::vector<float> logits_buf((size_t)V);
                step(cur_tok, true, logits_buf.data());
                cur_tok = sample_from_logits(logits_buf.data(), V, sampling, rng).token;
            } else {
                cur_tok = step(cur_tok, true, nullptr);
            }
            generated++;
            stats.total_generated++;
            if (cur_tok == eos_id || cur_tok == im_end_id) {
                stats.hit_eos = true;
            } else {
                (void)on_token(cur_tok);
            }
            break;
        }

        // 1. Draft K tokens on GPU inside ONE command buffer (zero mid-draft CPU-GPU sync!)
        auto td0 = Clock::now();
        int32_t batch_toks[MAX_MTP_M];
        int mtp_base_pos = impl_->pos - 1;
        impl_->draft_k_mtp(cur_tok, K, mtp_base_pos, batch_toks);
        auto td1 = Clock::now();
        stats.draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
        stats.total_drafted += K;
        stats.rounds++;

        // Save Engram rolling 2-token history BEFORE verify batch!
        int64_t saved_eg_hist[2];
        impl_->engram.save_state(saved_eg_hist);

        // 2. Verify M = K + 1 tokens in ONE batched forward pass!
        uint32_t M = (uint32_t)(K + 1);
        uint32_t start_pos = (uint32_t)impl_->pos;
        auto tv0 = Clock::now();
        impl_->run_batch_forward(batch_toks, M, start_pos, do_sample ? 3 : 2, true);
        auto tv1 = Clock::now();
        stats.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int accepted = 0;
        int32_t final_tok = 0;
        if (!do_sample) {
            const uint32_t* preds = (const uint32_t*)impl_->buf_lm_out_tok.contents;
            for (int k = 0; k < K; ++k) {
                if ((int32_t)preds[k] == batch_toks[k + 1]) {
                    accepted++;
                } else {
                    break;
                }
            }
            final_tok = (int32_t)preds[accepted];
        } else {
            // Exact speculative rejection sampling against the target (temperature/top_p/top_k) distribution:
            // For deterministic draft token d, accept with prob p(d); on reject, sample from p(x | x != d).
            // Marginal distribution is mathematically identical to sampling directly from p!
            const float* all_logits = (const float*)impl_->buf_lm_logits_batch.contents;
            bool rejected = false;
            for (int k = 0; k < K; ++k) {
                const float* row = all_logits + (size_t)k * V;
                int32_t draft_tok = batch_toks[k + 1];
                SampleOutcome so = sample_from_logits(row, V, sampling, rng, -1, draft_tok);
                if (so.probe_prob >= 1.0f - 1e-6f || u01(rng) < so.probe_prob) {
                    accepted++;
                } else {
                    final_tok = sample_from_logits(row, V, sampling, rng, draft_tok, -1).token;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const float* bonus_row = all_logits + (size_t)K * V;
                final_tok = sample_from_logits(bonus_row, V, sampling, rng).token;
            }
        }
        stats.total_accepted += accepted;
        double round_acc = (K > 0) ? ((double)accepted / (double)K) : 0.0;
        ema_acc = 0.65 * ema_acc + 0.35 * round_acc;
        if (mtp_k >= 3) {
            if (ema_acc >= 0.28) dyn_k = mtp_k;
            else if (ema_acc >= 0.14) dyn_k = 2;
            else dyn_k = 1;
        } else if (mtp_k == 2) {
            dyn_k = (ema_acc >= 0.16) ? 2 : 1;
        }
        uint32_t keep_steps = (uint32_t)(accepted + 1); // tokens [0..accepted] were valid inputs!

        // 3. Emit accepted draft tokens + the bonus/correction token final_tok
        bool stop_loop = false;
        for (int k = 0; k < accepted; ++k) {
            int32_t t = batch_toks[k + 1];
            generated++;
            stats.total_generated++;
            if (t == eos_id || t == im_end_id) { stats.hit_eos = true; stop_loop = true; break; }
            if (!on_token(t)) { stop_loop = true; break; }
            if (generated >= max_new_tokens) { stop_loop = true; break; }
        }
        if (!stop_loop) {
            generated++;
            stats.total_generated++;
            if (final_tok == eos_id || final_tok == im_end_id) {
                stats.hit_eos = true;
                stop_loop = true;
            } else {
                if (!on_token(final_tok)) stop_loop = true;
            }
        }

        // 4. Advance pos & rollback states ONLY if accepted < K!
        impl_->pos = (int)(start_pos + keep_steps);
        for (uint32_t s = 0; s < keep_steps; ++s) {
            impl_->cached_tokens.push_back(batch_toks[s]);
        }
        if (accepted < K) {
            auto tr0 = Clock::now();
            impl_->rollback_states(keep_steps);
            // Restore exact Engram rolling history after consuming batch_toks[0..accepted]
            int64_t new_hist[2] = {saved_eg_hist[0], saved_eg_hist[1]};
            for (uint32_t s = 0; s < keep_steps; ++s) {
                new_hist[0] = new_hist[1];
                new_hist[1] = batch_toks[s];
            }
            impl_->engram.restore_state(new_hist);
            auto tr1 = Clock::now();
            stats.rollback_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        }

        // 5. Refresh exact MTP KV cache for accepted positions [start_pos .. start_pos+accepted-1]
        //    and place Layer-47 HC state of token `accepted` into buf_hc_state slot 0!
        if (accepted > 0) {
            impl_->fill_mtp_kv(&batch_toks[1], (uint32_t)accepted, start_pos);
            float* hc = (float*)impl_->buf_hc_state.contents;
            std::memcpy(hc, hc + (size_t)accepted * 10240, 10240 * sizeof(float));
        }
        cur_tok = final_tok;
        if (stop_loop) break;
    }
    // Also checkpoint end-of-generation state if substantial tokens were generated (accelerates next turn when reasoning is echoed)
    if (!used_single_step && stats.rounds > 0 && generated >= 24 && impl_->pos > 0) {
        impl_->save_prefix_checkpoint(impl_->pos, (const float*)impl_->buf_hc_state.contents);
    }
    return stats;
}

void QFlashEngine::profile_step(int32_t token_id) {
    @autoreleasepool {
        auto time_gpu = [&](void (^work)(id<MTLComputeCommandEncoder>)) -> double {
            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            work(enc);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            return (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
        };

        const auto& cfg = impl_->weights.cfg;
        const auto& L0 = impl_->weights.layers[0];
        const auto& L3 = impl_->weights.layers[3];
        uint32_t M = 4;
        float eps = cfg.rms_norm_eps;

        // Seed realistic activations & routing on 4 distinct tokens so dedup unique count is genuine!
        int32_t sample_toks[4] = {785, 6722, 315, 9625};
        impl_->run_batch_forward(sample_toks, 4, 0, 0, false);

        double b_hc = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_hc_pre_batch(enc, L0.attn_hc, M, true);
        }) * 97.0;

        double b_dn_proj = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_multi4_batch(enc, impl_->buf_hc_mixed,
                L0.linear_attn.in_proj_qkv, impl_->buf_dn_qkv,
                L0.linear_attn.in_proj_z,   impl_->buf_dn_z,
                L0.linear_attn.in_proj_a,   impl_->buf_dn_a,
                L0.linear_attn.in_proj_b,   impl_->buf_dn_b, M);
            impl_->enc_qgemm_batch(enc, impl_->buf_dn_out, L0.linear_attn.out_proj, impl_->buf_hc_state, impl_->buf_hc_inj_part, M, 2);
        }) * 36.0;

        double b_dn_rec = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t C = 10240, ro = 0;
            [enc setComputePipelineState:impl_->pso_dn_conv1d_batch];
            [enc setBuffer:impl_->buf_dn_qkv offset:0 atIndex:0];
            [enc setBuffer:impl_->dn_states[0].conv_state offset:0 atIndex:1];
            [enc setBuffer:L0.linear_attn.conv1d_weight.buf offset:L0.linear_attn.conv1d_weight.off atIndex:2];
            [enc setBuffer:impl_->buf_dn_conv offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4]; [enc setBytes:&M length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(C / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->pso_dn_rec_batch];
            [enc setBuffer:impl_->buf_dn_conv offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_dn_z offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_dn_a offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_dn_b offset:0 atIndex:3];
            [enc setBuffer:L0.linear_attn.A_log.buf offset:L0.linear_attn.A_log.off atIndex:4];
            [enc setBuffer:L0.linear_attn.dt_bias.buf offset:L0.linear_attn.dt_bias.off atIndex:5];
            [enc setBuffer:L0.linear_attn.norm_weight.buf offset:L0.linear_attn.norm_weight.off atIndex:6];
            [enc setBuffer:impl_->dn_states[0].ssm_state offset:0 atIndex:7];
            [enc setBuffer:impl_->buf_dn_out offset:0 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9]; [enc setBytes:&M length:4 atIndex:10]; [enc setBytes:&ro length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(48, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }) * 36.0;

        double b_fa_proj = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_multi4_batch(enc, impl_->buf_hc_mixed,
                L3.self_attn.q_proj, impl_->buf_fa_qraw, L3.self_attn.k_proj, impl_->buf_fa_k,
                L3.self_attn.v_proj, impl_->buf_fa_v, L3.self_attn.indexer_qk_proj, impl_->buf_qsa_qk, M);
            impl_->enc_qgemm_batch(enc, impl_->buf_fa_out, L3.self_attn.o_proj, impl_->buf_hc_state, impl_->buf_hc_inj_part, M, 2);
        }) * 12.0;

        double b_moe_rtr = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t rtr_bits = (uint32_t)L0.mlp.gate.bits;
            [enc setComputePipelineState:impl_->pso_moe_router_batch];
            [enc setBuffer:impl_->buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:L0.mlp.gate.w_buf offset:L0.mlp.gate.w_off atIndex:1];
            [enc setBuffer:L0.mlp.gate.s_buf offset:L0.mlp.gate.s_off atIndex:2];
            [enc setBuffer:L0.mlp.gate.b_buf offset:L0.mlp.gate.b_off atIndex:3];
            [enc setBuffer:L0.mlp.shared_expert_gate.buf offset:L0.mlp.shared_expert_gate.off atIndex:4];
            [enc setBuffer:impl_->buf_moe_logits offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_moe_sh_w offset:0 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7]; [enc setBytes:&rtr_bits length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_moe_topk10_batch];
            [enc setBuffer:impl_->buf_moe_logits offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_top_w offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }) * 48.0;

        double b_moe_sh = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t sh_bits = (uint32_t)L0.mlp.shared_gate.bits;
            [enc setComputePipelineState:impl_->pso_moe_shared_gu_batch];
            [enc setBuffer:impl_->buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:L0.mlp.shared_gate.w_buf offset:L0.mlp.shared_gate.w_off atIndex:1];
            [enc setBuffer:L0.mlp.shared_gate.s_buf offset:L0.mlp.shared_gate.s_off atIndex:2];
            [enc setBuffer:L0.mlp.shared_gate.b_buf offset:L0.mlp.shared_gate.b_off atIndex:3];
            [enc setBuffer:L0.mlp.shared_up.w_buf offset:L0.mlp.shared_up.w_off atIndex:4];
            [enc setBuffer:L0.mlp.shared_up.s_buf offset:L0.mlp.shared_up.s_off atIndex:5];
            [enc setBuffer:L0.mlp.shared_up.b_buf offset:L0.mlp.shared_up.b_off atIndex:6];
            [enc setBuffer:impl_->buf_moe_act offset:0 atIndex:7];
            [enc setBytes:&M length:4 atIndex:8]; [enc setBytes:&sh_bits length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(80, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }) * 48.0;

        double b_moe_rgu = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_moe_routed10_gu_batch];
            [enc setBuffer:impl_->buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:L0.mlp.switch_gate.w_buf offset:L0.mlp.switch_gate.w_off atIndex:2];
            [enc setBuffer:L0.mlp.switch_gate.s_buf offset:L0.mlp.switch_gate.s_off atIndex:3];
            [enc setBuffer:L0.mlp.switch_gate.b_buf offset:L0.mlp.switch_gate.b_off atIndex:4];
            [enc setBuffer:L0.mlp.switch_up.w_buf offset:L0.mlp.switch_up.w_off atIndex:5];
            [enc setBuffer:L0.mlp.switch_up.s_buf offset:L0.mlp.switch_up.s_off atIndex:6];
            [enc setBuffer:L0.mlp.switch_up.b_buf offset:L0.mlp.switch_up.b_off atIndex:7];
            [enc setBuffer:impl_->buf_moe_act offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(20, 10, M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }) * 48.0;

        double b_moe_dn = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t shd_bits = (uint32_t)L0.mlp.shared_down.bits;
            [enc setComputePipelineState:impl_->pso_moe_down_hc_batch];
            [enc setBuffer:impl_->buf_moe_act offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_top_idx offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_top_w offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_moe_sh_w offset:0 atIndex:3];
            [enc setBuffer:L0.mlp.switch_down.w_buf offset:L0.mlp.switch_down.w_off atIndex:4];
            [enc setBuffer:L0.mlp.switch_down.s_buf offset:L0.mlp.switch_down.s_off atIndex:5];
            [enc setBuffer:L0.mlp.switch_down.b_buf offset:L0.mlp.switch_down.b_off atIndex:6];
            [enc setBuffer:L0.mlp.shared_down.w_buf offset:L0.mlp.shared_down.w_off atIndex:7];
            [enc setBuffer:L0.mlp.shared_down.s_buf offset:L0.mlp.shared_down.s_off atIndex:8];
            [enc setBuffer:L0.mlp.shared_down.b_buf offset:L0.mlp.shared_down.b_off atIndex:9];
            [enc setBuffer:impl_->buf_hc_inj_part offset:0 atIndex:10];
            [enc setBuffer:impl_->buf_hc_state offset:0 atIndex:11];
            [enc setBytes:&shd_bits length:4 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(320, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }) * 48.0;

        double b_lm = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t V = (uint32_t)cfg.vocab_size, n_blks = (V + 15) / 16;
            [enc setComputePipelineState:impl_->pso_lm_batch_s1_q8];
            [enc setBuffer:impl_->buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:impl_->weights.lm_head.w_buf offset:impl_->weights.lm_head.w_off atIndex:1];
            [enc setBuffer:impl_->weights.lm_head.s_buf offset:impl_->weights.lm_head.s_off atIndex:2];
            [enc setBuffer:impl_->weights.lm_head.b_buf offset:impl_->weights.lm_head.b_off atIndex:3];
            [enc setBuffer:impl_->buf_lm_blk_val offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_lm_blk_idx offset:0 atIndex:5];
            uint32_t save_l = 0;
            [enc setBytes:&V length:4 atIndex:6]; [enc setBytes:&M length:4 atIndex:7]; [enc setBytes:&n_blks length:4 atIndex:8];
            [enc setBuffer:impl_->buf_lm_logits_batch offset:0 atIndex:9]; [enc setBytes:&save_l length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_lm_batch_s2];
            [enc setBuffer:impl_->buf_lm_blk_val offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_lm_blk_idx offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_lm_out_tok offset:0 atIndex:2];
            [enc setBytes:&n_blks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        fprintf(stderr, "\n=== BATCHED M=4 VERIFY PROFILE (pure half4-acc + uint2/uchar4 + SLC MoE, x48) ===\n");
        fprintf(stderr, "  HC Pre-Mix M=4 (x97):     %6.2f ms\n", b_hc);
        fprintf(stderr, "  DeltaNet Projs M=4 (x36): %6.2f ms\n", b_dn_proj);
        fprintf(stderr, "  DeltaNet Rec M=4 (x36):   %6.2f ms\n", b_dn_rec);
        fprintf(stderr, "  FullAttn Projs M=4 (x12): %6.2f ms\n", b_fa_proj);
        fprintf(stderr, "  MoE Router M=4 (x48):     %6.2f ms\n", b_moe_rtr);
        fprintf(stderr, "  MoE Shared GU M=4 (x48):  %6.2f ms\n", b_moe_sh);
        fprintf(stderr, "  MoE Routed GU M=4 (x48):  %6.2f ms\n", b_moe_rgu);
        fprintf(stderr, "  MoE Down+HC M=4 (x48):    %6.2f ms\n", b_moe_dn);
        fprintf(stderr, "  LM Head M=4:              %6.2f ms\n", b_lm);
        fprintf(stderr, "  Sum of GPU kernels:       %6.2f ms\n",
                b_hc + b_dn_proj + b_dn_rec + b_fa_proj + b_moe_rtr + b_moe_sh + b_moe_rgu + b_moe_dn + b_lm);

        // Also profile M=512 Prefill components (BM=64 AMX + Splash 384-TG GDN + ExpertTile16)!
        uint32_t P = 512;
        std::vector<int32_t> ptoks(P);
        for (uint32_t i = 0; i < P; ++i) ptoks[i] = 500 + (int32_t)((i * 37) % 10000);
        impl_->run_batch_forward(ptoks.data(), P, 0, 0, false);

        double p_hc = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_hc_pre_batch(enc, L0.attn_hc, P, true);
        }) * 97.0;
        double p_dn_proj = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_multi4_batch(enc, impl_->buf_hc_mixed,
                L0.linear_attn.in_proj_qkv, impl_->buf_dn_qkv,
                L0.linear_attn.in_proj_z,   impl_->buf_dn_z,
                L0.linear_attn.in_proj_a,   impl_->buf_dn_a,
                L0.linear_attn.in_proj_b,   impl_->buf_dn_b, P);
            impl_->enc_qgemm_batch(enc, impl_->buf_dn_out, L0.linear_attn.out_proj, impl_->buf_hc_state, impl_->buf_hc_inj_part, P, 2);
        }) * 36.0;
        double p_dn_rec = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t C = 10240;
            [enc setComputePipelineState:impl_->pso_dn_conv1d_batch];
            [enc setBuffer:impl_->buf_dn_qkv offset:0 atIndex:0];
            [enc setBuffer:impl_->dn_states[0].conv_state offset:0 atIndex:1];
            [enc setBuffer:L0.linear_attn.conv1d_weight.buf offset:L0.linear_attn.conv1d_weight.off atIndex:2];
            [enc setBuffer:impl_->buf_dn_conv offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4]; [enc setBytes:&P length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(C / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_dn_prefill_prep];
            [enc setBuffer:impl_->buf_dn_conv offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_dn_a offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_dn_b offset:0 atIndex:2];
            [enc setBuffer:L0.linear_attn.A_log.buf offset:L0.linear_attn.A_log.off atIndex:3];
            [enc setBuffer:L0.linear_attn.dt_bias.buf offset:L0.linear_attn.dt_bias.off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, P, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:impl_->pso_dn_prefill_scan];
            [enc setBuffer:impl_->buf_dn_conv offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_dn_a offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_dn_b offset:0 atIndex:2];
            [enc setBuffer:impl_->dn_states[0].ssm_state offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_dn_out offset:0 atIndex:4];
            [enc setBytes:&P length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(48 * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:impl_->pso_dn_prefill_norm_gate];
            [enc setBuffer:impl_->buf_dn_out offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_dn_z offset:0 atIndex:1];
            [enc setBuffer:L0.linear_attn.norm_weight.buf offset:L0.linear_attn.norm_weight.off atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(48, P, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }) * 36.0;
        double p_fa_proj = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_multi4_batch(enc, impl_->buf_hc_mixed,
                L3.self_attn.q_proj, impl_->buf_fa_qraw, L3.self_attn.k_proj, impl_->buf_fa_k,
                L3.self_attn.v_proj, impl_->buf_fa_v, L3.self_attn.indexer_qk_proj, impl_->buf_qsa_qk, P);
            impl_->enc_qgemm_batch(enc, impl_->buf_fa_out, L3.self_attn.o_proj, impl_->buf_hc_state, impl_->buf_hc_inj_part, P, 2);
        }) * 12.0;
        double p_moe_sh = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            impl_->enc_qgemm_batch(enc, impl_->buf_hc_mixed, L0.mlp.shared_gate, impl_->buf_moe_sh_gate, nil, P, 0);
            impl_->enc_qgemm_batch(enc, impl_->buf_hc_mixed, L0.mlp.shared_up,   impl_->buf_moe_sh_up,   nil, P, 0);
            uint32_t n_sh = P * 640u;
            [enc setComputePipelineState:impl_->pso_swiglu_batch];
            [enc setBuffer:impl_->buf_moe_sh_gate offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_sh_up   offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_sh_act  offset:0 atIndex:2];
            [enc setBytes:&n_sh length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_sh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->enc_qgemm_batch(enc, impl_->buf_moe_sh_act, L0.mlp.shared_down, impl_->buf_moe_sh_out, nil, P, 0);
        }) * 48.0;
        double p_moe_grp_gu = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_moe_group_experts16];
            [enc setBuffer:impl_->buf_moe_top_idx offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_tiles   offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_ind_gu  offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_moe_ind_dn  offset:0 atIndex:3];
            [enc setBytes:&P length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_moe_routed_amx16_gu];
            [enc setBuffer:impl_->buf_hc_mixed offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_tiles offset:0 atIndex:1];
            [enc setBuffer:L0.mlp.switch_gate.w_buf offset:L0.mlp.switch_gate.w_off atIndex:2];
            [enc setBuffer:L0.mlp.switch_gate.s_buf offset:L0.mlp.switch_gate.s_off atIndex:3];
            [enc setBuffer:L0.mlp.switch_gate.b_buf offset:L0.mlp.switch_gate.b_off atIndex:4];
            [enc setBuffer:L0.mlp.switch_up.w_buf offset:L0.mlp.switch_up.w_off atIndex:5];
            [enc setBuffer:L0.mlp.switch_up.s_buf offset:L0.mlp.switch_up.s_off atIndex:6];
            [enc setBuffer:L0.mlp.switch_up.b_buf offset:L0.mlp.switch_up.b_off atIndex:7];
            [enc setBuffer:impl_->buf_moe_act offset:0 atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:impl_->buf_moe_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }) * 48.0;
        double p_moe_grp_dn = time_gpu(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_moe_routed_amx16_down];
            [enc setBuffer:impl_->buf_moe_act offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_tiles offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_top_w offset:0 atIndex:2];
            [enc setBuffer:L0.mlp.switch_down.w_buf offset:L0.mlp.switch_down.w_off atIndex:3];
            [enc setBuffer:L0.mlp.switch_down.s_buf offset:L0.mlp.switch_down.s_off atIndex:4];
            [enc setBuffer:L0.mlp.switch_down.b_buf offset:L0.mlp.switch_down.b_off atIndex:5];
            [enc setBuffer:impl_->buf_moe_slot_out offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:impl_->buf_moe_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:impl_->pso_moe_reduce_hc_batch];
            [enc setBuffer:impl_->buf_moe_slot_out offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_moe_sh_out   offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_moe_sh_w     offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_hc_inj_part  offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_hc_state     offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(10, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }) * 48.0;
        uint32_t num_tiles = ((const uint32_t*)impl_->buf_moe_ind_gu.contents)[1];
        double p_sum = p_hc + p_dn_proj + p_dn_rec + p_fa_proj + p_moe_sh + p_moe_grp_gu + p_moe_grp_dn;
        fprintf(stderr, "\n=== PREFILL M=%u PROFILE (num_tiles=%u vs %u ungrouped, x48) ===\n", P, num_tiles, P * 10u);
        fprintf(stderr, "  HC Pre-Mix M=%u (x97):     %6.2f ms\n", P, p_hc);
        fprintf(stderr, "  DeltaNet Projs M=%u (x36): %6.2f ms\n", P, p_dn_proj);
        fprintf(stderr, "  DeltaNet Rec M=%u (x36):   %6.2f ms\n", P, p_dn_rec);
        fprintf(stderr, "  FullAttn Projs M=%u (x12): %6.2f ms\n", P, p_fa_proj);
        fprintf(stderr, "  MoE Shared AMX M=%u (x48): %6.2f ms\n", P, p_moe_sh);
        fprintf(stderr, "  MoE Grouped GU M=%u (x48): %6.2f ms\n", P, p_moe_grp_gu);
        fprintf(stderr, "  MoE Grouped DN M=%u (x48): %6.2f ms\n", P, p_moe_grp_dn);
        fprintf(stderr, "  Sum of GPU kernels (M=%u): %6.2f ms (%.1f tok/s)\n", P, p_sum, (double)P * 1000.0 / p_sum);
        reset_state();
        (void)token_id;
    }
}

const ModelConfig& QFlashEngine::config() const { return impl_->weights.cfg; }
uint64_t QFlashEngine::mapped_weight_bytes() const { return impl_->weights.total_mapped_bytes; }
uint64_t QFlashEngine::residency_bytes() const { return impl_->residency.resident_bytes(); }
bool QFlashEngine::residency_active() const { return impl_->residency.active(); }
int QFlashEngine::current_pos() const { return impl_->pos; }
uint64_t QFlashEngine::engram_hits() const { return impl_->engram.hits(); }
uint64_t QFlashEngine::engram_misses() const { return impl_->engram.misses(); }

class FlashNextBackend final : public baremetal::ModelEngine {
    QFlashEngine eng_;
    baremetal::QwenTokenizer tok_;
    int max_ctx_ = 16384;
    int default_mtp_k_ = 3;

public:
    bool load(const baremetal::LoadOptions& opts) override {
        if (!tok_.load(opts.model_dir)) {
            fprintf(stderr, "[baremetal/flash_next] Failed to load tokenizer from %s\n", opts.model_dir.c_str());
            return false;
        }
        std::string kdir = opts.kernel_dir;
        if (kdir.empty()) {
            std::string exe_d = baremetal::executable_dir();
            std::ifstream probe(exe_d + "/src/models/flash_next/kernels.metal");
            kdir = probe.good() ? (exe_d + "/src/models/flash_next") : "src/models/flash_next";
        }
        max_ctx_ = opts.max_ctx;
        default_mtp_k_ = opts.mtp_k;
        return eng_.init(opts.model_dir, kdir, opts.max_ctx, opts.warm_pages,
                         opts.disable_engram, opts.prefill_bound_ms, opts.keep_alive_sec);
    }

    void reset() override { eng_.reset_state(); }
    void clear_prefix_cache() override { eng_.reset_state(); }

    baremetal::EngineInfo info() const override {
        const auto& c = eng_.config();
        baremetal::EngineInfo out;
        out.arch = baremetal::ModelArch::Qwen38FlashNext;
        out.spec_mode = (default_mtp_k_ > 0) ? ("mtp-" + std::to_string(default_mtp_k_)) : "none";
        out.num_layers = c.num_layers;
        out.hidden_size = c.hidden_size;
        out.num_experts = c.num_experts;
        out.top_k = c.top_k;
        out.max_ctx = max_ctx_;
        out.eos_token_id = tok_.eos_id;
        out.im_end_token_id = tok_.im_end_id;
        out.core_weight_bytes = eng_.mapped_weight_bytes();
        out.residency_bytes = eng_.residency_bytes();
        out.residency_active = eng_.residency_active();
        return out;
    }

    const baremetal::QwenTokenizer& tokenizer() const override { return tok_; }
    int current_pos() const override { return eng_.current_pos(); }
    uint64_t aux_hits() const override { return eng_.engram_hits(); }
    uint64_t aux_misses() const override { return eng_.engram_misses(); }

    baremetal::PrefillResult prefill(const std::vector<int32_t>& tokens,
                                     const baremetal::SamplingParams& /*sampling*/) override {
        baremetal::PrefillResult res{};
        auto t0 = std::chrono::steady_clock::now();
        res.first_token = eng_.prefill(tokens);
        res.computed_tokens = (int)tokens.size();
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    baremetal::PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                            const std::vector<int>& checkpoint_hints,
                                            const baremetal::SamplingParams& sampling) override {
        auto t0 = std::chrono::steady_clock::now();
        auto res = eng_.prefill_cached(tokens, checkpoint_hints, sampling);
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    baremetal::StreamStats generate_stream(int32_t first_token,
                                           int max_new_tokens,
                                           int32_t eos_id,
                                           int32_t im_end_id,
                                           const baremetal::SamplingParams& sampling,
                                           const std::function<bool(int32_t)>& on_token,
                                           int mtp_k_override) override {
        int k = (mtp_k_override >= 0) ? mtp_k_override : default_mtp_k_;
        auto ms = eng_.generate_mtp(first_token, max_new_tokens, k, eos_id, im_end_id, on_token, sampling);
        baremetal::StreamStats st;
        st.generated_tokens = ms.total_generated;
        st.spec_rounds = ms.rounds;
        st.spec_drafted = ms.total_drafted;
        st.spec_accepted = ms.total_accepted;
        st.hit_eos = ms.hit_eos;
        st.draft_ms = ms.draft_ms;
        st.verify_ms = ms.verify_ms;
        st.rollback_ms = ms.rollback_ms;
        return st;
    }

    void warm_pipelines() override {
        auto warm_ids = tok_.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        int32_t ft = eng_.prefill(warm_ids);
        eng_.generate_mtp(ft, 4, default_mtp_k_, tok_.eos_id, tok_.im_end_id, [](int32_t) { return true; });
        eng_.reset_state();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        if (!prompt_ids.empty()) eng_.profile_step(prompt_ids.back());
    }
};

} // namespace baremetal::flash_next

namespace baremetal {
std::unique_ptr<ModelEngine> create_flash_next_engine() {
    return std::make_unique<flash_next::FlashNextBackend>();
}
} // namespace baremetal
