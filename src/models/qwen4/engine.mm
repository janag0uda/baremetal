#import "engine.hpp"
#import "dflash2.hpp"
#import "vision.hpp"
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

namespace baremetal::qwen4 {
using baremetal::JsonValue;
using baremetal::JsonParser;
using baremetal::QwenTokenizer;
using baremetal::SamplingParams;
using baremetal::PrefillResult;

namespace {

static constexpr uint32_t MAX_BATCH = 1536;

struct Multi4Params {
    uint32_t n0, n1, n2, n3;
    uint32_t tg1, tg2, tg3;
};

struct ExpertTile32 {
    uint32_t eid;
    uint32_t cnt;
    uint32_t tok[32];
    uint32_t slot[32];
};

struct IndirectArgs {
    uint32_t x, y, z;
};

struct UniqueExp8Host {
    uint32_t eid;
    uint32_t cnt;
    uint32_t tok[8];
    uint32_t slot[8];
};

static inline int dflash_tap_slot(int layer_idx) {
    switch (layer_idx) {
        case 20: return 0;
        case 24: return 1;
        case 28: return 2;
        case 32: return 3;
        case 36: return 4;
        default: return -1;
    }
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string load_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

struct Qwen4Engine::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    ModelWeights weights;
    QwenTokenizer tokenizer;
    PLENgramStreamer ple;
    DFlash2Drafter dflash;

    int max_ctx = 8192;
    uint32_t seq_pos = 0;
    bool kv_int8 = false;
    bool ple_ram = false;
    int prefill_bound_ms = 2000;
    uint32_t adaptive_batch = MAX_BATCH;
    baremetal::MetalResidency residency;
    dispatch_queue_t ple_q = nil;

    // M=1 Decode PSOs
    id<MTLComputePipelineState> pso_embed_q8 = nil;
    id<MTLComputePipelineState> pso_hc_norm = nil;
    id<MTLComputePipelineState> pso_hc_down_inj = nil;
    id<MTLComputePipelineState> pso_hc_up_red = nil;
    id<MTLComputePipelineState> pso_qgemv_q8 = nil;
    id<MTLComputePipelineState> pso_multi4_q8 = nil;
    id<MTLComputePipelineState> pso_multi4_lin_q8 = nil;
    id<MTLComputePipelineState> pso_ple_gc = nil;
    id<MTLComputePipelineState> pso_dn_conv = nil;
    id<MTLComputePipelineState> pso_dn_rec_st = nil;
    id<MTLComputePipelineState> pso_dn_rec_nm = nil;
    id<MTLComputePipelineState> pso_attn_prep_all = nil;
    id<MTLComputePipelineState> pso_attn_prep_all_i8 = nil;
    id<MTLComputePipelineState> pso_qsa_score = nil;
    id<MTLComputePipelineState> pso_qsa_sel = nil;
    id<MTLComputePipelineState> pso_attn_sdpa = nil;
    id<MTLComputePipelineState> pso_attn_sdpa_i8 = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_moe_topk8 = nil;
    id<MTLComputePipelineState> pso_moe_sh_gu = nil;
    id<MTLComputePipelineState> pso_moe_gu9 = nil;
    id<MTLComputePipelineState> pso_moe_r8_gu_q4 = nil;
    id<MTLComputePipelineState> pso_moe_r8_gu_q6 = nil;
    id<MTLComputePipelineState> pso_moe_dn9 = nil;
    id<MTLComputePipelineState> pso_moe_dn9_q4 = nil;
    id<MTLComputePipelineState> pso_moe_dn9_q6 = nil;
    id<MTLComputePipelineState> pso_lm1_q8 = nil;
    id<MTLComputePipelineState> pso_lm1_q6 = nil;
    id<MTLComputePipelineState> pso_lm2 = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;

    // M>1 Prefill PSOs
    id<MTLComputePipelineState> pso_b_embed_q8 = nil;
    id<MTLComputePipelineState> pso_b_embed_mm_q8 = nil;
    id<MTLComputePipelineState> pso_b_hc_norm = nil;
    id<MTLComputePipelineState> pso_b_sgmm64_q8 = nil;
    id<MTLComputePipelineState> pso_b_hc_up_epi = nil;
    id<MTLComputePipelineState> pso_b_ple_gc = nil;
    id<MTLComputePipelineState> pso_b_dn_conv = nil;
    id<MTLComputePipelineState> pso_b_dn_prep = nil;
    id<MTLComputePipelineState> pso_b_dn_scan = nil;
    id<MTLComputePipelineState> pso_b_dn_ng = nil;
    id<MTLComputePipelineState> pso_b_attn_q = nil;
    id<MTLComputePipelineState> pso_b_attn_kv = nil;
    id<MTLComputePipelineState> pso_b_attn_kv_i8 = nil;
    id<MTLComputePipelineState> pso_b_qsa_idx = nil;
    id<MTLComputePipelineState> pso_b_qsa_cmp = nil;
    id<MTLComputePipelineState> pso_b_qsa_score = nil;
    id<MTLComputePipelineState> pso_b_qsa_sel = nil;
    id<MTLComputePipelineState> pso_b_attn_sdpa = nil;
    id<MTLComputePipelineState> pso_b_attn_sdpa_i8 = nil;
    id<MTLComputePipelineState> pso_b_moe_router = nil;
    id<MTLComputePipelineState> pso_b_moe_topk8 = nil;
    id<MTLComputePipelineState> pso_b_moe_grp16 = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_gu = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_gu_q4 = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_gu_q6 = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_dn = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_dn_q4 = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_dn_q6 = nil;
    id<MTLComputePipelineState> pso_b_swiglu = nil;
    id<MTLComputePipelineState> pso_b_moe_red = nil;

    // Small-M (M=1..8) Speculative Verify & Zero-Copy Commit PSOs
    id<MTLComputePipelineState> pso_v_hc_norm = nil;
    id<MTLComputePipelineState> pso_v_qgemm = nil;
    id<MTLComputePipelineState> pso_v_qgemm_unroll = nil;
    id<MTLComputePipelineState> pso_v_multi4 = nil;
    id<MTLComputePipelineState> pso_v_hc_up = nil;
    id<MTLComputePipelineState> pso_v_tap_batch = nil;
    id<MTLComputePipelineState> pso_v_tap_m1 = nil;
    id<MTLComputePipelineState> pso_v_ple_gc = nil;
    id<MTLComputePipelineState> pso_v_ple_commit = nil;
    id<MTLComputePipelineState> pso_v_dn_fused = nil;
    id<MTLComputePipelineState> pso_v_dn_conv = nil;
    id<MTLComputePipelineState> pso_v_dn_ab = nil;
    id<MTLComputePipelineState> pso_v_dn_scan = nil;
    id<MTLComputePipelineState> pso_v_dn_norm = nil;
    id<MTLComputePipelineState> pso_v_dn_commit_conv = nil;
    id<MTLComputePipelineState> pso_v_dn_commit_rec = nil;
    id<MTLComputePipelineState> pso_v_moe_router = nil;
    id<MTLComputePipelineState> pso_v_moe_grp = nil;
    id<MTLComputePipelineState> pso_v_moe_sh_gu = nil;
    id<MTLComputePipelineState> pso_v_moe_gu_c1 = nil;
    id<MTLComputePipelineState> pso_v_moe_gu_c1_q4 = nil;
    id<MTLComputePipelineState> pso_v_moe_gu_c1_q6 = nil;
    id<MTLComputePipelineState> pso_v_moe_gu = nil;
    id<MTLComputePipelineState> pso_v_moe_gu_q4 = nil;
    id<MTLComputePipelineState> pso_v_moe_gu_q6 = nil;
    id<MTLComputePipelineState> pso_v_moe_dn = nil;
    id<MTLComputePipelineState> pso_v_moe_dn_q4 = nil;
    id<MTLComputePipelineState> pso_v_moe_dn_q6 = nil;
    id<MTLComputePipelineState> pso_v_moe_sh_dn_red = nil;
    id<MTLComputePipelineState> pso_v_lm1 = nil;
    id<MTLComputePipelineState> pso_v_lm1_q6 = nil;
    id<MTLComputePipelineState> pso_v_lm2 = nil;

    // Persistent states (1 per layer where applicable)
    std::vector<id<MTLBuffer>> dn_conv_state; // 30 linear layers: [3, 8192] FP32
    std::vector<id<MTLBuffer>> dn_rec_state;  // 30 linear layers: [32, 128, 128] FP32
    std::vector<id<MTLBuffer>> k_cache;       // 10 full layers: [2, max_ctx, 256] FP16 or INT8
    std::vector<id<MTLBuffer>> v_cache;       // 10 full layers: [2, max_ctx, 256] FP16 or INT8
    std::vector<id<MTLBuffer>> k_scale;       // 10 full layers (if kv_int8): [2, max_ctx] FP16
    std::vector<id<MTLBuffer>> v_scale;       // 10 full layers (if kv_int8): [2, max_ctx] FP16
    std::vector<id<MTLBuffer>> qsa_raw_k;     // 10 full layers: [max_ctx, 128] FP16
    std::vector<id<MTLBuffer>> qsa_blk_k;     // 10 full layers: [max_ctx/4, 128] FP16
    id<MTLBuffer> ple_conv_state = nil;       // [9, 8192] FP32

    // Scratch buffers (sized for MAX_BATCH=512 so M=1 and M>1 share seamlessly!)
    id<MTLBuffer> buf_tok_ids = nil;    // [MAX_BATCH] uint32
    id<MTLBuffer> buf_hc = nil;         // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_hc_norm = nil;    // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_hc_norm_h = nil;  // [8192] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_hc_down = nil;    // [MAX_BATCH, 256] FP32
    id<MTLBuffer> buf_hc_down_h = nil;  // [256] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_hc_up = nil;      // [MAX_BATCH, 8192] FP32 (prefill only)
    id<MTLBuffer> buf_hc_inj = nil;     // [MAX_BATCH, 4] FP32
    id<MTLBuffer> buf_x = nil;          // [MAX_BATCH, 2048] FP32
    id<MTLBuffer> buf_x_h = nil;        // [2048] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_out_h = nil;      // [4096] FP16 (M=1 attn/gdn -> out_proj!)

    // PLE scratch
    id<MTLBuffer> buf_ple_emb = nil;    // [MAX_BATCH, 2048] FP32
    id<MTLBuffer> buf_ple_emb_h = nil;  // [2048] FP16
    id<MTLBuffer> buf_ple_k = nil;      // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_ple_v = nil;      // [MAX_BATCH, 2048] FP32

    // Attention / DeltaNet scratch
    id<MTLBuffer> buf_qkv = nil;        // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_conv_out = nil;   // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_z = nil;          // [MAX_BATCH, 4096] FP32 (also Q_out/attn_out)
    id<MTLBuffer> buf_gate = nil;       // [MAX_BATCH, 4096] FP32 (also dn y_out)
    id<MTLBuffer> buf_a = nil;          // [MAX_BATCH, 512] FP32 (also k_raw / iq_out)
    id<MTLBuffer> buf_b = nil;          // [MAX_BATCH, 512] FP32 (also v_raw)
    id<MTLBuffer> buf_idx_qk = nil;     // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_idx_iq = nil;     // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_qsa_scores = nil; // [MAX_BATCH, max_ctx/4] FP32
    id<MTLBuffer> buf_qsa_sel = nil;    // [MAX_BATCH, 512] uint32

    // MoE scratch
    id<MTLBuffer> buf_router_logits = nil; // [MAX_BATCH, 256] FP32
    id<MTLBuffer> buf_top_idx = nil;       // [MAX_BATCH, 8] uint32
    id<MTLBuffer> buf_top_w = nil;         // [MAX_BATCH, 8] FP32
    id<MTLBuffer> buf_shared_w = nil;      // [MAX_BATCH] FP32
    id<MTLBuffer> buf_moe_act = nil;       // [MAX_BATCH, 9, 512] FP16
    id<MTLBuffer> buf_moe_tiles = nil;     // [MAX_BATCH * 8 + 256] ExpertTile16
    id<MTLBuffer> buf_ind_gu = nil;        // IndirectArgs
    id<MTLBuffer> buf_ind_gu_c1 = nil;     // IndirectArgs (cnt==1 verify fast path)
    id<MTLBuffer> buf_ind_dn = nil;        // IndirectArgs
    id<MTLBuffer> buf_slot_out = nil;      // [MAX_BATCH, 8, 2048] FP32
    id<MTLBuffer> buf_sh_gate = nil;       // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_sh_up = nil;         // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_sh_out = nil;        // [MAX_BATCH, 2048] FP32

    // LM Head scratch
    id<MTLBuffer> buf_lm_val = nil;        // [32768] FP32
    id<MTLBuffer> buf_lm_idx = nil;        // [32768] uint32
    id<MTLBuffer> buf_logits = nil;        // [vocab_size] FP32 (shared, only written when temperature > 0)
    id<MTLBuffer> buf_out_tok = nil;       // [8] uint32
    id<MTLBuffer> buf_out_val = nil;       // [8] FP32
    id<MTLBuffer> buf_dummy = nil;         // [64] FP32
    id<MTLBuffer> buf_vis_idx = nil;       // [MAX_BATCH] int32
    id<MTLBuffer> buf_pos3d = nil;         // [MAX_BATCH] int4 (t, h, w, 0)
    Qwen4VisionEncoder vision;
    int32_t rope_delta = 0;

    // Small-M Verify & DFlash 2 Scratch Buffers
    id<MTLBuffer> buf_df_taps = nil;       // [MAX_BATCH, 5*2048] FP32 (captured taps for DFlash 2)
    id<MTLBuffer> buf_ple_conv_work = nil; // [9, 8192] FP32
    id<MTLBuffer> buf_ple_ver_nv = nil;    // [8, 8192] FP32
    std::vector<id<MTLBuffer>> buf_dn_ver_qkv;  // 30x [8, 8192] FP32
    std::vector<id<MTLBuffer>> buf_dn_ver_conv; // 30x [8, 8192] FP32
    std::vector<id<MTLBuffer>> buf_dn_ver_ab;   // 30x [8, 64] FP32
    id<MTLBuffer> buf_ver_tiles = nil;     // [64] UniqueExp8
    id<MTLBuffer> buf_v_hc_norm_h = nil;   // [8, 8192] FP16
    id<MTLBuffer> buf_v_hc_down_h = nil;   // [8, 256] FP16
    id<MTLBuffer> buf_v_x_h = nil;         // [8, 2048] FP16
    id<MTLBuffer> buf_v_out_h = nil;       // [8, 4096] FP16
    id<MTLBuffer> buf_v_ple_emb_h = nil;   // [8, 2048] FP16
    bool draft_ready = false;
    int32_t draft_ready_anchor = -1;
    uint32_t draft_ready_pos = 0;

    // Exact prefix-state checkpoints (~63 MB each: 30x DeltaNet conv+rec + PLE conv+hist + optional 10.8 MB DFlash2 rings)
    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        int32_t rope_delta = 0;
        int64_t ple_hist[2] = {0, 0};
        std::vector<uint8_t> ple_conv;
        std::vector<std::vector<uint8_t>> dn_conv;
        std::vector<std::vector<uint8_t>> dn_rec;
        std::vector<uint8_t> dflash_rings;
        uint32_t dflash_min_pos = 0;
    };
    static constexpr size_t MAX_CHECKPOINTS = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<std::pair<float, int32_t>> samp_buf;

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            fprintf(stderr, "Missing Metal kernel: %s\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "Failed PSO %s: %s\n", name, [[err localizedDescription] UTF8String]);
            return nil;
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) std::memset([b contents], 0, sz);
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        return [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    }

    bool compile_kernels(const std::string& base_dir) {
        std::vector<std::string> search_paths;
        if (!base_dir.empty()) {
            search_paths.push_back(base_dir);
            search_paths.push_back(base_dir + "/src/models/qwen4");
            search_paths.push_back(base_dir + "/src");
        }
        std::string exe_d = baremetal::executable_dir();
        search_paths.push_back(exe_d + "/src/models/qwen4");
        search_paths.push_back("src/models/qwen4");
        search_paths.push_back("src");
        search_paths.push_back(".");
        std::string k1, k2, k3, k4;
        for (const auto& d : search_paths) {
            k1 = load_text_file(d + "/kernels.metal");
            k2 = load_text_file(d + "/kernels_batch.metal");
            k3 = load_text_file(d + "/kernels_verify.metal");
            k4 = load_text_file(d + "/dflash2.metal");
            if (!k1.empty() && !k2.empty() && !k3.empty() && !k4.empty()) break;
        }
        if (k1.empty() || k2.empty() || k3.empty() || k4.empty()) {
            fprintf(stderr, "Failed to locate Metal kernel sources (kernels*.metal / dflash2.metal)\n");
            return false;
        }
        std::string combined = k1 + "\n" + k2 + "\n" + k3 + "\n" + k4;
        NSString* src = [NSString stringWithUTF8String:combined.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
            #pragma clang diagnostic pop
        }
        NSError* err = nil;
        library = [device newLibraryWithSource:src options:opts error:&err];
        if (!library) {
            fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return false;
        }

        // M=1 PSOs
        pso_embed_q8    = make_pso("embed_tile_hc_q8");
        pso_hc_norm     = make_pso("hc_norm_only");
        pso_hc_down_inj = make_pso("hc_mix_down_and_inj_q8");
        pso_hc_up_red   = make_pso("hc_mix_up_reduce_q8");
        pso_qgemv_q8    = make_pso("qgemv_q8_g64");
        pso_multi4_q8   = make_pso("qgemv_multi4_2048_q8");
        pso_multi4_lin_q8 = make_pso("qgemv_multi4_lin_2048_q8");
        pso_ple_gc      = make_pso("ple_gate_conv_add");
        pso_dn_conv     = make_pso("deltanet_conv1d_silu");
        pso_dn_rec_st   = make_pso("deltanet_rec_state_128tg");
        pso_dn_rec_nm   = make_pso("deltanet_rec_norm_32tg");
        pso_attn_prep_all    = make_pso("attn_prep_all_m1");
        pso_attn_prep_all_i8 = make_pso("attn_prep_all_m1_i8");
        pso_qsa_score   = make_pso("qsa_score_blocks");
        pso_qsa_sel     = make_pso("qsa_select_top512");
        pso_attn_sdpa   = make_pso("attn_gqa_sdpa_gated");
        pso_attn_sdpa_i8 = make_pso("attn_gqa_sdpa_gated_i8");
        pso_moe_router  = make_pso("moe_router_bf16_and_shared_gate");
        pso_moe_topk8   = make_pso("moe_topk8_fast");
        pso_moe_sh_gu   = make_pso("moe_shared_gate_up_swiglu_q8");
        pso_moe_gu9     = make_pso("moe_all9_gate_up_swiglu_q8");
        pso_moe_r8_gu_q4 = make_pso("moe_routed8_gate_up_swiglu_q4");
        pso_moe_r8_gu_q6 = make_pso("moe_routed8_gate_up_swiglu_q6");
        pso_moe_dn9     = make_pso("moe_down9_reduce_hc_inject_q8");
        pso_moe_dn9_q4  = make_pso("moe_down9_reduce_hc_inject_q4");
        pso_moe_dn9_q6  = make_pso("moe_down9_reduce_hc_inject_q6");
        pso_lm1_q8      = make_pso("lm_head_argmax_stage1_q8");
        pso_lm1_q6      = make_pso("lm_head_argmax_stage1_q6");
        pso_lm2         = make_pso("lm_head_argmax_stage2");
        pso_cast_f16    = make_pso("cast_f32_to_f16");

        // M>1 Prefill PSOs
        pso_b_embed_q8    = make_pso("embed_tile_hc_batch_q8");
        pso_b_embed_mm_q8 = make_pso("embed_tile_hc_batch_mm_q8");
        pso_b_hc_norm    = make_pso("hc_norm_batch");
        pso_b_sgmm64_q8  = make_pso("qgemm_prefill_sgmm64_q8");
        pso_b_hc_up_epi  = make_pso("hc_up_reduce_epilogue");
        pso_b_ple_gc     = make_pso("ple_gate_conv_add_batch");
        pso_b_dn_conv    = make_pso("deltanet_conv1d_batch");
        pso_b_dn_prep    = make_pso("deltanet_prefill_prep");
        pso_b_dn_scan    = make_pso("deltanet_prefill_scan");
        pso_b_dn_ng      = make_pso("deltanet_prefill_norm_gate");
        pso_b_attn_q     = make_pso("attn_prep_q_batch");
        pso_b_attn_kv    = make_pso("attn_prep_kv_batch");
        pso_b_attn_kv_i8 = make_pso("attn_prep_kv_batch_i8");
        pso_b_qsa_idx    = make_pso("qsa_indexer_batch");
        pso_b_qsa_cmp    = make_pso("qsa_compress_blocks_batch");
        pso_b_qsa_score  = make_pso("qsa_score_blocks_batch");
        pso_b_qsa_sel    = make_pso("qsa_select_top512_batch");
        pso_b_attn_sdpa  = make_pso("attn_gqa_sdpa_batch");
        pso_b_attn_sdpa_i8 = make_pso("attn_gqa_sdpa_batch_i8");
        pso_b_moe_router = make_pso("moe_router_bf16_batch");
        pso_b_moe_topk8  = make_pso("moe_topk8_batch");
        pso_b_moe_grp16  = make_pso("moe_group_experts32");
        pso_b_moe_amx_gu = make_pso("moe_routed_amx32_gu_q8");
        pso_b_moe_amx_gu_q4 = make_pso("moe_routed_amx32_gu_q4");
        pso_b_moe_amx_gu_q6 = make_pso("moe_routed_amx32_gu_q6");
        pso_b_moe_amx_dn = make_pso("moe_routed_amx32_down_q8");
        pso_b_moe_amx_dn_q4 = make_pso("moe_routed_amx32_down_q4");
        pso_b_moe_amx_dn_q6 = make_pso("moe_routed_amx32_down_q6");
        pso_b_swiglu     = make_pso("swiglu_batch");
        pso_b_moe_red    = make_pso("moe_reduce_hc_batch");

        // Small-M Verify & Commit PSOs
        pso_v_hc_norm        = make_pso("hc_norm_smallm");
        pso_v_qgemm          = make_pso("qgemm_smallm_q8");
        pso_v_qgemm_unroll   = make_pso("qgemm_smallm_unroll_q8");
        pso_v_multi4         = make_pso("qgemm_multi4_amx8_q8");
        pso_v_hc_up          = make_pso("hc_up_reduce_smallm_q8");
        pso_v_tap_batch      = make_pso("tap_copy_batch");
        pso_v_tap_m1         = make_pso("tap_copy_m1_h");
        pso_v_ple_gc         = make_pso("ple_gate_conv_add_verify");
        pso_v_ple_commit     = make_pso("ple_commit_conv_state");
        pso_v_dn_fused       = make_pso("deltanet_verify_fused");
        pso_v_dn_conv        = make_pso("deltanet_conv1d_verify");
        pso_v_dn_ab          = make_pso("deltanet_prep_ab_verify");
        pso_v_dn_scan        = make_pso("deltanet_verify_scan");
        pso_v_dn_norm        = make_pso("deltanet_rec_norm_smallm");
        pso_v_dn_commit_conv = make_pso("deltanet_commit_conv");
        pso_v_dn_commit_rec  = make_pso("deltanet_commit_rec");
        pso_v_moe_router     = make_pso("moe_router_smallm");
        pso_v_moe_grp        = make_pso("moe_group_unique_smallm");
        pso_v_moe_sh_gu      = make_pso("moe_shared_smallm_gu_q8");
        pso_v_moe_gu_c1      = make_pso("moe_verify_gu_c1_q8");
        pso_v_moe_gu_c1_q4   = make_pso("moe_verify_gu_c1_q4");
        pso_v_moe_gu_c1_q6   = make_pso("moe_verify_gu_c1_q6");
        pso_v_moe_gu         = make_pso("moe_verify_gu_q8");
        pso_v_moe_gu_q4      = make_pso("moe_verify_gu_q4");
        pso_v_moe_gu_q6      = make_pso("moe_verify_gu_q6");
        pso_v_moe_dn         = make_pso("moe_verify_dn_q8");
        pso_v_moe_dn_q4      = make_pso("moe_verify_dn_q4");
        pso_v_moe_dn_q6      = make_pso("moe_verify_dn_q6");
        pso_v_moe_sh_dn_red  = make_pso("moe_shared_smallm_dn_reduce_hc_q8");
        pso_v_lm1            = make_pso("lm_head_smallm_stage1_q8");
        pso_v_lm1_q6         = make_pso("lm_head_smallm_stage1_q6");
        pso_v_lm2            = make_pso("lm_head_smallm_stage2");

        return pso_embed_q8 && pso_hc_norm && pso_hc_down_inj && pso_hc_up_red &&
               pso_qgemv_q8 && pso_multi4_q8 && pso_multi4_lin_q8 && pso_ple_gc && pso_dn_conv && pso_dn_rec_st && pso_dn_rec_nm &&
               pso_attn_prep_all && pso_attn_prep_all_i8 && pso_qsa_score && pso_qsa_sel &&
               pso_attn_sdpa && pso_attn_sdpa_i8 && pso_moe_router && pso_moe_topk8 && pso_moe_sh_gu &&
               pso_moe_gu9 && pso_moe_r8_gu_q4 && pso_moe_r8_gu_q6 && pso_moe_dn9 && pso_moe_dn9_q4 && pso_moe_dn9_q6 &&
               pso_lm1_q8 && pso_lm1_q6 && pso_lm2 && pso_cast_f16 && pso_b_embed_q8 && pso_b_embed_mm_q8 && pso_b_hc_norm && pso_b_sgmm64_q8 &&
               pso_b_hc_up_epi && pso_b_ple_gc && pso_b_dn_conv && pso_b_dn_prep && pso_b_dn_scan &&
               pso_b_dn_ng && pso_b_attn_q && pso_b_attn_kv && pso_b_attn_kv_i8 && pso_b_qsa_idx && pso_b_qsa_cmp &&
               pso_b_qsa_score && pso_b_qsa_sel && pso_b_attn_sdpa && pso_b_attn_sdpa_i8 && pso_b_moe_router &&
               pso_b_moe_topk8 && pso_b_moe_grp16 && pso_b_moe_amx_gu && pso_b_moe_amx_gu_q4 && pso_b_moe_amx_gu_q6 && pso_b_moe_amx_dn && pso_b_moe_amx_dn_q4 && pso_b_moe_amx_dn_q6 &&
               pso_b_swiglu && pso_b_moe_red &&
               pso_v_hc_norm && pso_v_qgemm && pso_v_qgemm_unroll && pso_v_multi4 && pso_v_hc_up && pso_v_tap_batch && pso_v_tap_m1 &&
               pso_v_ple_gc && pso_v_ple_commit && pso_v_dn_conv && pso_v_dn_ab && pso_v_dn_scan &&
               pso_v_dn_norm && pso_v_dn_commit_conv && pso_v_dn_commit_rec && pso_v_moe_router &&
               pso_v_moe_grp && pso_v_moe_sh_gu && pso_v_moe_gu_c1 && pso_v_moe_gu_c1_q4 && pso_v_moe_gu_c1_q6 && pso_v_moe_gu && pso_v_moe_gu_q4 && pso_v_moe_gu_q6 &&
               pso_v_moe_dn && pso_v_moe_dn_q4 && pso_v_moe_dn_q6 && pso_v_moe_sh_dn_red &&
               pso_v_lm1 && pso_v_lm1_q6 && pso_v_lm2;
    }

    void alloc_states() {
        const auto& c = weights.cfg;
        dn_conv_state.resize(c.num_layers, nil);
        dn_rec_state.resize(c.num_layers, nil);
        k_cache.resize(c.num_layers, nil);
        v_cache.resize(c.num_layers, nil);
        k_scale.resize(c.num_layers, nil);
        v_scale.resize(c.num_layers, nil);
        qsa_raw_k.resize(c.num_layers, nil);
        qsa_blk_k.resize(c.num_layers, nil);

        for (int i = 0; i < c.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                dn_conv_state[i] = alloc_shared(3ULL * 8192 * sizeof(float));
                dn_rec_state[i]  = alloc_shared(32ULL * 128 * 128 * sizeof(float));
            } else {
                size_t elem_sz = kv_int8 ? sizeof(int8_t) : sizeof(uint16_t);
                k_cache[i]   = alloc_shared(2ULL * max_ctx * 256 * elem_sz);
                v_cache[i]   = alloc_shared(2ULL * max_ctx * 256 * elem_sz);
                if (kv_int8) {
                    k_scale[i] = alloc_shared(2ULL * max_ctx * sizeof(uint16_t));
                    v_scale[i] = alloc_shared(2ULL * max_ctx * sizeof(uint16_t));
                }
                qsa_raw_k[i] = alloc_shared((uint64_t)max_ctx * 128 * sizeof(uint16_t));
                qsa_blk_k[i] = alloc_shared((uint64_t)(max_ctx / 4 + 4) * 128 * sizeof(uint16_t));
            }
        }
        ple_conv_state = alloc_shared(9ULL * 8192 * sizeof(float));

        buf_tok_ids    = alloc_shared(MAX_BATCH * sizeof(uint32_t));
        buf_hc         = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_norm    = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_norm_h  = alloc_private(8192 * sizeof(uint16_t));
        buf_hc_down    = alloc_private((size_t)MAX_BATCH * 256 * sizeof(float));
        buf_hc_down_h  = alloc_private(256 * sizeof(uint16_t));
        buf_hc_up      = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_inj     = alloc_private((size_t)MAX_BATCH * 4 * sizeof(float));
        buf_x          = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));
        buf_x_h        = alloc_private(2048 * sizeof(uint16_t));
        buf_out_h      = alloc_private(4096 * sizeof(uint16_t));

        buf_ple_emb    = alloc_shared((size_t)MAX_BATCH * 2048 * sizeof(float));
        buf_ple_emb_h  = alloc_private(2048 * sizeof(uint16_t));
        buf_ple_k      = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_ple_v      = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));

        buf_qkv        = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_conv_out   = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_z          = alloc_private((size_t)MAX_BATCH * 4096 * sizeof(float));
        buf_gate       = alloc_private((size_t)MAX_BATCH * 4096 * sizeof(float));
        buf_a          = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_b          = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_idx_qk     = alloc_private((size_t)MAX_BATCH * 640 * sizeof(float));
        buf_idx_iq     = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_qsa_scores = alloc_private((size_t)MAX_BATCH * (max_ctx / 4 + 4) * sizeof(float));
        buf_qsa_sel    = alloc_private((size_t)MAX_BATCH * 512 * sizeof(uint32_t));

        buf_router_logits = alloc_private((size_t)MAX_BATCH * 256 * sizeof(float));
        buf_top_idx    = alloc_private((size_t)MAX_BATCH * 8 * sizeof(uint32_t));
        buf_top_w      = alloc_private((size_t)MAX_BATCH * 8 * sizeof(float));
        buf_shared_w   = alloc_private((size_t)MAX_BATCH * sizeof(float));
        buf_moe_act    = alloc_private((size_t)MAX_BATCH * 9 * 512 * sizeof(uint16_t));
        buf_moe_tiles  = alloc_private((size_t)((MAX_BATCH * 8) / 32 + 256 + 16) * sizeof(ExpertTile32));
        buf_ind_gu     = alloc_private(sizeof(IndirectArgs));
        buf_ind_gu_c1  = alloc_private(sizeof(IndirectArgs));
        buf_ind_dn     = alloc_private(sizeof(IndirectArgs));
        buf_slot_out   = alloc_private((size_t)MAX_BATCH * 8 * 2048 * sizeof(float));
        buf_sh_gate    = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_sh_up      = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_sh_out     = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));

        buf_lm_val     = alloc_private(8ULL * 65536 * sizeof(float));
        buf_lm_idx     = alloc_private(8ULL * 65536 * sizeof(uint32_t));
        buf_logits     = alloc_shared(8ULL * (size_t)c.vocab_size * sizeof(float));
        buf_out_tok    = alloc_shared(64);
        buf_out_val    = alloc_shared(64);
        buf_dummy      = alloc_shared(256);
        buf_vis_idx    = alloc_shared((size_t)MAX_BATCH * sizeof(int32_t));
        buf_pos3d      = alloc_shared((size_t)MAX_BATCH * 4 * sizeof(int32_t));

        // Verify + DFlash 2 scratch buffers
        buf_df_taps       = alloc_private((size_t)MAX_BATCH * 10240 * sizeof(float));
        buf_ple_conv_work = alloc_private(9ULL * 8192 * sizeof(float));
        buf_ple_ver_nv    = alloc_private(8ULL * 8192 * sizeof(float));
        buf_ver_tiles     = alloc_private(192ULL * sizeof(UniqueExp8Host));
        buf_v_hc_norm_h   = alloc_private(8ULL * 8192 * sizeof(uint16_t));
        buf_v_hc_down_h   = alloc_private(8ULL * 256 * sizeof(uint16_t));
        buf_v_x_h         = alloc_private(8ULL * 2048 * sizeof(uint16_t));
        buf_v_out_h       = alloc_private(8ULL * 4096 * sizeof(uint16_t));
        buf_v_ple_emb_h   = alloc_private(8ULL * 2048 * sizeof(uint16_t));
        buf_dn_ver_qkv.resize(c.num_layers, nil);
        buf_dn_ver_conv.resize(c.num_layers, nil);
        buf_dn_ver_ab.resize(c.num_layers, nil);
        for (int i = 0; i < c.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                buf_dn_ver_qkv[i]  = alloc_private(8ULL * 8192 * sizeof(float));
                buf_dn_ver_conv[i] = alloc_private(8ULL * 8192 * sizeof(float));
                buf_dn_ver_ab[i]   = alloc_private(8ULL * 64 * sizeof(float));
            }
        }
    }

    void reset_states() {
        seq_pos = 0;
        rope_delta = 0;
        draft_ready = false;
        ple.reset();
        dflash.reset();
        for (auto b : dn_conv_state) if (b) std::memset([b contents], 0, [b length]);
        for (auto b : dn_rec_state)  if (b) std::memset([b contents], 0, [b length]);
        if (ple_conv_state) std::memset([ple_conv_state contents], 0, [ple_conv_state length]);
    }

    void clear_checkpoints() {
        checkpoints.clear();
    }

    void prune_checkpoints_above(size_t pos) {
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(),
                           [pos](const PrefixCheckpoint& cp) { return cp.tokens.size() > pos; }),
            checkpoints.end());
    }

    void save_checkpoint(const int32_t* tok_data, size_t len) {
        if (len == 0 || len != seq_pos) return;
        for (const auto& cp : checkpoints) {
            if (cp.tokens.size() == len && std::memcmp(cp.tokens.data(), tok_data, len * sizeof(int32_t)) == 0) {
                return; // already saved
            }
        }
        PrefixCheckpoint cp;
        cp.tokens.assign(tok_data, tok_data + len);
        cp.rope_delta = rope_delta;
        ple.get_hist(cp.ple_hist);
        if (ple_conv_state) {
            size_t sz = [ple_conv_state length];
            cp.ple_conv.resize(sz);
            std::memcpy(cp.ple_conv.data(), [ple_conv_state contents], sz);
        }
        cp.dn_conv.resize(weights.cfg.num_layers);
        cp.dn_rec.resize(weights.cfg.num_layers);
        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                size_t cs = [dn_conv_state[i] length];
                cp.dn_conv[i].resize(cs);
                std::memcpy(cp.dn_conv[i].data(), [dn_conv_state[i] contents], cs);
                size_t rs = [dn_rec_state[i] length];
                cp.dn_rec[i].resize(rs);
                std::memcpy(cp.dn_rec[i].data(), [dn_rec_state[i] contents], rs);
            }
        }
        if (dflash.is_loaded()) {
            dflash.save_rings(cp.dflash_rings, cp.dflash_min_pos);
        }
        if (checkpoints.size() >= MAX_CHECKPOINTS) {
            // Keep index 0 (earliest system+tools checkpoint) and evict oldest mid checkpoint
            if (checkpoints.size() > 1) checkpoints.erase(checkpoints.begin() + 1);
            else checkpoints.erase(checkpoints.begin());
        }
        checkpoints.push_back(std::move(cp));
    }

    void restore_checkpoint(const PrefixCheckpoint& cp) {
        seq_pos = (uint32_t)cp.tokens.size();
        rope_delta = cp.rope_delta;
        draft_ready = false;
        ple.set_hist(cp.ple_hist);
        if (ple_conv_state && !cp.ple_conv.empty()) {
            std::memcpy([ple_conv_state contents], cp.ple_conv.data(), cp.ple_conv.size());
        }
        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                if (!cp.dn_conv[i].empty())
                    std::memcpy([dn_conv_state[i] contents], cp.dn_conv[i].data(), cp.dn_conv[i].size());
                if (!cp.dn_rec[i].empty())
                    std::memcpy([dn_rec_state[i] contents], cp.dn_rec[i].data(), cp.dn_rec[i].size());
            }
        }
        if (dflash.is_loaded()) {
            if (!cp.dflash_rings.empty()) dflash.restore_rings(cp.dflash_rings, cp.dflash_min_pos);
            else dflash.set_min_pos(seq_pos);
        }
    }

    int32_t sample_from_logits(const SamplingParams& s) {
        if (s.temperature <= 0.0f) return (int32_t)(*(uint32_t*)[buf_out_tok contents]);
        const int V = weights.cfg.vocab_size;
        const float* lg = (const float*)[buf_logits contents];
        const float inv_t = 1.0f / s.temperature;

        if (s.seed != 0) rng.seed(s.seed + seq_pos * 1315423911ULL);

        // Fast threshold prefilter: anything > 20 nats below max has exp(-20) < 2e-9 probability
        float max_l = *(const float*)[buf_out_val contents];
        float cutoff = max_l - 20.0f * s.temperature;
        samp_buf.clear();
        for (int i = 0; i < V; ++i) {
            if (lg[i] >= cutoff) samp_buf.emplace_back(lg[i], i);
        }
        if (samp_buf.empty()) return (int32_t)(*(uint32_t*)[buf_out_tok contents]);

        int k = (s.top_k > 0 && s.top_k < (int)samp_buf.size()) ? s.top_k : (int)samp_buf.size();
        if (k < (int)samp_buf.size()) {
            std::nth_element(samp_buf.begin(), samp_buf.begin() + k, samp_buf.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            samp_buf.resize((size_t)k);
        }
        std::sort(samp_buf.begin(), samp_buf.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_v = samp_buf[0].first;
        double sum = 0.0;
        for (auto& p : samp_buf) {
            float pr = std::exp((p.first - max_v) * inv_t);
            p.first = pr;
            sum += pr;
        }
        if (s.top_p > 0.0f && s.top_p < 1.0f && samp_buf.size() > 1) {
            double cum = 0.0;
            double thresh = (double)s.top_p * sum;
            size_t keep = 0;
            for (; keep < samp_buf.size(); ++keep) {
                cum += samp_buf[keep].first;
                if (cum >= thresh) { ++keep; break; }
            }
            if (keep > 0 && keep < samp_buf.size()) {
                samp_buf.resize(keep);
                sum = cum;
            }
        }
        std::uniform_real_distribution<double> u01(0.0, sum);
        double r = u01(rng);
        double acc = 0.0;
        for (const auto& p : samp_buf) {
            acc += p.first;
            if (acc >= r) return p.second;
        }
        return samp_buf.back().second;
    }

    // ---- M=1 Encode Helpers (supports BOTH serial profiling & MTLDispatchTypeConcurrent!) ----
    static inline void maybe_bar(id<MTLComputeCommandEncoder> enc, bool conc) {
        if (conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void enc_hc_m1(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, bool has_inj, bool conc = false) {
        uint32_t D = 2048;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_hc_norm];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBuffer:buf_hc_norm_h offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_bar(enc, conc);

        [enc setComputePipelineState:pso_hc_down_inj];
        [enc setBuffer:buf_hc_norm_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
        [enc setBuffer:buf_hc_down_h offset:0 atIndex:4];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(has_inj ? 260 : 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_bar(enc, conc);

        [enc setComputePipelineState:pso_hc_up_red];
        [enc setBuffer:buf_hc_down_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
        [enc setBuffer:buf_x_h offset:0 atIndex:5];
        [enc setBytes:&D length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        maybe_bar(enc, conc);
    }

    void enc_qgemv_m1(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h, const QTensor& W,
                      id<MTLBuffer> out, uint32_t op_mode) {
        uint32_t N = (uint32_t)W.out_dim;
        uint32_t K = (uint32_t)W.in_dim;
        [enc setComputePipelineState:pso_qgemv_q8];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:W.w_buf offset:W.w_off atIndex:1];
        [enc setBuffer:W.s_buf offset:W.s_off atIndex:2];
        [enc setBuffer:W.b_buf offset:W.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&op_mode length:4 atIndex:8];
        uint32_t n_tg = (N + 3) / 4; // 2 SGs x 2 rows = 4 rows/TG -> 512 TGs for out_proj!
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void enc_multi4_m1(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h,
                       const QTensor& Q0, id<MTLBuffer> O0,
                       const QTensor& Q1, id<MTLBuffer> O1,
                       const QTensor& Q2, id<MTLBuffer> O2,
                       const QTensor& Q3, id<MTLBuffer> O3) {
        uint32_t t0 = ((uint32_t)Q0.out_dim + 1) / 2; // 2 rows/TG (k5c_2r_32 -> 672 GB/s!)
        uint32_t t1 = ((uint32_t)Q1.out_dim + 1) / 2;
        uint32_t t2 = ((uint32_t)Q2.out_dim + 1) / 2;
        uint32_t t3 = ((uint32_t)Q3.out_dim + 1) / 2;
        Multi4Params p{(uint32_t)Q0.out_dim, (uint32_t)Q1.out_dim, (uint32_t)Q2.out_dim, (uint32_t)Q3.out_dim,
                       t0, t0 + t1, t0 + t1 + t2};
        [enc setComputePipelineState:pso_multi4_q8];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:Q0.w_buf offset:Q0.w_off atIndex:1];
        [enc setBuffer:Q0.s_buf offset:Q0.s_off atIndex:2];
        [enc setBuffer:Q0.b_buf offset:Q0.b_off atIndex:3];
        [enc setBuffer:O0 offset:0 atIndex:4];
        [enc setBuffer:Q1.w_buf offset:Q1.w_off atIndex:5];
        [enc setBuffer:Q1.s_buf offset:Q1.s_off atIndex:6];
        [enc setBuffer:Q1.b_buf offset:Q1.b_off atIndex:7];
        [enc setBuffer:O1 offset:0 atIndex:8];
        [enc setBuffer:Q2.w_buf offset:Q2.w_off atIndex:9];
        [enc setBuffer:Q2.s_buf offset:Q2.s_off atIndex:10];
        [enc setBuffer:Q2.b_buf offset:Q2.b_off atIndex:11];
        [enc setBuffer:O2 offset:0 atIndex:12];
        [enc setBuffer:Q3.w_buf offset:Q3.w_off atIndex:13];
        [enc setBuffer:Q3.s_buf offset:Q3.s_off atIndex:14];
        [enc setBuffer:Q3.b_buf offset:Q3.b_off atIndex:15];
        [enc setBuffer:O3 offset:0 atIndex:16];
        [enc setBytes:&p length:sizeof(p) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_ple_m1(id<MTLComputeCommandEncoder> enc, const PLEWeights& P, bool conc = false) {
        uint32_t D = 2048;
        [enc setComputePipelineState:pso_cast_f16];
        [enc setBuffer:buf_ple_emb offset:0 atIndex:0];
        [enc setBuffer:buf_ple_emb_h offset:0 atIndex:1];
        [enc setBytes:&D length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_bar(enc, conc);

        // key_proj and value_proj run CONCURRENTLY under MTLDispatchTypeConcurrent!
        enc_qgemv_m1(enc, buf_ple_emb_h, P.key_proj, buf_ple_k, 0);
        enc_qgemv_m1(enc, buf_ple_emb_h, P.value_proj, buf_ple_v, 0);
        maybe_bar(enc, conc);

        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_ple_gc];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:buf_ple_k offset:0 atIndex:1];
        [enc setBuffer:buf_ple_v offset:0 atIndex:2];
        [enc setBuffer:P.norm_key.buf offset:P.norm_key.off atIndex:3];
        [enc setBuffer:P.norm_query.buf offset:P.norm_query.off atIndex:4];
        [enc setBuffer:P.norm_conv.buf offset:P.norm_conv.off atIndex:5];
        [enc setBuffer:P.conv1d_weight.buf offset:P.conv1d_weight.off atIndex:6];
        [enc setBuffer:ple_conv_state offset:0 atIndex:7];
        [enc setBytes:&D length:4 atIndex:8];
        [enc setBytes:&eps length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_bar(enc, conc);
    }

    void enc_linear_attn_m1(id<MTLComputeCommandEncoder> enc, int i, bool conc = false) {
        const auto& LA = weights.layers[i].linear_attn;
        uint32_t t0 = 8192 / 2, t1 = 4096 / 2, t2 = 32 / 2, t3 = 32 / 2;
        Multi4Params p{8192, 4096, 32, 32, t0, t0 + t1, t0 + t1 + t2};
        [enc setComputePipelineState:pso_multi4_lin_q8];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:LA.in_proj_qkv.w_buf offset:LA.in_proj_qkv.w_off atIndex:1];
        [enc setBuffer:LA.in_proj_qkv.s_buf offset:LA.in_proj_qkv.s_off atIndex:2];
        [enc setBuffer:LA.in_proj_qkv.b_buf offset:LA.in_proj_qkv.b_off atIndex:3];
        [enc setBuffer:buf_conv_out offset:0 atIndex:4];
        [enc setBuffer:LA.in_proj_z.w_buf offset:LA.in_proj_z.w_off atIndex:5];
        [enc setBuffer:LA.in_proj_z.s_buf offset:LA.in_proj_z.s_off atIndex:6];
        [enc setBuffer:LA.in_proj_z.b_buf offset:LA.in_proj_z.b_off atIndex:7];
        [enc setBuffer:buf_z offset:0 atIndex:8];
        [enc setBuffer:LA.in_proj_a.w_buf offset:LA.in_proj_a.w_off atIndex:9];
        [enc setBuffer:LA.in_proj_a.s_buf offset:LA.in_proj_a.s_off atIndex:10];
        [enc setBuffer:LA.in_proj_a.b_buf offset:LA.in_proj_a.b_off atIndex:11];
        [enc setBuffer:buf_a offset:0 atIndex:12];
        [enc setBuffer:LA.in_proj_b.w_buf offset:LA.in_proj_b.w_off atIndex:13];
        [enc setBuffer:LA.in_proj_b.s_buf offset:LA.in_proj_b.s_off atIndex:14];
        [enc setBuffer:LA.in_proj_b.b_buf offset:LA.in_proj_b.b_off atIndex:15];
        [enc setBuffer:buf_b offset:0 atIndex:16];
        [enc setBytes:&p length:sizeof(p) atIndex:17];
        [enc setBuffer:dn_conv_state[i] offset:0 atIndex:18];
        [enc setBuffer:LA.conv1d_weight.buf offset:LA.conv1d_weight.off atIndex:19];
        [enc setBuffer:LA.A_log.buf offset:LA.A_log.off atIndex:20];
        [enc setBuffer:LA.dt_bias.buf offset:LA.dt_bias.off atIndex:21];
        [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        maybe_bar(enc, conc);

        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_dn_rec_st];
        [enc setBuffer:buf_conv_out offset:0 atIndex:0];
        [enc setBuffer:buf_a offset:0 atIndex:1];
        [enc setBuffer:buf_b offset:0 atIndex:2];
        [enc setBuffer:dn_rec_state[i] offset:0 atIndex:3];
        [enc setBuffer:buf_gate offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_bar(enc, conc);

        [enc setComputePipelineState:pso_dn_rec_nm];
        [enc setBuffer:buf_gate offset:0 atIndex:0];
        [enc setBuffer:buf_z offset:0 atIndex:1];
        [enc setBuffer:LA.norm_weight.buf offset:LA.norm_weight.off atIndex:2];
        [enc setBuffer:buf_out_h offset:0 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        maybe_bar(enc, conc);

        enc_qgemv_m1(enc, buf_out_h, LA.out_proj, buf_hc, 2);
        maybe_bar(enc, conc);
    }

    void enc_full_attn_m1(id<MTLComputeCommandEncoder> enc, int i, uint32_t pos, bool conc = false) {
        const auto& FA = weights.layers[i].self_attn;
        float theta = weights.cfg.rope_theta;
        float eps = weights.cfg.rms_norm_eps;
        uint32_t mseq = (uint32_t)max_ctx;

        enc_multi4_m1(enc, buf_x_h,
                      FA.q_proj,          buf_qkv,
                      FA.k_proj,          buf_a,
                      FA.v_proj,          buf_b,
                      FA.indexer_qk_proj, buf_idx_qk);
        maybe_bar(enc, conc);

        if (kv_int8) {
            [enc setComputePipelineState:pso_attn_prep_all_i8];
            [enc setBuffer:buf_qkv offset:0 atIndex:0];
            [enc setBuffer:buf_a offset:0 atIndex:1];
            [enc setBuffer:buf_b offset:0 atIndex:2];
            [enc setBuffer:buf_idx_qk offset:0 atIndex:3];
            [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:4];
            [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:5];
            [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:6];
            [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:7];
            [enc setBuffer:buf_z offset:0 atIndex:8];
            [enc setBuffer:buf_gate offset:0 atIndex:9];
            [enc setBuffer:k_cache[i] offset:0 atIndex:10];
            [enc setBuffer:v_cache[i] offset:0 atIndex:11];
            [enc setBuffer:k_scale[i] offset:0 atIndex:12];
            [enc setBuffer:v_scale[i] offset:0 atIndex:13];
            [enc setBuffer:buf_idx_iq offset:0 atIndex:14];
            [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:15];
            [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:16];
            [enc setBytes:&pos length:4 atIndex:17];
            [enc setBytes:&mseq length:4 atIndex:18];
            [enc setBytes:&theta length:4 atIndex:19];
            [enc setBytes:&eps length:4 atIndex:20];
            [enc setBytes:&rope_delta length:4 atIndex:21];
        } else {
            [enc setComputePipelineState:pso_attn_prep_all];
            [enc setBuffer:buf_qkv offset:0 atIndex:0];
            [enc setBuffer:buf_a offset:0 atIndex:1];
            [enc setBuffer:buf_b offset:0 atIndex:2];
            [enc setBuffer:buf_idx_qk offset:0 atIndex:3];
            [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:4];
            [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:5];
            [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:6];
            [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:7];
            [enc setBuffer:buf_z offset:0 atIndex:8];
            [enc setBuffer:buf_gate offset:0 atIndex:9];
            [enc setBuffer:k_cache[i] offset:0 atIndex:10];
            [enc setBuffer:v_cache[i] offset:0 atIndex:11];
            [enc setBuffer:buf_idx_iq offset:0 atIndex:12];
            [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:13];
            [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:14];
            [enc setBytes:&pos length:4 atIndex:15];
            [enc setBytes:&mseq length:4 atIndex:16];
            [enc setBytes:&theta length:4 atIndex:17];
            [enc setBytes:&eps length:4 atIndex:18];
            [enc setBytes:&rope_delta length:4 atIndex:19];
        }
        [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_bar(enc, conc);

        uint32_t seq_len = pos + 1;
        uint32_t num_blks = seq_len >> 2;
        uint32_t use_sparse = (num_blks > 512u) ? 1u : 0u;
        if (use_sparse) {
            [enc setComputePipelineState:pso_qsa_score];
            [enc setBuffer:buf_idx_iq offset:0 atIndex:0];
            [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:1];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
            [enc setBytes:&num_blks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            maybe_bar(enc, conc);

            [enc setComputePipelineState:pso_qsa_sel];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
            [enc setBytes:&num_blks length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            maybe_bar(enc, conc);
        }

        if (kv_int8) {
            [enc setComputePipelineState:pso_attn_sdpa_i8];
            [enc setBuffer:buf_z offset:0 atIndex:0];
            [enc setBuffer:buf_gate offset:0 atIndex:1];
            [enc setBuffer:k_cache[i] offset:0 atIndex:2];
            [enc setBuffer:v_cache[i] offset:0 atIndex:3];
            [enc setBuffer:k_scale[i] offset:0 atIndex:4];
            [enc setBuffer:v_scale[i] offset:0 atIndex:5];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:6];
            [enc setBuffer:buf_out_h offset:0 atIndex:7];
            [enc setBytes:&seq_len length:4 atIndex:8];
            [enc setBytes:&mseq length:4 atIndex:9];
            [enc setBytes:&use_sparse length:4 atIndex:10];
        } else {
            [enc setComputePipelineState:pso_attn_sdpa];
            [enc setBuffer:buf_z offset:0 atIndex:0];
            [enc setBuffer:buf_gate offset:0 atIndex:1];
            [enc setBuffer:k_cache[i] offset:0 atIndex:2];
            [enc setBuffer:v_cache[i] offset:0 atIndex:3];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
            [enc setBuffer:buf_out_h offset:0 atIndex:5];
            [enc setBytes:&seq_len length:4 atIndex:6];
            [enc setBytes:&mseq length:4 atIndex:7];
            [enc setBytes:&use_sparse length:4 atIndex:8];
        }
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_bar(enc, conc);

        enc_qgemv_m1(enc, buf_out_h, FA.o_proj, buf_hc, 2);
        maybe_bar(enc, conc);
    }

    void enc_moe_m1(id<MTLComputeCommandEncoder> enc, const MoeWeights& M, bool conc = false) {
        [enc setComputePipelineState:pso_moe_router];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:M.gate_bf16.buf offset:M.gate_bf16.off atIndex:1];
        [enc setBuffer:M.shared_expert_gate.w_buf offset:M.shared_expert_gate.w_off atIndex:2];
        [enc setBuffer:M.shared_expert_gate.s_buf offset:M.shared_expert_gate.s_off atIndex:3];
        [enc setBuffer:M.shared_expert_gate.b_buf offset:M.shared_expert_gate.b_off atIndex:4];
        [enc setBuffer:buf_router_logits offset:0 atIndex:5];
        [enc setBuffer:buf_shared_w offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_bar(enc, conc);

        // Under Concurrent encoder, run 1-TG topk8 AND 512-TG shared_expert CONCURRENTLY to fill all 48 cores!
        [enc setComputePipelineState:pso_moe_topk8];
        [enc setBuffer:buf_router_logits offset:0 atIndex:0];
        [enc setBuffer:buf_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_top_w offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (conc || weights.moe_bits != 8) {
            [enc setComputePipelineState:pso_moe_sh_gu];
            [enc setBuffer:buf_x_h offset:0 atIndex:0];
            [enc setBuffer:M.shared_gate.w_buf offset:M.shared_gate.w_off atIndex:1];
            [enc setBuffer:M.shared_gate.s_buf offset:M.shared_gate.s_off atIndex:2];
            [enc setBuffer:M.shared_gate.b_buf offset:M.shared_gate.b_off atIndex:3];
            [enc setBuffer:M.shared_up.w_buf offset:M.shared_up.w_off atIndex:4];
            [enc setBuffer:M.shared_up.s_buf offset:M.shared_up.s_off atIndex:5];
            [enc setBuffer:M.shared_up.b_buf offset:M.shared_up.b_off atIndex:6];
            [enc setBuffer:buf_moe_act offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            maybe_bar(enc, conc);
        }

        if (weights.moe_bits != 8) {
            [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_moe_r8_gu_q4 : pso_moe_r8_gu_q6)];
            [enc setBuffer:buf_x_h offset:0 atIndex:0];
            [enc setBuffer:buf_top_idx offset:0 atIndex:1];
            [enc setBuffer:M.switch_gate.w_buf offset:M.switch_gate.w_off atIndex:2];
            [enc setBuffer:M.switch_gate.s_buf offset:M.switch_gate.s_off atIndex:3];
            [enc setBuffer:M.switch_gate.b_buf offset:M.switch_gate.b_off atIndex:4];
            [enc setBuffer:M.switch_up.w_buf offset:M.switch_up.w_off atIndex:5];
            [enc setBuffer:M.switch_up.s_buf offset:M.switch_up.s_off atIndex:6];
            [enc setBuffer:M.switch_up.b_buf offset:M.switch_up.b_off atIndex:7];
            [enc setBuffer:buf_moe_act offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(512, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            maybe_bar(enc, conc);
        } else {
            [enc setComputePipelineState:pso_moe_gu9];
            [enc setBuffer:buf_x_h offset:0 atIndex:0];
            [enc setBuffer:buf_top_idx offset:0 atIndex:1];
            [enc setBuffer:M.switch_gate.w_buf offset:M.switch_gate.w_off atIndex:2];
            [enc setBuffer:M.switch_gate.s_buf offset:M.switch_gate.s_off atIndex:3];
            [enc setBuffer:M.switch_gate.b_buf offset:M.switch_gate.b_off atIndex:4];
            [enc setBuffer:M.switch_up.w_buf offset:M.switch_up.w_off atIndex:5];
            [enc setBuffer:M.switch_up.s_buf offset:M.switch_up.s_off atIndex:6];
            [enc setBuffer:M.switch_up.b_buf offset:M.switch_up.b_off atIndex:7];
            [enc setBuffer:M.shared_gate.w_buf offset:M.shared_gate.w_off atIndex:8];
            [enc setBuffer:M.shared_gate.s_buf offset:M.shared_gate.s_off atIndex:9];
            [enc setBuffer:M.shared_gate.b_buf offset:M.shared_gate.b_off atIndex:10];
            [enc setBuffer:M.shared_up.w_buf offset:M.shared_up.w_off atIndex:11];
            [enc setBuffer:M.shared_up.s_buf offset:M.shared_up.s_off atIndex:12];
            [enc setBuffer:M.shared_up.b_buf offset:M.shared_up.b_off atIndex:13];
            [enc setBuffer:buf_moe_act offset:0 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(512, conc ? 8 : 9, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            maybe_bar(enc, conc);
        }

        [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_moe_dn9_q4 : (weights.moe_bits == 6 ? pso_moe_dn9_q6 : pso_moe_dn9))];
        [enc setBuffer:buf_moe_act offset:0 atIndex:0];
        [enc setBuffer:buf_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_top_w offset:0 atIndex:2];
        [enc setBuffer:buf_shared_w offset:0 atIndex:3];
        [enc setBuffer:M.switch_down.w_buf offset:M.switch_down.w_off atIndex:4];
        [enc setBuffer:M.switch_down.s_buf offset:M.switch_down.s_off atIndex:5];
        [enc setBuffer:M.switch_down.b_buf offset:M.switch_down.b_off atIndex:6];
        [enc setBuffer:M.shared_down.w_buf offset:M.shared_down.w_off atIndex:7];
        [enc setBuffer:M.shared_down.s_buf offset:M.shared_down.s_off atIndex:8];
        [enc setBuffer:M.shared_down.b_buf offset:M.shared_down.b_off atIndex:9];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:10];
        [enc setBuffer:buf_hc offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        maybe_bar(enc, conc);
    }

    void enc_lm_head_m1(id<MTLComputeCommandEncoder> enc, bool save_logits_flag = false, bool conc = false) {
        uint32_t V = (uint32_t)weights.cfg.vocab_size;
        uint32_t save_logits = save_logits_flag ? 1u : 0u;
        uint32_t n_blks = (V + 7) / 8; // k5b_4r_64: 8 rows/TG -> 729 GB/s!
        [enc setComputePipelineState:(weights.lm_head_is_q6 ? pso_lm1_q6 : pso_lm1_q8)];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
        [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
        [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
        [enc setBuffer:(save_logits_flag ? buf_logits : buf_dummy) offset:0 atIndex:4];
        [enc setBuffer:buf_lm_val offset:0 atIndex:5];
        [enc setBuffer:buf_lm_idx offset:0 atIndex:6];
        [enc setBytes:&V length:4 atIndex:7];
        [enc setBytes:&save_logits length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        maybe_bar(enc, conc);

        [enc setComputePipelineState:pso_lm2];
        [enc setBuffer:buf_lm_val offset:0 atIndex:0];
        [enc setBuffer:buf_lm_idx offset:0 atIndex:1];
        [enc setBuffer:buf_out_tok offset:0 atIndex:2];
        [enc setBuffer:buf_out_val offset:0 atIndex:3];
        [enc setBytes:&n_blks length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ---- M > 1 Batched AMX Prefill Helpers ----
    void enc_sgmm64(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const QTensor& W,
                    id<MTLBuffer> out, id<MTLBuffer> aux, uint32_t M, uint32_t op_mode) {
        uint32_t N = (uint32_t)W.out_dim;
        uint32_t K = (uint32_t)W.in_dim;
        [enc setComputePipelineState:pso_b_sgmm64_q8];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:W.w_buf offset:W.w_off atIndex:1];
        [enc setBuffer:W.s_buf offset:W.s_off atIndex:2];
        [enc setBuffer:W.b_buf offset:W.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:(aux ? aux : buf_dummy) offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&M length:4 atIndex:8];
        [enc setBytes:&op_mode length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_hc_batch(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, uint32_t M) {
        uint32_t D = 2048;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_b_hc_norm];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // op_mode=3: rows 0..255 -> buf_hc_down (silu), rows 256..259 -> buf_hc_inj (2*sigmoid)
        enc_sgmm64(enc, buf_hc_norm, hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
        enc_sgmm64(enc, buf_hc_down, hc.input_mix_up, buf_hc_up, nil, M, 0);

        [enc setComputePipelineState:pso_b_hc_up_epi];
        [enc setBuffer:buf_hc_up offset:0 atIndex:0];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    int32_t run_batch_chunk(const int32_t* toks, uint32_t M, bool need_logits, double* ple_ms_acc,
                            const SamplingParams& sampling = {},
                            id<MTLBuffer> vis_emb_buf = nil,
                            const int32_t* vis_idx_chunk = nullptr,
                            const int32_t* pos3d_chunk = nullptr) {
        uint32_t pos0 = seq_pos;
        double tp0 = now_ms();
        ple.lookup_batch(toks, M, (float*)[buf_ple_emb contents]);
        if (ple_ms_acc) *ple_ms_acc += (now_ms() - tp0);

        uint32_t* td = (uint32_t*)[buf_tok_ids contents];
        for (uint32_t m = 0; m < M; ++m) td[m] = (uint32_t)toks[m];

        bool is_mm = (vis_emb_buf != nil && vis_idx_chunk != nullptr);
        if (is_mm) {
            std::memcpy([buf_vis_idx contents], vis_idx_chunk, (size_t)M * sizeof(int32_t));
        }
        uint32_t use_mrope = (pos3d_chunk != nullptr) ? 1u : 0u;
        if (use_mrope) {
            std::memcpy([buf_pos3d contents], pos3d_chunk, (size_t)M * 4 * sizeof(int32_t));
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

            uint32_t D = 2048;
            float eps = weights.cfg.rms_norm_eps;
            float theta = weights.cfg.rope_theta;
            uint32_t mseq = (uint32_t)max_ctx;

            if (is_mm) {
                [enc setComputePipelineState:pso_b_embed_mm_q8];
                [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
                [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
                [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
                [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
                [enc setBuffer:buf_hc offset:0 atIndex:4];
                [enc setBuffer:vis_emb_buf offset:0 atIndex:5];
                [enc setBuffer:buf_vis_idx offset:0 atIndex:6];
                [enc setBytes:&D length:4 atIndex:7];
                [enc setBytes:&M length:4 atIndex:8];
            } else {
                [enc setComputePipelineState:pso_b_embed_q8];
                [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
                [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
                [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
                [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
                [enc setBuffer:buf_hc offset:0 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
            }
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                const auto& L = weights.layers[i];

                if (L.ple.present) {
                    // key_proj and value_proj run CONCURRENTLY!
                    enc_sgmm64(enc, buf_ple_emb, L.ple.key_proj, buf_ple_k, nil, M, 0);
                    enc_sgmm64(enc, buf_ple_emb, L.ple.value_proj, buf_ple_v, nil, M, 0);
                    barrier();
                    [enc setComputePipelineState:pso_b_ple_gc];
                    [enc setBuffer:buf_hc offset:0 atIndex:0];
                    [enc setBuffer:buf_ple_k offset:0 atIndex:1];
                    [enc setBuffer:buf_ple_v offset:0 atIndex:2];
                    [enc setBuffer:L.ple.norm_key.buf offset:L.ple.norm_key.off atIndex:3];
                    [enc setBuffer:L.ple.norm_query.buf offset:L.ple.norm_query.off atIndex:4];
                    [enc setBuffer:L.ple.norm_conv.buf offset:L.ple.norm_conv.off atIndex:5];
                    [enc setBuffer:L.ple.conv1d_weight.buf offset:L.ple.conv1d_weight.off atIndex:6];
                    [enc setBuffer:ple_conv_state offset:0 atIndex:7];
                    [enc setBytes:&D length:4 atIndex:8];
                    [enc setBytes:&M length:4 atIndex:9];
                    [enc setBytes:&eps length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // Attn HC
                [enc setComputePipelineState:pso_b_hc_norm];
                [enc setBuffer:buf_hc offset:0 atIndex:0];
                [enc setBuffer:L.attn_hc.hc_norm.buf offset:L.attn_hc.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_sgmm64(enc, buf_hc_norm, L.attn_hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
                barrier();
                enc_sgmm64(enc, buf_hc_down, L.attn_hc.input_mix_up, buf_hc_up, nil, M, 0);
                barrier();
                [enc setComputePipelineState:pso_b_hc_up_epi];
                [enc setBuffer:buf_hc_up offset:0 atIndex:0];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // Capture DFlash 2 hidden-state taps at layers [20, 24, 28, 32, 36] (= target_layer_ids + 1)!
                int tslot = dflash.is_loaded() ? dflash_tap_slot(i) : -1;
                if (tslot >= 0) {
                    uint32_t r0 = 0, nr = M, ts = (uint32_t)tslot;
                    [enc setComputePipelineState:pso_v_tap_batch];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_df_taps offset:0 atIndex:1];
                    [enc setBytes:&r0 length:4 atIndex:2];
                    [enc setBytes:&nr length:4 atIndex:3];
                    [enc setBytes:&ts length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                if (L.is_linear) {
                    const auto& LA = L.linear_attn;
                    // ALL 4 projections run CONCURRENTLY (keeps all 48 cores full during tiny a & b)!
                    enc_sgmm64(enc, buf_x, LA.in_proj_qkv, buf_qkv, nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_z,   buf_z,   nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_a,   buf_a,   nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_b,   buf_b,   nil, M, 0);
                    barrier();

                    uint32_t C = 8192;
                    [enc setComputePipelineState:pso_b_dn_conv];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:dn_conv_state[i] offset:0 atIndex:1];
                    [enc setBuffer:LA.conv1d_weight.buf offset:LA.conv1d_weight.off atIndex:2];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:3];
                    [enc setBytes:&C length:4 atIndex:4];
                    [enc setBytes:&M length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_prep];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:0];
                    [enc setBuffer:buf_a offset:0 atIndex:1];
                    [enc setBuffer:buf_b offset:0 atIndex:2];
                    [enc setBuffer:LA.A_log.buf offset:LA.A_log.off atIndex:3];
                    [enc setBuffer:LA.dt_bias.buf offset:LA.dt_bias.off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_scan];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:0];
                    [enc setBuffer:buf_a offset:0 atIndex:1];
                    [enc setBuffer:buf_b offset:0 atIndex:2];
                    [enc setBuffer:dn_rec_state[i] offset:0 atIndex:3];
                    [enc setBuffer:buf_gate offset:0 atIndex:4];
                    [enc setBytes:&M length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_ng];
                    [enc setBuffer:buf_gate offset:0 atIndex:0];
                    [enc setBuffer:buf_z offset:0 atIndex:1];
                    [enc setBuffer:LA.norm_weight.buf offset:LA.norm_weight.off atIndex:2];
                    [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    enc_sgmm64(enc, buf_gate, LA.out_proj, buf_hc, buf_hc_inj, M, 2);
                    barrier();
                } else {
                    const auto& FA = L.self_attn;
                    // ALL 4 projections run CONCURRENTLY!
                    enc_sgmm64(enc, buf_x, FA.q_proj,          buf_qkv,    nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.k_proj,          buf_a,      nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.v_proj,          buf_b,      nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.indexer_qk_proj, buf_idx_qk, nil, M, 0);
                    barrier();

                    // Q prep, KV prep, and QSA indexer prep run CONCURRENTLY!
                    [enc setComputePipelineState:pso_b_attn_q];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:1];
                    [enc setBuffer:buf_z offset:0 atIndex:2];
                    [enc setBuffer:buf_gate offset:0 atIndex:3];
                    [enc setBytes:&pos0 length:4 atIndex:4];
                    [enc setBytes:&theta length:4 atIndex:5];
                    [enc setBytes:&eps length:4 atIndex:6];
                    [enc setBuffer:buf_pos3d offset:0 atIndex:7];
                    [enc setBytes:&use_mrope length:4 atIndex:8];
                    [enc setBytes:&rope_delta length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (kv_int8) {
                        [enc setComputePipelineState:pso_b_attn_kv_i8];
                        [enc setBuffer:buf_a offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:2];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:4];
                        [enc setBuffer:k_scale[i] offset:0 atIndex:5];
                        [enc setBuffer:v_scale[i] offset:0 atIndex:6];
                        [enc setBytes:&pos0 length:4 atIndex:7];
                        [enc setBytes:&mseq length:4 atIndex:8];
                        [enc setBytes:&theta length:4 atIndex:9];
                        [enc setBytes:&eps length:4 atIndex:10];
                        [enc setBuffer:buf_pos3d offset:0 atIndex:11];
                        [enc setBytes:&use_mrope length:4 atIndex:12];
                        [enc setBytes:&rope_delta length:4 atIndex:13];
                    } else {
                        [enc setComputePipelineState:pso_b_attn_kv];
                        [enc setBuffer:buf_a offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:2];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:4];
                        [enc setBytes:&pos0 length:4 atIndex:5];
                        [enc setBytes:&mseq length:4 atIndex:6];
                        [enc setBytes:&theta length:4 atIndex:7];
                        [enc setBytes:&eps length:4 atIndex:8];
                        [enc setBuffer:buf_pos3d offset:0 atIndex:9];
                        [enc setBytes:&use_mrope length:4 atIndex:10];
                        [enc setBytes:&rope_delta length:4 atIndex:11];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_qsa_idx];
                    [enc setBuffer:buf_idx_qk offset:0 atIndex:0];
                    [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:1];
                    [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:2];
                    [enc setBuffer:buf_idx_iq offset:0 atIndex:3];
                    [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:4];
                    [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:5];
                    [enc setBytes:&pos0 length:4 atIndex:6];
                    [enc setBytes:&M length:4 atIndex:7];
                    [enc setBytes:&theta length:4 atIndex:8];
                    [enc setBytes:&eps length:4 atIndex:9];
                    [enc setBuffer:buf_pos3d offset:0 atIndex:10];
                    [enc setBytes:&use_mrope length:4 atIndex:11];
                    [enc setBytes:&rope_delta length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(5, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    uint32_t prev_blks = pos0 >> 2;
                    uint32_t new_blks  = (pos0 + M) >> 2;
                    if (new_blks > prev_blks) {
                        [enc setComputePipelineState:pso_b_qsa_cmp];
                        [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:0];
                        [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:1];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:2];
                        [enc setBytes:&prev_blks length:4 atIndex:3];
                        [enc setBytes:&theta length:4 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc setBytes:&rope_delta length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(new_blks - prev_blks, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                    }
                    if (new_blks > 512u) {
                        uint32_t stride = new_blks;
                        [enc setComputePipelineState:pso_b_qsa_score];
                        [enc setBuffer:buf_idx_iq offset:0 atIndex:0];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:1];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
                        [enc setBytes:&pos0 length:4 atIndex:3];
                        [enc setBytes:&stride length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(stride, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        [enc setComputePipelineState:pso_b_qsa_sel];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&pos0 length:4 atIndex:2];
                        [enc setBytes:&stride length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }

                    if (kv_int8) {
                        [enc setComputePipelineState:pso_b_attn_sdpa_i8];
                        [enc setBuffer:buf_z offset:0 atIndex:0];
                        [enc setBuffer:buf_gate offset:0 atIndex:1];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:2];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:k_scale[i] offset:0 atIndex:4];
                        [enc setBuffer:v_scale[i] offset:0 atIndex:5];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:6];
                        [enc setBuffer:buf_conv_out offset:0 atIndex:7];
                        [enc setBytes:&pos0 length:4 atIndex:8];
                        [enc setBytes:&mseq length:4 atIndex:9];
                    } else {
                        [enc setComputePipelineState:pso_b_attn_sdpa];
                        [enc setBuffer:buf_z offset:0 atIndex:0];
                        [enc setBuffer:buf_gate offset:0 atIndex:1];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:2];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                        [enc setBuffer:buf_conv_out offset:0 atIndex:5];
                        [enc setBytes:&pos0 length:4 atIndex:6];
                        [enc setBytes:&mseq length:4 atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    enc_sgmm64(enc, buf_conv_out, FA.o_proj, buf_hc, buf_hc_inj, M, 2);
                    barrier();
                }

                // MLP HC
                [enc setComputePipelineState:pso_b_hc_norm];
                [enc setBuffer:buf_hc offset:0 atIndex:0];
                [enc setBuffer:L.mlp_hc.hc_norm.buf offset:L.mlp_hc.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_sgmm64(enc, buf_hc_norm, L.mlp_hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
                barrier();
                enc_sgmm64(enc, buf_hc_down, L.mlp_hc.input_mix_up, buf_hc_up, nil, M, 0);
                barrier();
                [enc setComputePipelineState:pso_b_hc_up_epi];
                [enc setBuffer:buf_hc_up offset:0 atIndex:0];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // MoE: Router + Shared Gate + Shared Up ALL run CONCURRENTLY!
                const auto& MO = L.mlp;
                [enc setComputePipelineState:pso_b_moe_router];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:MO.gate_bf16.buf offset:MO.gate_bf16.off atIndex:1];
                [enc setBuffer:MO.shared_expert_gate.w_buf offset:MO.shared_expert_gate.w_off atIndex:2];
                [enc setBuffer:MO.shared_expert_gate.s_buf offset:MO.shared_expert_gate.s_off atIndex:3];
                [enc setBuffer:MO.shared_expert_gate.b_buf offset:MO.shared_expert_gate.b_off atIndex:4];
                [enc setBuffer:buf_router_logits offset:0 atIndex:5];
                [enc setBuffer:buf_shared_w offset:0 atIndex:6];
                [enc setBytes:&M length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(9, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_sgmm64(enc, buf_x, MO.shared_gate, buf_sh_gate, nil, M, 0);
                enc_sgmm64(enc, buf_x, MO.shared_up,   buf_sh_up,   nil, M, 0);
                barrier();

                // topk8 + shared SwiGLU run CONCURRENTLY!
                [enc setComputePipelineState:pso_b_moe_topk8];
                [enc setBuffer:buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                uint32_t sw_tot = M * 512u;
                [enc setComputePipelineState:pso_b_swiglu];
                [enc setBuffer:buf_sh_gate offset:0 atIndex:0];
                [enc setBuffer:buf_sh_up offset:0 atIndex:1];
                [enc setBytes:&sw_tot length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(sw_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // group_experts16 + shared_down run CONCURRENTLY (fills all 48 cores during 1-TG group_experts16!)
                [enc setComputePipelineState:pso_b_moe_grp16];
                [enc setBuffer:buf_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_ind_gu offset:0 atIndex:2];
                [enc setBuffer:buf_ind_dn offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_sgmm64(enc, buf_sh_gate, MO.shared_down, buf_sh_out, nil, M, 0);
                // Must end concurrent encoder before indirect dispatches so GPU command processor sees buf_ind_gu/dn!
                [enc endEncoding];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_b_moe_amx_gu_q4 : (weights.moe_bits == 6 ? pso_b_moe_amx_gu_q6 : pso_b_moe_amx_gu))];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:MO.switch_gate.w_buf offset:MO.switch_gate.w_off atIndex:2];
                [enc setBuffer:MO.switch_gate.s_buf offset:MO.switch_gate.s_off atIndex:3];
                [enc setBuffer:MO.switch_gate.b_buf offset:MO.switch_gate.b_off atIndex:4];
                [enc setBuffer:MO.switch_up.w_buf offset:MO.switch_up.w_off atIndex:5];
                [enc setBuffer:MO.switch_up.s_buf offset:MO.switch_up.s_off atIndex:6];
                [enc setBuffer:MO.switch_up.b_buf offset:MO.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_b_moe_amx_dn_q4 : (weights.moe_bits == 6 ? pso_b_moe_amx_dn_q6 : pso_b_moe_amx_dn))];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc setBuffer:MO.switch_down.w_buf offset:MO.switch_down.w_off atIndex:3];
                [enc setBuffer:MO.switch_down.s_buf offset:MO.switch_down.s_off atIndex:4];
                [enc setBuffer:MO.switch_down.b_buf offset:MO.switch_down.b_off atIndex:5];
                [enc setBuffer:buf_slot_out offset:0 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_b_moe_red];
                [enc setBuffer:buf_slot_out offset:0 atIndex:0];
                [enc setBuffer:buf_sh_out offset:0 atIndex:1];
                [enc setBuffer:buf_shared_w offset:0 atIndex:2];
                [enc setBuffer:buf_hc_inj offset:0 atIndex:3];
                [enc setBuffer:buf_hc offset:0 atIndex:4];
                [enc setBytes:&M length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(2048, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            if (need_logits) {
                uint64_t last_hc_off = uint64_t(M - 1) * 8192 * sizeof(float);
                [enc setComputePipelineState:pso_hc_norm];
                [enc setBuffer:buf_hc offset:last_hc_off atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.hc_norm.buf offset:weights.final_hc_mixer.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBuffer:buf_hc_norm_h offset:0 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_hc_down_inj];
                [enc setBuffer:buf_hc_norm_h offset:0 atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.w_buf offset:weights.final_hc_mixer.input_mix_down.w_off atIndex:1];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.s_buf offset:weights.final_hc_mixer.input_mix_down.s_off atIndex:2];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.b_buf offset:weights.final_hc_mixer.input_mix_down.b_off atIndex:3];
                [enc setBuffer:buf_hc_down_h offset:0 atIndex:4];
                [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_hc_up_red];
                [enc setBuffer:buf_hc_down_h offset:0 atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.w_buf offset:weights.final_hc_mixer.input_mix_up.w_off atIndex:1];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.s_buf offset:weights.final_hc_mixer.input_mix_up.s_off atIndex:2];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.b_buf offset:weights.final_hc_mixer.input_mix_up.b_off atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:buf_x_h offset:0 atIndex:5];
                [enc setBytes:&D length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                uint32_t V = (uint32_t)weights.cfg.vocab_size;
                uint32_t save_logits = (sampling.temperature > 0.0f) ? 1u : 0u;
                uint32_t n_blks = (V + 7) / 8;
                [enc setComputePipelineState:(weights.lm_head_is_q6 ? pso_lm1_q6 : pso_lm1_q8)];
                [enc setBuffer:buf_x_h offset:0 atIndex:0];
                [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
                [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
                [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
                [enc setBuffer:(save_logits ? buf_logits : buf_dummy) offset:0 atIndex:4];
                [enc setBuffer:buf_lm_val offset:0 atIndex:5];
                [enc setBuffer:buf_lm_idx offset:0 atIndex:6];
                [enc setBytes:&V length:4 atIndex:7];
                [enc setBytes:&save_logits length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_lm2];
                [enc setBuffer:buf_lm_val offset:0 atIndex:0];
                [enc setBuffer:buf_lm_idx offset:0 atIndex:1];
                [enc setBuffer:buf_out_tok offset:0 atIndex:2];
                [enc setBuffer:buf_out_val offset:0 atIndex:3];
                [enc setBytes:&n_blks length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            // Commit prompt hidden-state taps to DFlash 2 KV ring buffer inside the SAME command buffer!
            if (dflash.is_loaded()) {
                id<MTLComputeCommandEncoder> df_enc = [cb computeCommandEncoder];
                dflash.encode_commit_taps(df_enc, buf_df_taps, M, pos0);
                [df_enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal prefill CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
        seq_pos += M;
        draft_ready = false;
        if (!need_logits) return 0;
        return sample_from_logits(sampling);
    }

    // ---- Peak-BW Small-M (M=1..8) Speculative Verify + Zero-Copy Exact Commit ----
    void enc_qgemm_v(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h, const QTensor& W,
                     id<MTLBuffer> out, id<MTLBuffer> aux, uint32_t M, uint32_t op_mode) {
        uint32_t N = (uint32_t)W.out_dim;
        uint32_t K = (uint32_t)W.in_dim;
        bool use_unroll = (N <= 1024u) || ((K & 255u) != 0);
        [enc setComputePipelineState:(use_unroll ? pso_v_qgemm_unroll : pso_v_qgemm)];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:W.w_buf offset:W.w_off atIndex:1];
        [enc setBuffer:W.s_buf offset:W.s_off atIndex:2];
        [enc setBuffer:W.b_buf offset:W.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:(aux ? aux : buf_dummy) offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&M length:4 atIndex:8];
        [enc setBytes:&op_mode length:4 atIndex:9];
        if (use_unroll) {
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_multi4_v(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h,
                      const QTensor& W0, id<MTLBuffer> O0,
                      const QTensor& W1, id<MTLBuffer> O1,
                      const QTensor& W2, id<MTLBuffer> O2,
                      const QTensor& W3, id<MTLBuffer> O3, uint32_t M) {
        uint32_t ns[4] = {(uint32_t)W0.out_dim, (uint32_t)W1.out_dim, (uint32_t)W2.out_dim, (uint32_t)W3.out_dim};
        uint32_t tot_n = ns[0] + ns[1] + ns[2] + ns[3];
        [enc setComputePipelineState:pso_v_multi4];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:W0.w_buf offset:W0.w_off atIndex:1]; [enc setBuffer:W0.s_buf offset:W0.s_off atIndex:2];
        [enc setBuffer:W0.b_buf offset:W0.b_off atIndex:3]; [enc setBuffer:O0 offset:0 atIndex:4];
        [enc setBuffer:W1.w_buf offset:W1.w_off atIndex:5]; [enc setBuffer:W1.s_buf offset:W1.s_off atIndex:6];
        [enc setBuffer:W1.b_buf offset:W1.b_off atIndex:7]; [enc setBuffer:O1 offset:0 atIndex:8];
        [enc setBuffer:W2.w_buf offset:W2.w_off atIndex:9]; [enc setBuffer:W2.s_buf offset:W2.s_off atIndex:10];
        [enc setBuffer:W2.b_buf offset:W2.b_off atIndex:11]; [enc setBuffer:O2 offset:0 atIndex:12];
        [enc setBuffer:W3.w_buf offset:W3.w_off atIndex:13]; [enc setBuffer:W3.s_buf offset:W3.s_off atIndex:14];
        [enc setBuffer:W3.b_buf offset:W3.b_off atIndex:15]; [enc setBuffer:O3 offset:0 atIndex:16];
        [enc setBytes:ns length:16 atIndex:17];
        [enc setBytes:&M length:4 atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(tot_n >> 3, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_hc_v(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc,
                  uint32_t M, bool has_inj, int tap_slot = -1) {
        uint32_t D = 2048;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_v_hc_norm];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBuffer:buf_v_hc_norm_h offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t N_down = has_inj ? 260u : 256u;
        uint32_t K_down = 8192u, op3 = 3u;
        [enc setComputePipelineState:pso_v_qgemm_unroll];
        [enc setBuffer:buf_v_hc_norm_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
        [enc setBuffer:buf_v_hc_down_h offset:0 atIndex:4];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
        [enc setBytes:&N_down length:4 atIndex:6];
        [enc setBytes:&K_down length:4 atIndex:7];
        [enc setBytes:&M length:4 atIndex:8];
        [enc setBytes:&op3 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(N_down, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_v_hc_up];
        [enc setBuffer:buf_v_hc_down_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
        [enc setBuffer:buf_v_x_h offset:0 atIndex:5];
        [enc setBuffer:buf_df_taps offset:0 atIndex:6];
        [enc setBytes:&M length:4 atIndex:7];
        [enc setBytes:&tap_slot length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Runs target model on M<=8 candidate tokens WITHOUT mutating dn_conv_state, dn_rec_state, or ple_conv_state!
    void run_verify_block(const int32_t* toks, uint32_t M, double* ple_ms_out, bool save_logits) {
        int64_t saved_hist[2];
        ple.get_hist(saved_hist);
        double tp0 = now_ms();
        ple.lookup_batch(toks, M, (float*)[buf_ple_emb contents]);
        if (ple_ms_out) *ple_ms_out += (now_ms() - tp0);
        // Restore ple hist immediately; commit_verify_state advances by exact n_accept!
        ple.set_hist(saved_hist);

        uint32_t* td = (uint32_t*)[buf_tok_ids contents];
        for (uint32_t m = 0; m < M; ++m) td[m] = (uint32_t)toks[m];

        uint32_t pos0 = seq_pos;
        uint32_t D = 2048, mseq = (uint32_t)max_ctx;
        float eps = weights.cfg.rms_norm_eps;
        float theta = weights.cfg.rope_theta;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_b_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
            [enc setBuffer:buf_hc offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                const auto& L = weights.layers[i];

                if (L.ple.present) {
                    uint32_t np = M * D;
                    [enc setComputePipelineState:pso_cast_f16];
                    [enc setBuffer:buf_ple_emb offset:0 atIndex:0];
                    [enc setBuffer:buf_v_ple_emb_h offset:0 atIndex:1];
                    [enc setBytes:&np length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    enc_qgemm_v(enc, buf_v_ple_emb_h, L.ple.key_proj,   buf_ple_k, nil, M, 0);
                    enc_qgemm_v(enc, buf_v_ple_emb_h, L.ple.value_proj, buf_ple_v, nil, M, 0);

                    [enc setComputePipelineState:pso_v_ple_gc];
                    [enc setBuffer:buf_hc offset:0 atIndex:0];
                    [enc setBuffer:buf_ple_k offset:0 atIndex:1];
                    [enc setBuffer:buf_ple_v offset:0 atIndex:2];
                    [enc setBuffer:L.ple.norm_key.buf offset:L.ple.norm_key.off atIndex:3];
                    [enc setBuffer:L.ple.norm_query.buf offset:L.ple.norm_query.off atIndex:4];
                    [enc setBuffer:L.ple.norm_conv.buf offset:L.ple.norm_conv.off atIndex:5];
                    [enc setBuffer:L.ple.conv1d_weight.buf offset:L.ple.conv1d_weight.off atIndex:6];
                    [enc setBuffer:ple_conv_state offset:0 atIndex:7];
                    [enc setBuffer:buf_ple_conv_work offset:0 atIndex:8];
                    [enc setBuffer:buf_ple_ver_nv offset:0 atIndex:9];
                    [enc setBytes:&D length:4 atIndex:10];
                    [enc setBytes:&M length:4 atIndex:11];
                    [enc setBytes:&eps length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Attn HC (with inline DFlash 2 tap capture at layers [20, 24, 28, 32, 36]!)
                int tslot = dflash.is_loaded() ? dflash_tap_slot(i) : -1;
                enc_hc_v(enc, L.attn_hc, M, true, tslot);

                if (L.is_linear) {
                    const auto& LA = L.linear_attn;
                    enc_multi4_v(enc, buf_v_x_h,
                                 LA.in_proj_qkv, buf_qkv, LA.in_proj_z, buf_z,
                                 LA.in_proj_a,   buf_a,   LA.in_proj_b, buf_b, M);

                    // Single fused DeltaNet verify kernel (conv1d + prep_ab + 128-TG scan: 90 -> 30 dispatches/round!)
                    [enc setComputePipelineState:pso_v_dn_fused];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:buf_a offset:0 atIndex:1];
                    [enc setBuffer:buf_b offset:0 atIndex:2];
                    [enc setBuffer:dn_conv_state[i] offset:0 atIndex:3];
                    [enc setBuffer:LA.conv1d_weight.buf offset:LA.conv1d_weight.off atIndex:4];
                    [enc setBuffer:LA.A_log.buf offset:LA.A_log.off atIndex:5];
                    [enc setBuffer:LA.dt_bias.buf offset:LA.dt_bias.off atIndex:6];
                    [enc setBuffer:dn_rec_state[i] offset:0 atIndex:7];
                    [enc setBuffer:buf_gate offset:0 atIndex:8];
                    [enc setBuffer:buf_dn_ver_qkv[i] offset:0 atIndex:9];
                    [enc setBuffer:buf_dn_ver_conv[i] offset:0 atIndex:10];
                    [enc setBuffer:buf_dn_ver_ab[i] offset:0 atIndex:11];
                    [enc setBytes:&M length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_v_dn_norm];
                    [enc setBuffer:buf_gate offset:0 atIndex:0];
                    [enc setBuffer:buf_z offset:0 atIndex:1];
                    [enc setBuffer:LA.norm_weight.buf offset:LA.norm_weight.off atIndex:2];
                    [enc setBuffer:buf_v_out_h offset:0 atIndex:3];
                    [enc setBytes:&eps length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    enc_qgemm_v(enc, buf_v_out_h, LA.out_proj, buf_hc, buf_hc_inj, M, 2);
                } else {
                    const auto& FA = L.self_attn;
                    enc_multi4_v(enc, buf_v_x_h,
                                 FA.q_proj, buf_qkv, FA.k_proj, buf_a,
                                 FA.v_proj, buf_b,   FA.indexer_qk_proj, buf_idx_qk, M);

                    uint32_t no_mrope = 0u;
                    [enc setComputePipelineState:pso_b_attn_q];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:1];
                    [enc setBuffer:buf_z offset:0 atIndex:2];
                    [enc setBuffer:buf_gate offset:0 atIndex:3];
                    [enc setBytes:&pos0 length:4 atIndex:4];
                    [enc setBytes:&theta length:4 atIndex:5];
                    [enc setBytes:&eps length:4 atIndex:6];
                    [enc setBuffer:buf_pos3d offset:0 atIndex:7];
                    [enc setBytes:&no_mrope length:4 atIndex:8];
                    [enc setBytes:&rope_delta length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (kv_int8) {
                        [enc setComputePipelineState:pso_b_attn_kv_i8];
                        [enc setBuffer:buf_a offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:2];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:4];
                        [enc setBuffer:k_scale[i] offset:0 atIndex:5];
                        [enc setBuffer:v_scale[i] offset:0 atIndex:6];
                        [enc setBytes:&pos0 length:4 atIndex:7];
                        [enc setBytes:&mseq length:4 atIndex:8];
                        [enc setBytes:&theta length:4 atIndex:9];
                        [enc setBytes:&eps length:4 atIndex:10];
                        [enc setBuffer:buf_pos3d offset:0 atIndex:11];
                        [enc setBytes:&no_mrope length:4 atIndex:12];
                        [enc setBytes:&rope_delta length:4 atIndex:13];
                    } else {
                        [enc setComputePipelineState:pso_b_attn_kv];
                        [enc setBuffer:buf_a offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:2];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:4];
                        [enc setBytes:&pos0 length:4 atIndex:5];
                        [enc setBytes:&mseq length:4 atIndex:6];
                        [enc setBytes:&theta length:4 atIndex:7];
                        [enc setBytes:&eps length:4 atIndex:8];
                        [enc setBuffer:buf_pos3d offset:0 atIndex:9];
                        [enc setBytes:&no_mrope length:4 atIndex:10];
                        [enc setBytes:&rope_delta length:4 atIndex:11];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_qsa_idx];
                    [enc setBuffer:buf_idx_qk offset:0 atIndex:0];
                    [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:1];
                    [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:2];
                    [enc setBuffer:buf_idx_iq offset:0 atIndex:3];
                    [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:4];
                    [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:5];
                    [enc setBytes:&pos0 length:4 atIndex:6];
                    [enc setBytes:&M length:4 atIndex:7];
                    [enc setBytes:&theta length:4 atIndex:8];
                    [enc setBytes:&eps length:4 atIndex:9];
                    [enc setBuffer:buf_pos3d offset:0 atIndex:10];
                    [enc setBytes:&no_mrope length:4 atIndex:11];
                    [enc setBytes:&rope_delta length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(5, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    uint32_t prev_blks = pos0 >> 2;
                    uint32_t new_blks  = (pos0 + M) >> 2;
                    if (new_blks > prev_blks) {
                        [enc setComputePipelineState:pso_b_qsa_cmp];
                        [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:0];
                        [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:1];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:2];
                        [enc setBytes:&prev_blks length:4 atIndex:3];
                        [enc setBytes:&theta length:4 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc setBytes:&rope_delta length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(new_blks - prev_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (new_blks > 512u) {
                        uint32_t stride = new_blks;
                        [enc setComputePipelineState:pso_b_qsa_score];
                        [enc setBuffer:buf_idx_iq offset:0 atIndex:0];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:1];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
                        [enc setBytes:&pos0 length:4 atIndex:3];
                        [enc setBytes:&stride length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(stride, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:pso_b_qsa_sel];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&pos0 length:4 atIndex:2];
                        [enc setBytes:&stride length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    if (kv_int8) {
                        [enc setComputePipelineState:pso_b_attn_sdpa_i8];
                        [enc setBuffer:buf_z offset:0 atIndex:0];
                        [enc setBuffer:buf_gate offset:0 atIndex:1];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:2];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:k_scale[i] offset:0 atIndex:4];
                        [enc setBuffer:v_scale[i] offset:0 atIndex:5];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:6];
                        [enc setBuffer:buf_conv_out offset:0 atIndex:7];
                        [enc setBytes:&pos0 length:4 atIndex:8];
                        [enc setBytes:&mseq length:4 atIndex:9];
                    } else {
                        [enc setComputePipelineState:pso_b_attn_sdpa];
                        [enc setBuffer:buf_z offset:0 atIndex:0];
                        [enc setBuffer:buf_gate offset:0 atIndex:1];
                        [enc setBuffer:k_cache[i] offset:0 atIndex:2];
                        [enc setBuffer:v_cache[i] offset:0 atIndex:3];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                        [enc setBuffer:buf_conv_out offset:0 atIndex:5];
                        [enc setBytes:&pos0 length:4 atIndex:6];
                        [enc setBytes:&mseq length:4 atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t n_ao = M * 4096u;
                    [enc setComputePipelineState:pso_cast_f16];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:0];
                    [enc setBuffer:buf_v_out_h offset:0 atIndex:1];
                    [enc setBytes:&n_ao length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n_ao, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    enc_qgemm_v(enc, buf_v_out_h, FA.o_proj, buf_hc, buf_hc_inj, M, 2);
                }

                // MLP HC
                enc_hc_v(enc, L.mlp_hc, M, true, -1);

                // Grouped Unique-Expert MoE Verify
                const auto& MO = L.mlp;
                [enc setComputePipelineState:pso_v_moe_router];
                [enc setBuffer:buf_v_x_h offset:0 atIndex:0];
                [enc setBuffer:MO.gate_bf16.buf offset:MO.gate_bf16.off atIndex:1];
                [enc setBuffer:MO.shared_expert_gate.w_buf offset:MO.shared_expert_gate.w_off atIndex:2];
                [enc setBuffer:MO.shared_expert_gate.s_buf offset:MO.shared_expert_gate.s_off atIndex:3];
                [enc setBuffer:MO.shared_expert_gate.b_buf offset:MO.shared_expert_gate.b_off atIndex:4];
                [enc setBuffer:buf_router_logits offset:0 atIndex:5];
                [enc setBuffer:buf_shared_w offset:0 atIndex:6];
                [enc setBytes:&M length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_b_moe_topk8];
                [enc setBuffer:buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_v_moe_grp];
                [enc setBuffer:buf_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_ver_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_ind_gu_c1 offset:0 atIndex:2];
                [enc setBuffer:buf_ind_gu offset:0 atIndex:3];
                [enc setBuffer:buf_ind_dn offset:0 atIndex:4];
                [enc setBytes:&M length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_v_moe_sh_gu];
                [enc setBuffer:buf_v_x_h offset:0 atIndex:0];
                [enc setBuffer:MO.shared_gate.w_buf offset:MO.shared_gate.w_off atIndex:1];
                [enc setBuffer:MO.shared_gate.s_buf offset:MO.shared_gate.s_off atIndex:2];
                [enc setBuffer:MO.shared_gate.b_buf offset:MO.shared_gate.b_off atIndex:3];
                [enc setBuffer:MO.shared_up.w_buf offset:MO.shared_up.w_off atIndex:4];
                [enc setBuffer:MO.shared_up.s_buf offset:MO.shared_up.s_off atIndex:5];
                [enc setBuffer:MO.shared_up.b_buf offset:MO.shared_up.b_off atIndex:6];
                [enc setBuffer:buf_moe_act offset:0 atIndex:7];
                [enc setBytes:&M length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Serial compute encoder guarantees memory visibility for buf_ind_gu_c1/gu/dn without splitting encoders!
                [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_v_moe_gu_c1_q4 : (weights.moe_bits == 6 ? pso_v_moe_gu_c1_q6 : pso_v_moe_gu_c1))];
                [enc setBuffer:buf_v_x_h offset:0 atIndex:0];
                [enc setBuffer:buf_ver_tiles offset:0 atIndex:1];
                [enc setBuffer:MO.switch_gate.w_buf offset:MO.switch_gate.w_off atIndex:2];
                [enc setBuffer:MO.switch_gate.s_buf offset:MO.switch_gate.s_off atIndex:3];
                [enc setBuffer:MO.switch_gate.b_buf offset:MO.switch_gate.b_off atIndex:4];
                [enc setBuffer:MO.switch_up.w_buf offset:MO.switch_up.w_off atIndex:5];
                [enc setBuffer:MO.switch_up.s_buf offset:MO.switch_up.s_off atIndex:6];
                [enc setBuffer:MO.switch_up.b_buf offset:MO.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_gu_c1 indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_v_moe_gu_q4 : (weights.moe_bits == 6 ? pso_v_moe_gu_q6 : pso_v_moe_gu))];
                [enc setBuffer:buf_v_x_h offset:0 atIndex:0];
                [enc setBuffer:buf_ver_tiles offset:0 atIndex:1];
                [enc setBuffer:MO.switch_gate.w_buf offset:MO.switch_gate.w_off atIndex:2];
                [enc setBuffer:MO.switch_gate.s_buf offset:MO.switch_gate.s_off atIndex:3];
                [enc setBuffer:MO.switch_gate.b_buf offset:MO.switch_gate.b_off atIndex:4];
                [enc setBuffer:MO.switch_up.w_buf offset:MO.switch_up.w_off atIndex:5];
                [enc setBuffer:MO.switch_up.s_buf offset:MO.switch_up.s_off atIndex:6];
                [enc setBuffer:MO.switch_up.b_buf offset:MO.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(weights.moe_bits == 4 ? pso_v_moe_dn_q4 : (weights.moe_bits == 6 ? pso_v_moe_dn_q6 : pso_v_moe_dn))];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_ver_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc setBuffer:MO.switch_down.w_buf offset:MO.switch_down.w_off atIndex:3];
                [enc setBuffer:MO.switch_down.s_buf offset:MO.switch_down.s_off atIndex:4];
                [enc setBuffer:MO.switch_down.b_buf offset:MO.switch_down.b_off atIndex:5];
                [enc setBuffer:buf_slot_out offset:0 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_v_moe_sh_dn_red];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_slot_out offset:0 atIndex:1];
                [enc setBuffer:buf_shared_w offset:0 atIndex:2];
                [enc setBuffer:MO.shared_down.w_buf offset:MO.shared_down.w_off atIndex:3];
                [enc setBuffer:MO.shared_down.s_buf offset:MO.shared_down.s_off atIndex:4];
                [enc setBuffer:MO.shared_down.b_buf offset:MO.shared_down.b_off atIndex:5];
                [enc setBuffer:buf_hc_inj offset:0 atIndex:6];
                [enc setBuffer:buf_hc offset:0 atIndex:7];
                [enc setBytes:&M length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Final HC mixer + Batched M<=8 LM Head (AMX32: reads 540 MB weights ONCE for all M tokens!)
            enc_hc_v(enc, weights.final_hc_mixer, M, false, -1);

            uint32_t V = (uint32_t)weights.cfg.vocab_size;
            uint32_t save_lg = save_logits ? 1u : 0u;
            uint32_t n_blks = (V + 31u) >> 5;
            [enc setComputePipelineState:(weights.lm_head_is_q6 ? pso_v_lm1_q6 : pso_v_lm1)];
            [enc setBuffer:buf_v_x_h offset:0 atIndex:0];
            [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
            [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
            [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
            [enc setBuffer:(save_logits ? buf_logits : buf_dummy) offset:0 atIndex:4];
            [enc setBuffer:buf_lm_val offset:0 atIndex:5];
            [enc setBuffer:buf_lm_idx offset:0 atIndex:6];
            [enc setBytes:&V length:4 atIndex:7];
            [enc setBytes:&M length:4 atIndex:8];
            [enc setBytes:&save_lg length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_v_lm2];
            [enc setBuffer:buf_lm_val offset:0 atIndex:0];
            [enc setBuffer:buf_lm_idx offset:0 atIndex:1];
            [enc setBuffer:buf_out_tok offset:0 atIndex:2];
            [enc setBuffer:buf_out_val offset:0 atIndex:3];
            [enc setBytes:&n_blks length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal verify CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
    }

    // Commits exact n_accept (1..M) tokens into PLE conv, all 30 DeltaNet states, and DFlash 2 KV ring —
    // AND optionally fuses the NEXT round's DFlash 2 GPU draft into the SAME command buffer (saves 1 CPU-GPU sync/round)!
    void commit_verify_state(uint32_t n_accept, const int32_t* accepted_block, uint32_t pos0, int32_t next_draft_anchor = -1) {
        // Advance CPU PLE n-gram history by exact accepted_block[0..n_accept-1]
        int64_t h[2];
        ple.get_hist(h);
        for (uint32_t m = 0; m < n_accept; ++m) {
            h[0] = h[1];
            h[1] = (int64_t)accepted_block[m];
        }
        ple.set_hist(h);

        uint32_t next_pos = pos0 + n_accept;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            // Concurrent encoder: all 30 linear layers + PLE conv commit are 100% independent (~0.16ms total!)
            id<MTLComputeCommandEncoder> conc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            [conc setComputePipelineState:pso_v_ple_commit];
            [conc setBuffer:ple_conv_state offset:0 atIndex:0];
            [conc setBuffer:buf_ple_ver_nv offset:0 atIndex:1];
            [conc setBytes:&n_accept length:4 atIndex:2];
            [conc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                if (!weights.layers[i].is_linear) continue;
                [conc setComputePipelineState:pso_v_dn_commit_conv];
                [conc setBuffer:dn_conv_state[i] offset:0 atIndex:0];
                [conc setBuffer:buf_dn_ver_qkv[i] offset:0 atIndex:1];
                [conc setBytes:&n_accept length:4 atIndex:2];
                [conc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [conc setComputePipelineState:pso_v_dn_commit_rec];
                [conc setBuffer:buf_dn_ver_conv[i] offset:0 atIndex:0];
                [conc setBuffer:buf_dn_ver_ab[i] offset:0 atIndex:1];
                [conc setBuffer:dn_rec_state[i] offset:0 atIndex:2];
                [conc setBytes:&n_accept length:4 atIndex:3];
                [conc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [conc endEncoding];

            // Commit accepted target hidden-state taps to DFlash 2 KV ring (+ fuse next round's draft!) in the SAME CB!
            if (dflash.is_loaded()) {
                id<MTLComputeCommandEncoder> df_enc = [cb computeCommandEncoder];
                dflash.encode_commit_taps(df_enc, buf_df_taps, n_accept, pos0);
                if (next_draft_anchor >= 0) {
                    dflash.encode_draft_gpu(df_enc, next_draft_anchor, next_pos, weights.embed_tokens, weights.lm_head,
                                            buf_logits, buf_lm_val, buf_lm_idx);
                }
                [df_enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal commit CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
        seq_pos = next_pos;
        if (dflash.is_loaded() && next_draft_anchor >= 0) {
            draft_ready = true;
            draft_ready_anchor = next_draft_anchor;
            draft_ready_pos = next_pos;
        } else {
            draft_ready = false;
        }
    }

    // Build normalized target distribution on row m of buf_logits (using exact SamplingParams)
    void build_target_dist(uint32_t m, const SamplingParams& s,
                           std::vector<std::pair<float, int32_t>>& dist_out) {
        const int V = weights.cfg.vocab_size;
        const float* lg = (const float*)[buf_logits contents] + (size_t)m * V;
        const float max_l = ((const float*)[buf_out_val contents])[m];
        const float inv_t = 1.0f / s.temperature;
        const float cutoff = max_l - 20.0f * s.temperature;

        dist_out.clear();
        for (int i = 0; i < V; ++i) {
            if (lg[i] >= cutoff) dist_out.emplace_back(lg[i], i);
        }
        if (dist_out.empty()) {
            dist_out.emplace_back(1.0f, (int32_t)((const uint32_t*)[buf_out_tok contents])[m]);
            return;
        }
        int k = (s.top_k > 0 && s.top_k < (int)dist_out.size()) ? s.top_k : (int)dist_out.size();
        if (k < (int)dist_out.size()) {
            std::nth_element(dist_out.begin(), dist_out.begin() + k, dist_out.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            dist_out.resize((size_t)k);
        }
        std::sort(dist_out.begin(), dist_out.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_v = dist_out[0].first;
        double sum = 0.0;
        for (auto& p : dist_out) {
            float pr = std::exp((p.first - max_v) * inv_t);
            p.first = pr;
            sum += pr;
        }
        if (s.top_p > 0.0f && s.top_p < 1.0f && dist_out.size() > 1) {
            double cum = 0.0;
            double thresh = (double)s.top_p * sum;
            size_t keep = 0;
            for (; keep < dist_out.size(); ++keep) {
                cum += dist_out[keep].first;
                if (cum >= thresh) { ++keep; break; }
            }
            if (keep > 0 && keep < dist_out.size()) {
                dist_out.resize(keep);
                sum = cum;
            }
        }
        float inv_sum = (float)(1.0 / std::max(sum, 1e-12));
        for (auto& p : dist_out) p.first *= inv_sum;
    }

    int run_spec_step(int32_t anchor_tok, int max_emit, std::vector<int32_t>& out_tokens,
                      double* ple_ms_out, const SamplingParams& sampling) {
        out_tokens.clear();
        if (!dflash.is_loaded() || max_emit <= 1 || (int)seq_pos + 2 >= max_ctx) {
            int32_t t = run_decode_m1(anchor_tok, ple_ms_out, sampling, true);
            out_tokens.push_back(t);
            return 0;
        }

        static uint32_t blk_lim = []() -> uint32_t {
            const char* e = getenv("QWEN4_BLOCK");
            if (!e) return DFlash2Drafter::BLOCK;
            int v = std::atoi(e);
            return (uint32_t)std::clamp(v, 2, (int)DFlash2Drafter::BLOCK);
        }();

        uint32_t pos0 = seq_pos;
        uint32_t M = (uint32_t)std::min<int>({(int)blk_lim, max_emit, max_ctx - (int)seq_pos});
        if (M <= 1) {
            int32_t t = run_decode_m1(anchor_tok, ple_ms_out, sampling, true);
            out_tokens.push_back(t);
            return 0;
        }

        // 1. Run DFlash 2 5-layer GPU draft + lm_head Top-16 (SKIPPED if already fused into previous commit CB!)
        double td0 = now_ms();
        if (!(draft_ready && draft_ready_anchor == anchor_tok && draft_ready_pos == pos0)) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                dflash.encode_draft_gpu(enc, anchor_tok, pos0, weights.embed_tokens, weights.lm_head,
                                        buf_logits, buf_lm_val, buf_lm_idx);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        draft_ready = false;
        double draft_ms = now_ms() - td0;

        int32_t draft_toks[DFlash2Drafter::N_PRED];
        uint32_t cand_ids[DFlash2Drafter::N_PRED][DFlash2Drafter::TOP_K];
        float q_probs[DFlash2Drafter::N_PRED][DFlash2Drafter::TOP_K];
        if (sampling.seed != 0) rng.seed(sampling.seed + pos0 * 2654435761ULL);
        dflash.select_draft_path(anchor_tok, sampling, rng, draft_toks, cand_ids, q_probs);

        int32_t block[DFlash2Drafter::BLOCK];
        block[0] = anchor_tok;
        for (uint32_t j = 1; j < M; ++j) block[j] = draft_toks[j - 1];

        // 2. Run Target Model Verify on block[0..M-1]
        double tv0 = now_ms();
        const bool greedy = (sampling.temperature <= 0.0f);
        run_verify_block(block, M, ple_ms_out, !greedy);
        double ver_ms = now_ms() - tv0;

        // 3. Exact Verification (100% lossless!)
        int n_draft_acc = 0;
        int32_t bonus_tok = 0;
        if (greedy) {
            const uint32_t* tgt = (const uint32_t*)[buf_out_tok contents];
            for (uint32_t j = 0; j + 1 < M; ++j) {
                int32_t t_j = (int32_t)tgt[j];
                if (t_j == block[j + 1]) {
                    out_tokens.push_back(t_j);
                    n_draft_acc++;
                } else {
                    bonus_tok = t_j;
                    out_tokens.push_back(bonus_tok);
                    goto do_commit;
                }
            }
            // All M-1 drafts matched! Emit bonus token from position M-1!
            bonus_tok = (int32_t)tgt[M - 1];
            out_tokens.push_back(bonus_tok);
        } else {
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            for (uint32_t j = 0; j + 1 < M; ++j) {
                build_target_dist(j, sampling, samp_buf);
                int32_t d_tok = block[j + 1];
                float p_d = 0.0f;
                for (const auto& kv : samp_buf) {
                    if (kv.second == d_tok) { p_d = kv.first; break; }
                }
                float q_d = 0.0f;
                for (uint32_t c = 0; c < DFlash2Drafter::TOP_K; ++c) {
                    if ((int32_t)cand_ids[j][c] == d_tok) { q_d = q_probs[j][c]; break; }
                }
                if (q_d > 0.0f && u01(rng) * q_d < p_d) {
                    out_tokens.push_back(d_tok);
                    n_draft_acc++;
                } else {
                    // Sample from residual (p - q)_+
                    double rsum = 0.0;
                    for (auto& kv : samp_buf) {
                        float qv = 0.0f;
                        for (uint32_t c = 0; c < DFlash2Drafter::TOP_K; ++c) {
                            if ((int32_t)cand_ids[j][c] == kv.second) { qv = q_probs[j][c]; break; }
                        }
                        kv.first = std::max(0.0f, kv.first - qv);
                        rsum += kv.first;
                    }
                    if (rsum > 1e-12) {
                        double r = u01(rng) * rsum, cum = 0.0;
                        bonus_tok = samp_buf.back().second;
                        for (const auto& kv : samp_buf) {
                            cum += kv.first;
                            if (r <= cum) { bonus_tok = kv.second; break; }
                        }
                    } else {
                        bonus_tok = (int32_t)((const uint32_t*)[buf_out_tok contents])[j];
                    }
                    out_tokens.push_back(bonus_tok);
                    goto do_commit;
                }
            }
            // All M-1 drafts accepted -> sample bonus token from row M-1
            build_target_dist(M - 1, sampling, samp_buf);
            double r = u01(rng), cum = 0.0;
            bonus_tok = samp_buf.back().second;
            for (const auto& kv : samp_buf) {
                cum += kv.first;
                if (r <= cum) { bonus_tok = kv.second; break; }
            }
            out_tokens.push_back(bonus_tok);
        }

    do_commit:
        double tc0 = now_ms();
        uint32_t n_commit = (uint32_t)(n_draft_acc + 1); // rows 0..n_draft_acc in block
        bool is_stop = (bonus_tok == weights.cfg.eos_token_id || bonus_tok == 151645 || bonus_tok == 151643);
        bool fuse_next = !is_stop && ((int)out_tokens.size() + 1 < max_emit) && ((int)(pos0 + n_commit) + 2 < max_ctx);
        commit_verify_state(n_commit, block, pos0, fuse_next ? bonus_tok : -1);
        double com_ms = now_ms() - tc0;

        static int spec_dbg = 0;
        if (getenv("QWEN4_TIMING") && ++spec_dbg <= 20) {
            fprintf(stderr, "[spec %2d] M=%u acc=%d (+1=%u tok) | draft=%.2fms ver=%.2fms com=%.2fms tot=%.2fms (%.1f tok/s)\n",
                    spec_dbg, M, n_draft_acc, n_commit, draft_ms, ver_ms, com_ms,
                    draft_ms + ver_ms + com_ms, n_commit * 1000.0 / (draft_ms + ver_ms + com_ms));
        }
        return n_draft_acc;
    }

    int32_t run_decode_m1(int32_t tok_id, double* ple_ms_out, const SamplingParams& sampling = {}, bool need_logits = true) {
        // Overlap CPU PLE lookup with Metal command-buffer encoding (Basalt #1422 pattern)!
        dispatch_group_t ple_grp = dispatch_group_create();
        __block double ple_dur = 0.0;
        float* ple_dst = (float*)[buf_ple_emb contents];
        PLENgramStreamer* ple_ptr = &ple;
        dispatch_group_async(ple_grp, ple_q, ^{
            double tp0 = now_ms();
            ple_ptr->lookup_token((int64_t)tok_id, ple_dst);
            ple_dur = now_ms() - tp0;
        });

        uint32_t pos = seq_pos;
        draft_ready = false;
        uint32_t tid_u = (uint32_t)tok_id;
        uint32_t D = 2048, hc_cnt = 4;

        double t_enc0 = now_ms();
        double gpu_ms = 0.0, enc_ms = 0.0, wait_ms = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_hc offset:0 atIndex:3];
            [enc setBytes:&tid_u length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&hc_cnt length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                const auto& L = weights.layers[i];
                if (L.ple.present) enc_ple_m1(enc, L.ple, false);

                enc_hc_m1(enc, L.attn_hc, true, false);
                if (dflash.is_loaded()) {
                    int tslot = dflash_tap_slot(i);
                    if (tslot >= 0) {
                        uint32_t ts = (uint32_t)tslot;
                        [enc setComputePipelineState:pso_v_tap_m1];
                        [enc setBuffer:buf_x_h offset:0 atIndex:0];
                        [enc setBuffer:buf_df_taps offset:0 atIndex:1];
                        [enc setBytes:&ts length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                if (L.is_linear) enc_linear_attn_m1(enc, i, false);
                else             enc_full_attn_m1(enc, i, pos, false);

                enc_hc_m1(enc, L.mlp_hc, true, false);
                enc_moe_m1(enc, L.mlp, false);
            }

            if (dflash.is_loaded()) {
                dflash.encode_commit_taps(enc, buf_df_taps, 1, pos);
            }

            if (need_logits) {
                enc_hc_m1(enc, weights.final_hc_mixer, false, false);
                enc_lm_head_m1(enc, sampling.temperature > 0.0f, false);
            }

            [enc endEncoding];
            // Wait for overlapped CPU PLE lookup right before submitting GPU command buffer
            dispatch_group_wait(ple_grp, DISPATCH_TIME_FOREVER);
            if (ple_ms_out) *ple_ms_out += ple_dur;

            double t_com = now_ms();
            enc_ms = t_com - t_enc0;
            [cb commit];
            [cb waitUntilCompleted];
            double t_done = now_ms();
            wait_ms = t_done - t_com;
            gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal decode CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
        static int dbg_cnt = 0;
        if (getenv("QWEN4_TIMING") && ++dbg_cnt <= 25 && dbg_cnt >= 16) {
            fprintf(stderr, "[step %2d] enc=%.3fms gpu=%.3fms wait=%.3fms total=%.3fms (%.1f tok/s)\n",
                    dbg_cnt, enc_ms, gpu_ms, wait_ms, enc_ms + wait_ms, 1000.0 / (enc_ms + wait_ms));
        }
        seq_pos++;
        if (!need_logits) return 0;
        return sample_from_logits(sampling);
    }

    BenchProfile run_profile_m1(int32_t tok_id) {
        BenchProfile prof{};
        double tp0 = now_ms();
        ple.lookup_token((int64_t)tok_id, (float*)[buf_ple_emb contents]);
        prof.ple_cpu_ms = now_ms() - tp0;

        auto time_gpu_ms = [&](auto fn) -> double {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            }
        };

        uint32_t pos = seq_pos;
        draft_ready = false;
        uint32_t tid_u = (uint32_t)tok_id;
        uint32_t D = 2048, hc_cnt = 4;

        time_gpu_ms([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_hc offset:0 atIndex:3];
            [enc setBytes:&tid_u length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&hc_cnt length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            const auto& L = weights.layers[i];
            if (L.ple.present) prof.ple_ms += time_gpu_ms([&](auto e) { enc_ple_m1(e, L.ple); });
            prof.hc_ms += time_gpu_ms([&](auto e) { enc_hc_m1(e, L.attn_hc, true); });
            if (L.is_linear) prof.linear_attn_ms += time_gpu_ms([&](auto e) { enc_linear_attn_m1(e, i); });
            else             prof.full_attn_ms   += time_gpu_ms([&](auto e) { enc_full_attn_m1(e, i, pos); });
            prof.hc_ms  += time_gpu_ms([&](auto e) { enc_hc_m1(e, L.mlp_hc, true); });
            prof.moe_ms += time_gpu_ms([&](auto e) { enc_moe_m1(e, L.mlp); });
        }
        prof.hc_ms += time_gpu_ms([&](auto e) { enc_hc_m1(e, weights.final_hc_mixer, false); });
        prof.lm_head_ms += time_gpu_ms([&](auto e) { enc_lm_head_m1(e); });
        prof.total_ms = prof.hc_ms + prof.linear_attn_ms + prof.full_attn_ms + prof.moe_ms + prof.ple_ms + prof.lm_head_ms;
        seq_pos++;
        return prof;
    }
};

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() { delete impl_; }

bool Qwen4Engine::load(const std::string& model_dir, int max_ctx, bool warm_pages,
                       bool lock_core, bool ple_ram, bool kv_int8,
                       const std::string& dflash_dir, const std::string& kernel_dir,
                       int prefill_bound_ms, double keep_alive_sec) {
    impl_->max_ctx = max_ctx;
    impl_->ple_ram = ple_ram;
    impl_->kv_int8 = kv_int8;
    impl_->prefill_bound_ms = prefill_bound_ms;
    impl_->adaptive_batch = MAX_BATCH;
    impl_->ple_q = dispatch_queue_create("baremetal.qwen4.ple", DISPATCH_QUEUE_SERIAL);
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        fprintf(stderr, "No Metal GPU device available!\n");
        return false;
    }
    impl_->queue = [impl_->device newCommandQueue];

    double t0 = now_ms();
    if (!impl_->compile_kernels(kernel_dir)) return false;
    double t_k = now_ms() - t0;

    double t1 = now_ms();
    if (!impl_->tokenizer.load(model_dir)) {
        fprintf(stderr, "Failed to load tokenizer from %s\n", model_dir.c_str());
        return false;
    }
    double t_tok = now_ms() - t1;

    double t2 = now_ms();
    if (!impl_->weights.load(model_dir, impl_->device, warm_pages, lock_core)) {
        fprintf(stderr, "Failed to load weights from %s\n", model_dir.c_str());
        return false;
    }
    double t_w = now_ms() - t2;

    const auto& c = impl_->weights.cfg;
    impl_->ple.init_multipliers(c.vocab_size, 0, c.ple_seed, c.eos_token_id);
    std::string ple_prefix = impl_->weights.model_prefix + ".layers." + std::to_string(c.ple_layer_idx) + ".ple";
    if (!impl_->ple.open_from_safetensors(model_dir, ple_prefix, impl_->weights.weight_map)) {
        fprintf(stderr, "Failed to initialize PLE n-gram streamer!\n");
        return false;
    }
    if (ple_ram) {
        double tp0 = now_ms();
        impl_->ple.enable_ram_mode();
        fprintf(stderr, "[qwen4flash] Pre-warmed %.2f GB PLE tables into RAM in %.0fms (--ple-io ram)\n",
                impl_->ple.total_bytes() / 1e9, now_ms() - tp0);
    }

    impl_->alloc_states();

    if (!dflash_dir.empty()) {
        double td0 = now_ms();
        if (!impl_->dflash.load(dflash_dir, impl_->device, impl_->queue, impl_->library)) {
            fprintf(stderr, "[qwen4flash] Warning: failed to load DFlash 2 drafter from %s (running standard M=1)\n",
                    dflash_dir.c_str());
        } else {
            fprintf(stderr, "[qwen4flash] DFlash 2 drafter ready in %.0fms\n", now_ms() - td0);
        }
    }

    if (keep_alive_sec > 0.0 && impl_->residency.init(impl_->device, impl_->queue, keep_alive_sec)) {
        std::vector<id<MTLBuffer>> rbufs;
        rbufs.reserve(impl_->weights.shards.size() + impl_->weights.extra_bufs.size());
        for (const auto& s : impl_->weights.shards) if (s.mtl_buf) rbufs.push_back(s.mtl_buf);
        for (id<MTLBuffer> eb : impl_->weights.extra_bufs) if (eb) rbufs.push_back(eb);
        impl_->residency.add_buffers(rbufs);
    }

    impl_->vision.probe(impl_->device, impl_->queue, model_dir);

    const char* quant_str =
        (impl_->weights.moe_bits == 4 && impl_->weights.lm_head_is_q6) ? "oQ4e (Q4-MoE/Q6-LM/Q8-dense)" :
        (impl_->weights.moe_bits == 4) ? "Q4-MoE/Q8-dense" :
        (impl_->weights.moe_bits == 6 && impl_->weights.lm_head_is_q6) ? "oQ6e (Q6-MoE/Q6-LM/Q8-dense)" :
        (impl_->weights.moe_bits == 6) ? "oQ6e (Q6-MoE/Q8-dense)" :
        "8-bit";
    fprintf(stderr, "[baremetal/qwen4] GPU: %s | %s (%.2f GB) | PLE: Q%d-%s | KV: %s | Spec: %s | Vision: %s | Residency: %s\n",
            [[impl_->device name] UTF8String], quant_str, impl_->weights.core_weight_bytes / 1e9,
            impl_->ple.bits(),
            ple_ram ? "RAM" : "mmap+512K", kv_int8 ? "int8" : "fp16",
            impl_->dflash.is_loaded() ? "DFlash2 (block=8)" : "off",
            impl_->vision.is_available() ? "ViT-27L (lazy)" : "off",
            impl_->residency.active() ? "MTLResidencySet" : "off");
    fprintf(stderr, "[baremetal/qwen4] Loaded in %.2fs (metal=%.0fms, tok=%.0fms, weights=%.0fms) | max_ctx=%d | prefill_bound=%dms\n",
            (now_ms() - t0) / 1000.0, t_k, t_tok, t_w, max_ctx, prefill_bound_ms);
    return true;
}

void Qwen4Engine::reset() { impl_->reset_states(); }
void Qwen4Engine::clear_prefix_cache() { impl_->clear_checkpoints(); }
const Qwen4Config& Qwen4Engine::config() const { return impl_->weights.cfg; }
const QwenTokenizer& Qwen4Engine::tokenizer() const { return impl_->tokenizer; }
uint64_t Qwen4Engine::core_weight_bytes() const { return impl_->weights.core_weight_bytes; }
uint64_t Qwen4Engine::residency_bytes() const { return impl_->residency.resident_bytes(); }
bool Qwen4Engine::residency_active() const { return impl_->residency.active(); }
uint64_t Qwen4Engine::ple_hits() const { return impl_->ple.hits(); }
uint64_t Qwen4Engine::ple_misses() const { return impl_->ple.misses(); }
int Qwen4Engine::current_pos() const { return (int)impl_->seq_pos; }
int Qwen4Engine::max_ctx() const { return impl_->max_ctx; }
bool Qwen4Engine::has_dflash() const { return impl_->dflash.is_loaded(); }
bool Qwen4Engine::supports_vision() const { return impl_->vision.is_available(); }

PrefillResult Qwen4Engine::prefill_multimodal(const std::vector<int32_t>& tokens,
                                              const std::vector<ImageData>& images,
                                              const SamplingParams& sampling)
{
    if (images.empty() || !impl_->vision.is_available()) {
        return prefill_cached(tokens, {}, sampling);
    }

    PrefillResult res{};
    impl_->residency.use();

    // 1. Encode all images via native Metal ViT
    double tv0 = now_ms();
    std::vector<EncodedImage> enc_imgs;
    enc_imgs.reserve(images.size());
    size_t total_vis_tokens = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        EncodedImage ei;
        std::string err;
        if (!impl_->vision.encode_image(images[i].bytes.data(), images[i].bytes.size(), ei, &err)) {
            fprintf(stderr, "[baremetal/vision] Image %zu encode failed: %s\n", i, err.c_str());
            return prefill_cached(tokens, {}, sampling);
        }
        total_vis_tokens += (size_t)ei.num_tokens;
        enc_imgs.push_back(std::move(ei));
    }
    res.vision_ms = now_ms() - tv0;

    // 2. Concatenate vision embeddings into a single Metal buffer [total_vis_tokens, 2048]
    const int D = impl_->weights.cfg.hidden_size; // 2048
    id<MTLBuffer> buf_vis_all = [impl_->device newBufferWithLength:(total_vis_tokens * (size_t)D * sizeof(float))
                                                           options:MTLResourceStorageModeShared];
    float* vis_dst = (float*)[buf_vis_all contents];
    std::vector<int32_t> img_vis_offsets(enc_imgs.size(), 0);
    int32_t vcursor = 0;
    for (size_t i = 0; i < enc_imgs.size(); ++i) {
        img_vis_offsets[i] = vcursor;
        std::memcpy(vis_dst + (size_t)vcursor * D, enc_imgs[i].embeddings.data(),
                    enc_imgs[i].embeddings.size() * sizeof(float));
        vcursor += enc_imgs[i].num_tokens;
    }

    // 3. Expand <|image_pad|> (248056) placeholders & build exact Qwen4 3D M-RoPE positions
    static constexpr int32_t IMAGE_PAD_ID = 248056;
    std::vector<int32_t> exp_tokens;
    std::vector<int32_t> vis_idx;
    std::vector<int32_t> pos3d; // flat [len, 4]: (t, h, w, 0)
    exp_tokens.reserve(tokens.size() + total_vis_tokens);
    vis_idx.reserve(tokens.size() + total_vis_tokens);
    pos3d.reserve((tokens.size() + total_vis_tokens) * 4);

    int32_t cur_pos = 0;
    size_t img_i = 0;
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        if (tokens[ti] == IMAGE_PAD_ID && img_i < enc_imgs.size()) {
            const auto& ei = enc_imgs[img_i];
            int32_t base_v = img_vis_offsets[img_i];
            int32_t local_v = 0;
            for (int hi = 0; hi < ei.merged_h; ++hi) {
                for (int wi = 0; wi < ei.merged_w; ++wi) {
                    exp_tokens.push_back(IMAGE_PAD_ID);
                    vis_idx.push_back(base_v + local_v++);
                    pos3d.push_back(cur_pos);
                    pos3d.push_back(cur_pos + hi);
                    pos3d.push_back(cur_pos + wi);
                    pos3d.push_back(0);
                }
            }
            cur_pos += std::max(ei.merged_h, ei.merged_w);
            ++img_i;
        } else {
            exp_tokens.push_back(tokens[ti]);
            vis_idx.push_back(-1);
            pos3d.push_back(cur_pos);
            pos3d.push_back(cur_pos);
            pos3d.push_back(cur_pos);
            pos3d.push_back(0);
            cur_pos += 1;
        }
    }

    // 4. Reset states, compute exact mrope_position_delta for subsequent decode/verify, and prefill chunks
    impl_->reset_states();
    impl_->clear_checkpoints();
    impl_->rope_delta = cur_pos - (int32_t)exp_tokens.size();

    double t0 = now_ms();
    double ple_acc = 0.0;
    int32_t next_tok = 0;
    size_t n = exp_tokens.size();
    for (size_t off = 0; off < n; ) {
        uint32_t cap = (impl_->prefill_bound_ms > 0) ? impl_->adaptive_batch : MAX_BATCH;
        uint32_t chunk = (uint32_t)std::min<size_t>(cap, n - off);
        bool last = (off + chunk >= n);
        double tc0 = now_ms();
        next_tok = impl_->run_batch_chunk(
            exp_tokens.data() + off, chunk, last, &ple_acc, sampling,
            buf_vis_all, vis_idx.data() + off, pos3d.data() + off * 4);
        double cms = now_ms() - tc0;
        if (impl_->prefill_bound_ms > 0 && chunk >= 64) {
            if (cms > impl_->prefill_bound_ms && impl_->adaptive_batch > 64) {
                impl_->adaptive_batch = std::max<uint32_t>(64, chunk / 2);
            } else if (cms < impl_->prefill_bound_ms * 0.4 && chunk == impl_->adaptive_batch && impl_->adaptive_batch < MAX_BATCH) {
                impl_->adaptive_batch = std::min<uint32_t>(MAX_BATCH, impl_->adaptive_batch * 2);
            }
        }
        off += chunk;
    }

    res.first_token = next_tok;
    res.cached_tokens = 0;
    res.computed_tokens = (int)n;
    res.expanded_prompt_tokens = (int)n;
    res.prefill_ms = now_ms() - t0;
    res.aux_ms = ple_acc;
    return res;
}

int32_t Qwen4Engine::prefill(const std::vector<int32_t>& tokens, double* prefill_ms_out, double* ple_ms_out) {
    if (tokens.empty()) return 0;
    impl_->residency.use();
    double t0 = now_ms();
    double ple_acc = 0.0;
    int32_t next_tok = 0;
    size_t n = tokens.size();
    if (n == 1) {
        next_tok = impl_->run_decode_m1(tokens[0], &ple_acc);
    } else {
        for (size_t off = 0; off < n; ) {
            uint32_t cap = (impl_->prefill_bound_ms > 0) ? impl_->adaptive_batch : MAX_BATCH;
            uint32_t chunk = (uint32_t)std::min<size_t>(cap, n - off);
            bool last = (off + chunk >= n);
            double tc0 = now_ms();
            next_tok = impl_->run_batch_chunk(tokens.data() + off, chunk, last, &ple_acc);
            double cms = now_ms() - tc0;
            if (impl_->prefill_bound_ms > 0 && chunk >= 64) {
                if (cms > impl_->prefill_bound_ms && impl_->adaptive_batch > 64) {
                    impl_->adaptive_batch = std::max<uint32_t>(64, chunk / 2);
                } else if (cms < impl_->prefill_bound_ms * 0.4 && chunk == impl_->adaptive_batch && impl_->adaptive_batch < MAX_BATCH) {
                    impl_->adaptive_batch = std::min<uint32_t>(MAX_BATCH, impl_->adaptive_batch * 2);
                }
            }
            off += chunk;
        }
    }
    if (prefill_ms_out) *prefill_ms_out = now_ms() - t0;
    if (ple_ms_out) *ple_ms_out = ple_acc;
    return next_tok;
}

PrefillResult Qwen4Engine::prefill_cached(const std::vector<int32_t>& tokens,
                                          const std::vector<int>& checkpoint_hints,
                                          const SamplingParams& sampling)
{
    PrefillResult res{};
    if (tokens.empty()) return res;
    impl_->residency.use();
    double t0 = now_ms();
    double ple_acc = 0.0;
    const size_t n = tokens.size();

    // Find longest exact matching prefix checkpoint strictly shorter than `tokens`
    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < impl_->checkpoints.size(); ++i) {
        const auto& cp = impl_->checkpoints[i];
        size_t clen = cp.tokens.size();
        if (clen > best_len && clen < n &&
            std::memcmp(cp.tokens.data(), tokens.data(), clen * sizeof(int32_t)) == 0) {
            best_len = clen;
            best_idx = (int)i;
        }
    }

    size_t cur = 0;
    if (best_idx >= 0) {
        impl_->restore_checkpoint(impl_->checkpoints[best_idx]);
        impl_->prune_checkpoints_above(best_len);
        cur = best_len;
        res.cached_tokens = (int)best_len;
    } else {
        impl_->reset_states();
        impl_->clear_checkpoints();
        cur = 0;
        res.cached_tokens = 0;
    }

    // Build sorted list of intermediate save points strictly inside (cur, n)
    std::vector<size_t> stops;
    for (int h : checkpoint_hints) {
        if (h > (int)cur && h < (int)n) stops.push_back((size_t)h);
    }
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    stops.push_back(n);

    int32_t next_tok = 0;
    for (size_t target : stops) {
        bool is_final = (target == n);
        while (cur < target) {
            size_t rem = target - cur;
            if (rem == 1) {
                next_tok = impl_->run_decode_m1(tokens[cur], &ple_acc, sampling, is_final);
                cur += 1;
            } else {
                uint32_t cap = (impl_->prefill_bound_ms > 0) ? impl_->adaptive_batch : MAX_BATCH;
                uint32_t chunk = (uint32_t)std::min<size_t>(cap, rem);
                bool need_lg = is_final && (cur + chunk == n);
                double tc0 = now_ms();
                next_tok = impl_->run_batch_chunk(tokens.data() + cur, chunk, need_lg, &ple_acc, sampling);
                double cms = now_ms() - tc0;
                if (impl_->prefill_bound_ms > 0 && chunk >= 64) {
                    if (cms > impl_->prefill_bound_ms && impl_->adaptive_batch > 64) {
                        impl_->adaptive_batch = std::max<uint32_t>(64, chunk / 2);
                    } else if (cms < impl_->prefill_bound_ms * 0.4 && chunk == impl_->adaptive_batch && impl_->adaptive_batch < MAX_BATCH) {
                        impl_->adaptive_batch = std::min<uint32_t>(MAX_BATCH, impl_->adaptive_batch * 2);
                    }
                }
                cur += chunk;
            }
        }
        if (!is_final) {
            impl_->save_checkpoint(tokens.data(), target);
        }
    }

    if (n - (size_t)res.cached_tokens >= 32) {
        impl_->save_checkpoint(tokens.data(), n);
    }

    res.first_token = next_tok;
    res.computed_tokens = (int)(n - (size_t)res.cached_tokens);
    res.prefill_ms = now_ms() - t0;
    res.aux_ms = ple_acc;
    return res;
}

int32_t Qwen4Engine::decode_step(int32_t tok_id, double* ple_ms_out, const SamplingParams& sampling) {
    impl_->residency.use();
    return impl_->run_decode_m1(tok_id, ple_ms_out, sampling, true);
}

int Qwen4Engine::decode_spec_step(int32_t anchor_tok, int max_emit, std::vector<int32_t>& out_tokens,
                                  double* ple_ms_out, const SamplingParams& sampling) {
    impl_->residency.use();
    return impl_->run_spec_step(anchor_tok, max_emit, out_tokens, ple_ms_out, sampling);
}

BenchProfile Qwen4Engine::profile_decode_step(int32_t tok_id) {
    return impl_->run_profile_m1(tok_id);
}

std::string Qwen4Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    GenStats* stats_out,
    const std::function<void(const std::string&)>& on_token)
{
    reset();
    GenStats st{};
    st.prompt_tokens = (int)prompt_ids.size();
    uint64_t h0 = impl_->ple.hits(), m0 = impl_->ple.misses();

    double ple_ms = 0.0;
    int32_t tok = prefill(prompt_ids, &st.prefill_ms, &ple_ms);

    std::string out;
    if (max_new_tokens <= 0) {
        if (stats_out) *stats_out = st;
        return out;
    }

    auto emit = [&](int32_t t) {
        std::string piece = impl_->tokenizer.decode_token(t);
        out += piece;
        if (on_token) on_token(piece);
    };

    if (tok == impl_->weights.cfg.eos_token_id || tok == impl_->weights.cfg.im_end_token_id) {
        if (stats_out) {
            st.ple_cpu_ms = ple_ms;
            st.ple_hits = impl_->ple.hits() - h0;
            st.ple_misses = impl_->ple.misses() - m0;
            *stats_out = st;
        }
        return out;
    }

    emit(tok);
    st.gen_tokens = 1;

    double td0 = now_ms();
    if (impl_->dflash.is_loaded()) {
        std::vector<int32_t> batch_toks;
        batch_toks.reserve(8);
        while (st.gen_tokens < max_new_tokens) {
            int rem = max_new_tokens - st.gen_tokens;
            int acc = decode_spec_step(tok, rem, batch_toks, &ple_ms);
            st.spec_steps++;
            st.spec_accepted += acc;
            bool stopped = false;
            for (int32_t nt : batch_toks) {
                if (nt == impl_->weights.cfg.eos_token_id || nt == impl_->weights.cfg.im_end_token_id) {
                    stopped = true;
                    break;
                }
                emit(nt);
                st.gen_tokens++;
                tok = nt;
                if (st.gen_tokens >= max_new_tokens) { stopped = true; break; }
            }
            if (stopped) break;
        }
    } else {
        for (int step = 1; step < max_new_tokens; ++step) {
            tok = decode_step(tok, &ple_ms);
            if (tok == impl_->weights.cfg.eos_token_id || tok == impl_->weights.cfg.im_end_token_id) break;
            emit(tok);
            st.gen_tokens++;
        }
    }
    st.decode_ms = now_ms() - td0;
    st.ple_cpu_ms = ple_ms;
    st.ple_hits = impl_->ple.hits() - h0;
    st.ple_misses = impl_->ple.misses() - m0;
    if (stats_out) *stats_out = st;
    return out;
}

class Qwen4Backend final : public baremetal::ModelEngine {
    Qwen4Engine eng_;

public:
    bool load(const baremetal::LoadOptions& opts) override {
        return eng_.load(opts.model_dir, opts.max_ctx, opts.warm_pages,
                         opts.lock_core, opts.ple_ram, opts.kv_int8,
                         opts.dflash_dir, opts.kernel_dir,
                         opts.prefill_bound_ms, opts.keep_alive_sec);
    }

    void reset() override { eng_.reset(); }
    void clear_prefix_cache() override { eng_.clear_prefix_cache(); }

    baremetal::EngineInfo info() const override {
        const auto& c = eng_.config();
        baremetal::EngineInfo out;
        out.arch = baremetal::ModelArch::Qwen4Moe;
        out.spec_mode = eng_.has_dflash() ? "dflash2" : "none";
        out.num_layers = c.num_layers;
        out.hidden_size = c.hidden_size;
        out.num_experts = c.num_experts;
        out.top_k = c.top_k;
        out.max_ctx = eng_.max_ctx();
        out.eos_token_id = c.eos_token_id;
        out.im_end_token_id = c.im_end_token_id;
        out.core_weight_bytes = eng_.core_weight_bytes();
        out.residency_bytes = eng_.residency_bytes();
        out.residency_active = eng_.residency_active();
        out.supports_vision = eng_.supports_vision();
        return out;
    }

    const baremetal::QwenTokenizer& tokenizer() const override { return eng_.tokenizer(); }
    int current_pos() const override { return eng_.current_pos(); }
    uint64_t aux_hits() const override { return eng_.ple_hits(); }
    uint64_t aux_misses() const override { return eng_.ple_misses(); }

    baremetal::PrefillResult prefill(const std::vector<int32_t>& tokens,
                                     const baremetal::SamplingParams& /*sampling*/) override {
        baremetal::PrefillResult res{};
        res.computed_tokens = (int)tokens.size();
        res.first_token = eng_.prefill(tokens, &res.prefill_ms, &res.aux_ms);
        return res;
    }

    baremetal::PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                            const std::vector<int>& checkpoint_hints,
                                            const baremetal::SamplingParams& sampling) override {
        return eng_.prefill_cached(tokens, checkpoint_hints, sampling);
    }

    baremetal::PrefillResult prefill_multimodal(const std::vector<int32_t>& tokens,
                                                const std::vector<baremetal::ImageData>& images,
                                                const baremetal::SamplingParams& sampling) override {
        return eng_.prefill_multimodal(tokens, images, sampling);
    }

    baremetal::StreamStats generate_stream(int32_t first_token,
                                           int max_new_tokens,
                                           int32_t eos_id,
                                           int32_t im_end_id,
                                           const baremetal::SamplingParams& sampling,
                                           const std::function<bool(int32_t)>& on_token,
                                           int /*mtp_k_override*/) override {
        baremetal::StreamStats st;
        int32_t cur = first_token;
        int max_ctx = eng_.max_ctx();
        if (eng_.has_dflash()) {
            std::vector<int32_t> batch_toks;
            batch_toks.reserve(8);
            while (st.generated_tokens < max_new_tokens && eng_.current_pos() < max_ctx - 2) {
                int rem = std::min(max_new_tokens - st.generated_tokens, max_ctx - 2 - eng_.current_pos());
                int acc = eng_.decode_spec_step(cur, rem, batch_toks, &st.aux_ms, sampling);
                st.spec_rounds++;
                st.spec_drafted += 7;
                st.spec_accepted += acc;
                bool keep_going = true;
                for (int32_t nt : batch_toks) {
                    cur = nt;
                    st.generated_tokens++;
                    if (nt == eos_id || nt == im_end_id) {
                        st.hit_eos = true;
                        keep_going = false;
                        break;
                    }
                    if (!on_token(nt)) {
                        keep_going = false;
                        break;
                    }
                    if (st.generated_tokens >= max_new_tokens) {
                        keep_going = false;
                        break;
                    }
                }
                if (!keep_going) break;
            }
        } else {
            while (st.generated_tokens < max_new_tokens && eng_.current_pos() < max_ctx - 2) {
                cur = eng_.decode_step(cur, &st.aux_ms, sampling);
                st.generated_tokens++;
                if (cur == eos_id || cur == im_end_id) {
                    st.hit_eos = true;
                    break;
                }
                if (!on_token(cur)) break;
            }
        }
        return st;
    }

    void warm_pipelines() override {
        auto warm_ids = eng_.tokenizer().encode(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
        int32_t ft = eng_.prefill(warm_ids);
        if (eng_.has_dflash()) {
            std::vector<int32_t> bt;
            eng_.decode_spec_step(ft, 8, bt);
        } else {
            for (int k = 0; k < 4; ++k) ft = eng_.decode_step(ft);
        }
        eng_.reset();
        eng_.clear_prefix_cache();
    }

    void profile_step(const std::vector<int32_t>& prompt_ids) override {
        eng_.reset();
        int32_t tok = eng_.prefill(prompt_ids);
        for (int i = 0; i < 3; ++i) tok = eng_.decode_step(tok);
        BenchProfile avg{};
        constexpr int N = 10;
        for (int i = 0; i < N; ++i) {
            auto p = eng_.profile_decode_step(tok);
            avg.hc_ms += p.hc_ms / N;
            avg.ple_ms += p.ple_ms / N;
            avg.linear_attn_ms += p.linear_attn_ms / N;
            avg.full_attn_ms += p.full_attn_ms / N;
            avg.moe_ms += p.moe_ms / N;
            avg.lm_head_ms += p.lm_head_ms / N;
            avg.ple_cpu_ms += p.ple_cpu_ms / N;
            avg.total_ms += p.total_ms / N;
        }
        printf("\n=== baremetal/qwen4 GPU Decode Profile (avg of %d steps, with sync overhead) ===\n", N);
        printf("  Hyper-Connections (81x): %6.3f ms (%4.1f%%)\n", avg.hc_ms, 100.0 * avg.hc_ms / avg.total_ms);
        printf("  Gated DeltaNet    (30x): %6.3f ms (%4.1f%%)\n", avg.linear_attn_ms, 100.0 * avg.linear_attn_ms / avg.total_ms);
        printf("  Full Attn + QSA   (10x): %6.3f ms (%4.1f%%)\n", avg.full_attn_ms, 100.0 * avg.full_attn_ms / avg.total_ms);
        printf("  MoE 8+1 Experts   (40x): %6.3f ms (%4.1f%%)\n", avg.moe_ms, 100.0 * avg.moe_ms / avg.total_ms);
        printf("  PLE GPU            (1x): %6.3f ms (%4.1f%%)\n", avg.ple_ms, 100.0 * avg.ple_ms / avg.total_ms);
        printf("  PLE CPU lookup     (1x): %6.3f ms (%4.1f%%)\n", avg.ple_cpu_ms, 100.0 * avg.ple_cpu_ms / avg.total_ms);
        printf("  LM Head + Argmax   (1x): %6.3f ms (%4.1f%%)\n", avg.lm_head_ms, 100.0 * avg.lm_head_ms / avg.total_ms);
        printf("  Sum (with syncs):        %6.3f ms\n", avg.total_ms);
    }
};

} // namespace baremetal::qwen4

namespace baremetal {
std::unique_ptr<ModelEngine> create_qwen4_engine() {
    return std::make_unique<qwen4::Qwen4Backend>();
}
} // namespace baremetal
