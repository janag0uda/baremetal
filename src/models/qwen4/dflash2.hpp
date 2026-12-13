#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "engine.hpp"
#include "../../core/json.hpp"
#include "weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace baremetal::qwen4 {
using baremetal::JsonValue;
using baremetal::JsonParser;
using baremetal::QwenTokenizer;
using baremetal::SamplingParams;
using baremetal::PrefillResult;

// Bare-Metal Apple M1 Ultra Metal 3.0 DFlash 2 Block-Diffusion Drafter
// Target: RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers, H=2048, FF=6144, 16Q/2KV, HD=128,
//         window=2048, block=8, conv_k=2, G=128, bilinear selector rank=256, top_k=16)
class DFlash2Drafter {
public:
    static constexpr uint32_t NUM_LAYERS = 5;
    static constexpr uint32_t H = 2048;
    static constexpr uint32_t FF = 6144;
    static constexpr uint32_t N_HEAD = 16;
    static constexpr uint32_t N_KV = 2;
    static constexpr uint32_t HD = 128;
    static constexpr uint32_t BLOCK = 8;
    static constexpr uint32_t N_PRED = BLOCK - 1; // 7 predicted slots
    static constexpr uint32_t WINDOW = 2048;
    static constexpr uint32_t CAP = WINDOW + 64;  // 2112 ring slots
    static constexpr uint32_t SEL_RANK = 256;
    static constexpr uint32_t TOP_K = 16;
    static constexpr uint32_t MASK_TOKEN_ID = 248077;
    static constexpr float ROPE_THETA = 10000000.0f;
    static constexpr float RMS_EPS = 1e-6f;
    static constexpr int TARGET_TAP_LAYERS[5] = {20, 24, 28, 32, 36}; // target_layer_ids [19,23,27,31,35] + 1

private:
    struct LayerW {
        id<MTLBuffer> input_norm = nil;      // [2048] half
        id<MTLBuffer> post_norm = nil;       // [2048] half
        id<MTLBuffer> attn_conv_base = nil;  // [2, 2, 2048] half
        id<MTLBuffer> attn_conv_proj = nil;  // [512, 2048] half
        id<MTLBuffer> mlp_conv_base = nil;   // [2, 2, 2048] half
        id<MTLBuffer> mlp_conv_proj = nil;   // [512, 2048] half
        id<MTLBuffer> q_proj = nil;          // [2048, 2048] half
        id<MTLBuffer> k_proj = nil;          // [256, 2048] half
        id<MTLBuffer> v_proj = nil;          // [256, 2048] half
        id<MTLBuffer> o_proj = nil;          // [2048, 2048] half
        id<MTLBuffer> q_norm = nil;          // [128] half
        id<MTLBuffer> k_norm = nil;          // [128] half
        id<MTLBuffer> gate_proj = nil;       // [6144, 2048] half
        id<MTLBuffer> up_proj = nil;         // [6144, 2048] half
        id<MTLBuffer> down_proj = nil;       // [2048, 6144] half
    };

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    bool loaded_ = false;
    uint32_t vocab_size_ = 248320;
    uint32_t min_pos_ = 0;

    // Weights
    id<MTLBuffer> fc_w_ = nil;          // [2048, 10240] half
    id<MTLBuffer> hidden_norm_ = nil;   // [2048] half
    id<MTLBuffer> final_norm_ = nil;    // [2048] half
    id<MTLBuffer> sel_hproj_ = nil;     // [256, 2048] half
    LayerW layers_[NUM_LAYERS];

    // Selector codebooks kept in host-accessible memory (2 x 248320 x 256 x 2B = 254 MB, only 16 rows/slot indexed!)
    std::vector<uint16_t> pred_cb_bf16_;
    std::vector<uint16_t> succ_cb_bf16_;

    // KV Ring Buffers (5 layers x 2 KV heads x 2112 slots x 128 dim x 2B = 10.8 MB total!)
    id<MTLBuffer> ring_k_[NUM_LAYERS] = {nil};
    id<MTLBuffer> ring_v_[NUM_LAYERS] = {nil};

    // Scratch buffers
    static constexpr uint32_t MAX_COMMIT = 2048;
    id<MTLBuffer> buf_ctx_f_ = nil;      // [MAX_COMMIT, 2048] float
    id<MTLBuffer> buf_ctx_h_ = nil;      // [MAX_COMMIT, 2048] half
    id<MTLBuffer> buf_ck_ = nil;         // [MAX_COMMIT, 256] float
    id<MTLBuffer> buf_cv_ = nil;         // [MAX_COMMIT, 256] float

    id<MTLBuffer> buf_toks_ = nil;       // [8] uint32 shared
    id<MTLBuffer> buf_x_ = nil;          // [8, 2048] float
    id<MTLBuffer> buf_xn_f_ = nil;       // [8, 2048] float
    id<MTLBuffer> buf_xn_h_ = nil;       // [8, 2048] half
    id<MTLBuffer> buf_dyn_ = nil;        // [8, 512] float
    id<MTLBuffer> buf_in_h_ = nil;       // [8, 2048] half
    id<MTLBuffer> buf_q_raw_ = nil;      // [8, 2048] float
    id<MTLBuffer> buf_k_raw_ = nil;      // [8, 256] float
    id<MTLBuffer> buf_v_raw_ = nil;      // [8, 256] float
    id<MTLBuffer> buf_q_rot_ = nil;      // [8, 2048] float
    id<MTLBuffer> buf_att_h_ = nil;      // [8, 2048] half
    id<MTLBuffer> buf_sub_ = nil;        // [8, 2048] float
    id<MTLBuffer> buf_g_ = nil;          // [8, 6144] float
    id<MTLBuffer> buf_u_ = nil;          // [8, 6144] float
    id<MTLBuffer> buf_mlp_h_ = nil;      // [8, 6144] half
    id<MTLBuffer> buf_pred_h_ = nil;     // [7, 2048] half
    id<MTLBuffer> buf_sel_h_ = nil;      // [7, 256] float shared
    id<MTLBuffer> buf_c_val_ = nil;      // [7, 4096] float
    id<MTLBuffer> buf_c_idx_ = nil;      // [7, 4096] uint32
    id<MTLBuffer> buf_top_val_ = nil;    // [7, 16] float shared
    id<MTLBuffer> buf_top_idx_ = nil;    // [7, 16] uint32 shared
    id<MTLBuffer> buf_dummy_ = nil;      // 64B

    // PSOs
    id<MTLComputePipelineState> pso_embed_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_gemm_ = nil;
    id<MTLComputePipelineState> pso_conv_prep_ = nil;
    id<MTLComputePipelineState> pso_conv_fin_ = nil;
    id<MTLComputePipelineState> pso_qk_rope_ = nil;
    id<MTLComputePipelineState> pso_attn_ = nil;
    id<MTLComputePipelineState> pso_swiglu_ = nil;
    id<MTLComputePipelineState> pso_lm1_ = nil;
    id<MTLComputePipelineState> pso_lm1_q6_ = nil;
    id<MTLComputePipelineState> pso_topk1_ = nil;
    id<MTLComputePipelineState> pso_topk2_ = nil;

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    static inline uint16_t f32_to_f16(float x) {
        __fp16 h = (__fp16)x;
        uint16_t u;
        std::memcpy(&u, &h, 2);
        return u;
    }

    id<MTLBuffer> upload_bf16_as_f16(const uint16_t* src, size_t n_elems) {
        size_t bytes = std::max<size_t>(n_elems * 2, 256);
        id<MTLBuffer> b = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) return nil;
        uint16_t* dst = (uint16_t*)[b contents];
        for (size_t i = 0; i < n_elems; ++i) {
            dst[i] = f32_to_f16(bf16_to_f32(src[i]));
        }
        return b;
    }

    id<MTLBuffer> alloc_priv(size_t bytes) {
        return [device_ newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate];
    }

    id<MTLBuffer> alloc_sh(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device_ newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) std::memset([b contents], 0, sz);
        return b;
    }

    void enc_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t x_off,
                  id<MTLBuffer> w, id<MTLBuffer> out, uint64_t out_off,
                  uint32_t N, uint32_t K, uint32_t M, uint32_t in_f32) {
        [enc setComputePipelineState:pso_gemm_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:out_off atIndex:2];
        [enc setBytes:&N length:4 atIndex:3];
        [enc setBytes:&K length:4 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&in_f32 length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3, (M + 7u) >> 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t x_off,
                     id<MTLBuffer> w, id<MTLBuffer> out_h, id<MTLBuffer> out_f,
                     uint32_t M, uint32_t write_f32) {
        float eps = RMS_EPS;
        [enc setComputePipelineState:pso_rmsnorm_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out_h offset:0 atIndex:2];
        [enc setBuffer:(out_f ? out_f : buf_dummy_) offset:0 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc setBytes:&write_f32 length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

public:
    bool is_loaded() const { return loaded_; }

    void reset() {
        min_pos_ = 0;
    }

    void set_min_pos(uint32_t p) { min_pos_ = p; }
    uint32_t min_pos() const { return min_pos_; }

    void save_rings(std::vector<uint8_t>& out, uint32_t& out_min_pos) const {
        out_min_pos = min_pos_;
        if (!loaded_) { out.clear(); return; }
        size_t one = [ring_k_[0] length];
        out.resize(NUM_LAYERS * 2 * one);
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            std::memcpy(out.data() + (2 * l + 0) * one, [ring_k_[l] contents], one);
            std::memcpy(out.data() + (2 * l + 1) * one, [ring_v_[l] contents], one);
        }
    }

    void restore_rings(const std::vector<uint8_t>& in, uint32_t saved_min_pos) {
        min_pos_ = saved_min_pos;
        if (!loaded_ || in.empty()) return;
        size_t one = [ring_k_[0] length];
        if (in.size() != NUM_LAYERS * 2 * one) return;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            std::memcpy([ring_k_[l] contents], in.data() + (2 * l + 0) * one, one);
            std::memcpy([ring_v_[l] contents], in.data() + (2 * l + 1) * one, one);
        }
    }

    bool load(const std::string& draft_dir, id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
        device_ = dev;
        queue_ = q;

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[DFlash2] Missing kernel %s\n", name); return nil; }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) fprintf(stderr, "[DFlash2] PSO error %s: %s\n", name, [[err localizedDescription] UTF8String]);
            return pso;
        };

        pso_embed_     = make_pso("df_embed_block_q8");
        pso_rmsnorm_   = make_pso("df_rmsnorm");
        pso_gemm_      = make_pso("df_gemm_f16");
        pso_conv_prep_ = make_pso("df_dyn_conv_prepare");
        pso_conv_fin_  = make_pso("df_dyn_conv_finish_add");
        pso_qk_rope_   = make_pso("df_qk_norm_rope_store");
        pso_attn_      = make_pso("df_gqa_window_attn");
        pso_swiglu_    = make_pso("df_swiglu_f16");
        pso_lm1_       = make_pso("lm_head_smallm_stage1_q8");
        pso_lm1_q6_    = make_pso("lm_head_smallm_stage1_q6");
        pso_topk1_     = make_pso("topk16_stage1");
        pso_topk2_     = make_pso("topk16_stage2");
        if (!pso_embed_ || !pso_rmsnorm_ || !pso_gemm_ || !pso_conv_prep_ || !pso_conv_fin_ ||
            !pso_qk_rope_ || !pso_attn_ || !pso_swiglu_ || !pso_lm1_ || !pso_lm1_q6_ || !pso_topk1_ || !pso_topk2_) {
            return false;
        }

        std::string sf_path = draft_dir + "/model.safetensors";
        int fd = open(sf_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[DFlash2] Failed to open %s\n", sf_path.c_str());
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); return false; }
        size_t fsz = (size_t)st.st_size;
        void* mapped = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) { close(fd); return false; }

        uint64_t hlen = 0;
        std::memcpy(&hlen, mapped, 8);
        JsonValue hdr = JsonParser::parse((const char*)mapped + 8, (size_t)hlen);
        const uint8_t* data_base = (const uint8_t*)mapped + 8 + hlen;

        auto load_f16 = [&](const std::string& name, size_t expected_elems) -> id<MTLBuffer> {
            auto it = hdr.obj.find(name);
            if (it == hdr.obj.end()) { fprintf(stderr, "[DFlash2] Missing tensor %s\n", name.c_str()); return nil; }
            const JsonValue& v = it->second;
            uint64_t s = (uint64_t)v["data_offsets"][0].as_int();
            uint64_t e = (uint64_t)v["data_offsets"][1].as_int();
            if ((e - s) != expected_elems * 2) {
                fprintf(stderr, "[DFlash2] Size mismatch %s: got %llu, want %zu\n",
                        name.c_str(), (unsigned long long)(e - s), expected_elems * 2);
                return nil;
            }
            return upload_bf16_as_f16((const uint16_t*)(data_base + s), expected_elems);
        };

        auto load_host_bf16 = [&](const std::string& name, std::vector<uint16_t>& dst) -> bool {
            auto it = hdr.obj.find(name);
            if (it == hdr.obj.end()) { fprintf(stderr, "[DFlash2] Missing tensor %s\n", name.c_str()); return false; }
            const JsonValue& v = it->second;
            uint64_t s = (uint64_t)v["data_offsets"][0].as_int();
            uint64_t e = (uint64_t)v["data_offsets"][1].as_int();
            dst.resize((e - s) / 2);
            std::memcpy(dst.data(), data_base + s, e - s);
            return true;
        };

        fc_w_        = load_f16("fc.weight", (size_t)H * (5 * H));
        hidden_norm_ = load_f16("hidden_norm.weight", H);
        final_norm_  = load_f16("norm.weight", H);
        sel_hproj_   = load_f16("candidate_selector.hidden_projection.weight", (size_t)SEL_RANK * H);
        bool ok = fc_w_ && hidden_norm_ && final_norm_ && sel_hproj_ &&
                  load_host_bf16("candidate_selector.predecessor_codebook", pred_cb_bf16_) &&
                  load_host_bf16("candidate_selector.successor_codebook", succ_cb_bf16_);

        for (uint32_t l = 0; ok && l < NUM_LAYERS; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            LayerW& L = layers_[l];
            L.input_norm     = load_f16(p + "input_layernorm.weight", H);
            L.post_norm      = load_f16(p + "post_attention_layernorm.weight", H);
            L.attn_conv_base = load_f16(p + "attention_conv.base_kernel", 4 * H);
            L.attn_conv_proj = load_f16(p + "attention_conv.kernel_projection.weight", 512 * H);
            L.mlp_conv_base  = load_f16(p + "mlp_conv.base_kernel", 4 * H);
            L.mlp_conv_proj  = load_f16(p + "mlp_conv.kernel_projection.weight", 512 * H);
            L.q_proj         = load_f16(p + "self_attn.q_proj.weight", (size_t)H * H);
            L.k_proj         = load_f16(p + "self_attn.k_proj.weight", (size_t)(N_KV * HD) * H);
            L.v_proj         = load_f16(p + "self_attn.v_proj.weight", (size_t)(N_KV * HD) * H);
            L.o_proj         = load_f16(p + "self_attn.o_proj.weight", (size_t)H * H);
            L.q_norm         = load_f16(p + "self_attn.q_norm.weight", HD);
            L.k_norm         = load_f16(p + "self_attn.k_norm.weight", HD);
            L.gate_proj      = load_f16(p + "mlp.gate_proj.weight", (size_t)FF * H);
            L.up_proj        = load_f16(p + "mlp.up_proj.weight", (size_t)FF * H);
            L.down_proj      = load_f16(p + "mlp.down_proj.weight", (size_t)H * FF);
            ok = L.input_norm && L.post_norm && L.attn_conv_base && L.attn_conv_proj &&
                 L.mlp_conv_base && L.mlp_conv_proj && L.q_proj && L.k_proj && L.v_proj &&
                 L.o_proj && L.q_norm && L.k_norm && L.gate_proj && L.up_proj && L.down_proj;
        }

        munmap(mapped, fsz);
        close(fd);
        if (!ok) return false;

        // Allocate ring buffers (Shared: 10.8 MB total so prefix checkpoints save/restore them in 0.5ms!) & scratch
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            ring_k_[l] = alloc_sh((size_t)N_KV * CAP * HD * sizeof(uint16_t));
            ring_v_[l] = alloc_sh((size_t)N_KV * CAP * HD * sizeof(uint16_t));
        }
        buf_ctx_f_   = alloc_priv((size_t)MAX_COMMIT * H * sizeof(float));
        buf_ctx_h_   = alloc_priv((size_t)MAX_COMMIT * H * sizeof(uint16_t));
        buf_ck_      = alloc_priv((size_t)MAX_COMMIT * (N_KV * HD) * sizeof(float));
        buf_cv_      = alloc_priv((size_t)MAX_COMMIT * (N_KV * HD) * sizeof(float));

        buf_toks_    = alloc_sh(BLOCK * sizeof(uint32_t));
        buf_x_       = alloc_priv(BLOCK * H * sizeof(float));
        buf_xn_f_    = alloc_priv(BLOCK * H * sizeof(float));
        buf_xn_h_    = alloc_priv(BLOCK * H * sizeof(uint16_t));
        buf_dyn_     = alloc_priv(BLOCK * 512 * sizeof(float));
        buf_in_h_    = alloc_priv(BLOCK * H * sizeof(uint16_t));
        buf_q_raw_   = alloc_priv(BLOCK * H * sizeof(float));
        buf_k_raw_   = alloc_priv(BLOCK * (N_KV * HD) * sizeof(float));
        buf_v_raw_   = alloc_priv(BLOCK * (N_KV * HD) * sizeof(float));
        buf_q_rot_   = alloc_priv(BLOCK * H * sizeof(float));
        buf_att_h_   = alloc_priv(BLOCK * H * sizeof(uint16_t));
        buf_sub_     = alloc_priv(BLOCK * H * sizeof(float));
        buf_g_       = alloc_priv(BLOCK * FF * sizeof(float));
        buf_u_       = alloc_priv(BLOCK * FF * sizeof(float));
        buf_mlp_h_   = alloc_priv(BLOCK * FF * sizeof(uint16_t));
        buf_pred_h_  = alloc_priv(N_PRED * H * sizeof(uint16_t));
        buf_sel_h_   = alloc_sh(N_PRED * SEL_RANK * sizeof(float));
        buf_c_val_   = alloc_priv(N_PRED * 4096 * sizeof(float));
        buf_c_idx_   = alloc_priv(N_PRED * 4096 * sizeof(uint32_t));
        buf_top_val_ = alloc_sh(N_PRED * TOP_K * sizeof(float));
        buf_top_idx_ = alloc_sh(N_PRED * TOP_K * sizeof(uint32_t));
        buf_dummy_   = alloc_sh(256);

        vocab_size_ = (uint32_t)(pred_cb_bf16_.size() / SEL_RANK);
        loaded_ = true;
        fprintf(stderr, "[DFlash2] Loaded 5-layer drafter (%u vocab, block=%u, window=%u, ~245 MB GPU FP16 + 254 MB codebooks)\n",
                vocab_size_, BLOCK, WINDOW);
        return true;
    }

    // Encode target-context KV commit into an existing serial MTLComputeCommandEncoder
    void encode_commit_taps(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> df_taps, uint32_t n_rows, uint32_t pos0) {
        if (!loaded_ || n_rows == 0) return;
        uint32_t n = std::min(n_rows, MAX_COMMIT);
        // 1. ctx = RMSNorm(fc @ taps[0..n-1], hidden_norm)
        enc_gemm(enc, df_taps, 0, fc_w_, buf_ctx_f_, 0, H, 5 * H, n, 1u);
        enc_rmsnorm(enc, buf_ctx_f_, 0, hidden_norm_, buf_ctx_h_, nil, n, 0u);

        // 2. For each draft layer, project K, V and store rotated K + V into ring buffer
        uint32_t cap = CAP;
        float theta = ROPE_THETA, eps = RMS_EPS;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const LayerW& L = layers_[l];
            enc_gemm(enc, buf_ctx_h_, 0, L.k_proj, buf_ck_, 0, N_KV * HD, H, n, 0u);
            enc_gemm(enc, buf_ctx_h_, 0, L.v_proj, buf_cv_, 0, N_KV * HD, H, n, 0u);

            [enc setComputePipelineState:pso_qk_rope_];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:0];
            [enc setBuffer:buf_ck_ offset:0 atIndex:1];
            [enc setBuffer:buf_cv_ offset:0 atIndex:2];
            [enc setBuffer:L.q_norm offset:0 atIndex:3];
            [enc setBuffer:L.k_norm offset:0 atIndex:4];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:5];
            [enc setBuffer:ring_k_[l] offset:0 atIndex:6];
            [enc setBuffer:ring_v_[l] offset:0 atIndex:7];
            [enc setBytes:&pos0 length:4 atIndex:8];
            [enc setBytes:&cap length:4 atIndex:9];
            [enc setBytes:&theta length:4 atIndex:10];
            [enc setBytes:&eps length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(2, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Run commit_taps standalone (used right after prompt prefill)
    void commit_taps_sync(id<MTLBuffer> df_taps, uint32_t n_rows, uint32_t pos0) {
        if (!loaded_ || n_rows == 0) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_commit_taps(enc, df_taps, n_rows, pos0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // Encode full 8-token DFlash 2 draft pass + target lm_head Top-16 + selector hidden_proj!
    void encode_draft_gpu(id<MTLComputeCommandEncoder> enc,
                          int32_t anchor_tok, uint32_t pos0,
                          const QTensor& target_embed, const QTensor& target_lm_head,
                          id<MTLBuffer> shared_logits_buf,
                          id<MTLBuffer> shared_lm_val, id<MTLBuffer> shared_lm_idx)
    {
        uint32_t* tptr = (uint32_t*)[buf_toks_ contents];
        tptr[0] = (uint32_t)anchor_tok;
        for (uint32_t m = 1; m < BLOCK; ++m) tptr[m] = MASK_TOKEN_ID;

        // 1. Embed [anchor, MASK x 7] -> buf_x_ [8, 2048]
        [enc setComputePipelineState:pso_embed_];
        [enc setBuffer:target_embed.w_buf offset:target_embed.w_off atIndex:0];
        [enc setBuffer:target_embed.s_buf offset:target_embed.s_off atIndex:1];
        [enc setBuffer:target_embed.b_buf offset:target_embed.b_off atIndex:2];
        [enc setBuffer:buf_toks_ offset:0 atIndex:3];
        [enc setBuffer:buf_x_ offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H, BLOCK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t B = BLOCK, win = WINDOW, cap = CAP, min_p = min_pos_;
        float theta = ROPE_THETA, eps = RMS_EPS;

        // 2. Five DFlash2 layers
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const LayerW& L = layers_[l];

            // --- Attention sublayer wrapped by grouped dynamic conv ---
            enc_rmsnorm(enc, buf_x_, 0, L.input_norm, buf_xn_h_, buf_xn_f_, B, 1u);
            enc_gemm(enc, buf_xn_h_, 0, L.attn_conv_proj, buf_dyn_, 0, 512, H, B, 0u);

            [enc setComputePipelineState:pso_conv_prep_];
            [enc setBuffer:buf_xn_f_ offset:0 atIndex:0];
            [enc setBuffer:buf_dyn_ offset:0 atIndex:1];
            [enc setBuffer:L.attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_in_h_ offset:0 atIndex:3];
            [enc setBytes:&B length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_gemm(enc, buf_in_h_, 0, L.q_proj, buf_q_raw_, 0, H, H, B, 0u);
            enc_gemm(enc, buf_in_h_, 0, L.k_proj, buf_k_raw_, 0, N_KV * HD, H, B, 0u);
            enc_gemm(enc, buf_in_h_, 0, L.v_proj, buf_v_raw_, 0, N_KV * HD, H, B, 0u);

            [enc setComputePipelineState:pso_qk_rope_];
            [enc setBuffer:buf_q_raw_ offset:0 atIndex:0];
            [enc setBuffer:buf_k_raw_ offset:0 atIndex:1];
            [enc setBuffer:buf_v_raw_ offset:0 atIndex:2];
            [enc setBuffer:L.q_norm offset:0 atIndex:3];
            [enc setBuffer:L.k_norm offset:0 atIndex:4];
            [enc setBuffer:buf_q_rot_ offset:0 atIndex:5];
            [enc setBuffer:ring_k_[l] offset:0 atIndex:6];
            [enc setBuffer:ring_v_[l] offset:0 atIndex:7];
            [enc setBytes:&pos0 length:4 atIndex:8];
            [enc setBytes:&cap length:4 atIndex:9];
            [enc setBytes:&theta length:4 atIndex:10];
            [enc setBytes:&eps length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(18, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_attn_];
            [enc setBuffer:buf_q_rot_ offset:0 atIndex:0];
            [enc setBuffer:ring_k_[l] offset:0 atIndex:1];
            [enc setBuffer:ring_v_[l] offset:0 atIndex:2];
            [enc setBuffer:buf_att_h_ offset:0 atIndex:3];
            [enc setBytes:&pos0 length:4 atIndex:4];
            [enc setBytes:&min_p length:4 atIndex:5];
            [enc setBytes:&win length:4 atIndex:6];
            [enc setBytes:&cap length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(N_HEAD, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_gemm(enc, buf_att_h_, 0, L.o_proj, buf_sub_, 0, H, H, B, 0u);

            [enc setComputePipelineState:pso_conv_fin_];
            [enc setBuffer:buf_sub_ offset:0 atIndex:0];
            [enc setBuffer:buf_dyn_ offset:0 atIndex:1];
            [enc setBuffer:L.attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_x_ offset:0 atIndex:3];
            [enc setBytes:&B length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // --- MLP sublayer wrapped by grouped dynamic conv ---
            enc_rmsnorm(enc, buf_x_, 0, L.post_norm, buf_xn_h_, buf_xn_f_, B, 1u);
            enc_gemm(enc, buf_xn_h_, 0, L.mlp_conv_proj, buf_dyn_, 0, 512, H, B, 0u);

            [enc setComputePipelineState:pso_conv_prep_];
            [enc setBuffer:buf_xn_f_ offset:0 atIndex:0];
            [enc setBuffer:buf_dyn_ offset:0 atIndex:1];
            [enc setBuffer:L.mlp_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_in_h_ offset:0 atIndex:3];
            [enc setBytes:&B length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_gemm(enc, buf_in_h_, 0, L.gate_proj, buf_g_, 0, FF, H, B, 0u);
            enc_gemm(enc, buf_in_h_, 0, L.up_proj,   buf_u_, 0, FF, H, B, 0u);

            uint32_t sw_tot = B * FF;
            [enc setComputePipelineState:pso_swiglu_];
            [enc setBuffer:buf_g_ offset:0 atIndex:0];
            [enc setBuffer:buf_u_ offset:0 atIndex:1];
            [enc setBuffer:buf_mlp_h_ offset:0 atIndex:2];
            [enc setBytes:&sw_tot length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(sw_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_gemm(enc, buf_mlp_h_, 0, L.down_proj, buf_sub_, 0, H, FF, B, 0u);

            [enc setComputePipelineState:pso_conv_fin_];
            [enc setBuffer:buf_sub_ offset:0 atIndex:0];
            [enc setBuffer:buf_dyn_ offset:0 atIndex:1];
            [enc setBuffer:L.mlp_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_x_ offset:0 atIndex:3];
            [enc setBytes:&B length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 3. Final RMSNorm on predicted slots 1..7 (offset 1 * 2048 * sizeof(float))
        enc_rmsnorm(enc, buf_x_, (uint64_t)H * sizeof(float), final_norm_, buf_pred_h_, nil, N_PRED, 0u);

        // 4. Selector hidden projection: [7, 2048] -> [7, 256]
        enc_gemm(enc, buf_pred_h_, 0, sel_hproj_, buf_sel_h_, 0, SEL_RANK, H, N_PRED, 0u);

        // 5. Target LM head (Q8 or Q6, weight read ONCE for all 7 rows!) + Top-16 candidate extraction!
        uint32_t V = vocab_size_;
        uint32_t M7 = N_PRED;
        uint32_t save_lg = 1u;
        uint32_t n_blks = (V + 31u) >> 5;
        [enc setComputePipelineState:(target_lm_head.bits == 6 ? pso_lm1_q6_ : pso_lm1_)];
        [enc setBuffer:buf_pred_h_ offset:0 atIndex:0];
        [enc setBuffer:target_lm_head.w_buf offset:target_lm_head.w_off atIndex:1];
        [enc setBuffer:target_lm_head.s_buf offset:target_lm_head.s_off atIndex:2];
        [enc setBuffer:target_lm_head.b_buf offset:target_lm_head.b_off atIndex:3];
        [enc setBuffer:shared_logits_buf offset:0 atIndex:4];
        [enc setBuffer:shared_lm_val offset:0 atIndex:5];
        [enc setBuffer:shared_lm_idx offset:0 atIndex:6];
        [enc setBytes:&V length:4 atIndex:7];
        [enc setBytes:&M7 length:4 atIndex:8];
        [enc setBytes:&save_lg length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_topk1_];
        [enc setBuffer:shared_logits_buf offset:0 atIndex:0];
        [enc setBuffer:buf_c_val_ offset:0 atIndex:1];
        [enc setBuffer:buf_c_idx_ offset:0 atIndex:2];
        [enc setBytes:&V length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, M7, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_topk2_];
        [enc setBuffer:buf_c_val_ offset:0 atIndex:0];
        [enc setBuffer:buf_c_idx_ offset:0 atIndex:1];
        [enc setBuffer:buf_top_val_ offset:0 atIndex:2];
        [enc setBuffer:buf_top_idx_ offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // CPU Bilinear CandidateSelector walk (< 0.05 ms!) — exact SGLang DFlash2 math!
    void select_draft_path(int32_t anchor_tok,
                           const SamplingParams& sampling,
                           std::mt19937_64& rng,
                           int32_t out_draft[N_PRED],
                           uint32_t out_cand_ids[N_PRED][TOP_K],
                           float out_q_probs[N_PRED][TOP_K]) const
    {
        const uint32_t* cids = (const uint32_t*)[buf_top_idx_ contents];
        const float*    cval = (const float*)[buf_top_val_ contents];
        const float*    hsel = (const float*)[buf_sel_h_ contents];

        for (uint32_t e = 0; e < N_PRED; ++e) {
            for (uint32_t c = 0; c < TOP_K; ++c) {
                out_cand_ids[e][c] = cids[e * TOP_K + c];
            }
        }

        const bool greedy = (sampling.temperature <= 0.0f);
        const float inv_t = greedy ? 1.0f : (1.0f / std::max(sampling.temperature, 1e-5f));
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        uint32_t prev_tok = (uint32_t)anchor_tok;
        float ph[SEL_RANK];
        float scores[TOP_K];

        for (uint32_t e = 0; e < N_PRED; ++e) {
            const uint16_t* p_row = pred_cb_bf16_.data() + (size_t)prev_tok * SEL_RANK;
            const float*    h_row = hsel + (size_t)e * SEL_RANK;
            for (uint32_t r = 0; r < SEL_RANK; ++r) {
                ph[r] = bf16_to_f32(p_row[r]) * h_row[r];
            }

            float best_s = -1e30f;
            uint32_t best_c = 0;
            for (uint32_t c = 0; c < TOP_K; ++c) {
                uint32_t cid = out_cand_ids[e][c];
                const uint16_t* s_row = succ_cb_bf16_.data() + (size_t)cid * SEL_RANK;
                float dot = 0.0f;
                for (uint32_t r = 0; r < SEL_RANK; ++r) {
                    dot += ph[r] * bf16_to_f32(s_row[r]);
                }
                float sc = cval[e * TOP_K + c] + dot;
                scores[c] = sc;
                if (sc > best_s) { best_s = sc; best_c = c; }
            }

            uint32_t chosen_c = best_c;
            if (greedy) {
                for (uint32_t c = 0; c < TOP_K; ++c) out_q_probs[e][c] = (c == best_c) ? 1.0f : 0.0f;
            } else {
                float mx = best_s * inv_t;
                float sum = 0.0f;
                for (uint32_t c = 0; c < TOP_K; ++c) {
                    out_q_probs[e][c] = std::exp(scores[c] * inv_t - mx);
                    sum += out_q_probs[e][c];
                }
                float inv_sum = 1.0f / std::max(sum, 1e-12f);
                for (uint32_t c = 0; c < TOP_K; ++c) out_q_probs[e][c] *= inv_sum;

                float u = u01(rng);
                float cdf = 0.0f;
                chosen_c = TOP_K - 1;
                for (uint32_t c = 0; c < TOP_K; ++c) {
                    cdf += out_q_probs[e][c];
                    if (u < cdf) { chosen_c = c; break; }
                }
            }
            out_draft[e] = (int32_t)out_cand_ids[e][chosen_c];
            prev_tok = (uint32_t)out_draft[e];
        }
    }
};

} // namespace baremetal::qwen4
