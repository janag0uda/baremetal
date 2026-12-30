#pragma once
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTLBuffer;
using MtlDevHandle = id<MTLDevice>;
using MtlBufHandle = id<MTLBuffer>;
#else
using MtlDevHandle = void*;
using MtlBufHandle = void*;
#endif

namespace baremetal::muse_glimmer {

struct QTensor {
    MtlBufHandle w_buf = nullptr;
    uint64_t w_off = 0;
    MtlBufHandle s_buf = nullptr;
    uint64_t s_off = 0;
    MtlBufHandle b_buf = nullptr;
    uint64_t b_off = 0;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t bits = 8; // 8 or 4
    bool swizzled = false;
    bool valid() const { return w_buf != nullptr && s_buf != nullptr && b_buf != nullptr; }
};

struct RawTensor {
    MtlBufHandle buf = nullptr;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    bool valid() const { return buf != nullptr; }
};

struct MuseGlimmerConfig {
    int num_hidden_layers = 52;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    int max_position_embeddings = 1048576;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;

    int32_t bos_token_id = 200000;
    int32_t eos_token_id = 200001;
    int32_t eot_token_id = 200008;
    int32_t eom_token_id = 200007;
    int32_t pad_token_id = 200018;

    // Per-layer flags parsed from config.json
    std::vector<uint8_t> is_sliding;       // 1 = sliding_attention, 0 = full_attention
    std::vector<float> layer_rope_theta;   // > 0 -> RoPE, == 0 -> NoPE

    // Auto-detected from actual layer 0 input_layernorm.weight values:
    // 1.0f if zero-centered (MuseGlimmerTextCenteredRMSNorm), 0.0f if +1 already baked
    float centered_norm_offset = 1.0f;
    float final_norm_offset = 0.0f;
};

struct DecoderLayerWeights {
    RawTensor input_layernorm;
    RawTensor post_attention_layernorm;
    RawTensor pre_feedforward_layernorm;
    RawTensor post_feedforward_layernorm;

    QTensor q_proj;
    QTensor k_proj;
    QTensor v_proj;
    QTensor gate_proj; // self_attn.gate_proj
    QTensor o_proj;

    QTensor mlp_gate_proj;
    QTensor mlp_up_proj;
    QTensor mlp_down_proj;
};

struct ShardBuf {
    std::string path;
    void* ptr = nullptr;
    size_t alloc_size = 0;
    MtlBufHandle mtl_buf = nullptr;
};

struct ModelWeights {
    MuseGlimmerConfig cfg;
    std::vector<ShardBuf> shards;
    std::vector<MtlBufHandle> extra_bufs;

    QTensor embed_tokens;
    QTensor lm_head;
    RawTensor final_norm;
    std::vector<DecoderLayerWeights> layers;

    uint64_t core_weight_bytes = 0;

    ~ModelWeights();
    bool load(const std::string& model_dir, MtlDevHandle device, bool warm_pages = true);
    std::vector<MtlBufHandle> all_buffers() const;
};

// DFlash 2 Drafter Weights (supports Q8_g64 and Q4_g64 quantized drafters like
// kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-8bit / -4bit)
struct DFlash2Config {
    int num_hidden_layers = 5;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    int block_size = 16;
    int mask_token_id = 201818;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int bits = 8;
    bool is_causal = false;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;
    std::vector<int> target_layer_ids; // e.g. {1, 13, 25, 37, 49}
};

struct DFlash2LayerWeights {
    RawTensor input_norm;      // [H] bf16
    RawTensor post_norm;       // [H] bf16
    RawTensor attn_conv_base;  // [2, 2, H] bf16
    QTensor   attn_conv_proj;  // [4 * (H / conv_group_size), H] Q8/Q4
    RawTensor mlp_conv_base;   // [2, 2, H] bf16
    QTensor   mlp_conv_proj;   // [4 * (H / conv_group_size), H] Q8/Q4
    QTensor   q_proj;          // [N_HEAD*HD, H]
    QTensor   k_proj;          // [N_KV*HD, H]
    QTensor   v_proj;          // [N_KV*HD, H]
    QTensor   o_proj;          // [H, N_HEAD*HD]
    RawTensor q_norm;          // [HD] bf16
    RawTensor k_norm;          // [HD] bf16
    QTensor   gate_proj;       // [FF, H]
    QTensor   up_proj;         // [FF, H]
    QTensor   down_proj;       // [H, FF]
};

struct DFlash2Weights {
    DFlash2Config cfg;
    ShardBuf shard;
    QTensor fc;               // [H, 5*H]
    RawTensor hidden_norm;    // [H] bf16
    RawTensor final_norm;     // [H] bf16
    RawTensor sel_hproj;      // [SEL_RANK, H] bf16
    std::vector<DFlash2LayerWeights> layers;

    // Host-side BF16 codebooks (only 16 rows/slot indexed on CPU -> < 0.05 ms!)
    std::vector<uint16_t> pred_cb_bf16;
    std::vector<uint16_t> succ_cb_bf16;

    uint64_t weight_bytes = 0;

    ~DFlash2Weights();
    bool load(const std::string& draft_dir, MtlDevHandle device);
    std::vector<MtlBufHandle> all_buffers() const;
};

} // namespace baremetal::muse_glimmer
