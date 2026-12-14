#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
using MtlBufHandle = id<MTLBuffer>;
using MtlDevHandle = id<MTLDevice>;
#else
using MtlBufHandle = void*;
using MtlDevHandle = void*;
#endif

namespace baremetal::qwen4 {

struct Qwen4Config {
    int hidden_size = 2048;
    int hc_count = 4;
    int hc_lowrank = 256;
    int num_layers = 40;
    int vocab_size = 248320;
    int num_attn_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;

    int linear_num_k_heads = 16;
    int linear_num_v_heads = 32;
    int linear_k_dim = 128;
    int linear_v_dim = 128;
    int linear_conv_k = 4;

    int num_experts = 256;
    int top_k = 8;
    int moe_inter_size = 512;
    int shared_inter_size = 512;

    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    int ple_layer_idx = 1; // 0-based (ple_layer_ids = [2] -> layer 1)
    int ple_seed = 1234;
    int eos_token_id = 248044;
    int im_end_token_id = 248046;
};

struct QTensor {
    MtlBufHandle w_buf = nil;
    uint64_t w_off = 0;
    MtlBufHandle s_buf = nil;
    uint64_t s_off = 0;
    MtlBufHandle b_buf = nil;
    uint64_t b_off = 0;
    int out_dim = 0;
    int in_dim = 0;
    int num_experts = 1;
    int bits = 8;
    int group_size = 64;
};

struct RawTensor {
    MtlBufHandle buf = nil;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
};

struct HyperConnectionWeights {
    RawTensor hc_norm;       // BF16 [8192] (already 1+w baked in!)
    QTensor input_mix_down;  // Q8 [260, 8192] (rows 0..255 = mix_down, 256..259 = block_inject) or [256, 8192]
    QTensor input_mix_up;    // Q8 [8192, 256]
};

struct LinearAttnWeights {
    QTensor in_proj_qkv;     // Q8 [8192, 2048]
    QTensor in_proj_z;       // Q8 [4096, 2048]
    QTensor in_proj_a;       // Q8 [32, 2048]
    QTensor in_proj_b;       // Q8 [32, 2048]
    RawTensor conv1d_weight; // BF16 [8192, 4, 1]
    RawTensor A_log;         // BF16 [32]
    RawTensor dt_bias;       // BF16 [32]
    RawTensor norm_weight;   // BF16 [128]
    QTensor out_proj;        // Q8 [2048, 4096]
};

struct FullAttnWeights {
    QTensor q_proj;          // Q8 [8192, 2048] (16 heads x [256 Q, 256 gate])
    QTensor k_proj;          // Q8 [512, 2048]
    QTensor v_proj;          // Q8 [512, 2048]
    QTensor o_proj;          // Q8 [2048, 4096]
    RawTensor q_norm;        // BF16 [256]
    RawTensor k_norm;        // BF16 [256]
    QTensor indexer_qk_proj; // Q8 [640, 2048]
    RawTensor indexer_q_norm;// BF16 [128]
    RawTensor indexer_k_norm;// BF16 [128]
};

struct MoeWeights {
    RawTensor gate_bf16;       // BF16 [256, 2048]
    QTensor switch_gate;       // Q8 [256, 512, 2048]
    QTensor switch_up;         // Q8 [256, 512, 2048]
    QTensor switch_down;       // Q8 [256, 2048, 512]
    QTensor shared_gate;       // Q8 [512, 2048]
    QTensor shared_up;         // Q8 [512, 2048]
    QTensor shared_down;       // Q8 [2048, 512]
    QTensor shared_expert_gate;// Q8 [1, 2048]
};

struct PLEWeights {
    bool present = false;
    QTensor key_proj;          // Q8 [8192, 2048]
    QTensor value_proj;        // Q8 [2048, 2048]
    RawTensor norm_key;        // BF16 [8192]
    RawTensor norm_query;      // BF16 [8192]
    RawTensor norm_conv;       // BF16 [8192]
    RawTensor conv1d_weight;   // BF16 [8192, 4, 1]
};

struct LayerWeights {
    bool is_linear = true;
    HyperConnectionWeights attn_hc;
    HyperConnectionWeights mlp_hc;
    LinearAttnWeights linear_attn;
    FullAttnWeights self_attn;
    MoeWeights mlp;
    PLEWeights ple;
};

struct MappedShard {
    void* ptr = nullptr;
    size_t aligned_size = 0;
    MtlBufHandle mtl_buf = nil;
};

class ModelWeights {
public:
    Qwen4Config cfg;
    std::vector<MappedShard> shards;
    std::vector<MtlBufHandle> extra_bufs; // concatenated HC mix_down+inject & expanded gs128->gs64 scales
    std::unordered_map<std::string, std::string> weight_map;
    std::string model_prefix = "model"; // "model" or "language_model.model"
    bool moe_is_q4 = false;
    int  moe_bits = 8;
    bool lm_head_is_q6 = false;
    bool delta_norms = false;

    QTensor embed_tokens;
    HyperConnectionWeights final_hc_mixer;
    QTensor lm_head;
    std::vector<LayerWeights> layers;

    size_t core_weight_bytes = 0;
    size_t total_mapped_bytes = 0;

    ~ModelWeights();
    bool load(const std::string& model_dir, MtlDevHandle device, bool warm_pages = true, bool lock_core = false);
};

} // namespace baremetal::qwen4
