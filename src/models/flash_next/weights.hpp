#pragma once
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
using MtlBufHandle = id<MTLBuffer>;
using MtlDevHandle = id<MTLDevice>;
#else
using MtlBufHandle = void*;
using MtlDevHandle = void*;
#endif

namespace baremetal::flash_next {

struct RawTensor {
    MtlBufHandle buf = nullptr;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    const void* host_ptr = nullptr;
};

struct QTensor {
    MtlBufHandle w_buf = nullptr;
    uint64_t w_off = 0;
    MtlBufHandle s_buf = nullptr;
    uint64_t s_off = 0;
    MtlBufHandle b_buf = nullptr;
    uint64_t b_off = 0;
    int out_dim = 0;      // N (per expert if num_experts > 1)
    int in_dim = 0;       // K
    int bits = 4;         // 4 or 8
    int group_size = 64;
    int num_experts = 1;  // 512 for switch_mlp
};

struct HyperConnectionWeights {
    RawTensor hc_norm;               // BF16 [10240]
    QTensor input_mix_down;          // [320, 10240]
    QTensor input_mix_up;            // [10240, 320]
    RawTensor block_inject_weight;   // BF16 [4, 10240] (unused on final mixer)
};

struct DeltaNetWeights {
    QTensor in_proj_qkv;             // [10240, 2560]
    QTensor in_proj_z;               // [6144, 2560]
    QTensor in_proj_a;               // [48, 2560]
    QTensor in_proj_b;               // [48, 2560]
    RawTensor conv1d_weight;         // BF16 [10240, 4, 1]
    RawTensor A_log;                 // BF16 [48]
    RawTensor dt_bias;               // BF16 [48]
    RawTensor norm_weight;           // BF16 [128]
    QTensor out_proj;                // [2560, 6144]
};

struct FullAttnWeights {
    QTensor q_proj;                  // [12288, 2560] -> 24 heads * 256 * 2 (Q + gate)
    QTensor k_proj;                  // [512, 2560]   -> 2 heads * 256
    QTensor v_proj;                  // [512, 2560]   -> 2 heads * 256
    QTensor o_proj;                  // [2560, 6144]
    RawTensor q_norm;                // BF16 [256]
    RawTensor k_norm;                // BF16 [256]
    // QSA Sparse Indexer
    QTensor indexer_qk_proj;         // [640, 2560]   -> (4 + 1) * 128
    RawTensor indexer_q_norm;        // BF16 [128]
    RawTensor indexer_k_norm;        // BF16 [128]
};

struct MoeWeights {
    QTensor gate;                    // [512, 2560]
    QTensor switch_gate;             // [512, 640, 2560]
    QTensor switch_up;               // [512, 640, 2560]
    QTensor switch_down;             // [512, 2560, 640]
    QTensor shared_gate;             // [640, 2560]
    QTensor shared_up;               // [640, 2560]
    QTensor shared_down;             // [2560, 640]
    RawTensor shared_expert_gate;    // BF16 [1, 2560]
};

struct PLEWeights {
    bool present = false;
    QTensor key_proj;                // [10240, 2560]
    QTensor value_proj;              // [2560, 2560]
    RawTensor norm_key;              // BF16 [10240]
    RawTensor norm_query;            // BF16 [10240]
    RawTensor norm_conv;             // BF16 [10240]
    RawTensor conv1d_weight;         // BF16 [10240, 4, 1]
    int64_t layer_multipliers[3] = {};
    int64_t head_vocab_sizes[16] = {};
    int64_t head_offsets[16] = {};
};

struct DecoderLayerWeights {
    bool is_linear = true;
    PLEWeights ple;
    HyperConnectionWeights attn_hc;
    DeltaNetWeights linear_attn;
    FullAttnWeights self_attn;
    HyperConnectionWeights mlp_hc;
    MoeWeights mlp;
};

struct MTPWeights {
    bool present = false;
    RawTensor pre_fc_norm_embedding; // BF16 [2560]
    RawTensor pre_fc_norm_hidden;    // BF16 [10240]
    QTensor fc_embedding;            // [2560, 2560]
    QTensor fc_hidden;               // [2560, 2560]
    DecoderLayerWeights layer;       // full_attention + MoE
    HyperConnectionWeights final_hc; // mixer (no inject)
};

struct ModelConfig {
    int hidden_size = 2560;
    int hc_count = 4;
    int hc_lowrank = 320;
    int num_layers = 48;
    int vocab_size = 248320;
    int num_attn_heads = 24;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;             // 256 * 0.25
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int linear_num_k_heads = 16;
    int linear_num_v_heads = 48;
    int linear_k_dim = 128;
    int linear_v_dim = 128;
    int linear_conv_k = 4;
    int num_experts = 512;
    int top_k = 10;
    int moe_inter_size = 640;
    int shared_inter_size = 640;
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    int ple_layer_idx = 1;           // 0-indexed (config ple_layer_ids = [2])
    int ple_conv_k = 4;
    int ngram_size = 3;
    int eos_token_id = 248044;
};

struct MappedShard {
    int fd = -1;
    void* ptr = nullptr;
    size_t file_size = 0;
    size_t aligned_size = 0;
    MtlBufHandle mtl_buf = nullptr;
};

class ModelWeights {
public:
    ModelConfig cfg;
    QTensor embed_tokens;
    std::vector<DecoderLayerWeights> layers;
    HyperConnectionWeights final_hc_mixer;
    QTensor lm_head;
    MTPWeights mtp;

    std::vector<MappedShard> shards;
    uint64_t total_mapped_bytes = 0;

    ~ModelWeights();
    bool load(const std::string& model_dir, MtlDevHandle device, bool warm_pages = false);
};

} // namespace baremetal::flash_next
