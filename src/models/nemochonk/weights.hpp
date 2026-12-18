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

namespace baremetal::nemochonk {

struct RawTensor {
    MtlBufHandle buf = nullptr;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    bool is_f32 = false;
    int rows = 0;
    int cols = 0;
};

// Supports BOTH:
//   - Q8 affine (mode=0, bits=8, group_size=64, uint32 W + BF16 S + BF16 B)
//   - MXFP4     (mode=1, bits=4, group_size=32, uint32 W + uint8 UE8M0 S, no B)
struct QTensor {
    MtlBufHandle w_buf = nullptr;
    uint64_t w_off = 0;
    MtlBufHandle s_buf = nullptr;
    uint64_t s_off = 0;
    MtlBufHandle b_buf = nullptr;
    uint64_t b_off = 0;
    int out_dim = 0;      // N (per expert if num_experts > 1)
    int in_dim = 0;       // K
    int bits = 8;         // 8 (affine) or 4 (mxfp4)
    int group_size = 64;  // 64 (affine) or 32 (mxfp4)
    int num_experts = 1;  // 512 for switch_mlp
    bool is_mxfp4 = false;
};

struct WideResidualWeights {
    float read_w[4]   = {0.3333333f, 0.3333333f, 0.3333333f, 0.0f};
    float retain_w[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    float write_w[4]  = {1.0f, 1.0f, 1.0f, 0.0f};
};

struct GDPWeights {
    QTensor q_proj;          // Q8 [3072, 3072]
    QTensor k_proj;          // Q8 [9216, 3072]
    QTensor v_proj;          // Q8 [4608, 3072]
    QTensor o_gate;          // Q8 [1536, 3072]
    QTensor o_proj;          // Q8 [3072, 1536]
    RawTensor decay_proj;    // BF16 [24, 3072]
    RawTensor beta_proj;     // BF16 [72, 3072]
    RawTensor conv1d_weight; // BF16 [16896, 4, 1]
    RawTensor A_log;         // F32 [24]
    RawTensor dt_bias;       // F32 [24]
    RawTensor o_norm;        // BF16 [1536]
};

struct DSAWeights {
    QTensor q_proj;             // Q8 [4096, 3072]
    QTensor k_proj;             // Q8 [256, 3072]
    QTensor v_proj;             // Q8 [256, 3072]
    QTensor o_proj;             // Q8 [3072, 4096]
    // Lightning Indexer
    RawTensor idx_q_norm_w;     // BF16 [3072]
    RawTensor idx_q_norm_b;     // BF16 [3072]
    QTensor   idx_wq_b;         // Q8   [512, 3072]
    RawTensor idx_wk;           // BF16 [128, 3072]
    RawTensor idx_k_norm_w;     // BF16 [128]
    RawTensor idx_k_norm_b;     // BF16 [128]
    RawTensor idx_weights_proj; // BF16 [4, 3072]
};

struct DenseFFNWeights {
    QTensor w1; // Q8 [12288, 3072]
    QTensor w2; // Q8 [3072, 12288]
};

struct LatentMoEWeights {
    RawTensor gate;                    // BF16 [512, 3072]
    RawTensor router_biases;           // F32  [512]
    QTensor   routed_expert_down_proj; // Q8   [768, 3072]
    QTensor   routed_expert_up_proj;   // Q8   [3072, 768]
    RawTensor routed_expert_norm;      // BF16 [768]
    QTensor   switch_w1;               // MXFP4 [512, 4096, 768]
    QTensor   switch_w2;               // MXFP4 [512, 768, 4096]
    QTensor   shared_w1;               // Q8   [4096, 3072]
    QTensor   shared_w2;               // Q8   [3072, 4096]
};

struct DecoderLayerWeights {
    std::string block_spec;
    bool is_linear = true;
    bool has_dense = false;
    bool has_moe   = false;

    RawTensor           input_layernorm;
    WideResidualWeights attn_conn;
    GDPWeights          linear_attn;
    DSAWeights          self_attn;

    RawTensor           post_attention_layernorm;
    WideResidualWeights ffn_conn;
    DenseFFNWeights     dense_mlp;

    float               shortcut_read_w[4] = {0.3333333f, 0.3333333f, 0.3333333f, 0.0f};
    RawTensor           shortcut_pre_norm;
    LatentMoEWeights    moe_mlp;
};

struct MTPWeights {
    bool present = false;
    RawTensor norm_e;                   // BF16 [3072]
    RawTensor norm_h;                   // BF16 [3072]
    QTensor   linear;                   // Q8   [3072, 6144]
    RawTensor out_norm;                 // BF16 [3072]
    RawTensor input_layernorm;          // BF16 [3072]
    DSAWeights self_attn;
    RawTensor shortcut_pre_norm;        // BF16 [3072]
    RawTensor post_attention_layernorm; // BF16 [3072]
    LatentMoEWeights mlp;
};

struct ModelConfig {
    int   vocab_size = 262144;
    int   hidden_size = 3072;
    int   intermediate_size = 12288;
    int   num_blocks = 40;
    int   num_attn_heads = 16;
    int   num_kv_heads = 1;
    int   head_dim = 256;
    float rms_norm_eps = 1e-5f;
    float clamp_limit = 16.0f;
    int   num_residuals = 3;

    // GDP linear attention
    int   gdp_n_heads = 24;
    int   gdp_dk = 128;
    int   gdp_dv = 64;
    int   gdp_conv_k = 4;
    int   gdp_num_householder = 3;
    bool  has_gdp_decay_lb = false;
    float gdp_decay_lb = 0.0f;

    // DSA sparse attention
    int   dsa_topk = 2048;
    int   dsa_n_heads = 4;
    int   dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;

    // Latent MoE
    int   num_experts = 512;
    int   top_k = 10;
    float routed_scale = 3.16f;
    int   expert_hidden_dim = 4096;
    int   expert_latent_dim = 768;
    bool  moe_norm_weights = true;
    bool  moe_bias_on_logits = false;

    int   bos_token_id = 1;
    int   eos_token_id = 2;
    std::vector<std::string> blocks;
};

struct MappedShard {
    int fd = -1;
    void* ptr = nullptr;
    size_t file_size = 0;
    size_t aligned_size = 0;
    bool is_malloc = false;
    MtlBufHandle mtl_buf = nullptr;
};

class ModelWeights {
public:
    ModelConfig cfg;
    QTensor embed_tokens;
    float head_read_w[4] = {0.3333333f, 0.3333333f, 0.3333333f, 0.0f};
    RawTensor final_norm;
    QTensor lm_head;
    std::vector<DecoderLayerWeights> layers;
    MTPWeights mtp;

    std::vector<MappedShard> shards;
    std::vector<MtlBufHandle> extra_bufs; // dtype-normalized copies (e.g. F32->BF16 or BF16->F32)
    uint64_t total_mapped_bytes = 0;

    ~ModelWeights();
    bool load(const std::string& model_dir, MtlDevHandle device, bool warm_pages = false);
};

} // namespace baremetal::nemochonk
