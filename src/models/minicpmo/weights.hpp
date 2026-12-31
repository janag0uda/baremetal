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

namespace baremetal::minicpmo {

struct MiniCPMOConfig {
    // LLM backbone (qwen3_5_moe_text)
    int hidden_size = 2048;
    int num_layers = 40;
    int vocab_size = 248168;
    int num_attn_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64; // partial_rotary_factor = 0.25 * 256
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    float norm_offset = 1.0f; // Qwen3.5 uses centered (1 + w) RMSNorm; auto-detected at load!

    int linear_num_k_heads = 16;
    int linear_num_v_heads = 32;
    int linear_k_dim = 128;
    int linear_v_dim = 128;
    int linear_conv_k = 4;

    int num_experts = 256;
    int top_k = 8;
    int moe_inter_size = 512;
    int shared_inter_size = 512;

    std::vector<bool> is_linear; // size num_layers (true = DeltaNet, false = Full Attn)

    int eos_token_id = 248046;
    int im_end_token_id = 248046;
    int bos_token_id = 248045;
    int pad_token_id = 248044;

    // Vision (minicpmv4_7_vision SigLIP-SO400M)
    bool has_vision = false;
    int vis_hidden = 1152;
    int vis_inter = 4304;
    int vis_layers = 27;
    int vis_heads = 16;
    int vis_patch = 14;
    int vis_image_size = 448;
    int vis_insert_layer = 6;
    float vis_eps = 1e-6f;

    // Audio (MiniCPMWhisperEncoder / Whisper-medium)
    bool has_audio = false;
    int aud_hidden = 1024;
    int aud_inter = 4096;
    int aud_layers = 24;
    int aud_heads = 16;
    int aud_mel_bins = 80;
    int aud_max_pos = 1500;
    int aud_pool_step = 5;

    // TTS (minicpmtts 20L Llama)
    bool has_tts = false;
    int tts_hidden = 768;
    int tts_inter = 3072;
    int tts_layers = 20;
    int tts_heads = 12;
    int tts_kv_heads = 12;
    int tts_head_dim = 64;
    int tts_audio_vocab = 6562;
    int tts_text_vocab = 248144;
    int tts_audio_bos_id = 248100;
    float tts_rope_theta = 10000.0f;
    float tts_eps = 1e-5f;
};

struct QTensor {
    MtlBufHandle w_buf = nullptr;
    uint64_t w_off = 0;
    MtlBufHandle s_buf = nullptr;
    uint64_t s_off = 0;
    MtlBufHandle b_buf = nullptr;
    uint64_t b_off = 0;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t num_experts = 1;
    uint32_t bits = 8;
    uint32_t group_size = 64;
    bool valid() const { return w_buf != nullptr && s_buf != nullptr && b_buf != nullptr; }
};

struct RawTensor {
    MtlBufHandle buf = nullptr;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    uint32_t dim0 = 0;
    uint32_t dim1 = 0;
    uint32_t dim2 = 0;
    uint32_t dim3 = 0;
    bool is_f32 = false;
    bool valid() const { return buf != nullptr; }
};

struct LinearAttnWeights {
    QTensor in_proj_qkv;     // Q8 [8192, 2048]
    QTensor in_proj_z;       // Q8 [4096, 2048]
    QTensor in_proj_a;       // Q8 [32, 2048]
    QTensor in_proj_b;       // Q8 [32, 2048]
    RawTensor conv1d_weight; // BF16 [8192, 4, 1]
    RawTensor A_log;         // BF16/F32 [32]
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
};

struct MoeWeights {
    QTensor gate_q8;           // Q8 [256, 2048] (or BF16 fallback)
    RawTensor gate_bf16;       // BF16 [256, 2048] if unquantized
    QTensor switch_gate;       // Q8 [256, 512, 2048]
    QTensor switch_up;         // Q8 [256, 512, 2048]
    QTensor switch_down;       // Q8 [256, 2048, 512]
    QTensor shared_gate;       // Q8 [512, 2048]
    QTensor shared_up;         // Q8 [512, 2048]
    QTensor shared_down;       // Q8 [2048, 512]
    QTensor shared_expert_gate;// Q8 [1, 2048]
};

struct LayerWeights {
    bool is_linear = true;
    RawTensor input_layernorm;          // BF16 [2048]
    RawTensor post_attention_layernorm; // BF16 [2048]
    LinearAttnWeights linear_attn;
    FullAttnWeights self_attn;
    MoeWeights mlp;
};

// Vision Encoder (27L SigLIP + vit_merger + merger.mlp)
struct VisionLayerWeights {
    RawTensor ln1_w, ln1_b;
    RawTensor ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    RawTensor fc1_w, fc1_b, fc2_w, fc2_b;
};

struct VisionWeights {
    RawTensor patch_w, patch_b, pos_emb;
    std::vector<VisionLayerWeights> layers;
    RawTensor post_ln_w, post_ln_b;
    // vit_merger
    RawTensor vm_ln1_w, vm_ln1_b, vm_pre_w, vm_pre_b;
    RawTensor vm_q_w, vm_q_b, vm_k_w, vm_k_b, vm_v_w, vm_v_b, vm_o_w, vm_o_b;
    RawTensor vm_l1_w, vm_l1_b, vm_l2_w, vm_l2_b;
    // merger.mlp.0
    RawTensor m_pre_w, m_pre_b, m_l1_w, m_l1_b, m_l2_w, m_l2_b;
};

// Audio Encoder (24L Whisper-medium + audio_projection_layer)
struct AudioLayerWeights {
    RawTensor sa_ln_w, sa_ln_b;
    RawTensor q_w, q_b, k_w, v_w, v_b, o_w, o_b;
    RawTensor fin_ln_w, fin_ln_b;
    RawTensor fc1_w, fc1_b, fc2_w, fc2_b;
};

struct AudioWeights {
    RawTensor conv1_w, conv1_b;
    RawTensor conv2_w, conv2_b;
    RawTensor embed_positions;
    std::vector<AudioLayerWeights> layers;
    RawTensor layer_norm_w, layer_norm_b;
    RawTensor proj_l1_w, proj_l1_b, proj_l2_w, proj_l2_b;
};

// TTS Speech Decoder (20L Llama)
struct TTSLayerWeights {
    RawTensor in_ln_w, post_ln_w;
    RawTensor q_w, k_w, v_w, o_w;
    RawTensor gate_w, up_w, down_w;
};

struct TTSWeights {
    RawTensor emb_code;       // [6562, 768]
    RawTensor emb_text;       // [248144, 768]
    RawTensor head_code;      // [6562, 768]
    RawTensor model_embed;    // optional
    RawTensor final_norm;     // [768]
    RawTensor proj_sem_l1_w, proj_sem_l1_b, proj_sem_l2_w, proj_sem_l2_b;
    RawTensor proj_spk_l1_w, proj_spk_l1_b, proj_spk_l2_w, proj_spk_l2_b;
    std::vector<TTSLayerWeights> layers;
};

struct MappedShard {
    void* ptr = nullptr;
    size_t aligned_size = 0;
    MtlBufHandle mtl_buf = nullptr;
};

class ModelWeights {
public:
    MiniCPMOConfig cfg;
    std::vector<MappedShard> shards;
    std::unordered_map<std::string, RawTensor> raw_map;

    QTensor embed_tokens;
    RawTensor final_norm;
    QTensor lm_head;
    std::vector<LayerWeights> layers;

    VisionWeights vision;
    AudioWeights audio;
    TTSWeights tts;

    // Optional live/causal_hift.safetensors raw map
    MappedShard hift_shard;
    std::unordered_map<std::string, RawTensor> hift_map;
    bool has_hift = false;

    size_t core_weight_bytes = 0;
    size_t total_mapped_bytes = 0;

    ~ModelWeights();
    bool load(const std::string& model_dir, MtlDevHandle dev, bool warm_pages = true);
    std::vector<MtlBufHandle> all_buffers() const;
};

} // namespace baremetal::minicpmo
