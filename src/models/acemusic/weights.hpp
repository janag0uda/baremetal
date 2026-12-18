#pragma once
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
using AceMtlBuf = id<MTLBuffer>;
using AceMtlDev = id<MTLDevice>;
#else
using AceMtlBuf = void*;
using AceMtlDev = void*;
#endif

namespace baremetal::acemusic {

struct RawTensor {
    AceMtlBuf buf = nullptr;
    uint64_t off = 0;
    uint64_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    bool is_f32 = false;
    bool is_f16 = false;
    int rows = 0;
    int cols = 0;
};

struct Q8Tensor {
    AceMtlBuf w_buf = nullptr;
    uint64_t w_off = 0;
    AceMtlBuf s_buf = nullptr;
    uint64_t s_off = 0;
    AceMtlBuf b_buf = nullptr;
    uint64_t b_off = 0;
    int out_dim = 0;
    int in_dim = 0;
    int group_size = 64;
};

// ============================================================================
// 1. Looped Qwen3.5-2B Language Model (Q8 affine gs=64)
// ============================================================================
struct LMLayerWeights {
    bool is_linear = true;
    RawTensor input_layernorm;          // BF16 [2048] (OffsetRMSNorm 1+w)
    RawTensor post_attention_layernorm; // BF16 [2048] (OffsetRMSNorm 1+w)

    // Linear attention (GDN)
    Q8Tensor in_proj_qkv;   // Q8 [6144, 2048]
    Q8Tensor in_proj_z;     // Q8 [2048, 2048]
    Q8Tensor in_proj_a;     // Q8 [16, 2048]
    Q8Tensor in_proj_b;     // Q8 [16, 2048]
    Q8Tensor out_proj;      // Q8 [2048, 2048]
    RawTensor conv1d_w;     // BF16 [6144, 4]
    RawTensor A_log;        // BF16 [16]
    RawTensor dt_bias;      // BF16 [16]
    RawTensor gdn_norm;     // BF16 [128] (regular RMSNorm, no 1+)

    // Full attention (GQA 8:2, head_dim=256, output gate)
    Q8Tensor q_proj;        // Q8 [4096, 2048] (interleaved per head: 256 q + 256 gate)
    Q8Tensor k_proj;        // Q8 [512, 2048]
    Q8Tensor v_proj;        // Q8 [512, 2048]
    Q8Tensor o_proj;        // Q8 [2048, 2048]
    RawTensor q_norm;       // BF16 [256] (OffsetRMSNorm 1+w)
    RawTensor k_norm;       // BF16 [256] (OffsetRMSNorm 1+w)

    // SwiGLU MLP
    Q8Tensor gate_proj;     // Q8 [6144, 2048]
    Q8Tensor up_proj;       // Q8 [6144, 2048]
    Q8Tensor down_proj;     // Q8 [2048, 6144]
};

struct LMLoopWeights {
    int core_start = 8;
    int core_end = 16;
    int default_depth = 2;
    int context_len = 24576;
    float ortho_eps = 1e-6f;
    RawTensor projection;    // BF16 [2048, 2048]
    RawTensor scale;         // F32  [2048] = softplus(dt_bias)
    RawTensor decay;         // F32  [2048] = exp(-scale * exp(log_a))
    RawTensor initial_state; // BF16 [24576, 2048]
};

struct LMConfig {
    int vocab_size = 280845;
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 24;
    int num_heads = 8;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rope_dims = 64;
    float rope_theta = 1e7f;
    float rms_norm_eps = 1e-6f;
    int gdn_heads = 16;
    int gdn_dk = 128;
    int gdn_dv = 128;
    int gdn_conv_k = 4;
    int eos_token_id = 248044;
    int im_end_token_id = 248046;
    int think_end_token_id = 248069;
    int music_first_id = 248077;
    int music_last_id = 280844;
};

struct LMWeights {
    LMConfig cfg;
    Q8Tensor embed_tokens; // tied output head
    RawTensor final_norm;  // BF16 [2048]
    std::vector<LMLayerWeights> layers;
    LMLoopWeights loop;
};

// ============================================================================
// 2. Bidirectional DiT + Dual Causal Text Encoders (BF16)
// ============================================================================
struct DitLayerWeights {
    bool is_linear = true;
    RawTensor input_layernorm;          // BF16 [D]
    RawTensor post_attention_layernorm; // BF16 [D]

    // Linear attention (GDN)
    RawTensor in_proj_qkv;  // BF16 [6144, D]
    RawTensor in_proj_z;    // BF16 [2048, D]
    RawTensor in_proj_a;    // BF16 [16, D]
    RawTensor in_proj_b;    // BF16 [16, D]
    RawTensor out_proj;     // BF16 [D, 2048]
    RawTensor conv1d_w;     // BF16 [6144, 4]
    RawTensor A_log;        // BF16 [16]
    RawTensor dt_bias;      // BF16 [16]
    RawTensor gdn_norm;     // BF16 [128] (regular RMSNorm)

    // Full attention
    RawTensor q_proj;       // BF16 [4096, D]
    RawTensor k_proj;       // BF16 [512, D]
    RawTensor v_proj;       // BF16 [512, D]
    RawTensor o_proj;       // BF16 [D, 2048]
    RawTensor q_norm;       // BF16 [256]
    RawTensor k_norm;       // BF16 [256]

    // MLP
    RawTensor gate_proj;    // BF16 [inter, D]
    RawTensor up_proj;      // BF16 [inter, D]
    RawTensor down_proj;    // BF16 [D, inter]

    // Audio Refiner (backbone layers 18..23 only)
    bool has_refiner = false;
    RawTensor refiner_key;   // F32 [heads, 16, head_dim]
    RawTensor refiner_value; // F32 [heads, 16, head_dim]
    float refiner_scale = 0.0f;
};

struct DitTowerConfig {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 24;
    int num_heads = 8;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rope_dims = 64;
    float rope_theta = 1e7f;
    float rms_norm_eps = 1e-6f;
    int gdn_heads = 16;
    int gdn_dk = 128;
    int gdn_dv = 128;
    int gdn_conv_k = 4;
    bool bidirectional = false;
};

struct DitTowerWeights {
    DitTowerConfig cfg;
    RawTensor embed_tokens; // BF16 [248320, 1024] (text encoders only)
    RawTensor final_norm;   // BF16 [D]
    std::vector<DitLayerWeights> layers;
};

struct DitSamplerConfig {
    int num_steps = 50;
    float cfg_scale = 1.0f;
    std::string guidance_mode = "apg";
    float shift = 1.0f;
    float apg_momentum = -0.75f;
    float apg_eta = 0.0f;
    float apg_norm_threshold = 2.5f;
    float cfg_interval_start = 0.0f;
    float cfg_interval_end = 1.0f;
};

struct DitWeights {
    DitSamplerConfig sampler;
    DitTowerWeights prompt_enc;
    DitTowerWeights lyric_enc;
    DitTowerWeights backbone;

    // Projections & embeddings (all BF16 unless noted)
    RawTensor target_w, target_b; // [2048, 128], [2048]
    RawTensor src_w, src_b;       // [2048, 128], [2048]
    RawTensor prompt_w, prompt_b; // [2048, 1024], [2048]
    RawTensor lyric_w, lyric_b;   // [2048, 1024], [2048]
    RawTensor proj_in_w, proj_in_b;   // [2048, 8192], [2048]
    RawTensor proj_out_w, proj_out_b; // [2048, 2048] (PRE-TRANSPOSED to [out, in]!), [2048]
    RawTensor flow_w, flow_b;         // [128, 2048], [128]
    RawTensor t0_w, t0_b;             // [2048, 256], [2048]
    RawTensor t2_w, t2_b;             // [2048, 2048], [2048]

    RawTensor music_embed; // BF16 [32768, 512]
    RawTensor music_proj;  // BF16 [2048, 512]
    RawTensor mask_embed;  // BF16 [2, 2048]
    RawTensor time_embed;  // BF16 [4096, 2048]
    RawTensor null_vocal;  // BF16 [2048]
    RawTensor prompt_null; // BF16 [1024]
    RawTensor lyric_null;  // BF16 [1024]
    RawTensor silence;     // F32  [10000, 128]
    int silence_rows = 10000;
    int time_marks = 4096;
};

// ============================================================================
// 3. Spectral Audio Decoder (FP16 weights, F32 biases & Snake parameters)
// ============================================================================
struct PhaseConvGroup {
    RawTensor weight; // FP16 [n_tp * n_fp * C_out, kt_p * kf_p * C_in]
    int kt_p = 1;
    int kf_p = 1;
    int pad_t_low = 0;
    int pad_f_low = 0;
    int n_tp = 1;
    int n_fp = 1;
    int t_phases[4] = {0, 0, 0, 0};
    int f_phases[4] = {0, 0, 0, 0};
};

struct DecoderBlockWeights {
    int c_in = 0;
    int c_out = 0;
    int f_in = 0;
    int stride_t = 1;
    int stride_f = 1;
    RawTensor alpha;         // F32 [f_in]
    RawTensor inverse_beta;  // F32 [f_in]
    RawTensor proj_w;        // FP16 [c_out, c_in]
    RawTensor shortcut_bias; // F32 [c_out] = projection.bias + transposed_conv.bias
    RawTensor conv1_w;       // FP16 [c_out, 3 * 3 * c_in]
    RawTensor conv1_b;       // F32 [c_out]
    std::vector<PhaseConvGroup> phases;
};

struct DecoderWeights {
    int width = 128;
    int latent_channels = 128;
    int fft_size = 4096;
    int hop_size = 480;
    int samples_per_latent = 1920;
    int chunk_frames = 128;
    int chunk_overlap = 32;

    // Bottleneck (1D residual block)
    RawTensor bn_act_alpha, bn_act_inv_beta;   // F32 [128]
    RawTensor bn_act2_alpha, bn_act2_inv_beta; // F32 [8192]
    RawTensor bn_conv1_w, bn_conv1_b;          // FP16 [8192, 128], F32 [8192]
    RawTensor bn_conv2_w, bn_conv2_b;          // FP16 [8192, 8192], F32 [8192]
    RawTensor bn_short_w, bn_short_b;          // FP16 [8192, 128], F32 [8192]

    // 8 blocks: [0] = pre_split_block (1,1), [1..7] = decoder_stream.0..6
    DecoderBlockWeights blocks[8];

    // Output 7x7 conv: [2, 7*7*128] FP16 + bias [2] F32
    RawTensor output_w;
    RawTensor output_b;
};

// ============================================================================
// Unified ACE-Music Model Container
// ============================================================================
struct MappedFile {
    int fd = -1;
    void* ptr = nullptr;
    size_t file_size = 0;
    size_t aligned_size = 0;
    bool is_malloc = false;
    AceMtlBuf mtl_buf = nullptr;
};

class AceMusicWeights {
public:
    LMWeights lm;
    DitWeights dit;
    DecoderWeights dec;

    std::vector<MappedFile> files;
    std::vector<AceMtlBuf> extra_bufs;
    uint64_t total_weight_bytes = 0;

    ~AceMusicWeights();
    bool load(const std::string& model_dir, AceMtlDev device, bool warm_pages = true);
};

} // namespace baremetal::acemusic
