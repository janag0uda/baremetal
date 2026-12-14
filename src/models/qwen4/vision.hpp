#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
using VisMtlDev = id<MTLDevice>;
using VisMtlQueue = id<MTLCommandQueue>;
#else
using VisMtlDev = void*;
using VisMtlQueue = void*;
#endif

namespace baremetal::qwen4 {

struct VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_heads = 16;
    int num_position_embeddings = 2304;
    int out_hidden_size = 2048;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int temporal_patch_size = 2;
    int in_channels = 3;
    float rope_theta = 10000.0f;
    float eps = 1e-6f;
    int min_pixels = 65536;    // 256x256
    int max_pixels = 1048576;  // 1024x1024 -> max 1024 merged tokens
};

struct EncodedImage {
    int orig_w = 0;
    int orig_h = 0;
    int resized_w = 0;
    int resized_h = 0;
    int grid_h = 0;     // resized_h / 16
    int grid_w = 0;     // resized_w / 16
    int merged_h = 0;   // grid_h / 2
    int merged_w = 0;   // grid_w / 2
    int num_tokens = 0; // merged_h * merged_w
    double encode_ms = 0.0;
    std::vector<float> embeddings; // [num_tokens, out_hidden_size] FP32
};

class Qwen4VisionEncoder {
public:
    Qwen4VisionEncoder();
    ~Qwen4VisionEncoder();

    // Fast metadata-only probe (does not load the ~893 MB vision weights until first image).
    bool probe(VisMtlDev device, VisMtlQueue queue, const std::string& model_dir);

    bool is_available() const;
    bool is_loaded() const;
    const VisionConfig& config() const;

    // Lazily loads vision weights + compiles Metal ViT kernels, then encodes raw PNG/JPEG/WebP/HEIC bytes.
    bool encode_image(const uint8_t* bytes, size_t nbytes, EncodedImage& out, std::string* err_out = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace baremetal::qwen4
