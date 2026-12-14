#import "vision.hpp"
#include "../../core/json.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unistd.h>

namespace baremetal::qwen4 {

namespace {

static std::string read_text_file(const std::string& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static double now_ms() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

struct Bf16Ref {
    uint64_t off = 0;
    uint64_t nbytes = 0;
};

struct VitBlockRefs {
    Bf16Ref norm1_w, norm1_b;
    Bf16Ref qkv_w, qkv_b;
    Bf16Ref proj_w, proj_b;
    Bf16Ref norm2_w, norm2_b;
    Bf16Ref fc1_w, fc1_b;
    Bf16Ref fc2_w, fc2_b;
};

// Qwen2VL smart resize: multiples of `factor` (32), pixel count in [min_pixels, max_pixels]
static void smart_resize(int orig_h, int orig_w, int factor, int min_pixels, int max_pixels,
                         int& out_h, int& out_w) {
    int h_bar = std::max(factor, (int)std::llround((double)orig_h / factor) * factor);
    int w_bar = std::max(factor, (int)std::llround((double)orig_w / factor) * factor);
    if ((int64_t)h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((double)orig_h * (double)orig_w / (double)max_pixels);
        h_bar = std::max(factor, (int)std::floor((double)orig_h / beta / factor) * factor);
        w_bar = std::max(factor, (int)std::floor((double)orig_w / beta / factor) * factor);
    } else if ((int64_t)h_bar * w_bar < min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)orig_h * (double)orig_w));
        h_bar = std::max(factor, (int)std::ceil((double)orig_h * beta / factor) * factor);
        w_bar = std::max(factor, (int)std::ceil((double)orig_w * beta / factor) * factor);
    }
    out_h = h_bar;
    out_w = w_bar;
}

static bool decode_and_resize_rgba(const uint8_t* data, size_t len,
                                   const VisionConfig& cfg,
                                   int& orig_w, int& orig_h,
                                   int& res_w, int& res_h,
                                   std::vector<uint8_t>& rgba_out,
                                   std::string* err_out) {
    if (!data || len == 0) {
        if (err_out) *err_out = "Empty image bytes";
        return false;
    }
    CFDataRef cf_data = CFDataCreate(kCFAllocatorDefault, data, (CFIndex)len);
    if (!cf_data) {
        if (err_out) *err_out = "CFDataCreate failed";
        return false;
    }
    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
    CFRelease(cf_data);
    if (!src) {
        if (err_out) *err_out = "CGImageSourceCreateWithData failed";
        return false;
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
        if (err_out) *err_out = "Unsupported or corrupt image data";
        return false;
    }

    orig_w = (int)CGImageGetWidth(img);
    orig_h = (int)CGImageGetHeight(img);
    if (orig_w <= 0 || orig_h <= 0) {
        CGImageRelease(img);
        if (err_out) *err_out = "Invalid image dimensions";
        return false;
    }

    int factor = cfg.patch_size * cfg.spatial_merge_size; // 32
    smart_resize(orig_h, orig_w, factor, cfg.min_pixels, cfg.max_pixels, res_h, res_w);

    rgba_out.assign((size_t)res_w * (size_t)res_h * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba_out.data(),
        (size_t)res_w,
        (size_t)res_h,
        8,
        (size_t)res_w * 4,
        cs,
        (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(img);
        if (err_out) *err_out = "CGBitmapContextCreate failed";
        return false;
    }
    // White background so transparent PNGs don't turn black
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, res_w, res_h));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, res_w, res_h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    return true;
}

} // namespace

struct Qwen4VisionEncoder::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string model_dir;
    std::string prefix; // "vision_tower." or "model.vision_tower."
    VisionConfig cfg;

    bool available = false;
    bool loaded = false;
    std::mutex load_mu;

    // Single contiguous 64B-aligned shared Metal arena holding all 333 BF16 vision tensors (~893 MB)
    void* arena_ptr = nullptr;
    size_t arena_size = 0;
    id<MTLBuffer> arena_buf = nil;

    Bf16Ref patch_w, patch_b;
    Bf16Ref pos_embed;
    std::vector<VitBlockRefs> blocks;
    Bf16Ref merger_norm_w, merger_norm_b;
    Bf16Ref merger_fc1_w, merger_fc1_b;
    Bf16Ref merger_fc2_w, merger_fc2_b;

    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> pso_gemm = nil;
    id<MTLComputePipelineState> pso_add_pos = nil;
    id<MTLComputePipelineState> pso_ln = nil;
    id<MTLComputePipelineState> pso_qkv_rope = nil;
    id<MTLComputePipelineState> pso_sdpa = nil;

    // Reusable scratch buffers (grown on demand)
    int cap_patches = 0;
    id<MTLBuffer> buf_patches = nil;  // [N, 1536] float
    id<MTLBuffer> buf_idx4 = nil;     // [N] uint4
    id<MTLBuffer> buf_wt4 = nil;      // [N] float4
    id<MTLBuffer> buf_cos = nil;      // [N, 36] float
    id<MTLBuffer> buf_sin = nil;      // [N, 36] float
    id<MTLBuffer> buf_hidden = nil;   // [N, 1152] float
    id<MTLBuffer> buf_norm = nil;     // [N, 1152] float
    id<MTLBuffer> buf_qkv = nil;      // [N, 3456] float
    id<MTLBuffer> buf_Q = nil;        // [16, N, 72] half
    id<MTLBuffer> buf_K = nil;        // [16, N, 72] half
    id<MTLBuffer> buf_V = nil;        // [16, N, 72] half
    id<MTLBuffer> buf_attn = nil;     // [N, 1152] float
    id<MTLBuffer> buf_mlp = nil;      // [N, 4304] float
    id<MTLBuffer> buf_mfc1 = nil;     // [N/4, 4608] float
    id<MTLBuffer> buf_out = nil;      // [N/4, 2048] float

    ~Impl() {
        arena_buf = nil;
        if (arena_ptr) { free(arena_ptr); arena_ptr = nullptr; }
    }

    bool compile_kernels() {
        NSString* src = nil;
        std::vector<std::string> candidates = {
            "src/models/qwen4/kernels_vision.metal",
            "./src/models/qwen4/kernels_vision.metal",
        };
        NSString* exePath = [[NSBundle mainBundle] executablePath];
        if (exePath) {
            std::string dir = [[exePath stringByDeletingLastPathComponent] UTF8String];
            candidates.push_back(dir + "/src/models/qwen4/kernels_vision.metal");
        }
        for (const auto& p : candidates) {
            std::string s = read_text_file(p);
            if (!s.empty()) {
                src = [NSString stringWithUTF8String:s.c_str()];
                break;
            }
        }
        if (!src) {
            fprintf(stderr, "[baremetal/vision] Failed to locate src/models/qwen4/kernels_vision.metal\n");
            return false;
        }
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[baremetal/vision] Metal compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                fprintf(stderr, "[baremetal/vision] Missing Metal function: %s\n", name);
                return nil;
            }
            NSError* pe = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&pe];
            if (!p) {
                fprintf(stderr, "[baremetal/vision] PSO error (%s): %s\n", name,
                        pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return p;
        };
        pso_gemm     = make_pso("vit_bf16_gemm");
        pso_add_pos  = make_pso("vit_add_pos_embed");
        pso_ln       = make_pso("vit_layernorm");
        pso_qkv_rope = make_pso("vit_qkv_rope");
        pso_sdpa     = make_pso("vit_sdpa");
        return pso_gemm && pso_add_pos && pso_ln && pso_qkv_rope && pso_sdpa;
    }

    bool load_weights_and_kernels() {
        std::lock_guard<std::mutex> lk(load_mu);
        if (loaded) return true;
        if (!available) return false;

        double t0 = now_ms();
        if (!compile_kernels()) return false;

        std::string idx_str = read_text_file(model_dir + "/model.safetensors.index.json");
        if (idx_str.empty()) return false;
        JsonValue idx_j = JsonParser::parse(idx_str);
        const auto& wm = idx_j["weight_map"].obj;

        std::unordered_map<std::string, std::vector<std::string>> shard_keys;
        for (const auto& kv : wm) {
            if (kv.first.rfind(prefix, 0) == 0) {
                shard_keys[kv.second.as_str()].push_back(kv.first);
            }
        }
        if (shard_keys.empty()) {
            fprintf(stderr, "[baremetal/vision] No keys found with prefix %s\n", prefix.c_str());
            return false;
        }

        struct LoadItem {
            std::string shard_path;
            std::string key;
            uint64_t file_off;
            uint64_t arena_off;
            uint64_t nbytes;
        };
        std::vector<LoadItem> items;
        std::unordered_map<std::string, Bf16Ref> refs;
        uint64_t cursor = 0;

        for (const auto& sk : shard_keys) {
            std::string spath = model_dir + "/" + sk.first;
            int fd = open(spath.c_str(), O_RDONLY);
            if (fd < 0) {
                fprintf(stderr, "[baremetal/vision] Failed to open shard %s\n", spath.c_str());
                return false;
            }
            uint64_t hdr_len = 0;
            if (pread(fd, &hdr_len, 8, 0) != 8) { close(fd); return false; }
            std::string hdr_str(hdr_len, '\0');
            if (pread(fd, hdr_str.data(), hdr_len, 8) != (ssize_t)hdr_len) { close(fd); return false; }
            close(fd);

            JsonValue hdr = JsonParser::parse(hdr_str);
            uint64_t data_base = 8 + hdr_len;

            std::vector<std::pair<uint64_t, std::string>> ordered;
            for (const auto& k : sk.second) {
                if (!hdr.contains(k)) continue;
                ordered.push_back({(uint64_t)hdr[k]["data_offsets"][0].as_int(), k});
            }
            std::sort(ordered.begin(), ordered.end());

            for (const auto& [off0, k] : ordered) {
                uint64_t off1 = (uint64_t)hdr[k]["data_offsets"][1].as_int();
                uint64_t nb = off1 - off0;
                cursor = (cursor + 63ULL) & ~63ULL;
                items.push_back({spath, k, data_base + off0, cursor, nb});
                refs[k] = {cursor, nb};
                cursor += nb;
            }
        }

        size_t page_sz = (size_t)getpagesize();
        arena_size = (size_t)((cursor + page_sz - 1) & ~(page_sz - 1));
        if (posix_memalign(&arena_ptr, page_sz, arena_size) != 0) {
            fprintf(stderr, "[baremetal/vision] posix_memalign(%zu) failed\n", arena_size);
            return false;
        }

        // Read shard by shard sequentially
        std::unordered_map<std::string, int> fds;
        for (const auto& it : items) {
            int fd = -1;
            auto fit = fds.find(it.shard_path);
            if (fit == fds.end()) {
                fd = open(it.shard_path.c_str(), O_RDONLY);
                if (fd < 0) {
                    for (auto& kv : fds) close(kv.second);
                    return false;
                }
                fcntl(fd, F_NOCACHE, 1);
                fds[it.shard_path] = fd;
            } else {
                fd = fit->second;
            }
            uint8_t* dst = (uint8_t*)arena_ptr + it.arena_off;
            uint64_t rem = it.nbytes, off = it.file_off;
            while (rem > 0) {
                ssize_t r = pread(fd, dst, (size_t)rem, (off_t)off);
                if (r <= 0) {
                    for (auto& kv : fds) close(kv.second);
                    return false;
                }
                dst += r; off += (uint64_t)r; rem -= (uint64_t)r;
            }
        }
        for (auto& kv : fds) close(kv.second);

        arena_buf = [device newBufferWithBytesNoCopy:arena_ptr
                                             length:arena_size
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
        if (!arena_buf) {
            fprintf(stderr, "[baremetal/vision] newBufferWithBytesNoCopy failed\n");
            return false;
        }

        auto get_ref = [&](const std::string& suffix, Bf16Ref& dst) -> bool {
            auto it = refs.find(prefix + suffix);
            if (it == refs.end()) {
                fprintf(stderr, "[baremetal/vision] Missing tensor: %s%s\n", prefix.c_str(), suffix.c_str());
                return false;
            }
            dst = it->second;
            return true;
        };

        bool ok = true;
        ok &= get_ref("patch_embed.proj.weight", patch_w);
        ok &= get_ref("patch_embed.proj.bias", patch_b);
        ok &= get_ref("pos_embed.weight", pos_embed);
        ok &= get_ref("merger.norm.weight", merger_norm_w);
        ok &= get_ref("merger.norm.bias", merger_norm_b);
        ok &= get_ref("merger.linear_fc1.weight", merger_fc1_w);
        ok &= get_ref("merger.linear_fc1.bias", merger_fc1_b);
        ok &= get_ref("merger.linear_fc2.weight", merger_fc2_w);
        ok &= get_ref("merger.linear_fc2.bias", merger_fc2_b);

        blocks.resize(cfg.depth);
        for (int i = 0; i < cfg.depth; ++i) {
            std::string bp = "blocks." + std::to_string(i) + ".";
            auto& b = blocks[i];
            ok &= get_ref(bp + "norm1.weight", b.norm1_w);
            ok &= get_ref(bp + "norm1.bias", b.norm1_b);
            ok &= get_ref(bp + "attn.qkv.weight", b.qkv_w);
            ok &= get_ref(bp + "attn.qkv.bias", b.qkv_b);
            ok &= get_ref(bp + "attn.proj.weight", b.proj_w);
            ok &= get_ref(bp + "attn.proj.bias", b.proj_b);
            ok &= get_ref(bp + "norm2.weight", b.norm2_w);
            ok &= get_ref(bp + "norm2.bias", b.norm2_b);
            ok &= get_ref(bp + "mlp.linear_fc1.weight", b.fc1_w);
            ok &= get_ref(bp + "mlp.linear_fc1.bias", b.fc1_b);
            ok &= get_ref(bp + "mlp.linear_fc2.weight", b.fc2_w);
            ok &= get_ref(bp + "mlp.linear_fc2.bias", b.fc2_b);
        }
        if (!ok) return false;

        loaded = true;
        fprintf(stderr, "[baremetal/vision] Loaded Qwen4 ViT (%d layers, %.1f MB BF16) in %.0f ms\n",
                cfg.depth, (double)arena_size / 1e6, now_ms() - t0);
        return true;
    }

    void ensure_scratch(int N) {
        if (N <= cap_patches) return;
        int cap = std::max(N, 1024);
        cap_patches = cap;
        auto mk = [&](size_t sz) -> id<MTLBuffer> {
            return [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        };
        int D = cfg.hidden_size;
        int I = cfg.intermediate_size;
        int merge_u = cfg.spatial_merge_size * cfg.spatial_merge_size; // 4
        int M_m = (cap + merge_u - 1) / merge_u;
        int patch_dim = cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels;
        int half_dh = (D / cfg.num_heads) / 2;

        buf_patches = mk((size_t)cap * patch_dim * sizeof(float));
        buf_idx4    = mk((size_t)cap * 4 * sizeof(uint32_t));
        buf_wt4     = mk((size_t)cap * 4 * sizeof(float));
        buf_cos     = mk((size_t)cap * half_dh * sizeof(float));
        buf_sin     = mk((size_t)cap * half_dh * sizeof(float));
        buf_hidden  = mk((size_t)cap * D * sizeof(float));
        buf_norm    = mk((size_t)cap * D * sizeof(float));
        buf_qkv     = mk((size_t)cap * 3 * D * sizeof(float));
        buf_Q       = mk((size_t)cap * D * sizeof(uint16_t));
        buf_K       = mk((size_t)cap * D * sizeof(uint16_t));
        buf_V       = mk((size_t)cap * D * sizeof(uint16_t));
        buf_attn    = mk((size_t)cap * D * sizeof(float));
        buf_mlp     = mk((size_t)cap * I * sizeof(float));
        buf_mfc1    = mk((size_t)M_m * (D * merge_u) * sizeof(float));
        buf_out     = mk((size_t)M_m * cfg.out_hidden_size * sizeof(float));
    }

    void enc_gemm(id<MTLComputeCommandEncoder> enc,
                  id<MTLBuffer> X, const Bf16Ref& W, const Bf16Ref& B, id<MTLBuffer> Y,
                  uint32_t M, uint32_t N, uint32_t K, uint32_t op_mode) {
        [enc setComputePipelineState:pso_gemm];
        [enc setBuffer:X offset:0 atIndex:0];
        [enc setBuffer:arena_buf offset:W.off atIndex:1];
        [enc setBuffer:arena_buf offset:B.off atIndex:2];
        [enc setBuffer:Y offset:0 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc setBytes:&op_mode length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_ln(id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> X, const Bf16Ref& W, const Bf16Ref& B, id<MTLBuffer> Y,
                uint32_t N, uint32_t D) {
        float eps = cfg.eps;
        [enc setComputePipelineState:pso_ln];
        [enc setBuffer:X offset:0 atIndex:0];
        [enc setBuffer:arena_buf offset:W.off atIndex:1];
        [enc setBuffer:arena_buf offset:B.off atIndex:2];
        [enc setBuffer:Y offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

Qwen4VisionEncoder::Qwen4VisionEncoder() : impl_(std::make_unique<Impl>()) {}
Qwen4VisionEncoder::~Qwen4VisionEncoder() = default;

bool Qwen4VisionEncoder::probe(VisMtlDev device, VisMtlQueue queue, const std::string& model_dir) {
    impl_->device = device;
    impl_->queue = queue;
    impl_->model_dir = model_dir;
    impl_->available = false;

    std::string cfg_str = read_text_file(model_dir + "/config.json");
    if (cfg_str.empty()) return false;
    JsonValue j = JsonParser::parse(cfg_str);
    if (!j.contains("vision_config") || !j["vision_config"].is_obj()) return false;

    const auto& vc = j["vision_config"];
    auto gi = [&](const char* k, int def) {
        return vc.contains(k) ? (int)vc[k].as_int(def) : def;
    };
    impl_->cfg.depth                   = gi("depth", 27);
    impl_->cfg.hidden_size             = gi("hidden_size", 1152);
    impl_->cfg.intermediate_size       = gi("intermediate_size", 4304);
    impl_->cfg.num_heads               = gi("num_heads", 16);
    impl_->cfg.num_position_embeddings = gi("num_position_embeddings", 2304);
    impl_->cfg.out_hidden_size         = gi("out_hidden_size", 2048);
    impl_->cfg.patch_size              = gi("patch_size", 16);
    impl_->cfg.spatial_merge_size      = gi("spatial_merge_size", 2);
    impl_->cfg.temporal_patch_size     = gi("temporal_patch_size", 2);
    impl_->cfg.in_channels             = gi("in_channels", 3);

    std::string idx_str = read_text_file(model_dir + "/model.safetensors.index.json");
    if (idx_str.empty()) return false;
    JsonValue ij = JsonParser::parse(idx_str);
    if (!ij.contains("weight_map") || !ij["weight_map"].is_obj()) return false;
    const auto& wm = ij["weight_map"].obj;

    if (wm.count("vision_tower.patch_embed.proj.weight")) {
        impl_->prefix = "vision_tower.";
        impl_->available = true;
    } else if (wm.count("model.vision_tower.patch_embed.proj.weight")) {
        impl_->prefix = "model.vision_tower.";
        impl_->available = true;
    }
    return impl_->available;
}

bool Qwen4VisionEncoder::is_available() const { return impl_->available; }
bool Qwen4VisionEncoder::is_loaded() const { return impl_->loaded; }
const VisionConfig& Qwen4VisionEncoder::config() const { return impl_->cfg; }

bool Qwen4VisionEncoder::encode_image(const uint8_t* bytes, size_t nbytes, EncodedImage& out, std::string* err_out) {
    if (!impl_->available) {
        if (err_out) *err_out = "Vision tower not present in this checkpoint";
        return false;
    }
    if (!impl_->load_weights_and_kernels()) {
        if (err_out) *err_out = "Failed to load Qwen4 vision weights/kernels";
        return false;
    }

    double t0 = now_ms();
    std::vector<uint8_t> rgba;
    if (!decode_and_resize_rgba(bytes, nbytes, impl_->cfg,
                                out.orig_w, out.orig_h,
                                out.resized_w, out.resized_h,
                                rgba, err_out)) {
        return false;
    }

    const auto& c = impl_->cfg;
    const int ps = c.patch_size;         // 16
    const int ms = c.spatial_merge_size; // 2
    const int tp = c.temporal_patch_size;// 2
    const int grid_h = out.resized_h / ps;
    const int grid_w = out.resized_w / ps;
    const int mh = grid_h / ms;
    const int mw = grid_w / ms;
    const int N = grid_h * grid_w;
    const int N_merged = mh * mw;
    const int patch_dim = tp * ps * ps * 3; // 1536
    const int D = c.hidden_size;            // 1152
    const int H = c.num_heads;              // 16
    const int Dh = D / H;                   // 72
    const int half_dh = Dh / 2;             // 36
    const int q_dim = half_dh / 2;          // 18
    const int grid_side = (int)std::llround(std::sqrt((double)c.num_position_embeddings)); // 48

    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.merged_h = mh;
    out.merged_w = mw;
    out.num_tokens = N_merged;

    impl_->ensure_scratch(N);

    // 1. Pack patches in 2x2 spatial-merge order + bilinear pos_embed indices/weights + 2D RoPE cos/sin
    float* p_patches = (float*)[impl_->buf_patches contents];
    uint32_t* p_idx4 = (uint32_t*)[impl_->buf_idx4 contents];
    float* p_wt4     = (float*)[impl_->buf_wt4 contents];
    float* p_cos     = (float*)[impl_->buf_cos contents];
    float* p_sin     = (float*)[impl_->buf_sin contents];

    float inv_freq[32];
    for (int i = 0; i < q_dim; ++i) {
        inv_freq[i] = 1.0f / std::pow(c.rope_theta, (float)(2 * i) / (float)half_dh);
    }

    const float scale_pix = 2.0f / 255.0f;
    int p_idx = 0;
    for (int bh = 0; bh < mh; ++bh) {
        for (int bw = 0; bw < mw; ++bw) {
            for (int sh = 0; sh < ms; ++sh) {
                for (int sw = 0; sw < ms; ++sw) {
                    int ph = bh * ms + sh;
                    int pw = bw * ms + sw;

                    // Patch pixels: [Kt=2, Kh=16, Kw=16, C=3] (matches MLX Conv3D [1152, 2, 16, 16, 3])
                    float* dst0 = p_patches + (size_t)p_idx * patch_dim;
                    float* dst1 = dst0 + ps * ps * 3;
                    int y0 = ph * ps;
                    int x0 = pw * ps;
                    for (int py = 0; py < ps; ++py) {
                        const uint8_t* row = rgba.data() + ((size_t)(y0 + py) * out.resized_w + x0) * 4;
                        float* r0 = dst0 + py * ps * 3;
                        float* r1 = dst1 + py * ps * 3;
                        for (int px = 0; px < ps; ++px) {
                            float rf = row[px * 4 + 0] * scale_pix - 1.0f;
                            float gf = row[px * 4 + 1] * scale_pix - 1.0f;
                            float bf = row[px * 4 + 2] * scale_pix - 1.0f;
                            r0[px * 3 + 0] = rf; r0[px * 3 + 1] = gf; r0[px * 3 + 2] = bf;
                            r1[px * 3 + 0] = rf; r1[px * 3 + 1] = gf; r1[px * 3 + 2] = bf;
                        }
                    }

                    // Bilinear 48x48 pos_embed interpolation (align_corners=True)
                    float yf = (grid_h > 1) ? ((float)ph * (float)(grid_side - 1) / (float)(grid_h - 1)) : 0.0f;
                    float xf = (grid_w > 1) ? ((float)pw * (float)(grid_side - 1) / (float)(grid_w - 1)) : 0.0f;
                    int iy0 = (int)std::floor(yf);
                    int ix0 = (int)std::floor(xf);
                    int iy1 = std::min(iy0 + 1, grid_side - 1);
                    int ix1 = std::min(ix0 + 1, grid_side - 1);
                    float dy = yf - (float)iy0;
                    float dx = xf - (float)ix0;

                    p_idx4[p_idx * 4 + 0] = (uint32_t)(iy0 * grid_side + ix0);
                    p_idx4[p_idx * 4 + 1] = (uint32_t)(iy0 * grid_side + ix1);
                    p_idx4[p_idx * 4 + 2] = (uint32_t)(iy1 * grid_side + ix0);
                    p_idx4[p_idx * 4 + 3] = (uint32_t)(iy1 * grid_side + ix1);
                    p_wt4[p_idx * 4 + 0]  = (1.0f - dy) * (1.0f - dx);
                    p_wt4[p_idx * 4 + 1]  = (1.0f - dy) * dx;
                    p_wt4[p_idx * 4 + 2]  = dy * (1.0f - dx);
                    p_wt4[p_idx * 4 + 3]  = dy * dx;

                    // 2D axial RoPE: [0..17] = ph * inv_freq, [18..35] = pw * inv_freq
                    float* cp = p_cos + (size_t)p_idx * half_dh;
                    float* sp = p_sin + (size_t)p_idx * half_dh;
                    for (int i = 0; i < q_dim; ++i) {
                        float ah = (float)ph * inv_freq[i];
                        float aw = (float)pw * inv_freq[i];
                        cp[i]         = std::cos(ah);
                        sp[i]         = std::sin(ah);
                        cp[q_dim + i] = std::cos(aw);
                        sp[q_dim + i] = std::sin(aw);
                    }
                    ++p_idx;
                }
            }
        }
    }

    // 2. Encode entire ViT (PatchEmbed + PosEmbed + 27 Blocks + Spatial Merger) in 1 Metal CommandBuffer
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // PatchEmbed: [N, 1536] @ [1152, 1536]^T + bias -> buf_hidden [N, 1152]
        impl_->enc_gemm(enc, impl_->buf_patches, impl_->patch_w, impl_->patch_b, impl_->buf_hidden,
                        (uint32_t)N, (uint32_t)D, (uint32_t)patch_dim, 0);

        // Add bilinear pos_embed
        uint32_t uD = (uint32_t)D, uN = (uint32_t)N, uH = (uint32_t)H, uDh = (uint32_t)Dh;
        [enc setComputePipelineState:impl_->pso_add_pos];
        [enc setBuffer:impl_->buf_hidden offset:0 atIndex:0];
        [enc setBuffer:impl_->arena_buf offset:impl_->pos_embed.off atIndex:1];
        [enc setBuffer:impl_->buf_idx4 offset:0 atIndex:2];
        [enc setBuffer:impl_->buf_wt4 offset:0 atIndex:3];
        [enc setBytes:&uD length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 27 Transformer Blocks
        for (int l = 0; l < c.depth; ++l) {
            const auto& blk = impl_->blocks[l];

            // norm1 -> qkv -> rope -> sdpa -> proj (+residual into buf_hidden)
            impl_->enc_ln(enc, impl_->buf_hidden, blk.norm1_w, blk.norm1_b, impl_->buf_norm, uN, uD);
            impl_->enc_gemm(enc, impl_->buf_norm, blk.qkv_w, blk.qkv_b, impl_->buf_qkv,
                            uN, (uint32_t)(3 * D), uD, 0);

            [enc setComputePipelineState:impl_->pso_qkv_rope];
            [enc setBuffer:impl_->buf_qkv offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_cos offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_sin offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_Q offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_K offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_V offset:0 atIndex:5];
            [enc setBytes:&uN length:4 atIndex:6];
            [enc setBytes:&uH length:4 atIndex:7];
            [enc setBytes:&uDh length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(H, N, 1)
                threadsPerThreadgroup:MTLSizeMake(half_dh, 1, 1)];

            [enc setComputePipelineState:impl_->pso_sdpa];
            [enc setBuffer:impl_->buf_Q offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_K offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_V offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_attn offset:0 atIndex:3];
            [enc setBytes:&uN length:4 atIndex:4];
            [enc setBytes:&uH length:4 atIndex:5];
            [enc setBytes:&uDh length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N, H, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            impl_->enc_gemm(enc, impl_->buf_attn, blk.proj_w, blk.proj_b, impl_->buf_hidden,
                            uN, uD, uD, 1); // op_mode=1: += residual

            // norm2 -> fc1 (gelu_tanh) -> fc2 (+residual into buf_hidden)
            impl_->enc_ln(enc, impl_->buf_hidden, blk.norm2_w, blk.norm2_b, impl_->buf_norm, uN, uD);
            impl_->enc_gemm(enc, impl_->buf_norm, blk.fc1_w, blk.fc1_b, impl_->buf_mlp,
                            uN, (uint32_t)c.intermediate_size, uD, 2); // op_mode=2: gelu_tanh
            impl_->enc_gemm(enc, impl_->buf_mlp, blk.fc2_w, blk.fc2_b, impl_->buf_hidden,
                            uN, uD, (uint32_t)c.intermediate_size, 1); // op_mode=1: += residual
        }

        // Spatial 2x2 Merger (use_postshuffle_norm = false -> LayerNorm on [N, 1152], then view as [N/4, 4608])
        impl_->enc_ln(enc, impl_->buf_hidden, impl_->merger_norm_w, impl_->merger_norm_b, impl_->buf_norm, uN, uD);
        uint32_t merge_dim = (uint32_t)(D * ms * ms); // 4608
        impl_->enc_gemm(enc, impl_->buf_norm, impl_->merger_fc1_w, impl_->merger_fc1_b, impl_->buf_mfc1,
                        (uint32_t)N_merged, merge_dim, merge_dim, 3); // op_mode=3: exact GELU
        impl_->enc_gemm(enc, impl_->buf_mfc1, impl_->merger_fc2_w, impl_->merger_fc2_b, impl_->buf_out,
                        (uint32_t)N_merged, (uint32_t)c.out_hidden_size, merge_dim, 0);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    size_t out_floats = (size_t)N_merged * (size_t)c.out_hidden_size;
    out.embeddings.resize(out_floats);
    memcpy(out.embeddings.data(), [impl_->buf_out contents], out_floats * sizeof(float));
    out.encode_ms = now_ms() - t0;

    fprintf(stderr, "[baremetal/vision] Encoded %dx%d -> %dx%d (%d patches -> %d vision tokens) in %.1f ms\n",
            out.orig_w, out.orig_h, out.resized_w, out.resized_h, N, N_merged, out.encode_ms);
    return true;
}

} // namespace baremetal::qwen4
