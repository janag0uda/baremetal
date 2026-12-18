#import "weights.hpp"
#import "dsp.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace baremetal::acemusic {
using baremetal::JsonParser;
using baremetal::JsonValue;

namespace {

struct STEntry {
    uint64_t abs_off = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct STFile {
    std::unordered_map<std::string, STEntry> tensors;
    size_t file_idx = 0;
    const uint8_t* base = nullptr;
    AceMtlBuf buf = nullptr;
};

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

bool pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = std::min<size_t>(nbytes - done, 64ULL * 1024ULL * 1024ULL);
        ssize_t r = pread(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

bool parse_st_header_json(const std::string& hstr, uint64_t data_base, std::unordered_map<std::string, STEntry>& out) {
    JsonValue hj = JsonParser::parse(hstr);
    if (!hj.is_obj()) return false;
    for (const auto& kv : hj.obj) {
        if (kv.first == "__metadata__" || !kv.second.is_obj()) continue;
        const auto& info = kv.second;
        if (!info.contains("data_offsets") || !info["data_offsets"].is_arr() || info["data_offsets"].arr.size() < 2) continue;
        uint64_t lo = (uint64_t)info["data_offsets"][0].as_int();
        uint64_t hi = (uint64_t)info["data_offsets"][1].as_int();
        STEntry e;
        e.abs_off = data_base + lo;
        e.nbytes = hi - lo;
        e.dtype = info.contains("dtype") ? info["dtype"].as_str() : "";
        if (info.contains("shape") && info["shape"].is_arr()) {
            for (const auto& s : info["shape"].arr) e.shape.push_back(s.as_int());
        }
        out[kv.first] = std::move(e);
    }
    return true;
}

bool parse_st_header(const uint8_t* data, size_t fsize, std::unordered_map<std::string, STEntry>& out) {
    if (fsize < 16) return false;
    uint64_t hlen = 0;
    std::memcpy(&hlen, data, 8);
    if (8 + hlen > fsize) return false;
    std::string hstr((const char*)(data + 8), (size_t)hlen);
    return parse_st_header_json(hstr, 8 + hlen, out);
}

bool load_safetensors_gpu(const std::string& path,
                          AceMtlDev device,
                          std::vector<MappedFile>& files,
                          uint64_t& total_bytes,
                          STFile& out) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[acemusic] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        close(fd);
        return false;
    }
    size_t fsize = (size_t)st.st_size;

    // 1. Read 8-byte header length + JSON header first so tensor payload starts at byte 0
    //    of the page-aligned MTLBuffer (guarantees 16-byte Metal alignment even when 8+hlen is odd!).
    uint64_t hlen = 0;
    if (!pread_all(fd, &hlen, 8, 0) || 8 + hlen > fsize) {
        close(fd);
        fprintf(stderr, "[acemusic] Bad safetensors header length in %s\n", path.c_str());
        return false;
    }
    std::string hstr((size_t)hlen, '\0');
    if (!pread_all(fd, hstr.data(), (size_t)hlen, 8)) {
        close(fd);
        return false;
    }
    if (!parse_st_header_json(hstr, 0 /* payload starts at buffer offset 0! */, out.tensors)) {
        close(fd);
        fprintf(stderr, "[acemusic] Bad safetensors header JSON in %s\n", path.c_str());
        return false;
    }

    const uint64_t payload_off = 8 + hlen;
    const size_t payload_sz = fsize - (size_t)payload_off;
    size_t page = (size_t)getpagesize();
    size_t aligned = (payload_sz + page - 1) & ~(page - 1);
    if (aligned == 0) aligned = page;

    fcntl(fd, F_NOCACHE, 1);
    void* mem = nullptr;
    if (posix_memalign(&mem, page, aligned) != 0 || !mem) {
        close(fd);
        return false;
    }
    if (aligned > payload_sz) std::memset((uint8_t*)mem + payload_sz, 0, aligned - payload_sz);

    // 2. Parallel pread of payload directly into page-aligned GPU buffer
    const int n_threads = (payload_sz > 64ULL * 1024ULL * 1024ULL) ? 8 : 1;
    std::atomic<bool> ok{true};
    if (n_threads == 1) {
        if (!pread_all(fd, mem, payload_sz, payload_off)) ok.store(false);
    } else {
        size_t chunk = (payload_sz + n_threads - 1) / n_threads;
        std::vector<std::thread> threads;
        for (int t = 0; t < n_threads; ++t) {
            size_t lo = (size_t)t * chunk;
            if (lo >= payload_sz) break;
            size_t len = std::min(chunk, payload_sz - lo);
            threads.emplace_back([&, lo, len]() {
                if (!pread_all(fd, (uint8_t*)mem + lo, len, payload_off + lo)) ok.store(false);
            });
        }
        for (auto& th : threads) th.join();
    }
    close(fd);
    if (!ok.load()) {
        free(mem);
        fprintf(stderr, "[acemusic] Failed reading %s\n", path.c_str());
        return false;
    }

    id<MTLBuffer> mb = [device newBufferWithBytesNoCopy:mem
                                                 length:aligned
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!mb) {
        free(mem);
        fprintf(stderr, "[acemusic] Failed wrapping MTLBuffer for %s\n", path.c_str());
        return false;
    }

    MappedFile mf;
    mf.fd = -1;
    mf.ptr = mem;
    mf.file_size = payload_sz;
    mf.aligned_size = aligned;
    mf.is_malloc = true;
    mf.mtl_buf = mb;
    out.file_idx = files.size();
    out.base = (const uint8_t*)mem;
    out.buf = mb;
    files.push_back(std::move(mf));
    total_bytes += payload_sz;
    return true;
}

RawTensor make_raw(const STFile& st, const std::string& name, bool required = true) {
    RawTensor t;
    auto it = st.tensors.find(name);
    if (it == st.tensors.end()) {
        if (required) fprintf(stderr, "[acemusic] Missing tensor: %s\n", name.c_str());
        return t;
    }
    const auto& e = it->second;
    t.buf = st.buf;
    t.off = e.abs_off;
    t.nbytes = e.nbytes;
    t.host_ptr = st.base + e.abs_off;
    t.is_f32 = (e.dtype == "F32");
    t.is_f16 = (e.dtype == "F16");
    if (e.shape.size() >= 2) {
        t.rows = (int)e.shape[0];
        t.cols = (int)e.shape[1];
    } else if (e.shape.size() == 1) {
        t.rows = 1;
        t.cols = (int)e.shape[0];
    }
    return t;
}

Q8Tensor make_q8(const STFile& st, const std::string& prefix, int gs = 64) {
    Q8Tensor q;
    auto iw = st.tensors.find(prefix + ".weight");
    auto is = st.tensors.find(prefix + ".scales");
    auto ib = st.tensors.find(prefix + ".biases");
    if (iw == st.tensors.end() || is == st.tensors.end() || ib == st.tensors.end()) {
        fprintf(stderr, "[acemusic] Missing Q8 tensor: %s\n", prefix.c_str());
        return q;
    }
    q.w_buf = st.buf; q.w_off = iw->second.abs_off;
    q.s_buf = st.buf; q.s_off = is->second.abs_off;
    q.b_buf = st.buf; q.b_off = ib->second.abs_off;
    q.out_dim = (int)iw->second.shape[0];
    q.in_dim = (int)iw->second.shape[1] * 4; // 4 uint8 weights packed per U32
    q.group_size = gs;
    return q;
}

RawTensor alloc_buf_copy(AceMtlDev device, std::vector<AceMtlBuf>& extra,
                         const void* data, size_t nbytes,
                         bool is_f32, bool is_f16, int rows, int cols) {
    RawTensor t;
    size_t alloc_sz = std::max<size_t>(nbytes, 16);
    id<MTLBuffer> b = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (data && nbytes > 0) std::memcpy([b contents], data, nbytes);
    extra.push_back(b);
    t.buf = b;
    t.off = 0;
    t.nbytes = nbytes;
    t.host_ptr = (const uint8_t*)[b contents];
    t.is_f32 = is_f32;
    t.is_f16 = is_f16;
    t.rows = rows;
    t.cols = cols;
    return t;
}

// Convert F32 tensor from host STFile to FP16 Metal buffer
RawTensor upload_f32_as_f16(AceMtlDev device, std::vector<AceMtlBuf>& extra,
                            const STFile& st, const std::string& name, int rows, int cols) {
    auto it = st.tensors.find(name);
    if (it == st.tensors.end()) {
        fprintf(stderr, "[acemusic] Missing decoder tensor: %s\n", name.c_str());
        return {};
    }
    const float* src = (const float*)(st.base + it->second.abs_off);
    size_t count = it->second.nbytes / sizeof(float);
    std::vector<uint16_t> fp16(count);
    for (size_t i = 0; i < count; ++i) fp16[i] = f32_to_f16(src[i]);
    return alloc_buf_copy(device, extra, fp16.data(), fp16.size() * sizeof(uint16_t), false, true, rows, cols);
}

RawTensor upload_f32(AceMtlDev device, std::vector<AceMtlBuf>& extra,
                     const STFile& st, const std::string& name, int rows, int cols) {
    auto it = st.tensors.find(name);
    if (it == st.tensors.end()) {
        fprintf(stderr, "[acemusic] Missing decoder tensor: %s\n", name.c_str());
        return {};
    }
    const void* src = st.base + it->second.abs_off;
    return alloc_buf_copy(device, extra, src, it->second.nbytes, true, false, rows, cols);
}

// Exact match to audio_decoder.py:_phases(kernel, stride)
struct AxisPhaseGroup {
    int low = 0;
    int high = 0;
    std::vector<int> phases;
    std::vector<std::vector<int>> taps; // taps[phase_idx][tap_idx]
};

std::vector<AxisPhaseGroup> compute_axis_phases(int kernel, int stride) {
    int padding = (kernel - stride) / 2;
    int count = kernel / stride;
    std::map<std::pair<int, int>, AxisPhaseGroup> groups;
    for (int phase = 0; phase < stride; ++phase) {
        int shift = (phase + padding) / stride;
        int first = (phase + padding) % stride;
        int low = count - 1 - shift;
        int high = shift;
        auto& g = groups[{low, high}];
        g.low = low;
        g.high = high;
        g.phases.push_back(phase);
        std::vector<int> t(count);
        for (int idx = 0; idx < count; ++idx) {
            t[idx] = stride * (count - 1 - idx) + first;
        }
        g.taps.push_back(std::move(t));
    }
    std::vector<AxisPhaseGroup> out;
    for (auto& kv : groups) out.push_back(std::move(kv.second));
    return out;
}

bool load_dit_tower(const STFile& st,
                    const std::string& prefix,
                    const std::string& norm_key,
                    const std::string& embed_key,
                    const DitTowerConfig& cfg,
                    AceMtlDev device,
                    std::vector<AceMtlBuf>& extra,
                    DitTowerWeights& out) {
    out.cfg = cfg;
    if (!embed_key.empty()) {
        out.embed_tokens = make_raw(st, embed_key);
        if (!out.embed_tokens.buf) return false;
    }
    out.final_norm = make_raw(st, norm_key);
    if (!out.final_norm.buf) return false;

    out.layers.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        DitLayerWeights& l = out.layers[i];
        std::string p = prefix + "layers." + std::to_string(i) + ".";
        l.is_linear = (i % 4 != 3);
        l.input_layernorm = make_raw(st, p + "input_layernorm.weight");
        l.post_attention_layernorm = make_raw(st, p + "post_attention_layernorm.weight");
        l.gate_proj = make_raw(st, p + "mlp.gate_proj.weight");
        l.up_proj   = make_raw(st, p + "mlp.up_proj.weight");
        l.down_proj = make_raw(st, p + "mlp.down_proj.weight");
        if (!l.input_layernorm.buf || !l.gate_proj.buf) return false;

        if (l.is_linear) {
            l.in_proj_qkv = make_raw(st, p + "linear_attn.in_proj_qkv.weight");
            l.in_proj_z   = make_raw(st, p + "linear_attn.in_proj_z.weight");
            l.in_proj_a   = make_raw(st, p + "linear_attn.in_proj_a.weight");
            l.in_proj_b   = make_raw(st, p + "linear_attn.in_proj_b.weight");
            l.out_proj    = make_raw(st, p + "linear_attn.out_proj.weight");
            l.conv1d_w    = make_raw(st, p + "linear_attn.conv1d.weight");
            l.A_log       = make_raw(st, p + "linear_attn.A_log");
            l.dt_bias     = make_raw(st, p + "linear_attn.dt_bias");
            l.gdn_norm    = make_raw(st, p + "linear_attn.norm.weight");
            if (!l.in_proj_qkv.buf || !l.conv1d_w.buf) return false;
        } else {
            l.q_proj = make_raw(st, p + "self_attn.q_proj.weight");
            l.k_proj = make_raw(st, p + "self_attn.k_proj.weight");
            l.v_proj = make_raw(st, p + "self_attn.v_proj.weight");
            l.o_proj = make_raw(st, p + "self_attn.o_proj.weight");
            l.q_norm = make_raw(st, p + "self_attn.q_norm.weight");
            l.k_norm = make_raw(st, p + "self_attn.k_norm.weight");
            if (!l.q_proj.buf || !l.q_norm.buf) return false;
        }

        // Backbone layers 18..23 have critical 16-slot audio refiner
        if (cfg.bidirectional && i >= 18 && i < 24) {
            RawTensor rk = make_raw(st, p + "refiner_key");
            RawTensor rv = make_raw(st, p + "refiner_value");
            RawTensor rs = make_raw(st, p + "refiner_scale");
            if (!rk.buf || !rv.buf || !rs.buf) {
                fprintf(stderr, "[acemusic] FATAL: Missing DiT audio refiner at layer %d!\n", i);
                return false;
            }
            int heads = l.is_linear ? cfg.gdn_heads : cfg.num_heads;
            int dim = cfg.hidden_size / heads; // 128 for GDN, 256 for Attn
            std::vector<float> k_pack(heads * 16 * dim);
            std::vector<float> v_pack(heads * 16 * dim);
            const uint16_t* rk_src = (const uint16_t*)rk.host_ptr;
            const uint16_t* rv_src = (const uint16_t*)rv.host_ptr;
            for (int h = 0; h < heads; ++h) {
                for (int slot = 0; slot < 16; ++slot) {
                    for (int d = 0; d < dim; ++d) {
                        size_t src_idx = (size_t)slot * cfg.hidden_size + (size_t)h * dim + d;
                        size_t dst_idx = ((size_t)h * 16 + slot) * dim + d;
                        k_pack[dst_idx] = bf16_to_f32(rk_src[src_idx]);
                        v_pack[dst_idx] = bf16_to_f32(rv_src[src_idx]);
                    }
                }
            }
            l.refiner_key = alloc_buf_copy(device, extra, k_pack.data(), k_pack.size() * sizeof(float), true, false, heads * 16, dim);
            l.refiner_value = alloc_buf_copy(device, extra, v_pack.data(), v_pack.size() * sizeof(float), true, false, heads * 16, dim);
            std::memcpy(&l.refiner_scale, rs.host_ptr, sizeof(float));
            l.has_refiner = true;
        }
    }
    return true;
}

} // namespace

AceMusicWeights::~AceMusicWeights() {
    extra_bufs.clear();
    for (auto& f : files) {
        f.mtl_buf = nil;
        if (f.is_malloc) {
            if (f.ptr) free(f.ptr);
        } else if (f.ptr && f.ptr != MAP_FAILED) {
            munmap(f.ptr, f.aligned_size);
        }
        if (f.fd >= 0) close(f.fd);
    }
}

bool AceMusicWeights::load(const std::string& model_dir, AceMtlDev device, bool warm_pages) {
    (void)warm_pages;

    // ------------------------------------------------------------------------
    // 1. Parse LM configs & load lm-mlx-8bit/model.safetensors + loop weights
    // ------------------------------------------------------------------------
    std::string lm_dir = model_dir + "/lm-mlx-8bit";
    {
        std::string s = read_file_str(lm_dir + "/config.json");
        if (s.empty()) {
            fprintf(stderr, "[acemusic] Missing %s/config.json\n", lm_dir.c_str());
            return false;
        }
        JsonValue cj = JsonParser::parse(s);
        const JsonValue& tc = cj.contains("text_config") ? cj["text_config"] : cj;
        if (tc.contains("vocab_size")) lm.cfg.vocab_size = (int)tc["vocab_size"].as_int(280845);
        if (tc.contains("hidden_size")) lm.cfg.hidden_size = (int)tc["hidden_size"].as_int(2048);
        if (tc.contains("intermediate_size")) lm.cfg.intermediate_size = (int)tc["intermediate_size"].as_int(6144);
        if (tc.contains("num_hidden_layers")) lm.cfg.num_layers = (int)tc["num_hidden_layers"].as_int(24);
        if (tc.contains("num_attention_heads")) lm.cfg.num_heads = (int)tc["num_attention_heads"].as_int(8);
        if (tc.contains("num_key_value_heads")) lm.cfg.num_kv_heads = (int)tc["num_key_value_heads"].as_int(2);
        if (tc.contains("head_dim")) lm.cfg.head_dim = (int)tc["head_dim"].as_int(256);
        if (tc.contains("rms_norm_eps")) lm.cfg.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(1e-6);
    }
    {
        std::string ls = read_file_str(lm_dir + "/loop/config.json");
        if (!ls.empty()) {
            JsonValue lj = JsonParser::parse(ls);
            if (lj.contains("depth")) lm.loop.default_depth = (int)lj["depth"].as_int(2);
            if (lj.contains("ortho_eps")) lm.loop.ortho_eps = (float)lj["ortho_eps"].as_double(1e-6);
            if (lj.contains("layout") && lj["layout"].is_arr() && lj["layout"].arr.size() == 3) {
                lm.loop.core_start = (int)lj["layout"][0].as_int(8);
                lm.loop.core_end = lm.loop.core_start + (int)lj["layout"][1].as_int(8);
            }
        }
    }

    STFile lm_st;
    if (!load_safetensors_gpu(lm_dir + "/model.safetensors", device, files, total_weight_bytes, lm_st)) return false;

    lm.embed_tokens = make_q8(lm_st, "language_model.model.embed_tokens", 64);
    lm.final_norm   = make_raw(lm_st, "language_model.model.norm.weight");
    if (!lm.embed_tokens.w_buf || !lm.final_norm.buf) return false;

    lm.layers.resize(lm.cfg.num_layers);
    for (int i = 0; i < lm.cfg.num_layers; ++i) {
        LMLayerWeights& l = lm.layers[i];
        std::string p = "language_model.model.layers." + std::to_string(i) + ".";
        l.is_linear = (i % 4 != 3);
        l.input_layernorm = make_raw(lm_st, p + "input_layernorm.weight");
        l.post_attention_layernorm = make_raw(lm_st, p + "post_attention_layernorm.weight");
        l.gate_proj = make_q8(lm_st, p + "mlp.gate_proj", 64);
        l.up_proj   = make_q8(lm_st, p + "mlp.up_proj", 64);
        l.down_proj = make_q8(lm_st, p + "mlp.down_proj", 64);
        if (!l.input_layernorm.buf || !l.gate_proj.w_buf) return false;

        if (l.is_linear) {
            l.in_proj_qkv = make_q8(lm_st, p + "linear_attn.in_proj_qkv", 64);
            l.in_proj_z   = make_q8(lm_st, p + "linear_attn.in_proj_z", 64);
            l.in_proj_a   = make_q8(lm_st, p + "linear_attn.in_proj_a", 64);
            l.in_proj_b   = make_q8(lm_st, p + "linear_attn.in_proj_b", 64);
            l.out_proj    = make_q8(lm_st, p + "linear_attn.out_proj", 64);
            l.conv1d_w    = make_raw(lm_st, p + "linear_attn.conv1d.weight");
            l.A_log       = make_raw(lm_st, p + "linear_attn.A_log");
            l.dt_bias     = make_raw(lm_st, p + "linear_attn.dt_bias");
            l.gdn_norm    = make_raw(lm_st, p + "linear_attn.norm.weight");
            if (!l.in_proj_qkv.w_buf || !l.conv1d_w.buf) return false;
        } else {
            l.q_proj = make_q8(lm_st, p + "self_attn.q_proj", 64);
            l.k_proj = make_q8(lm_st, p + "self_attn.k_proj", 64);
            l.v_proj = make_q8(lm_st, p + "self_attn.v_proj", 64);
            l.o_proj = make_q8(lm_st, p + "self_attn.o_proj", 64);
            l.q_norm = make_raw(lm_st, p + "self_attn.q_norm.weight");
            l.k_norm = make_raw(lm_st, p + "self_attn.k_norm.weight");
            if (!l.q_proj.w_buf || !l.q_norm.buf) return false;
        }
    }

    // Load loop weights
    STFile loop_st;
    if (!load_safetensors_gpu(lm_dir + "/loop/weights.safetensors", device, files, total_weight_bytes, loop_st)) return false;
    lm.loop.projection = make_raw(loop_st, "projection.weight");
    RawTensor dt_raw = make_raw(loop_st, "dt_bias");
    RawTensor la_raw = make_raw(loop_st, "log_a");
    if (!lm.loop.projection.buf || !dt_raw.buf || !la_raw.buf) return false;
    {
        const int D = lm.cfg.hidden_size;
        std::vector<float> sc(D), dc(D);
        const uint16_t* dt_p = (const uint16_t*)dt_raw.host_ptr;
        const uint16_t* la_p = (const uint16_t*)la_raw.host_ptr;
        for (int i = 0; i < D; ++i) {
            float dt = bf16_to_f32(dt_p[i]);
            float step = (dt > 20.0f) ? dt : std::log1pf(std::expf(dt));
            // Match flash_loop.py:58-60 BF16 rounding
            float scale_bf = bf16_to_f32(f32_to_bf16(step));
            float decay_f = std::expf(-step * std::expf(bf16_to_f32(la_p[i])));
            float decay_bf = bf16_to_f32(f32_to_bf16(decay_f));
            sc[i] = scale_bf;
            dc[i] = decay_bf;
        }
        lm.loop.scale = alloc_buf_copy(device, extra_bufs, sc.data(), sc.size() * sizeof(float), true, false, 1, D);
        lm.loop.decay = alloc_buf_copy(device, extra_bufs, dc.data(), dc.size() * sizeof(float), true, false, 1, D);
    }

    // Initial state [24576, 2048] BF16: load from file if present, else deterministic Threefry(seed=42)/sqrt(2048)
    std::string init_path = lm_dir + "/loop/initial_state.safetensors";
    if (access(init_path.c_str(), R_OK) == 0) {
        STFile init_st;
        if (!load_safetensors_gpu(init_path, device, files, total_weight_bytes, init_st)) return false;
        lm.loop.initial_state = make_raw(init_st, "initial_state");
    } else {
        const size_t n_elems = (size_t)lm.loop.context_len * (size_t)lm.cfg.hidden_size;
        std::vector<float> tmp_f32 = mlx_seeded_normal(n_elems, 42);
        const float inv_sqrt_d = 1.0f / std::sqrtf((float)lm.cfg.hidden_size);
        std::vector<uint16_t> init_bf16(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            float b = bf16_to_f32(f32_to_bf16(tmp_f32[i]));
            init_bf16[i] = f32_to_bf16(b * inv_sqrt_d);
        }
        lm.loop.initial_state = alloc_buf_copy(device, extra_bufs, init_bf16.data(),
                                               init_bf16.size() * sizeof(uint16_t), false, false,
                                               lm.loop.context_len, lm.cfg.hidden_size);
        total_weight_bytes += init_bf16.size() * sizeof(uint16_t);
    }

    // ------------------------------------------------------------------------
    // 2. Parse DiT config & load dit/weights.safetensors
    // ------------------------------------------------------------------------
    std::string dit_dir = model_dir + "/dit";
    DitTowerConfig text_cfg, back_cfg;
    text_cfg.hidden_size = 1024; text_cfg.intermediate_size = 3584; text_cfg.bidirectional = false;
    back_cfg.hidden_size = 2048; back_cfg.intermediate_size = 6144; back_cfg.bidirectional = true;
    {
        std::string ds = read_file_str(dit_dir + "/config.json");
        if (!ds.empty()) {
            JsonValue dj = JsonParser::parse(ds);
            if (dj.contains("sampler") && dj["sampler"].is_obj()) {
                const auto& sp = dj["sampler"];
                dit.sampler.num_steps = (int)sp["num_steps"].as_int(50);
                dit.sampler.cfg_scale = (float)sp["cfg_scale"].as_double(1.0);
                if (sp.contains("guidance_mode") && sp["guidance_mode"].is_str())
                    dit.sampler.guidance_mode = sp["guidance_mode"].as_str();
                dit.sampler.shift = (float)sp["shift"].as_double(1.0);
                dit.sampler.apg_momentum = (float)sp["apg_momentum"].as_double(-0.75);
                dit.sampler.apg_eta = (float)sp["apg_eta"].as_double(0.0);
                dit.sampler.apg_norm_threshold = (float)sp["apg_norm_threshold"].as_double(2.5);
                dit.sampler.cfg_interval_start = (float)sp["cfg_interval_start"].as_double(0.0);
                dit.sampler.cfg_interval_end = (float)sp["cfg_interval_end"].as_double(1.0);
            }
        }
    }

    STFile dit_st;
    if (!load_safetensors_gpu(dit_dir + "/weights.safetensors", device, files, total_weight_bytes, dit_st)) return false;

    if (!load_dit_tower(dit_st, "prompt_encoder.transformer.", "prompt_encoder.norm.weight",
                        "prompt_encoder.embed_tokens.weight", text_cfg, device, extra_bufs, dit.prompt_enc)) return false;
    if (!load_dit_tower(dit_st, "lyrics_encoder.transformer.", "lyrics_encoder.norm.weight",
                        "lyrics_encoder.embed_tokens.weight", text_cfg, device, extra_bufs, dit.lyric_enc)) return false;
    if (!load_dit_tower(dit_st, "model.transformer.", "model.final_norm.weight",
                        "", back_cfg, device, extra_bufs, dit.backbone)) return false;

    dit.target_w   = make_raw(dit_st, "model.target_proj.weight");
    dit.target_b   = make_raw(dit_st, "model.target_proj.bias");
    dit.src_w      = make_raw(dit_st, "model.src_proj.weight");
    dit.src_b      = make_raw(dit_st, "model.src_proj.bias");
    dit.prompt_w   = make_raw(dit_st, "model.prompt_proj.weight");
    dit.prompt_b   = make_raw(dit_st, "model.prompt_proj.bias");
    dit.lyric_w    = make_raw(dit_st, "model.lyric_proj.weight");
    dit.lyric_b    = make_raw(dit_st, "model.lyric_proj.bias");
    dit.proj_in_w  = make_raw(dit_st, "model.proj_in.weight");
    dit.proj_in_b  = make_raw(dit_st, "model.proj_in.bias");
    dit.proj_out_b = make_raw(dit_st, "model.proj_out.bias");
    dit.flow_w     = make_raw(dit_st, "model.flow_head.weight");
    dit.flow_b     = make_raw(dit_st, "model.flow_head.bias");
    dit.t0_w       = make_raw(dit_st, "model.t_embed.mlp.0.weight");
    dit.t0_b       = make_raw(dit_st, "model.t_embed.mlp.0.bias");
    dit.t2_w       = make_raw(dit_st, "model.t_embed.mlp.2.weight");
    dit.t2_b       = make_raw(dit_st, "model.t_embed.mlp.2.bias");

    dit.music_embed = make_raw(dit_st, "model.embeddings.ace_music_token_embed.weight");
    dit.music_proj  = make_raw(dit_st, "model.embeddings.ace_music_token_proj.weight");
    dit.mask_embed  = make_raw(dit_st, "model.embeddings.mask_embed.weight");
    dit.time_embed  = make_raw(dit_st, "model.embeddings.time_embed.weight");
    dit.null_vocal  = make_raw(dit_st, "model.vocal_ref_encoder.null_token");
    dit.prompt_null = make_raw(dit_st, "prompt_null_emb");
    dit.lyric_null  = make_raw(dit_st, "lyrics_null_emb");
    dit.silence     = make_raw(dit_st, "silence_latents");
    dit.silence_rows = 10000;
    dit.time_marks = 4096;

    // CRITICAL: model.proj_out.weight is ConvTranspose1d [in_dim=2048, out_dim=2048, k=1],
    // so dit.py:302 computes hidden @ weight[..., 0] (NOT weight.T). Pre-transpose to [out_dim, in_dim]
    // so all linear ops uniformly compute X @ W^T + b!
    {
        RawTensor po_raw = make_raw(dit_st, "model.proj_out.weight");
        if (!po_raw.buf) return false;
        const int D = 2048;
        const uint16_t* src = (const uint16_t*)po_raw.host_ptr;
        std::vector<uint16_t> trans((size_t)D * D);
        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < D; ++c) {
                trans[(size_t)c * D + r] = src[(size_t)r * D + c];
            }
        }
        dit.proj_out_w = alloc_buf_copy(device, extra_bufs, trans.data(), trans.size() * sizeof(uint16_t), false, false, D, D);
    }

    // ------------------------------------------------------------------------
    // 3. Load & pre-decompose Audio Decoder (decoder/weights.safetensors -> FP16)
    // ------------------------------------------------------------------------
    std::string dec_dir = model_dir + "/decoder";
    {
        std::string s = read_file_str(dec_dir + "/config.json");
        if (!s.empty()) {
            JsonValue j = JsonParser::parse(s);
            dec.width = (int)j["width"].as_int(128);
            dec.latent_channels = (int)j["latent_channels"].as_int(128);
            dec.fft_size = (int)j["fft_size"].as_int(4096);
            dec.hop_size = (int)j["hop_size"].as_int(480);
            dec.samples_per_latent = (int)j["samples_per_latent"].as_int(1920);
            dec.chunk_frames = (int)j["chunk_frames"].as_int(128);
            dec.chunk_overlap = (int)j["chunk_overlap"].as_int(32);
        }
    }

    // Read decoder/weights.safetensors into temporary host buffer, convert to FP16 Metal buffers, then free host buffer!
    std::string dec_path = dec_dir + "/weights.safetensors";
    int dfd = open(dec_path.c_str(), O_RDONLY);
    if (dfd < 0) {
        fprintf(stderr, "[acemusic] Failed to open %s\n", dec_path.c_str());
        return false;
    }
    struct stat dst{};
    fstat(dfd, &dst);
    size_t dfsize = (size_t)dst.st_size;
    std::vector<uint8_t> dec_raw(dfsize);
    fcntl(dfd, F_NOCACHE, 1);
    bool dok = pread_all(dfd, dec_raw.data(), dfsize, 0);
    close(dfd);
    if (!dok) {
        fprintf(stderr, "[acemusic] Failed reading %s\n", dec_path.c_str());
        return false;
    }

    STFile dec_st;
    dec_st.base = dec_raw.data();
    if (!parse_st_header(dec_raw.data(), dfsize, dec_st.tensors)) return false;

    dec.bn_act_alpha    = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.act.alpha", 1, 128);
    dec.bn_act_inv_beta = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.act.inverse_beta", 1, 128);
    dec.bn_act2_alpha    = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.act2.alpha", 1, 8192);
    dec.bn_act2_inv_beta = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.act2.inverse_beta", 1, 8192);
    dec.bn_conv1_w  = upload_f32_as_f16(device, extra_bufs, dec_st, "bottleneck_block.conv1.weight", 8192, 128);
    dec.bn_conv1_b  = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.conv1.bias", 1, 8192);
    dec.bn_conv2_w  = upload_f32_as_f16(device, extra_bufs, dec_st, "bottleneck_block.conv2.weight", 8192, 8192);
    dec.bn_conv2_b  = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.conv2.bias", 1, 8192);
    dec.bn_short_w  = upload_f32_as_f16(device, extra_bufs, dec_st, "bottleneck_block.shortcut.weight", 8192, 128);
    dec.bn_short_b  = upload_f32(device, extra_bufs, dec_st, "bottleneck_block.shortcut.bias", 1, 8192);

    static const char* kBlockNames[8] = {
        "pre_split_block",
        "decoder_stream.0", "decoder_stream.1", "decoder_stream.2",
        "decoder_stream.3", "decoder_stream.4", "decoder_stream.5", "decoder_stream.6"
    };
    static const int kStrides[8][2] = {
        {1, 1}, {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}
    };

    for (int bi = 0; bi < 8; ++bi) {
        DecoderBlockWeights& blk = dec.blocks[bi];
        std::string bn = kBlockNames[bi];
        blk.stride_t = kStrides[bi][0];
        blk.stride_f = kStrides[bi][1];

        auto it_a = dec_st.tensors.find(bn + ".act.alpha");
        auto it_p = dec_st.tensors.find(bn + ".projection.weight");
        auto it_pb = dec_st.tensors.find(bn + ".projection.bias");
        auto it_tb = dec_st.tensors.find(bn + ".transposed_conv.bias");
        auto it_tw = dec_st.tensors.find(bn + ".transposed_conv.weight");
        auto it_c1 = dec_st.tensors.find(bn + ".conv1.weight");
        if (it_a == dec_st.tensors.end() || it_p == dec_st.tensors.end() ||
            it_tw == dec_st.tensors.end() || it_c1 == dec_st.tensors.end()) {
            fprintf(stderr, "[acemusic] Missing decoder block %s tensors\n", bn.c_str());
            return false;
        }
        blk.f_in = (int)it_a->second.shape[0];
        blk.c_out = (int)it_p->second.shape[0];
        blk.c_in = (int)it_p->second.shape[1];

        blk.alpha        = upload_f32(device, extra_bufs, dec_st, bn + ".act.alpha", 1, blk.f_in);
        blk.inverse_beta = upload_f32(device, extra_bufs, dec_st, bn + ".act.inverse_beta", 1, blk.f_in);
        blk.proj_w       = upload_f32_as_f16(device, extra_bufs, dec_st, bn + ".projection.weight", blk.c_out, blk.c_in);
        blk.conv1_w      = upload_f32_as_f16(device, extra_bufs, dec_st, bn + ".conv1.weight", blk.c_out, 9 * blk.c_in);
        blk.conv1_b      = upload_f32(device, extra_bufs, dec_st, bn + ".conv1.bias", 1, blk.c_out);

        // Fold transposed_conv.bias + projection.bias into shortcut_bias
        std::vector<float> sb(blk.c_out);
        const float* pb_src = (const float*)(dec_st.base + it_pb->second.abs_off);
        const float* tb_src = (const float*)(dec_st.base + it_tb->second.abs_off);
        for (int c = 0; c < blk.c_out; ++c) sb[c] = pb_src[c] + tb_src[c];
        blk.shortcut_bias = alloc_buf_copy(device, extra_bufs, sb.data(), sb.size() * sizeof(float), true, false, 1, blk.c_out);

        // Pre-decompose transposed_conv.weight [C_out, KT, KF, C_mid] into ordinary stride-1 phase groups!
        const int c_out = (int)it_tw->second.shape[0];
        const int KT    = (int)it_tw->second.shape[1];
        const int KF    = (int)it_tw->second.shape[2];
        const int c_mid = (int)it_tw->second.shape[3];
        const float* tw = (const float*)(dec_st.base + it_tw->second.abs_off);

        auto t_groups = compute_axis_phases(KT, blk.stride_t);
        auto f_groups = compute_axis_phases(KF, blk.stride_f);
        for (const auto& tg : t_groups) {
            for (const auto& fg : f_groups) {
                PhaseConvGroup pg;
                pg.kt_p = (int)tg.taps[0].size();
                pg.kf_p = (int)fg.taps[0].size();
                pg.pad_t_low = tg.low;
                pg.pad_f_low = fg.low;
                pg.n_tp = (int)tg.phases.size();
                pg.n_fp = (int)fg.phases.size();
                for (int i = 0; i < pg.n_tp; ++i) pg.t_phases[i] = tg.phases[i];
                for (int i = 0; i < pg.n_fp; ++i) pg.f_phases[i] = fg.phases[i];

                const int N_out = pg.n_tp * pg.n_fp * c_out;
                const int K_in  = pg.kt_p * pg.kf_p * c_mid;
                std::vector<uint16_t> pw((size_t)N_out * K_in);
                for (int ti = 0; ti < pg.n_tp; ++ti) {
                    for (int fi = 0; fi < pg.n_fp; ++fi) {
                        for (int oc = 0; oc < c_out; ++oc) {
                            int row = ((ti * pg.n_fp) + fi) * c_out + oc;
                            uint16_t* dst_row = pw.data() + (size_t)row * K_in;
                            for (int dt = 0; dt < pg.kt_p; ++dt) {
                                int src_kt = tg.taps[ti][dt];
                                for (int df = 0; df < pg.kf_p; ++df) {
                                    int src_kf = fg.taps[fi][df];
                                    const float* src_vec = tw + (((size_t)oc * KT + src_kt) * KF + src_kf) * c_mid;
                                    uint16_t* dst_vec = dst_row + ((size_t)dt * pg.kf_p + df) * c_mid;
                                    for (int ic = 0; ic < c_mid; ++ic) {
                                        dst_vec[ic] = f32_to_f16(src_vec[ic]);
                                    }
                                }
                            }
                        }
                    }
                }
                pg.weight = alloc_buf_copy(device, extra_bufs, pw.data(), pw.size() * sizeof(uint16_t), false, true, N_out, K_in);
                total_weight_bytes += pw.size() * sizeof(uint16_t);
                blk.phases.push_back(std::move(pg));
            }
        }
    }

    dec.output_w = upload_f32_as_f16(device, extra_bufs, dec_st, "output_conv.weight", 2, 49 * 128);
    dec.output_b = upload_f32(device, extra_bufs, dec_st, "output_conv.bias", 1, 2);
    total_weight_bytes += dec.bn_conv2_w.nbytes + dec.output_w.nbytes;

    fprintf(stderr, "[acemusic] Loaded LM (24L Q8+Loop) + DiT (2x24L Text + 24L Bidir + 6-layer Refiner) + AudioDecoder (FP16 phases): %.2f GB\n",
            (double)total_weight_bytes / 1e9);
    return true;
}

} // namespace baremetal::acemusic
