#import "weights.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace baremetal::muse_glimmer {
using baremetal::JsonParser;
using baremetal::JsonValue;

namespace {

struct TensorLoc {
    size_t shard_idx = 0;
    uint64_t rel_off = 0; // offset within payload (starts at 0 of page-aligned MTLBuffer!)
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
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

// Parse safetensors header and load payload starting at offset 0 of a page-aligned MTLBuffer
// (guarantees 16-byte alignment even when 8 + header_len is not a multiple of 4!).
bool load_safetensors_payload(const std::string& path,
                              id<MTLDevice> dev,
                              ShardBuf& out_shard,
                              size_t shard_idx,
                              std::unordered_map<std::string, TensorLoc>& out_map,
                              uint64_t& out_payload_bytes,
                              const std::string& filter_prefix = "") {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[muse_glimmer] Failed to open %s\n", path.c_str());
        return false;
    }
    fcntl(fd, F_NOCACHE, 1);

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        close(fd);
        return false;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    uint64_t hlen = 0;
    if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || 8 + hlen > file_size) {
        close(fd);
        return false;
    }
    std::string hstr((size_t)hlen, '\0');
    if (!pread_all(fd, hstr.data(), (size_t)hlen, 8)) {
        close(fd);
        return false;
    }
    JsonValue hdr = JsonParser::parse(hstr);
    if (!hdr.is_obj()) {
        close(fd);
        return false;
    }

    // Determine max end offset of needed tensors so we don't allocate trailing vision bytes if unused
    uint64_t payload_start = 8 + hlen;
    uint64_t needed_end = 0;
    bool any_match = false;
    for (const auto& kv : hdr.obj) {
        if (kv.first == "__metadata__") continue;
        if (!filter_prefix.empty() && kv.first.rfind(filter_prefix, 0) != 0) continue;
        const JsonValue& v = kv.second;
        if (!v.is_obj() || !v.contains("data_offsets")) continue;
        uint64_t e = (uint64_t)v["data_offsets"][1].as_int();
        if (e > needed_end) needed_end = e;
        any_match = true;
    }
    if (!any_match) {
        close(fd);
        out_payload_bytes = 0;
        return true;
    }
    if (needed_end == 0) needed_end = file_size - payload_start;
    needed_end = std::min(needed_end, file_size - payload_start);

    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    size_t alloc_sz = ((size_t)needed_end + page_sz - 1) & ~(page_sz - 1);
    void* mem = nullptr;
    if (posix_memalign(&mem, page_sz, alloc_sz) != 0 || !mem) {
        close(fd);
        fprintf(stderr, "[muse_glimmer] posix_memalign failed (%zu bytes)\n", alloc_sz);
        return false;
    }

    // Parallel pread across 4 threads per shard (or 1 thread for small shards)
    int n_thr = (needed_end >= 128ULL * 1024ULL * 1024ULL) ? 4 : 1;
    std::atomic<bool> ok{true};
    if (n_thr == 1) {
        if (!pread_all(fd, mem, (size_t)needed_end, payload_start)) ok.store(false);
    } else {
        std::vector<std::thread> threads;
        uint64_t chunk = (needed_end + n_thr - 1) / n_thr;
        for (int t = 0; t < n_thr; ++t) {
            uint64_t off = (uint64_t)t * chunk;
            if (off >= needed_end) break;
            uint64_t len = std::min(chunk, needed_end - off);
            threads.emplace_back([&, off, len]() {
                if (!pread_all(fd, (uint8_t*)mem + off, (size_t)len, payload_start + off)) ok.store(false);
            });
        }
        for (auto& th : threads) th.join();
    }
    close(fd);
    if (!ok.load()) {
        free(mem);
        return false;
    }

    id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:mem
                                              length:alloc_sz
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!mb) {
        free(mem);
        fprintf(stderr, "[muse_glimmer] newBufferWithBytesNoCopy failed (%zu bytes)\n", alloc_sz);
        return false;
    }

    out_shard.path = path;
    out_shard.ptr = mem;
    out_shard.alloc_size = alloc_sz;
    out_shard.mtl_buf = mb;
    out_payload_bytes = needed_end;

    for (const auto& kv : hdr.obj) {
        if (kv.first == "__metadata__") continue;
        if (!filter_prefix.empty() && kv.first.rfind(filter_prefix, 0) != 0) continue;
        const JsonValue& v = kv.second;
        if (!v.is_obj() || !v.contains("data_offsets")) continue;
        uint64_t s = (uint64_t)v["data_offsets"][0].as_int();
        uint64_t e = (uint64_t)v["data_offsets"][1].as_int();
        TensorLoc loc;
        loc.shard_idx = shard_idx;
        loc.rel_off = s;
        loc.nbytes = e - s;
        loc.dtype = v.contains("dtype") ? v["dtype"].as_str() : "";
        if (v.contains("shape") && v["shape"].is_arr()) {
            for (const auto& sv : v["shape"].arr) loc.shape.push_back(sv.as_int());
        }
        out_map[kv.first] = std::move(loc);
    }
    return true;
}

} // namespace

ModelWeights::~ModelWeights() {
    extra_bufs.clear();
    for (auto& s : shards) {
        s.mtl_buf = nil;
        if (s.ptr) {
            free(s.ptr);
            s.ptr = nullptr;
        }
    }
}

std::vector<MtlBufHandle> ModelWeights::all_buffers() const {
    std::vector<MtlBufHandle> out;
    out.reserve(shards.size() + extra_bufs.size());
    for (const auto& s : shards) if (s.mtl_buf) out.push_back(s.mtl_buf);
    for (const auto& b : extra_bufs) if (b) out.push_back(b);
    return out;
}

bool ModelWeights::load(const std::string& model_dir, MtlDevHandle device, bool /*warm_pages*/) {
    id<MTLDevice> dev = (id<MTLDevice>)device;

    std::string cfg_str = read_file_str(model_dir + "/config.json");
    if (cfg_str.empty()) {
        fprintf(stderr, "[muse_glimmer] Failed to read config.json in %s\n", model_dir.c_str());
        return false;
    }
    JsonValue cj = JsonParser::parse(cfg_str);
    const JsonValue& tc = (cj.contains("text_config") && cj["text_config"].is_obj()) ? cj["text_config"] : cj;

    auto get_i = [](const JsonValue& j, const char* k, int def) -> int {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? (int)j[k].as_int(def) : def;
    };
    auto get_d = [](const JsonValue& j, const char* k, double def) -> double {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? j[k].as_double(def) : def;
    };

    cfg.num_hidden_layers       = get_i(tc, "num_hidden_layers", 52);
    cfg.hidden_size             = get_i(tc, "hidden_size", 6656);
    cfg.intermediate_size       = get_i(tc, "intermediate_size", 19968);
    cfg.num_attention_heads     = get_i(tc, "num_attention_heads", 32);
    cfg.num_key_value_heads     = get_i(tc, "num_key_value_heads", 2);
    cfg.head_dim                = get_i(tc, "head_dim", 128);
    cfg.vocab_size              = get_i(tc, "vocab_size", 202048);
    cfg.sliding_window          = get_i(tc, "sliding_window", 2048);
    cfg.max_position_embeddings = get_i(tc, "max_position_embeddings", 1048576);
    cfg.rms_norm_eps            = (float)get_d(tc, "rms_norm_eps", 1e-5);
    cfg.post_norm_eps           = (float)get_d(tc, "post_norm_eps", 1e-8);
    cfg.qk_scale_factor         = (float)get_d(tc, "qk_scale_factor", 3.87);
    cfg.output_multiplier       = (float)get_d(tc, "output_multiplier", 0.19611613513818404);
    cfg.final_logit_softcapping = (float)get_d(tc, "final_logit_softcapping", 20.0);
    cfg.bos_token_id            = get_i(tc, "bos_token_id", 200000);
    cfg.eos_token_id            = get_i(tc, "eos_token_id", 200001);
    cfg.pad_token_id            = get_i(tc, "pad_token_id", 200018);

    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_obj()) {
        cfg.rope_theta = (float)get_d(tc["rope_parameters"], "rope_theta", 500000.0);
    } else {
        cfg.rope_theta = (float)get_d(tc, "rope_theta", 500000.0);
    }

    if (cj.contains("eos_token_id") && cj["eos_token_id"].is_arr() && !cj["eos_token_id"].arr.empty()) {
        cfg.eos_token_id = (int32_t)cj["eos_token_id"].arr[0].as_int(200001);
        if (cj["eos_token_id"].arr.size() >= 2) {
            cfg.eot_token_id = (int32_t)cj["eos_token_id"].arr[1].as_int(200008);
        }
    }

    cfg.is_sliding.assign((size_t)cfg.num_hidden_layers, 0);
    cfg.layer_rope_theta.assign((size_t)cfg.num_hidden_layers, cfg.rope_theta);
    if (tc.contains("layer_types") && tc["layer_types"].is_arr()) {
        for (int i = 0; i < cfg.num_hidden_layers && (size_t)i < tc["layer_types"].arr.size(); ++i) {
            cfg.is_sliding[i] = (tc["layer_types"].arr[i].as_str() == "sliding_attention") ? 1 : 0;
        }
    } else {
        for (int i = 0; i < cfg.num_hidden_layers; ++i) cfg.is_sliding[i] = ((i % 4) != 3) ? 1 : 0;
    }
    if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_arr()) {
        for (int i = 0; i < cfg.num_hidden_layers && (size_t)i < tc["layer_rope_theta"].arr.size(); ++i) {
            cfg.layer_rope_theta[i] = (float)tc["layer_rope_theta"].arr[i].as_double(0.0);
        }
    } else {
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            cfg.layer_rope_theta[i] = cfg.is_sliding[i] ? cfg.rope_theta : 0.0f;
        }
    }

    int qbits = 8;
    if (cj.contains("quantization") && cj["quantization"].is_obj()) {
        qbits = get_i(cj["quantization"], "bits", 8);
    }

    // Discover safetensors shards containing language_model.* (or model.* for text-only checkpoints)
    std::vector<std::string> shard_files;
    std::string prefix = "language_model.";
    std::string idx_str = read_file_str(model_dir + "/model.safetensors.index.json");
    if (!idx_str.empty()) {
        JsonValue idx = JsonParser::parse(idx_str);
        if (idx.contains("weight_map") && idx["weight_map"].is_obj()) {
            bool has_lm_prefix = false;
            for (const auto& kv : idx["weight_map"].obj) {
                if (kv.first.rfind("language_model.", 0) == 0) { has_lm_prefix = true; break; }
            }
            if (!has_lm_prefix) prefix = "";
            std::set<std::string> needed;
            for (const auto& kv : idx["weight_map"].obj) {
                if (prefix.empty() || kv.first.rfind(prefix, 0) == 0) {
                    needed.insert(kv.second.as_str());
                }
            }
            for (const auto& fn : needed) shard_files.push_back(model_dir + "/" + fn);
        }
    }
    if (shard_files.empty()) {
        std::string single = model_dir + "/model.safetensors";
        if (access(single.c_str(), R_OK) == 0) {
            shard_files.push_back(single);
            prefix = "";
        } else {
            fprintf(stderr, "[muse_glimmer] No safetensors found in %s\n", model_dir.c_str());
            return false;
        }
    }

    // Load all needed language-model shards in parallel!
    shards.resize(shard_files.size());
    std::vector<std::unordered_map<std::string, TensorLoc>> per_shard_maps(shard_files.size());
    std::vector<uint64_t> per_shard_bytes(shard_files.size(), 0);
    std::atomic<bool> load_ok{true};

    // Load 2 shards concurrently (each using 4 pread threads -> 8 total I/O streams saturating Apple SSD)
    for (size_t b = 0; b < shard_files.size(); b += 2) {
        std::vector<std::thread> ths;
        for (size_t s = b; s < std::min(b + 2, shard_files.size()); ++s) {
            ths.emplace_back([&, s]() {
                if (!load_safetensors_payload(shard_files[s], dev, shards[s], s,
                                              per_shard_maps[s], per_shard_bytes[s], prefix)) {
                    load_ok.store(false);
                }
            });
        }
        for (auto& t : ths) t.join();
    }
    if (!load_ok.load()) return false;

    std::unordered_map<std::string, TensorLoc> tmap;
    core_weight_bytes = 0;
    for (size_t s = 0; s < shard_files.size(); ++s) {
        core_weight_bytes += per_shard_bytes[s];
        for (auto& kv : per_shard_maps[s]) tmap.emplace(std::move(kv.first), std::move(kv.second));
    }

    auto find_raw = [&](const std::string& key, RawTensor& out, bool required = true) -> bool {
        auto it = tmap.find(prefix + key);
        if (it == tmap.end()) it = tmap.find(key);
        if (it == tmap.end()) {
            if (required) fprintf(stderr, "[muse_glimmer] Missing tensor: %s\n", (prefix + key).c_str());
            return false;
        }
        out.buf = shards[it->second.shard_idx].mtl_buf;
        out.off = it->second.rel_off;
        out.nbytes = it->second.nbytes;
        return true;
    };

    auto find_q = [&](const std::string& base, uint32_t out_d, uint32_t in_d, QTensor& out) -> bool {
        auto get_part = [&](const std::string& suf, __strong MtlBufHandle& b, uint64_t& o, std::vector<int64_t>* sh = nullptr) -> bool {
            auto it = tmap.find(prefix + base + suf);
            if (it == tmap.end()) it = tmap.find(base + suf);
            if (it == tmap.end()) {
                fprintf(stderr, "[muse_glimmer] Missing QTensor part: %s%s\n", (prefix + base).c_str(), suf.c_str());
                return false;
            }
            b = shards[it->second.shard_idx].mtl_buf;
            o = it->second.rel_off;
            if (sh) *sh = it->second.shape;
            return true;
        };
        std::vector<int64_t> wsh;
        if (!get_part(".weight", out.w_buf, out.w_off, &wsh)) return false;
        if (!get_part(".scales", out.s_buf, out.s_off)) return false;
        if (!get_part(".biases", out.b_buf, out.b_off)) return false;
        out.out_dim = out_d;
        out.in_dim = in_d;
        // Infer actual bits per weight from packed U32 width
        if (wsh.size() == 2 && wsh[1] > 0) {
            uint32_t per_u32 = in_d / (uint32_t)wsh[1];
            out.bits = (per_u32 == 8) ? 4u : 8u;
        } else {
            out.bits = (uint32_t)qbits;
        }
        return true;
    };

    bool ok = true;
    ok &= find_q("model.embed_tokens", (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, embed_tokens);
    ok &= find_q("lm_head", (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, lm_head);
    ok &= find_raw("model.norm.weight", final_norm);

    const uint32_t H = (uint32_t)cfg.hidden_size;
    const uint32_t FF = (uint32_t)cfg.intermediate_size;
    const uint32_t Q_DIM = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KV_DIM = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    layers.resize((size_t)cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers && ok; ++i) {
        std::string p = "model.layers." + std::to_string(i) + ".";
        auto& L = layers[(size_t)i];
        ok &= find_raw(p + "input_layernorm.weight",            L.input_layernorm);
        ok &= find_raw(p + "post_attention_layernorm.weight",   L.post_attention_layernorm);
        ok &= find_raw(p + "pre_feedforward_layernorm.weight",  L.pre_feedforward_layernorm);
        ok &= find_raw(p + "post_feedforward_layernorm.weight", L.post_feedforward_layernorm);

        ok &= find_q(p + "self_attn.q_proj",    Q_DIM,  H,     L.q_proj);
        ok &= find_q(p + "self_attn.k_proj",    KV_DIM, H,     L.k_proj);
        ok &= find_q(p + "self_attn.v_proj",    KV_DIM, H,     L.v_proj);
        ok &= find_q(p + "self_attn.gate_proj", Q_DIM,  H,     L.gate_proj);
        ok &= find_q(p + "self_attn.o_proj",    H,      Q_DIM, L.o_proj);

        ok &= find_q(p + "mlp.gate_proj", FF, H,  L.mlp_gate_proj);
        ok &= find_q(p + "mlp.up_proj",   FF, H,  L.mlp_up_proj);
        ok &= find_q(p + "mlp.down_proj", H,  FF, L.mlp_down_proj);
    }
    if (!ok) return false;

    // Auto-detect whether centered RMSNorm weights have +1 baked or are zero-centered
    auto mean_bf16 = [](const RawTensor& t) -> float {
        const uint16_t* p = (const uint16_t*)((const uint8_t*)[(id<MTLBuffer>)t.buf contents] + t.off);
        size_t n = std::min<size_t>(t.nbytes / 2, 1024);
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += bf16_to_f32_host(p[i]);
        return (n > 0) ? (float)(s / (double)n) : 0.0f;
    };
    float ln0_mean = mean_bf16(layers[0].input_layernorm);
    cfg.centered_norm_offset = (std::fabs(ln0_mean) < 0.65f) ? 1.0f : 0.0f;
    cfg.final_norm_offset = 0.0f; // MuseGlimmerRMSNorm is always non-centered w

    fprintf(stderr,
            "[muse_glimmer] Loaded %d layers (H=%d, FF=%d, %dQ/%dKV, V=%d, Q%u_g64, %.2f GB, ln0_mean=%+.3f -> offset=%.1f)\n",
            cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size,
            layers[0].q_proj.bits, (double)core_weight_bytes / 1e9, ln0_mean, cfg.centered_norm_offset);
    return true;
}

// ============================================================================
// DFlash 2 Drafter Loader (Q8_g64 / Q4_g64)
// ============================================================================

DFlash2Weights::~DFlash2Weights() {
    shard.mtl_buf = nil;
    if (shard.ptr) {
        free(shard.ptr);
        shard.ptr = nullptr;
    }
}

std::vector<MtlBufHandle> DFlash2Weights::all_buffers() const {
    std::vector<MtlBufHandle> out;
    if (shard.mtl_buf) out.push_back(shard.mtl_buf);
    return out;
}

bool DFlash2Weights::load(const std::string& draft_dir, MtlDevHandle device) {
    id<MTLDevice> dev = (id<MTLDevice>)device;
    std::string cfg_str = read_file_str(draft_dir + "/config.json");
    if (cfg_str.empty()) {
        fprintf(stderr, "[muse_glimmer/dflash2] Failed to read %s/config.json\n", draft_dir.c_str());
        return false;
    }
    JsonValue cj = JsonParser::parse(cfg_str);
    auto get_i = [](const JsonValue& j, const char* k, int def) -> int {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? (int)j[k].as_int(def) : def;
    };
    auto get_d = [](const JsonValue& j, const char* k, double def) -> double {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? j[k].as_double(def) : def;
    };

    cfg.num_hidden_layers   = get_i(cj, "num_hidden_layers", 5);
    cfg.hidden_size         = get_i(cj, "hidden_size", 6656);
    cfg.intermediate_size   = get_i(cj, "intermediate_size", 19968);
    cfg.num_attention_heads = get_i(cj, "num_attention_heads", 32);
    cfg.num_key_value_heads = get_i(cj, "num_key_value_heads", 8);
    cfg.head_dim            = get_i(cj, "head_dim", 128);
    cfg.vocab_size          = get_i(cj, "vocab_size", 202048);
    cfg.sliding_window      = get_i(cj, "sliding_window", 2048);
    cfg.rms_norm_eps        = (float)get_d(cj, "rms_norm_eps", 1e-5);
    cfg.is_causal           = (cj.contains("is_causal") && cj["is_causal"].type == JsonValue::Bool) ? cj["is_causal"].b : false;
    if (cj.contains("rope_parameters") && cj["rope_parameters"].is_obj()) {
        cfg.rope_theta = (float)get_d(cj["rope_parameters"], "rope_theta", 500000.0);
    } else {
        cfg.rope_theta = (float)get_d(cj, "rope_theta", 500000.0);
    }
    if (cj.contains("quantization") && cj["quantization"].is_obj()) {
        cfg.bits = get_i(cj["quantization"], "bits", 8);
    }
    if (cj.contains("dflash_config") && cj["dflash_config"].is_obj()) {
        const auto& dc = cj["dflash_config"];
        cfg.block_size       = get_i(dc, "block_size", 16);
        cfg.mask_token_id    = get_i(dc, "mask_token_id", 201818);
        cfg.conv_kernel_size = get_i(dc, "conv_kernel_size", 2);
        cfg.conv_group_size  = get_i(dc, "conv_group_size", 16);
        cfg.selector_rank    = get_i(dc, "selector_rank", 256);
        cfg.selector_top_k   = get_i(dc, "selector_top_k", 16);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_arr()) {
            cfg.target_layer_ids.clear();
            for (const auto& v : dc["target_layer_ids"].arr) cfg.target_layer_ids.push_back((int)v.as_int());
        }
    }
    if (cfg.target_layer_ids.empty()) {
        cfg.target_layer_ids = {1, 13, 25, 37, 49};
    }

    std::string sf_path = draft_dir + "/model.safetensors";
    std::unordered_map<std::string, TensorLoc> tmap;
    if (!load_safetensors_payload(sf_path, dev, shard, 0, tmap, weight_bytes)) {
        return false;
    }

    auto find_raw = [&](const std::string& k, RawTensor& out) -> bool {
        auto it = tmap.find(k);
        if (it == tmap.end()) {
            fprintf(stderr, "[muse_glimmer/dflash2] Missing tensor %s\n", k.c_str());
            return false;
        }
        out.buf = shard.mtl_buf;
        out.off = it->second.rel_off;
        out.nbytes = it->second.nbytes;
        return true;
    };

    auto find_q = [&](const std::string& base, uint32_t out_d, uint32_t in_d, QTensor& out) -> bool {
        auto iw = tmap.find(base + ".weight");
        auto is = tmap.find(base + ".scales");
        auto ib = tmap.find(base + ".biases");
        if (iw == tmap.end() || is == tmap.end() || ib == tmap.end()) {
            fprintf(stderr, "[muse_glimmer/dflash2] Missing quantized tensor %s\n", base.c_str());
            return false;
        }
        out.w_buf = shard.mtl_buf; out.w_off = iw->second.rel_off;
        out.s_buf = shard.mtl_buf; out.s_off = is->second.rel_off;
        out.b_buf = shard.mtl_buf; out.b_off = ib->second.rel_off;
        out.out_dim = out_d;
        out.in_dim = in_d;
        if (iw->second.shape.size() == 2 && iw->second.shape[1] > 0) {
            uint32_t per_u32 = in_d / (uint32_t)iw->second.shape[1];
            out.bits = (per_u32 == 8) ? 4u : 8u;
        } else {
            out.bits = (uint32_t)cfg.bits;
        }
        return true;
    };

    const uint32_t H = (uint32_t)cfg.hidden_size;
    const uint32_t FF = (uint32_t)cfg.intermediate_size;
    const uint32_t Q_DIM = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KV_DIM = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);
    const uint32_t DYN_DIM = (uint32_t)(2 * cfg.conv_kernel_size * (cfg.hidden_size / cfg.conv_group_size));
    const uint32_t NTAPS = (uint32_t)cfg.target_layer_ids.size();

    bool ok = true;
    ok &= find_q("fc", H, NTAPS * H, fc);
    ok &= find_raw("hidden_norm.weight", hidden_norm);
    ok &= find_raw("norm.weight", final_norm);
    ok &= find_raw("candidate_selector.hidden_projection.weight", sel_hproj);

    RawTensor pred_raw, succ_raw;
    ok &= find_raw("candidate_selector.predecessor_codebook", pred_raw);
    ok &= find_raw("candidate_selector.successor_codebook", succ_raw);

    layers.resize((size_t)cfg.num_hidden_layers);
    for (int l = 0; l < cfg.num_hidden_layers && ok; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& L = layers[(size_t)l];
        ok &= find_raw(p + "input_layernorm.weight", L.input_norm);
        ok &= find_raw(p + "post_attention_layernorm.weight", L.post_norm);
        ok &= find_raw(p + "attention_conv.base_kernel", L.attn_conv_base);
        ok &= find_q(p + "attention_conv.kernel_projection", DYN_DIM, H, L.attn_conv_proj);
        ok &= find_raw(p + "mlp_conv.base_kernel", L.mlp_conv_base);
        ok &= find_q(p + "mlp_conv.kernel_projection", DYN_DIM, H, L.mlp_conv_proj);
        ok &= find_q(p + "self_attn.q_proj", Q_DIM,  H,     L.q_proj);
        ok &= find_q(p + "self_attn.k_proj", KV_DIM, H,     L.k_proj);
        ok &= find_q(p + "self_attn.v_proj", KV_DIM, H,     L.v_proj);
        ok &= find_q(p + "self_attn.o_proj", H,      Q_DIM, L.o_proj);
        ok &= find_raw(p + "self_attn.q_norm.weight", L.q_norm);
        ok &= find_raw(p + "self_attn.k_norm.weight", L.k_norm);
        ok &= find_q(p + "mlp.gate_proj", FF, H,  L.gate_proj);
        ok &= find_q(p + "mlp.up_proj",   FF, H,  L.up_proj);
        ok &= find_q(p + "mlp.down_proj", H,  FF, L.down_proj);
    }
    if (!ok) return false;

    // Copy selector codebooks to host vector for cache-friendly CPU path selection (< 0.05 ms!)
    pred_cb_bf16.resize((size_t)(pred_raw.nbytes / 2));
    succ_cb_bf16.resize((size_t)(succ_raw.nbytes / 2));
    std::memcpy(pred_cb_bf16.data(), (const uint8_t*)shard.ptr + pred_raw.off, (size_t)pred_raw.nbytes);
    std::memcpy(succ_cb_bf16.data(), (const uint8_t*)shard.ptr + succ_raw.off, (size_t)succ_raw.nbytes);

    fprintf(stderr,
            "[muse_glimmer/dflash2] Loaded %d-layer Q%u_g64 drafter (H=%d, %dQ/%dKV, block=%d, causal=%d, %.2f GB)\n",
            cfg.num_hidden_layers, fc.bits, cfg.hidden_size,
            cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.block_size, cfg.is_causal ? 1 : 0, (double)weight_bytes / 1e9);
    return true;
}

} // namespace baremetal::muse_glimmer
