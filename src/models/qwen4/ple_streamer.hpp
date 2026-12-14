#pragma once
#include "../../core/json.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace baremetal::qwen4 {
using baremetal::JsonValue;
using baremetal::JsonParser;


// Zero-syscall Qwen4 PLE (Per-Layer N-gram Embedding) Streamer using clean MAP_SHARED + MADV_RANDOM.
// Clean file-backed pages are never compressed/swapped by macOS and are instantly reclaimable,
// while eliminating 48 pread() syscalls per token!
class PLENgramStreamer {
public:
    static constexpr int NGRAM_HEADS = 16;
    static constexpr int HEADS_PER_NGRAM = 8;
    static constexpr int ROW_DIM = 128;
    static constexpr int GROUPS_PER_ROW = 2;

private:
    struct MappedFile {
        int fd = -1;
        void* ptr = nullptr;
        size_t size = 0;
    };

    struct TableLoc {
        const uint8_t* w_ptr = nullptr;
        const uint16_t* s_ptr = nullptr;
        const uint16_t* b_ptr = nullptr;
        int64_t vocab_size = 0;
    };

    struct Q4ShardLoc {
        const uint8_t* w_ptr = nullptr;  // [shard_rows, 64] bytes (128 x 4-bit nibbles)
        const uint16_t* s_ptr = nullptr; // [shard_rows, 4] BF16 (gs=32)
        const uint16_t* b_ptr = nullptr; // [shard_rows, 4] BF16 (gs=32)
    };

    std::vector<MappedFile> mapped_;
    TableLoc tables_[NGRAM_HEADS];
    bool sharded_ = false;
    int sharded_bits_ = 4;
    uint64_t shard_rows_ = 0;
    uint64_t head_offsets_[NGRAM_HEADS] = {};
    std::vector<Q4ShardLoc> q4_shards_;
    bool ready_ = false;

    static constexpr size_t CACHE_SIZE = 524288;
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    std::vector<uint64_t> cache_tag_;
    std::vector<float> cache_val_;
    bool ram_mode_ = false;

    int64_t mult_[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    int64_t eos_token_id_ = 248044;
    int64_t hist_[2] = {248044, 248044};

    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;

    static inline uint64_t splitmix64(uint64_t v) {
        constexpr uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
        constexpr uint64_t M1 = 0xBF58476D1CE4E5B9ULL;
        constexpr uint64_t M2 = 0x94D049BB133111EBULL;
        v += GAMMA;
        v = (v ^ (v >> 30)) * M1;
        v = (v ^ (v >> 27)) * M2;
        return v ^ (v >> 31);
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline uint64_t make_tag(int head, uint64_t row_id) {
        return (uint64_t(head) << 40) | row_id;
    }

    static inline size_t cache_slot(uint64_t tag) {
        return (size_t)((tag * 0x9E3779B97F4A7C15ULL) >> 46) & CACHE_MASK;
    }

    inline void dequant_row(int head, uint64_t row_id, float* dst) const {
        if (sharded_) {
            uint64_t grow = head_offsets_[head] + row_id;
            size_t si = (size_t)(grow / shard_rows_);
            uint64_t lr = grow % shard_rows_;
            const Q4ShardLoc& sh = q4_shards_[si];
            uint16_t sv[4], bv[4];
            std::memcpy(sv, (const uint8_t*)sh.s_ptr + lr * 8ULL, 8);
            std::memcpy(bv, (const uint8_t*)sh.b_ptr + lr * 8ULL, 8);
            if (sharded_bits_ == 8) {
                const uint8_t* bytes = sh.w_ptr + lr * 128ULL;
                for (int g = 0; g < 4; ++g) {
                    float sc = bf16_to_f32(sv[g]);
                    float bi = bf16_to_f32(bv[g]);
                    const uint8_t* gb = bytes + g * 32;
                    float* gd = dst + g * 32;
                    for (int i = 0; i < 32; ++i) gd[i] = (float)gb[i] * sc + bi;
                }
            } else if (sharded_bits_ == 6) {
                const uint32_t* words = (const uint32_t*)(sh.w_ptr + lr * 96ULL);
                for (int g = 0; g < 4; ++g) {
                    float sc = bf16_to_f32(sv[g]);
                    float bi = bf16_to_f32(bv[g]);
                    const uint32_t* gw = words + g * 6;
                    float* gd = dst + g * 32;
                    for (int h = 0; h < 2; ++h) {
                        uint32_t w0 = gw[h * 3 + 0], w1 = gw[h * 3 + 1], w2 = gw[h * 3 + 2];
                        float* o = gd + h * 16;
                        o[0]  = (float)(w0 & 63u) * sc + bi;
                        o[1]  = (float)((w0 >> 6) & 63u) * sc + bi;
                        o[2]  = (float)((w0 >> 12) & 63u) * sc + bi;
                        o[3]  = (float)((w0 >> 18) & 63u) * sc + bi;
                        o[4]  = (float)((w0 >> 24) & 63u) * sc + bi;
                        o[5]  = (float)(((w0 >> 30) | (w1 << 2)) & 63u) * sc + bi;
                        o[6]  = (float)((w1 >> 4) & 63u) * sc + bi;
                        o[7]  = (float)((w1 >> 10) & 63u) * sc + bi;
                        o[8]  = (float)((w1 >> 16) & 63u) * sc + bi;
                        o[9]  = (float)((w1 >> 22) & 63u) * sc + bi;
                        o[10] = (float)(((w1 >> 28) | (w2 << 4)) & 63u) * sc + bi;
                        o[11] = (float)((w2 >> 2) & 63u) * sc + bi;
                        o[12] = (float)((w2 >> 8) & 63u) * sc + bi;
                        o[13] = (float)((w2 >> 14) & 63u) * sc + bi;
                        o[14] = (float)((w2 >> 20) & 63u) * sc + bi;
                        o[15] = (float)((w2 >> 26) & 63u) * sc + bi;
                    }
                }
            } else {
                const uint8_t* bytes = sh.w_ptr + lr * 64ULL;
                for (int g = 0; g < 4; ++g) {
                    float sc = bf16_to_f32(sv[g]);
                    float bi = bf16_to_f32(bv[g]);
                    const uint8_t* gb = bytes + g * 16;
                    float* gd = dst + g * 32;
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b = gb[i];
                        gd[2 * i]     = (float)(b & 0x0Fu) * sc + bi;
                        gd[2 * i + 1] = (float)((b >> 4) & 0x0Fu) * sc + bi;
                    }
                }
            }
            return;
        }
        const TableLoc& t = tables_[head];
        const uint8_t* bytes = t.w_ptr + row_id * (uint64_t)ROW_DIM;
        uint16_t s0, s1, b0, b1;
        std::memcpy(&s0, (const uint8_t*)t.s_ptr + row_id * 4ULL, 2);
        std::memcpy(&s1, (const uint8_t*)t.s_ptr + row_id * 4ULL + 2, 2);
        std::memcpy(&b0, (const uint8_t*)t.b_ptr + row_id * 4ULL, 2);
        std::memcpy(&b1, (const uint8_t*)t.b_ptr + row_id * 4ULL + 2, 2);
        float sc0 = bf16_to_f32(s0), bi0 = bf16_to_f32(b0);
        float sc1 = bf16_to_f32(s1), bi1 = bf16_to_f32(b1);
        for (int i = 0; i < 64; ++i) dst[i]      = (float)bytes[i] * sc0 + bi0;
        for (int i = 0; i < 64; ++i) dst[64 + i] = (float)bytes[64 + i] * sc1 + bi1;
    }

public:
    ~PLENgramStreamer() {
        for (auto& m : mapped_) {
            if (m.ptr && m.ptr != MAP_FAILED) munmap(m.ptr, m.size);
            if (m.fd >= 0) close(m.fd);
        }
    }

    void init_multipliers(int64_t vocab_size, int ple_layer_index, int64_t seed, int64_t eos_id) {
        constexpr uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
        constexpr int64_t PRIME_1 = 10007;
        int64_t max_long = (1LL << 62) - 1 + (1LL << 62);
        int64_t mult_max = max_long / (vocab_size > 1 ? vocab_size : 1);
        int64_t half_bound = (mult_max / 2 > 1) ? (mult_max / 2) : 1;
        uint64_t base_seed = (uint64_t)(seed + PRIME_1 * ple_layer_index);
        for (int idx = 0; idx < 3; ++idx) {
            uint64_t val = base_seed + GAMMA * (uint64_t)(idx + 1);
            uint64_t r = splitmix64(val) % (uint64_t)half_bound;
            mult_[idx] = (int64_t)(2ULL * r + 1ULL);
        }
        eos_token_id_ = eos_id;
        reset();
    }

    bool open_from_safetensors(
        const std::string& model_dir,
        const std::string& ple_prefix,
        const std::unordered_map<std::string, std::string>& weight_map)
    {
        std::unordered_map<std::string, const uint8_t*> shard_ptrs;
        std::unordered_map<std::string, JsonValue> shard_hdrs;
        std::unordered_map<std::string, uint64_t> shard_data_base;

        auto ensure_shard = [&](const std::string& sname) -> bool {
            if (shard_ptrs.find(sname) != shard_ptrs.end()) return true;
            std::string fpath = model_dir + "/" + sname;
            int fd = open(fpath.c_str(), O_RDONLY);
            if (fd < 0) { perror("open PLE shard"); return false; }
            struct stat st;
            if (fstat(fd, &st) != 0) { close(fd); return false; }
            size_t sz = (size_t)st.st_size;
            void* ptr = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
            if (ptr == MAP_FAILED) { perror("mmap PLE shard"); close(fd); return false; }
            madvise(ptr, sz, MADV_RANDOM);
            mapped_.push_back({fd, ptr, sz});

            uint64_t hlen = 0;
            std::memcpy(&hlen, ptr, 8);
            shard_ptrs[sname] = (const uint8_t*)ptr;
            shard_hdrs[sname] = JsonParser::parse((const char*)ptr + 8, (size_t)hlen);
            shard_data_base[sname] = 8 + hlen;
            return true;
        };

        // Auto-detect sharded Q4 or Q8 (gs=32) PLE layout (e.g. oQ4e-mtp / oQ8e-mtp: ngram_embedding.shards.0..127)
        std::string sh0_k = ple_prefix + ".ple_embedding.ngram_embedding.shards.0.weight";
        if (weight_map.find(sh0_k) != weight_map.end()) {
            sharded_ = true;
            auto read_i64_tensor = [&](const std::string& k, int64_t* out, size_t n) -> bool {
                auto it = weight_map.find(k);
                if (it == weight_map.end() || !ensure_shard(it->second)) return false;
                uint64_t abs_off = shard_data_base[it->second] + (uint64_t)shard_hdrs[it->second][k]["data_offsets"][0].as_int();
                std::memcpy(out, shard_ptrs[it->second] + abs_off, n * sizeof(int64_t));
                return true;
            };
            int64_t offs[NGRAM_HEADS], vsizes[NGRAM_HEADS], mults[3];
            if (!read_i64_tensor(ple_prefix + ".ple_embedding.ngram_heads_offsets", offs, NGRAM_HEADS) ||
                !read_i64_tensor(ple_prefix + ".ple_embedding.ngram_heads_vocab_sizes", vsizes, NGRAM_HEADS)) {
                fprintf(stderr, "[PLE] Missing sharded head offsets/vocab_sizes\n");
                return false;
            }
            if (read_i64_tensor(ple_prefix + ".ple_embedding.layer_multipliers", mults, 3)) {
                mult_[0] = mults[0]; mult_[1] = mults[1]; mult_[2] = mults[2];
            }
            for (int h = 0; h < NGRAM_HEADS; ++h) {
                head_offsets_[h] = (uint64_t)offs[h];
                tables_[h].vocab_size = vsizes[h];
            }
            q4_shards_.clear();
            for (int si = 0; ; ++si) {
                std::string bk = ple_prefix + ".ple_embedding.ngram_embedding.shards." + std::to_string(si);
                auto it_w = weight_map.find(bk + ".weight");
                if (it_w == weight_map.end()) break;
                auto it_s = weight_map.find(bk + ".scales");
                auto it_b = weight_map.find(bk + ".biases");
                if (it_s == weight_map.end() || it_b == weight_map.end()) return false;
                if (!ensure_shard(it_w->second) || !ensure_shard(it_s->second) || !ensure_shard(it_b->second)) return false;
                Q4ShardLoc sh;
                uint64_t w_abs = shard_data_base[it_w->second] + (uint64_t)shard_hdrs[it_w->second][bk + ".weight"]["data_offsets"][0].as_int();
                uint64_t s_abs = shard_data_base[it_s->second] + (uint64_t)shard_hdrs[it_s->second][bk + ".scales"]["data_offsets"][0].as_int();
                uint64_t b_abs = shard_data_base[it_b->second] + (uint64_t)shard_hdrs[it_b->second][bk + ".biases"]["data_offsets"][0].as_int();
                sh.w_ptr = shard_ptrs[it_w->second] + w_abs;
                sh.s_ptr = (const uint16_t*)(shard_ptrs[it_s->second] + s_abs);
                sh.b_ptr = (const uint16_t*)(shard_ptrs[it_b->second] + b_abs);
                if (si == 0) {
                    shard_rows_ = (uint64_t)shard_hdrs[it_w->second][bk + ".weight"]["shape"][0].as_int();
                    int64_t w_cols = shard_hdrs[it_w->second][bk + ".weight"]["shape"][1].as_int();
                    sharded_bits_ = (w_cols == 32) ? 8 : (w_cols == 24 ? 6 : 4);
                }
                q4_shards_.push_back(sh);
            }
            cache_tag_.assign(CACHE_SIZE, UINT64_MAX);
            cache_val_.assign(CACHE_SIZE * ROW_DIM, 0.0f);
            ready_ = !q4_shards_.empty() && shard_rows_ > 0;
            return ready_;
        }

        for (int h = 0; h < NGRAM_HEADS; ++h) {
            std::string base_k = ple_prefix + ".ple_embedding.ngram_embedding." + std::to_string(h);
            auto it_w = weight_map.find(base_k + ".weight");
            auto it_s = weight_map.find(base_k + ".scales");
            auto it_b = weight_map.find(base_k + ".biases");
            if (it_w == weight_map.end() || it_s == weight_map.end() || it_b == weight_map.end()) {
                fprintf(stderr, "[PLE] Missing table %s\n", base_k.c_str());
                return false;
            }
            if (!ensure_shard(it_w->second) || !ensure_shard(it_s->second) || !ensure_shard(it_b->second)) {
                return false;
            }
            TableLoc& loc = tables_[h];
            uint64_t w_abs = shard_data_base[it_w->second] + (uint64_t)shard_hdrs[it_w->second][base_k + ".weight"]["data_offsets"][0].as_int();
            uint64_t s_abs = shard_data_base[it_s->second] + (uint64_t)shard_hdrs[it_s->second][base_k + ".scales"]["data_offsets"][0].as_int();
            uint64_t b_abs = shard_data_base[it_b->second] + (uint64_t)shard_hdrs[it_b->second][base_k + ".biases"]["data_offsets"][0].as_int();
            loc.w_ptr = shard_ptrs[it_w->second] + w_abs;
            loc.s_ptr = (const uint16_t*)(shard_ptrs[it_s->second] + s_abs);
            loc.b_ptr = (const uint16_t*)(shard_ptrs[it_b->second] + b_abs);
            loc.vocab_size = shard_hdrs[it_w->second][base_k + ".weight"]["shape"][0].as_int();
        }

        cache_tag_.assign(CACHE_SIZE, UINT64_MAX);
        cache_val_.assign(CACHE_SIZE * ROW_DIM, 0.0f);
        ready_ = true;
        return true;
    }

    bool is_ready() const { return ready_; }
    bool is_ram_mode() const { return ram_mode_; }
    bool is_q4() const { return sharded_ && sharded_bits_ == 4; }
    int bits() const { return sharded_ ? sharded_bits_ : 8; }
    uint64_t total_bytes() const {
        if (sharded_) {
            uint64_t bpr = (sharded_bits_ == 8) ? 144ULL : (sharded_bits_ == 6 ? 112ULL : 80ULL);
            return (uint64_t)q4_shards_.size() * shard_rows_ * bpr;
        }
        uint64_t tot = 0;
        for (int h = 0; h < NGRAM_HEADS; ++h) tot += (uint64_t)tables_[h].vocab_size * 136ULL;
        return tot;
    }

    // Pre-warm all mapped PLE tables into unified RAM page cache (--ple-io ram)
    void enable_ram_mode() {
        if (!ready_ || ram_mode_) return;
        ram_mode_ = true;
        for (const auto& m : mapped_) {
            if (!m.ptr || m.ptr == MAP_FAILED) continue;
            madvise(m.ptr, m.size, MADV_WILLNEED);
        }
        // Touch 1 byte per 16KB page in parallel across shards to fault tables into RAM cleanly
        const size_t n_shards = mapped_.size();
        const MappedFile* mf = mapped_.data();
        dispatch_apply(n_shards, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s) {
            const uint8_t* p = (const uint8_t*)mf[s].ptr;
            const size_t sz = mf[s].size;
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < sz; off += 16384) sink ^= p[off];
            (void)sink;
        });
    }

    void reset() {
        hist_[0] = eos_token_id_;
        hist_[1] = eos_token_id_;
    }

    void get_hist(int64_t out[2]) const {
        out[0] = hist_[0];
        out[1] = hist_[1];
    }

    void set_hist(const int64_t in[2]) {
        hist_[0] = in[0];
        hist_[1] = in[1];
    }

    void lookup_token(int64_t tok, float* out_2048) {
        if (!ready_) { std::memset(out_2048, 0, 2048 * sizeof(float)); return; }
        int64_t s0 = tok;
        int64_t s1 = (hist_[1] == eos_token_id_) ? eos_token_id_ : hist_[1];
        int64_t s2 = (hist_[1] == eos_token_id_ || hist_[0] == eos_token_id_) ? eos_token_id_ : hist_[0];
        hist_[0] = hist_[1];
        hist_[1] = tok;

        int64_t mix2 = (s0 * mult_[0]) ^ (s1 * mult_[1]);
        int64_t mix3 = mix2 ^ (s2 * mult_[2]);

        uint64_t row_ids[NGRAM_HEADS];
        uint64_t tags[NGRAM_HEADS];
        int miss_heads[NGRAM_HEADS];
        int n_misses = 0;

        for (int h = 0; h < NGRAM_HEADS; ++h) {
            int64_t mix = (h < HEADS_PER_NGRAM) ? mix2 : mix3;
            int64_t vs = tables_[h].vocab_size;
            int64_t mod = mix % vs;
            if (mod < 0) mod += vs;
            uint64_t rid = (uint64_t)mod;
            uint64_t tag = make_tag(h, rid);
            row_ids[h] = rid;
            tags[h] = tag;
            size_t slot = cache_slot(tag);
            if (cache_tag_[slot] == tag) {
                cache_hits_++;
                std::memcpy(out_2048 + h * ROW_DIM, &cache_val_[slot * ROW_DIM], ROW_DIM * sizeof(float));
            } else {
                cache_misses_++;
                miss_heads[n_misses++] = h;
            }
        }

        if (n_misses == 1) {
            int h = miss_heads[0];
            float* dst = out_2048 + h * ROW_DIM;
            dequant_row(h, row_ids[h], dst);
            size_t slot = cache_slot(tags[h]);
            std::memcpy(&cache_val_[slot * ROW_DIM], dst, ROW_DIM * sizeof(float));
            cache_tag_[slot] = tags[h];
        } else if (n_misses > 1) {
            const int* mh = miss_heads;
            const uint64_t* rids = row_ids;
            dispatch_apply((size_t)n_misses, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t idx) {
                int h = mh[idx];
                dequant_row(h, rids[h], out_2048 + h * ROW_DIM);
            });
            for (int i = 0; i < n_misses; ++i) {
                int h = miss_heads[i];
                size_t slot = cache_slot(tags[h]);
                std::memcpy(&cache_val_[slot * ROW_DIM], out_2048 + h * ROW_DIM, ROW_DIM * sizeof(float));
                cache_tag_[slot] = tags[h];
            }
        }
    }

    void lookup_batch(const int32_t* tokens, uint32_t M, float* out_M_2048) {
        if (!ready_) { std::memset(out_M_2048, 0, (size_t)M * 2048 * sizeof(float)); return; }
        struct MissJob { int head; uint64_t rid; uint64_t tag; float* dst; };
        std::vector<MissJob> misses;
        misses.reserve((size_t)M * NGRAM_HEADS);

        for (uint32_t m = 0; m < M; ++m) {
            int64_t tok = (int64_t)tokens[m];
            int64_t s0 = tok;
            int64_t s1 = (hist_[1] == eos_token_id_) ? eos_token_id_ : hist_[1];
            int64_t s2 = (hist_[1] == eos_token_id_ || hist_[0] == eos_token_id_) ? eos_token_id_ : hist_[0];
            hist_[0] = hist_[1];
            hist_[1] = tok;

            int64_t mix2 = (s0 * mult_[0]) ^ (s1 * mult_[1]);
            int64_t mix3 = mix2 ^ (s2 * mult_[2]);
            float* tok_out = out_M_2048 + (size_t)m * 2048;

            for (int h = 0; h < NGRAM_HEADS; ++h) {
                int64_t mix = (h < HEADS_PER_NGRAM) ? mix2 : mix3;
                int64_t vs = tables_[h].vocab_size;
                int64_t mod = mix % vs;
                if (mod < 0) mod += vs;
                uint64_t rid = (uint64_t)mod;
                uint64_t tag = make_tag(h, rid);
                size_t slot = cache_slot(tag);
                if (cache_tag_[slot] == tag) {
                    cache_hits_++;
                    std::memcpy(tok_out + h * ROW_DIM, &cache_val_[slot * ROW_DIM], ROW_DIM * sizeof(float));
                } else {
                    cache_misses_++;
                    misses.push_back({h, rid, tag, tok_out + h * ROW_DIM});
                }
            }
        }

        if (misses.size() == 1) {
            const auto& j = misses[0];
            dequant_row(j.head, j.rid, j.dst);
            size_t slot = cache_slot(j.tag);
            std::memcpy(&cache_val_[slot * ROW_DIM], j.dst, ROW_DIM * sizeof(float));
            cache_tag_[slot] = j.tag;
        } else if (misses.size() > 1) {
            const MissJob* jobs = misses.data();
            dispatch_apply(misses.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
                const auto& j = jobs[k];
                dequant_row(j.head, j.rid, j.dst);
            });
            for (const auto& j : misses) {
                size_t slot = cache_slot(j.tag);
                std::memcpy(&cache_val_[slot * ROW_DIM], j.dst, ROW_DIM * sizeof(float));
                cache_tag_[slot] = j.tag;
            }
        }
    }

    uint64_t hits() const { return cache_hits_; }
    uint64_t misses() const { return cache_misses_; }
};

} // namespace baremetal::qwen4
