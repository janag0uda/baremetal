#pragma once
#include "../../core/json.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace baremetal::flash_next {
using baremetal::JsonValue;
using baremetal::JsonParser;


// Zero-RAM 32 GB Engram (ngram_table.bin) SSD streamer with direct-mapped hot-row cache
// and parallel GCD pread() on cache misses!
class EngramStreamer {
    int fd_ = -1;
    uint64_t data_base_ = 0;
    uint64_t weight_off_ = 0;
    uint64_t scales_off_ = 0;
    uint64_t biases_off_ = 0;

    static constexpr int ROW_DIM = 160;        // 2560 / 16 heads
    static constexpr int WORDS_PER_ROW = 20;   // 160 / 8 nibbles
    static constexpr int GROUPS_PER_ROW = 5;   // 160 / 32 group_size
    static constexpr int NGRAM_HEADS = 16;     // 2 * 8
    static constexpr int HEADS_PER_NGRAM = 8;

    // 524,288-entry direct-mapped cache (~336 MB RAM) — high hit rate, zero 32 GB bloat
    static constexpr size_t CACHE_SIZE = 524288;
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    std::vector<uint64_t> cache_tag_;
    std::vector<float> cache_val_;

    int64_t mult_[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    int64_t head_sizes_[16] = {};
    int64_t head_offsets_[16] = {};
    int64_t eos_token_id_ = 248044;

    int64_t hist_[2] = {248044, 248044};

    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline size_t row_slot(uint64_t row_id) {
        return (size_t)((row_id * 0x9E3779B97F4A7C15ULL) >> 45) & CACHE_MASK;
    }

    void pread_dequant_row(uint64_t row_id, float* dst) const {
        uint32_t words[WORDS_PER_ROW];
        uint16_t scales[GROUPS_PER_ROW];
        uint16_t biases[GROUPS_PER_ROW];

        uint64_t w_pos = data_base_ + weight_off_ + row_id * (WORDS_PER_ROW * 4ULL);
        uint64_t s_pos = data_base_ + scales_off_ + row_id * (GROUPS_PER_ROW * 2ULL);
        uint64_t b_pos = data_base_ + biases_off_ + row_id * (GROUPS_PER_ROW * 2ULL);

        if (pread(fd_, words, sizeof(words), (off_t)w_pos) != (ssize_t)sizeof(words) ||
            pread(fd_, scales, sizeof(scales), (off_t)s_pos) != (ssize_t)sizeof(scales) ||
            pread(fd_, biases, sizeof(biases), (off_t)b_pos) != (ssize_t)sizeof(biases)) {
            std::memset(dst, 0, ROW_DIM * sizeof(float));
            return;
        }

        for (int g = 0; g < GROUPS_PER_ROW; ++g) {
            float sc = bf16_to_f32(scales[g]);
            float bi = bf16_to_f32(biases[g]);
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = words[g * 4 + w];
                int base = g * 32 + w * 8;
                for (int n = 0; n < 8; ++n) {
                    uint32_t q = (packed >> (4 * n)) & 0xFU;
                    dst[base + n] = (float)q * sc + bi;
                }
            }
        }
    }

public:
    ~EngramStreamer() {
        if (fd_ >= 0) close(fd_);
    }

    void set_constants(const int64_t mult[3], const int64_t sizes[16], const int64_t offsets[16], int64_t eos_id) {
        std::memcpy(mult_, mult, sizeof(mult_));
        std::memcpy(head_sizes_, sizes, sizeof(head_sizes_));
        std::memcpy(head_offsets_, offsets, sizeof(head_offsets_));
        eos_token_id_ = eos_id;
        reset();
    }

    bool open_table(const std::string& path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        fcntl(fd_, F_NOCACHE, 1);

        uint64_t hdr_len = 0;
        if (pread(fd_, &hdr_len, 8, 0) != 8) return false;
        std::string hdr_str(hdr_len, '\0');
        if (pread(fd_, hdr_str.data(), hdr_len, 8) != (ssize_t)hdr_len) return false;

        data_base_ = 8 + hdr_len;
        JsonValue hdr = JsonParser::parse(hdr_str);
        weight_off_ = (uint64_t)hdr["weight"]["data_offsets"][0].as_int();
        scales_off_ = (uint64_t)hdr["scales"]["data_offsets"][0].as_int();
        biases_off_ = (uint64_t)hdr["biases"]["data_offsets"][0].as_int();

        cache_tag_.assign(CACHE_SIZE, UINT64_MAX);
        cache_val_.assign(CACHE_SIZE * ROW_DIM, 0.0f);
        return true;
    }

    void reset() {
        hist_[0] = eos_token_id_;
        hist_[1] = eos_token_id_;
    }

    void save_state(int64_t out_hist[2]) const {
        out_hist[0] = hist_[0];
        out_hist[1] = hist_[1];
    }

    void restore_state(const int64_t in_hist[2]) {
        hist_[0] = in_hist[0];
        hist_[1] = in_hist[1];
    }

    void lookup_token(int64_t tok, float* out_2560) {
        int64_t s0 = tok;
        int64_t s1 = (hist_[1] == eos_token_id_) ? eos_token_id_ : hist_[1];
        int64_t s2 = (hist_[1] == eos_token_id_ || hist_[0] == eos_token_id_) ? eos_token_id_ : hist_[0];

        hist_[0] = hist_[1];
        hist_[1] = tok;

        int64_t mix2 = (s0 * mult_[0]) ^ (s1 * mult_[1]);
        int64_t mix3 = mix2 ^ (s2 * mult_[2]);

        uint64_t row_ids[NGRAM_HEADS];
        int miss_heads[NGRAM_HEADS];
        int n_misses = 0;

        for (int h = 0; h < NGRAM_HEADS; ++h) {
            int64_t mix = (h < HEADS_PER_NGRAM) ? mix2 : mix3;
            int64_t mod = mix % head_sizes_[h];
            if (mod < 0) mod += head_sizes_[h];
            uint64_t rid = (uint64_t)(mod + head_offsets_[h]);
            row_ids[h] = rid;
            size_t slot = row_slot(rid);
            if (cache_tag_[slot] == rid) {
                cache_hits_++;
                std::memcpy(out_2560 + h * ROW_DIM, &cache_val_[slot * ROW_DIM], ROW_DIM * sizeof(float));
            } else {
                cache_misses_++;
                miss_heads[n_misses++] = h;
            }
        }

        if (n_misses == 1) {
            int h = miss_heads[0];
            float* dst = out_2560 + h * ROW_DIM;
            pread_dequant_row(row_ids[h], dst);
            size_t slot = row_slot(row_ids[h]);
            std::memcpy(&cache_val_[slot * ROW_DIM], dst, ROW_DIM * sizeof(float));
            cache_tag_[slot] = row_ids[h];
        } else if (n_misses > 1) {
            // Parallel NVMe pread across GCD worker threads (hits high SSD queue depth!)
            const int* mh = miss_heads;
            const uint64_t* rids = row_ids;
            dispatch_apply((size_t)n_misses, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t idx) {
                int h = mh[idx];
                pread_dequant_row(rids[h], out_2560 + h * ROW_DIM);
            });
            for (int i = 0; i < n_misses; ++i) {
                int h = miss_heads[i];
                size_t slot = row_slot(row_ids[h]);
                std::memcpy(&cache_val_[slot * ROW_DIM], out_2560 + h * ROW_DIM, ROW_DIM * sizeof(float));
                cache_tag_[slot] = row_ids[h];
            }
        }
    }

    // Parallel batch lookup across M tokens: ONE single dispatch_apply for all misses!
    void lookup_batch(const int32_t* tokens, uint32_t M, float* out_M_2560) {
        struct MissJob { uint64_t rid; float* dst; };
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
            float* tok_out = out_M_2560 + (size_t)m * (NGRAM_HEADS * ROW_DIM);

            for (int h = 0; h < NGRAM_HEADS; ++h) {
                int64_t mix = (h < HEADS_PER_NGRAM) ? mix2 : mix3;
                int64_t mod = mix % head_sizes_[h];
                if (mod < 0) mod += head_sizes_[h];
                uint64_t rid = (uint64_t)(mod + head_offsets_[h]);
                size_t slot = row_slot(rid);
                if (cache_tag_[slot] == rid) {
                    cache_hits_++;
                    std::memcpy(tok_out + h * ROW_DIM, &cache_val_[slot * ROW_DIM], ROW_DIM * sizeof(float));
                } else {
                    cache_misses_++;
                    misses.push_back({rid, tok_out + h * ROW_DIM});
                }
            }
        }

        if (misses.size() == 1) {
            pread_dequant_row(misses[0].rid, misses[0].dst);
            size_t slot = row_slot(misses[0].rid);
            std::memcpy(&cache_val_[slot * ROW_DIM], misses[0].dst, ROW_DIM * sizeof(float));
            cache_tag_[slot] = misses[0].rid;
        } else if (misses.size() > 1) {
            // Deduplicate identical row_ids within the batch before parallel NVMe pread()
            std::vector<size_t> unique_idx;
            std::vector<std::pair<size_t, size_t>> dup_copy; // (src_job_idx, dst_job_idx)
            unique_idx.reserve(misses.size());
            // Small open-addressed table for fast O(1) batch dedup
            size_t cap = 64;
            while (cap < misses.size() * 2) cap <<= 1;
            std::vector<uint64_t> seen_rid(cap, UINT64_MAX);
            std::vector<size_t> seen_idx(cap, 0);
            size_t mask = cap - 1;
            for (size_t i = 0; i < misses.size(); ++i) {
                uint64_t r = misses[i].rid;
                size_t p = (size_t)((r * 0x9E3779B97F4A7C15ULL) >> 40) & mask;
                while (seen_rid[p] != UINT64_MAX && seen_rid[p] != r) p = (p + 1) & mask;
                if (seen_rid[p] == UINT64_MAX) {
                    seen_rid[p] = r;
                    seen_idx[p] = i;
                    unique_idx.push_back(i);
                } else {
                    dup_copy.push_back({seen_idx[p], i});
                }
            }

            const MissJob* jobs = misses.data();
            const size_t* uidx = unique_idx.data();
            dispatch_apply(unique_idx.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
                size_t idx = uidx[k];
                pread_dequant_row(jobs[idx].rid, jobs[idx].dst);
            });
            for (const auto& dc : dup_copy) {
                std::memcpy(misses[dc.second].dst, misses[dc.first].dst, ROW_DIM * sizeof(float));
            }
            for (size_t idx : unique_idx) {
                const auto& j = misses[idx];
                size_t slot = row_slot(j.rid);
                std::memcpy(&cache_val_[slot * ROW_DIM], j.dst, ROW_DIM * sizeof(float));
                cache_tag_[slot] = j.rid;
            }
        }
    }

    uint64_t hits() const { return cache_hits_; }
    uint64_t misses() const { return cache_misses_; }
};

} // namespace baremetal::flash_next
