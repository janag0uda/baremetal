#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace baremetal {

class QwenTokenizer {
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    bool tiktoken_mode_ = false;

    static std::string base64_decode(const std::string& in) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::string out;
        out.reserve((in.size() * 3) / 4);
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            if (c == '=') break;
            int8_t d = T[c];
            if (d < 0) continue;
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // GPT-2 byte <-> unicode char tables
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    static void encode_utf8_cp(uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string u;
            encode_utf8_cp(cp, u);
            byte_to_utf8_[b] = u;
            utf8_to_byte_[u] = (uint8_t)b;
        }
    }

    // Decode one UTF-8 codepoint at text[i], advancing `next_i`.
    static inline uint32_t next_utf8_cp(const std::string& text, size_t i, size_t& next_i) {
        size_t n = text.size();
        unsigned char c0 = (unsigned char)text[i];
        if (c0 < 0x80) { next_i = i + 1; return c0; }
        if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
            next_i = i + 2;
            return ((uint32_t)(c0 & 0x1F) << 6) | ((uint32_t)text[i + 1] & 0x3F);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
            next_i = i + 3;
            return ((uint32_t)(c0 & 0x0F) << 12) | (((uint32_t)text[i + 1] & 0x3F) << 6) | ((uint32_t)text[i + 2] & 0x3F);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
            next_i = i + 4;
            return ((uint32_t)(c0 & 0x07) << 18) | (((uint32_t)text[i + 1] & 0x3F) << 12) |
                   (((uint32_t)text[i + 2] & 0x3F) << 6) | ((uint32_t)text[i + 3] & 0x3F);
        }
        next_i = i + 1;
        return c0;
    }

    static inline bool is_ascii_letter(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    static inline bool is_digit_cp(uint32_t cp) {
        return (cp >= '0' && cp <= '9') ||
               (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
               (cp >= 0x0966 && cp <= 0x096F) || (cp >= 0x0CE6 && cp <= 0x0CEF) ||
               (cp >= 0xFF10 && cp <= 0xFF19);
    }
    static inline bool is_ws_cp(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
               cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
               cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }
    static inline bool is_non_letter_symbol_cp(uint32_t cp) {
        // Common Unicode punctuation / symbol / emoji blocks (not \p{L} or \p{M})
        if (cp < 0x80) return !is_ascii_letter(cp) && !is_digit_cp(cp) && !is_ws_cp(cp);
        if ((cp >= 0x00A1 && cp <= 0x00BF && cp != 0x00AA && cp != 0x00B5 && cp != 0x00BA) ||
            cp == 0x00D7 || cp == 0x00F7) return true;
        if (cp >= 0x200B && cp <= 0x2BFF) return true; // General punctuation, arrows, math, box drawing, dingbats
        if (cp >= 0x3001 && cp <= 0x303F) return true; // CJK punctuation
        if (cp >= 0xFE00 && cp <= 0xFE6F) return true; // Variation selectors & small forms
        if (cp >= 0xFF01 && cp <= 0xFF0F) return true; // Fullwidth punctuation
        if (cp >= 0xFF1A && cp <= 0xFF20) return true;
        if (cp >= 0xFF3B && cp <= 0xFF40) return true;
        if (cp >= 0xFF5B && cp <= 0xFF65) return true;
        if (cp >= 0x1F000 && cp <= 0x1FFFF) return true; // Emoji & pictographs
        return false;
    }
    static inline bool is_letter_or_mark_cp(uint32_t cp) {
        if (cp < 0x80) return is_ascii_letter(cp);
        if (is_ws_cp(cp) || is_digit_cp(cp) || is_non_letter_symbol_cp(cp)) return false;
        return true;
    }
    static inline bool is_letter_only_cp(uint32_t cp) {
        if (cp < 0x80) return is_ascii_letter(cp);
        if (cp >= 0x0300 && cp <= 0x036F) return false; // Combining Diacritical Marks (\p{M})
        return is_letter_or_mark_cp(cp);
    }

    // Exact Qwen3.8 / Qwen4 pre-tokenizer matching:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> pre_tokenize(const std::string& text) {
        std::vector<std::string> chunks;
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t ni = i;
            uint32_t cp = next_utf8_cp(text, i, ni);

            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp == '\'' && ni < n) {
                char c1 = text[ni];
                char lc1 = (c1 >= 'A' && c1 <= 'Z') ? (char)(c1 + 32) : c1;
                if (lc1 == 's' || lc1 == 't' || lc1 == 'm' || lc1 == 'd') {
                    chunks.push_back(text.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (ni + 1 < n) {
                    char c2 = text[ni + 1];
                    char lc2 = (c2 >= 'A' && c2 <= 'Z') ? (char)(c2 + 32) : c2;
                    if ((lc1 == 'r' && lc2 == 'e') || (lc1 == 'v' && lc2 == 'e') || (lc1 == 'l' && lc2 == 'l')) {
                        chunks.push_back(text.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }

            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_letter_or_mark_cp(cp)) {
                size_t start = i;
                i = ni;
                while (i < n) {
                    size_t ti = i;
                    uint32_t tcp = next_utf8_cp(text, i, ti);
                    if (!is_letter_or_mark_cp(tcp)) break;
                    i = ti;
                }
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
            if (cp != '\r' && cp != '\n' && !is_letter_only_cp(cp) && !is_digit_cp(cp) && ni < n) {
                size_t ni2 = ni;
                uint32_t cp2 = next_utf8_cp(text, ni, ni2);
                if (is_letter_or_mark_cp(cp2)) {
                    size_t start = i;
                    i = ni2;
                    while (i < n) {
                        size_t ti = i;
                        uint32_t tcp = next_utf8_cp(text, i, ti);
                        if (!is_letter_or_mark_cp(tcp)) break;
                        i = ti;
                    }
                    chunks.push_back(text.substr(start, i - start));
                    continue;
                }
            }

            // Branch 3: \p{N} (single digit)
            if (is_digit_cp(cp)) {
                chunks.push_back(text.substr(i, ni - i));
                i = ni;
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto is_punct_sym = [&](uint32_t c) {
                return !is_ws_cp(c) && !is_letter_or_mark_cp(c) && !is_digit_cp(c);
            };
            bool branch4 = false;
            size_t b4_pos = i;
            if (cp == ' ' && ni < n) {
                size_t ni2 = ni;
                uint32_t cp2 = next_utf8_cp(text, ni, ni2);
                if (is_punct_sym(cp2)) {
                    branch4 = true;
                    b4_pos = ni2;
                }
            } else if (is_punct_sym(cp)) {
                branch4 = true;
                b4_pos = ni;
            }
            if (branch4) {
                size_t start = i;
                i = b4_pos;
                while (i < n) {
                    size_t ti = i;
                    uint32_t tcp = next_utf8_cp(text, i, ti);
                    if (!is_punct_sym(tcp)) break;
                    i = ti;
                }
                while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
                chunks.push_back(text.substr(start, i - start));
                continue;
            }

            // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if (is_ws_cp(cp)) {
                size_t start = i;
                size_t end_ws = ni;
                size_t last_nl_end = (cp == '\r' || cp == '\n') ? ni : std::string::npos;
                size_t prev_ws = i;
                while (end_ws < n) {
                    size_t ti = end_ws;
                    uint32_t tcp = next_utf8_cp(text, end_ws, ti);
                    if (!is_ws_cp(tcp)) break;
                    prev_ws = end_ws;
                    end_ws = ti;
                    if (tcp == '\r' || tcp == '\n') last_nl_end = end_ws;
                }
                if (last_nl_end != std::string::npos) {
                    // Branch 5: \s*[\r\n]+
                    chunks.push_back(text.substr(start, last_nl_end - start));
                    i = last_nl_end;
                } else if (end_ws == n) {
                    // Branch 6 at EOF: \s+(?!\S)
                    chunks.push_back(text.substr(start, end_ws - start));
                    i = end_ws;
                } else if (prev_ws > start) {
                    // Branch 6 before non-ws: leave last whitespace char for next token
                    chunks.push_back(text.substr(start, prev_ws - start));
                    i = prev_ws;
                } else {
                    // Branch 7: single whitespace char before digit/etc.
                    chunks.push_back(text.substr(start, end_ws - start));
                    i = end_ws;
                }
                continue;
            }

            // Fallback (unreachable)
            chunks.push_back(text.substr(i, ni - i));
            i = ni;
        }
        return chunks;
    }

    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        std::vector<std::string> word;
        word.reserve(chunk.size());
        for (unsigned char b : chunk) word.push_back(byte_to_utf8_[b]);

        while (word.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                if (tiktoken_mode_) {
                    std::string merged = word[i] + word[i + 1];
                    auto it = token_to_id_.find(merged);
                    if (it != token_to_id_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                } else {
                    std::string key = word[i] + " " + word[i + 1];
                    auto it = merge_ranks_.find(key);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            std::vector<std::string> next;
            next.reserve(word.size() - 1);
            for (size_t i = 0; i < word.size(); ) {
                if (i + 1 < word.size() && word[i] == word[best_idx] && word[i + 1] == word[best_idx + 1]) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(std::move(word[i]));
                    i += 1;
                }
            }
            word = std::move(next);
        }

        for (const auto& tok : word) {
            auto it = token_to_id_.find(tok);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }

public:
    int32_t eos_id = 248044;
    int32_t im_start_id = 248045;
    int32_t im_end_id = 248046;

    bool load_tiktoken(const std::string& model_dir) {
        std::ifstream f(model_dir + "/tiktoken.model", std::ios::binary);
        if (!f) return false;
        tiktoken_mode_ = true;
        std::vector<std::pair<std::string, int32_t>> entries;
        entries.reserve(250000);
        int32_t max_id = 0;
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string raw = base64_decode(line.substr(0, sp));
            int32_t id = std::stoi(line.substr(sp + 1));
            std::string g2;
            g2.reserve(raw.size() * 2);
            for (unsigned char b : raw) g2 += byte_to_utf8_[b];
            entries.emplace_back(std::move(g2), id);
            if (id > max_id) max_id = id;
        }
        // Also parse added_tokens_decoder from tokenizer_config.json
        std::vector<std::pair<std::string, int32_t>> added;
        std::ifstream cf(model_dir + "/tokenizer_config.json", std::ios::binary);
        if (cf) {
            std::string cstr((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            JsonValue cj = JsonParser::parse(cstr);
            if (cj.contains("added_tokens_decoder")) {
                for (const auto& kv : cj["added_tokens_decoder"].obj) {
                    int32_t id = std::stoi(kv.first);
                    std::string content_str = kv.second["content"].as_str();
                    added.emplace_back(std::move(content_str), id);
                    if (id > max_id) max_id = id;
                }
            }
        }
        id_to_token_.assign((size_t)max_id + 1, "");
        token_to_id_.reserve(entries.size() + added.size() + 64);
        for (const auto& [tok, id] : entries) {
            token_to_id_[tok] = id;
            id_to_token_[id] = tok;
        }
        for (const auto& [tok, id] : added) {
            token_to_id_[tok] = id;
            id_to_token_[id] = tok;
            special_tokens_.push_back({tok, id});
            if (tok == "<|endoftext|>") eos_id = id;
            if (tok == "<|im_start|>") im_start_id = id;
            if (tok == "<|im_end|>") im_end_id = id;
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        return !entries.empty();
    }

    bool load(const std::string& model_dir) {
        init_byte_tables();
        std::ifstream f(model_dir + "/tokenizer.json", std::ios::binary);
        if (!f) return load_tiktoken(model_dir);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        JsonValue root = JsonParser::parse(content);

        const auto& vocab = root["model"]["vocab"].obj;
        int32_t max_id = 0;
        for (const auto& kv : vocab) {
            int32_t id = (int32_t)kv.second.as_int();
            if (id > max_id) max_id = id;
        }
        if (root.contains("added_tokens")) {
            for (const auto& at : root["added_tokens"].arr) {
                int32_t id = (int32_t)at["id"].as_int();
                if (id > max_id) max_id = id;
            }
        }
        id_to_token_.resize((size_t)max_id + 1);
        token_to_id_.reserve(vocab.size() + 64);
        for (const auto& kv : vocab) {
            int32_t id = (int32_t)kv.second.as_int();
            token_to_id_[kv.first] = id;
            id_to_token_[id] = kv.first;
        }
        if (root.contains("added_tokens")) {
            for (const auto& at : root["added_tokens"].arr) {
                int32_t id = (int32_t)at["id"].as_int();
                const std::string& content_str = at["content"].as_str();
                token_to_id_[content_str] = id;
                id_to_token_[id] = content_str;
                special_tokens_.push_back({content_str, id});
                if (content_str == "<|endoftext|>") eos_id = id;
                if (content_str == "<|im_start|>") im_start_id = id;
                if (content_str == "<|im_end|>") im_end_id = id;
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        const auto& merges = root["model"]["merges"].arr;
        merge_ranks_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            if (merges[i].is_str()) {
                merge_ranks_[merges[i].as_str()] = (int32_t)i;
            } else if (merges[i].is_arr() && merges[i].arr.size() == 2) {
                merge_ranks_[merges[i][0].as_str() + " " + merges[i][1].as_str()] = (int32_t)i;
            }
        }
        return true;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        size_t pos = 0;
        while (pos < text.size()) {
            // Check special tokens at current position
            bool matched = false;
            for (const auto& sp : special_tokens_) {
                if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                    ids.push_back(sp.second);
                    pos += sp.first.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            // Find next special token
            size_t next_sp = text.size();
            for (const auto& sp : special_tokens_) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && f < next_sp) next_sp = f;
            }
            auto chunks = pre_tokenize(text.substr(pos, next_sp - pos));
            for (const auto& c : chunks) bpe_encode_chunk(c, ids);
            pos = next_sp;
        }
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
        const std::string& tok = id_to_token_[id];
        for (const auto& sp : special_tokens_) {
            if (sp.second == id) return tok;
        }
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > tok.size()) len = tok.size() - i;
            std::string sym = tok.substr(i, len);
            auto it = utf8_to_byte_.find(sym);
            if (it != utf8_to_byte_.end()) out.push_back((char)it->second);
            else out.append(sym);
            i += len;
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }
};

} // namespace baremetal
