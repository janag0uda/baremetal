#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace baremetal {

struct JsonValue {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null() const { return type == Null; }
    bool is_obj() const { return type == Object; }
    bool is_arr() const { return type == Array; }
    bool is_str() const { return type == String; }

    int64_t as_int(int64_t def = 0) const {
        if (type == Int) return i;
        if (type == Double) return (int64_t)d;
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == Double) return d;
        if (type == Int) return (double)i;
        return def;
    }
    const std::string& as_str() const { return s; }
    bool contains(const std::string& k) const {
        return type == Object && obj.find(k) != obj.end();
    }
    const JsonValue& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    const JsonValue& operator[](size_t idx) const { return arr.at(idx); }
};

class JsonParser {
    const char* p_;
    const char* end_;
    JsonParser(const char* p, const char* e) : p_(p), end_(e) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            if (p_ >= end_) throw std::runtime_error("JSON unexpected EOF in \\u");
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else throw std::runtime_error("JSON invalid hex");
        }
        return v;
    }

    std::string parse_string() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= end_) throw std::runtime_error("JSON unexpected EOF in escape");
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t lo = parse_hex4();
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonValue parse_number() {
        const char* start = p_;
        bool is_float = false;
        if (p_ < end_ && *p_ == '-') ++p_;
        const char* int_start = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == int_start) {
            throw std::runtime_error("JSON invalid number: missing digits");
        }
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            const char* frac_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == frac_start) {
                throw std::runtime_error("JSON invalid number: missing fraction digits");
            }
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            const char* exp_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == exp_start) {
                throw std::runtime_error("JSON invalid number: missing exponent digits");
            }
        }
        std::string tmp(start, p_ - start);
        JsonValue v;
        if (is_float) {
            v.type = JsonValue::Double;
            v.d = std::strtod(tmp.c_str(), nullptr);
        } else {
            v.type = JsonValue::Int;
            v.i = std::strtoll(tmp.c_str(), nullptr, 10);
        }
        return v;
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("JSON unexpected EOF");
        char c = *p_;
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::String;
            v.s = parse_string();
            return v;
        }
        if (c == '{') {
            ++p_;
            JsonValue v;
            v.type = JsonValue::Object;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (p_ >= end_ || *p_ != ':') throw std::runtime_error("JSON expected ':'");
                ++p_;
                v.obj.emplace(std::move(k), parse_value());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; break; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JsonValue v;
            v.type = JsonValue::Array;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; break; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            JsonValue v; v.type = JsonValue::Bool; v.b = true; return v;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            JsonValue v; v.type = JsonValue::Bool; v.b = false; return v;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        throw std::runtime_error(std::string("JSON unexpected char: ") + c);
    }

public:
    static JsonValue parse(const char* data, size_t len) {
        JsonParser parser{data, data + len};
        return parser.parse_value();
    }
    static JsonValue parse(const std::string& str) {
        return parse(str.data(), str.size());
    }
    static JsonValue parse_strict(const char* data, size_t len) {
        JsonParser parser{data, data + len};
        JsonValue v = parser.parse_value();
        parser.skip_ws();
        if (parser.p_ != parser.end_) {
            throw std::runtime_error("JSON trailing characters");
        }
        return v;
    }
    static JsonValue parse_strict(const std::string& str) {
        return parse_strict(str.data(), str.size());
    }
};

} // namespace baremetal
