#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace curriculum {
namespace {

bool is_hex(char c) {
    return std::isxdigit(static_cast<unsigned char>(c)) != 0;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string vocab_string_to_bytes(const std::string& display) {
    std::string result;
    result.reserve(display.size());

    size_t i = 0;
    while (i < display.size()) {
        if (i + 5 < display.size() &&
            display[i] == '<' && display[i + 1] == '0' &&
            display[i + 2] == 'x' && is_hex(display[i + 3]) &&
            is_hex(display[i + 4]) && display[i + 5] == '>') {
            const int value = hex_value(display[i + 3]) * 16 + hex_value(display[i + 4]);
            result.push_back(static_cast<char>(value));
            i += 6;
        } else {
            result.push_back(display[i]);
            ++i;
        }
    }
    return result;
}

std::string bytes_to_vocab_string(const std::string& bytes) {
    std::string result;
    result.reserve(bytes.size());
    for (unsigned char c : bytes) {
        if (c >= 0x20 && c <= 0x7E && c != static_cast<unsigned char>('<')) {
            result.push_back(static_cast<char>(c));
        } else {
            char buffer[7];
            std::snprintf(buffer, sizeof(buffer), "<0x%02X>", c);
            result += buffer;
        }
    }
    return result;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_hex4(const std::string& input, size_t pos, uint32_t& value) {
    if (pos + 4 > input.size()) return false;
    value = 0;
    for (size_t j = 0; j < 4; ++j) {
        const int h = hex_value(input[pos + j]);
        if (h < 0) return false;
        value = (value << 4) | static_cast<uint32_t>(h);
    }
    return true;
}

bool parse_json_string(const std::string& content, size_t& i, std::string& output) {
    if (i >= content.size() || content[i] != '"') return false;
    ++i;
    output.clear();

    while (i < content.size()) {
        const char c = content[i++];
        if (c == '"') return true;
        if (c != '\\') {
            output.push_back(c);
            continue;
        }

        if (i >= content.size()) return false;
        const char esc = content[i++];
        switch (esc) {
            case '"': output.push_back('"'); break;
            case '\\': output.push_back('\\'); break;
            case '/': output.push_back('/'); break;
            case 'b': output.push_back('\b'); break;
            case 'f': output.push_back('\f'); break;
            case 'n': output.push_back('\n'); break;
            case 'r': output.push_back('\r'); break;
            case 't': output.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(content, i, cp)) return false;
                i += 4;

                // Handle UTF-16 surrogate pairs
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= content.size() &&
                    content[i] == '\\' && content[i + 1] == 'u') {
                    uint32_t low = 0;
                    if (parse_hex4(content, i + 2, low) && low >= 0xDC00 && low <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                        i += 6;
                    }
                }
                append_utf8(output, cp);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

void skip_json_space(const std::string& content, size_t& i) {
    while (i < content.size() &&
           (content[i] == ' ' || content[i] == '\n' ||
            content[i] == '\r' || content[i] == '\t')) {
        ++i;
    }
}

bool parse_vocab_json(
    const std::string& content,
    std::unordered_map<std::string, int32_t>& output) {
    size_t i = 0;
    skip_json_space(content, i);
    if (i >= content.size() || content[i++] != '{') return false;

    while (true) {
        skip_json_space(content, i);
        if (i < content.size() && content[i] == '}') return true;

        std::string key;
        if (!parse_json_string(content, i, key)) return false;
        skip_json_space(content, i);
        if (i >= content.size() || content[i++] != ':') return false;
        skip_json_space(content, i);

        if (i >= content.size() || !std::isdigit(static_cast<unsigned char>(content[i]))) {
            return false;
        }

        int64_t value = 0;
        while (i < content.size() && std::isdigit(static_cast<unsigned char>(content[i]))) {
            value = value * 10 + (content[i++] - '0');
            if (value > std::numeric_limits<int32_t>::max()) return false;
        }
        output.emplace(std::move(key), static_cast<int32_t>(value));

        skip_json_space(content, i);
        if (i < content.size() && content[i] == ',') {
            ++i;
            continue;
        }
        if (i < content.size() && content[i] == '}') return true;
        return false;
    }
}

struct CodePoint {
    uint32_t value;
    size_t length;
};

inline CodePoint decode_utf8(std::string_view text, size_t i) {
    const auto first = static_cast<unsigned char>(text[i]);
    if (first < 0x80) return {first, 1};

    auto continuation = [&](size_t offset) {
        return i + offset < text.size() &&
               (static_cast<unsigned char>(text[i + offset]) & 0xC0) == 0x80;
    };

    if ((first & 0xE0) == 0xC0 && continuation(1)) {
        return {static_cast<uint32_t>((first & 0x1F) << 6) |
                    (static_cast<unsigned char>(text[i + 1]) & 0x3F),
                2};
    }
    if ((first & 0xF0) == 0xE0 && continuation(1) && continuation(2)) {
        return {static_cast<uint32_t>((first & 0x0F) << 12) |
                    static_cast<uint32_t>((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(text[i + 2]) & 0x3F),
                3};
    }
    if ((first & 0xF8) == 0xF0 && continuation(1) && continuation(2) && continuation(3)) {
        return {static_cast<uint32_t>((first & 0x07) << 18) |
                    static_cast<uint32_t>((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
                    static_cast<uint32_t>((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(text[i + 3]) & 0x3F),
                4};
    }

    return {first, 1};
}

inline bool is_shared_whitespace(uint32_t cp) {
    return (cp >= 0x0009 && cp <= 0x000D) || cp == 0x0020 || cp == 0x0085 ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

inline bool is_isolated_punct(uint32_t cp) {
    return cp == '.' || cp == '!';
}

constexpr size_t kMaxNonWhitespaceBytes = 256;

inline uint64_t pair_key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
           static_cast<uint32_t>(right);
}

constexpr uint32_t kNoNode = std::numeric_limits<uint32_t>::max();

struct MergeHeapEntry {
    size_t rank;
    uint32_t left_node;
    uint64_t generation;
};

struct MergeHeapEntryGreater {
    bool operator()(const MergeHeapEntry& a, const MergeHeapEntry& b) const {
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.left_node > b.left_node;
    }
};

// Reuse merge buffers across words on each encoding thread.
struct ScratchBuffers {
    std::vector<int32_t> tokens;
    std::vector<uint32_t> previous;
    std::vector<uint32_t> next;
    std::vector<uint64_t> generation;
    std::priority_queue<MergeHeapEntry, std::vector<MergeHeapEntry>, MergeHeapEntryGreater> heap;
};

thread_local ScratchBuffers tl_scratch;

struct SegmentationStep {
    size_t count;
    size_t next;
    int32_t token_id;
};

thread_local std::vector<SegmentationStep> tl_segmentation;

template <typename Emit>
void for_each_phrase_block(std::string_view text, bool min_tokens, Emit&& emit) {
    size_t start = 0, region_start = 0, blocks = 0;
    for (size_t offset = 0; offset < text.size();) {
        const auto cp = decode_utf8(text, offset);
        if ((offset - start >= 96 && is_shared_whitespace(cp.value)) ||
            offset + cp.length - start > kMaxNonWhitespaceBytes) {
            // A shortest path across several training blocks includes every
            // block-by-block path. Bound DP scratch to 64 * 256 input bytes.
            if (!min_tokens || ++blocks == 64) {
                emit(text.substr(region_start, offset - region_start));
                region_start = offset;
                blocks = 0;
            }
            start = offset;
        }
        offset += cp.length;
    }
    if (region_start < text.size()) emit(text.substr(region_start));
}

template <typename Emit>
void for_each_line_piece(std::string_view text, Emit&& emit) {
    size_t start = 0;
    for (size_t offset = 0; offset < text.size();) {
        const auto cp = decode_utf8(text, offset);
        const size_t end = offset + cp.length;
        if (cp.value == '\r' || cp.value == '\n' || cp.value == 0x85 ||
            cp.value == 0x2028 || cp.value == 0x2029) {
            if (start < offset) emit(text.substr(start, offset - start));
            emit(text.substr(offset, cp.length));
            start = end;
        } else if (end - start > kMaxNonWhitespaceBytes) {
            emit(text.substr(start, offset - start));
            start = offset;
        }
        offset = end;
    }
    if (start < text.size()) emit(text.substr(start));
}

template <typename Emit>
void for_each_pretokenized_view(std::string_view text, bool isolate_punctuation, Emit&& emit) {
    size_t i = 0;

    while (i < text.size()) {
        const size_t start = i;

        // 1. Consume whitespace
        while (i < text.size()) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c < 0x80) {
                if (c != ' ' && (c < 0x09 || c > 0x0D)) break;
                ++i;
            } else {
                const CodePoint next = decode_utf8(text, i);
                if (!is_shared_whitespace(next.value)) break;
                i += next.length;
            }
        }

        if (i == text.size()) {
            emit(text.substr(start, i - start));
            break;
        }

        // 2. Consume non-whitespace field
        const size_t field_start = i;
        while (i < text.size()) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c < 0x80) {
                if (c == ' ' || (c >= 0x09 && c <= 0x0D)) break;

                if (isolate_punctuation && is_isolated_punct(c)) {
                    if (i == field_start) ++i;
                    break;
                }

                if (i > field_start && (i + 1 - field_start) > kMaxNonWhitespaceBytes) {
                    break;
                }
                ++i;
            } else {
                const CodePoint next = decode_utf8(text, i);
                if (is_shared_whitespace(next.value)) break;

                if (isolate_punctuation && is_isolated_punct(next.value)) {
                    if (i == field_start) i += next.length;
                    break;
                }

                if (i > field_start && (i + next.length - field_start) > kMaxNonWhitespaceBytes) {
                    break;
                }
                i += next.length;
            }
        }

        emit(text.substr(start, i - start));
    }
}

} // namespace

bool Tokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    id_to_token_.clear();
    token_to_id_.clear();
    merges_.clear();
    merge_lookup_.clear();
    fast_merge_order_ = true;
    special_trie_.clear();
    token_trie_.clear();

    if (!load_vocab(vocab_path)) {
        std::cerr << "Failed to load vocab from " << vocab_path << '\n';
        return false;
    }
    if (!load_merges(merges_path)) {
        std::cerr << "Failed to load merges from " << merges_path << '\n';
        return false;
    }
    if (min_tokens_) token_trie_ = build_token_trie(special_trie_);
    return true;
}

bool Tokenizer::load_vocab(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;

    const auto size = file.tellg();
    if (size <= 0) return false;

    std::string content;
    content.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(&content[0], size)) return false;

    std::unordered_map<std::string, int32_t> raw_vocab;
    raw_vocab.reserve(80000);
    if (!parse_vocab_json(content, raw_vocab) || raw_vocab.empty()) return false;

    int32_t max_id = -1;
    for (const auto& entry : raw_vocab) max_id = std::max(max_id, entry.second);
    id_to_token_.assign(static_cast<size_t>(max_id) + 1, std::string{});
    token_to_id_.reserve(raw_vocab.size());
    std::vector<bool> seen_ids(id_to_token_.size(), false);

    for (const auto& [display, id] : raw_vocab) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return false;
        const std::string bytes = vocab_string_to_bytes(display);
        if (bytes.empty()) {
            std::cerr << "Empty token in vocabulary at ID " << id << '\n';
            return false;
        }
        if (seen_ids[static_cast<size_t>(id)]) {
            std::cerr << "Duplicate vocabulary ID " << id << '\n';
            return false;
        }
        if (token_to_id_.find(bytes) != token_to_id_.end()) {
            std::cerr << "Duplicate vocabulary token bytes at ID " << id << '\n';
            return false;
        }
        seen_ids[static_cast<size_t>(id)] = true;
        id_to_token_[id] = bytes;
        token_to_id_[bytes] = id;
    }

    for (size_t id = 0; id < seen_ids.size(); ++id) {
        if (!seen_ids[id]) {
            std::cerr << "Missing vocabulary ID " << id << '\n';
            return false;
        }
    }

    for (int32_t id = 0; id < 256; ++id) {
        if (static_cast<size_t>(id) >= id_to_token_.size()) return false;
        const std::string expected(1, static_cast<char>(id));
        if (id_to_token_[id] != expected) {
            std::cerr << "Invalid base-byte token at ID " << id << '\n';
            return false;
        }
    }
    return true;
}

bool Tokenizer::load_merges(const std::string& path) {
    std::ifstream file(path);
    if (!file) return false;

    merge_lookup_.clear();
    merge_lookup_.reserve(75000);
    merges_.clear();
    merges_.reserve(75000);

    fast_merge_order_ = true;
    int32_t previous_result = 255;
    std::string line;
    size_t line_number = 0;

    while (std::getline(file, line)) {
        ++line_number;
        if (line.empty() || line[0] == '#') continue;

        const char* ptr = line.data();
        const char* end = ptr + line.size();

        while (ptr < end && std::isspace(static_cast<unsigned char>(*ptr))) ++ptr;
        if (ptr == end) continue;

        int32_t left = -1, right = -1, result = -1;

        auto res1 = std::from_chars(ptr, end, left);
        if (res1.ec != std::errc()) {
            std::cerr << "Invalid merge rule at line " << line_number << '\n';
            return false;
        }
        ptr = res1.ptr;

        while (ptr < end && std::isspace(static_cast<unsigned char>(*ptr))) ++ptr;
        auto res2 = std::from_chars(ptr, end, right);
        if (res2.ec != std::errc()) {
            std::cerr << "Invalid merge rule at line " << line_number << '\n';
            return false;
        }
        ptr = res2.ptr;

        while (ptr < end && std::isspace(static_cast<unsigned char>(*ptr))) ++ptr;
        auto res3 = std::from_chars(ptr, end, result);
        if (res3.ec != std::errc()) {
            std::cerr << "Invalid merge rule at line " << line_number << '\n';
            return false;
        }
        ptr = res3.ptr;

        while (ptr < end && std::isspace(static_cast<unsigned char>(*ptr))) ++ptr;
        if (ptr != end) {
            std::cerr << "Trailing garbage at line " << line_number << '\n';
            return false;
        }

        const auto valid_id = [&](int32_t id) {
            return id >= 0 && static_cast<size_t>(id) < id_to_token_.size();
        };
        if (!valid_id(left) || !valid_id(right) || !valid_id(result)) {
            std::cerr << "Out-of-range merge ID at line " << line_number << '\n';
            return false;
        }

        const std::string expected = id_to_token_[left] + id_to_token_[right];
        if (id_to_token_[result] != expected) {
            std::cerr << "Merge result bytes do not match at line " << line_number << '\n';
            return false;
        }

        const size_t rank = merges_.size();
        if (result <= previous_result || result <= left || result <= right) {
            fast_merge_order_ = false;
        }
        previous_result = result;

        const auto [_, inserted] = merge_lookup_.emplace(
            pair_key(left, right), MergeInfo{rank, result});
        if (!inserted) fast_merge_order_ = false;

        merges_.emplace_back(left, right, result);
    }
    return true;
}

std::vector<Tokenizer::TokenTrieNode> Tokenizer::build_token_trie(
    const std::vector<SpecialTrieNode>& specials) const {
    std::vector<bool> excluded(id_to_token_.size(), false);
    for (const auto& node : specials) {
        // Retain all 256 byte fallbacks even if explicitly marked special.
        if (node.token_id >= 256) excluded[node.token_id] = true;
    }

    std::vector<int32_t> by_bytes;
    by_bytes.reserve(id_to_token_.size());
    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        if (!excluded[id] && !id_to_token_[id].empty()) {
            by_bytes.push_back(static_cast<int32_t>(id));
        }
    }
    std::sort(by_bytes.begin(), by_bytes.end(), [&](int32_t a, int32_t b) {
        return id_to_token_[a] < id_to_token_[b];
    });

    // Sorted vocabulary ranges let us build contiguous child lists without a
    // temporary hash table of trie edges or recursive calls for long tokens.
    struct Range {
        size_t begin;
        size_t end;
        size_t depth;
    };
    std::vector<TokenTrieNode> nodes(1);
    std::vector<Range> ranges{{0, by_bytes.size(), 0}};
    for (size_t node = 0; node < ranges.size(); ++node) {
        auto [begin, end, depth] = ranges[node];
        if (begin == end) continue;
        if (id_to_token_[by_bytes[begin]].size() == depth) {
            nodes[node].token_id = by_bytes[begin++];
        }
        nodes[node].first_child = static_cast<uint32_t>(nodes.size());
        while (begin < end) {
            const auto byte = static_cast<unsigned char>(id_to_token_[by_bytes[begin]][depth]);
            size_t after = begin + 1;
            while (after < end &&
                   static_cast<unsigned char>(id_to_token_[by_bytes[after]][depth]) == byte) {
                ++after;
            }
            if (nodes.size() == std::numeric_limits<uint32_t>::max()) {
                throw std::length_error("token vocabulary trie is too large");
            }
            ++nodes[node].child_count;
            nodes.push_back(TokenTrieNode{0, -1, 0, byte});
            ranges.push_back({begin, after, depth + 1});
            begin = after;
        }
    }
    return nodes;
}

void Tokenizer::set_segmentation(std::string_view segmentation) {
    if (segmentation == "bpe") {
        min_tokens_ = false;
        std::vector<TokenTrieNode>().swap(token_trie_);
        return;
    }
    if (segmentation != "min_tokens_v1") {
        throw std::invalid_argument("segmentation must be 'bpe' or 'min_tokens_v1'");
    }
    if (!min_tokens_) {
        token_trie_ = build_token_trie(special_trie_);
        min_tokens_ = true;
    }
}

void Tokenizer::set_pre_tokenizer(std::string_view pre_tokenizer) {
    if (pre_tokenizer == "whitespace_prefix_v1") {
        isolate_punctuation_ = true;
        phrase_boundary_ = PhraseBoundary::Fields;
    } else if (pre_tokenizer == "whitespace_prefix_attached_v1" ||
               pre_tokenizer == "special_boundaries_whitespace_prefix_v2") {
        isolate_punctuation_ = false;
        phrase_boundary_ = PhraseBoundary::Fields;
    } else if (pre_tokenizer == "line_phrases_v1") {
        phrase_boundary_ = PhraseBoundary::Lines;
    } else if (pre_tokenizer == "phrase_blocks_v1") {
        phrase_boundary_ = PhraseBoundary::Blocks;
    } else {
        throw std::invalid_argument("unknown pre_tokenizer");
    }
}

void Tokenizer::encode_min_tokens_into(
    std::string_view word_bytes, std::vector<int32_t>& output) const {
    if (word_bytes.size() == 1 || token_trie_.size() <= 257) {
        for (unsigned char byte : word_bytes) output.push_back(byte);
        return;
    }
    auto& steps = tl_segmentation;
    steps.resize(word_bytes.size() + 1);
    steps[word_bytes.size()].count = 0;
    for (size_t start = word_bytes.size(); start-- > 0;) {
        const auto first = static_cast<unsigned char>(word_bytes[start]);
        SegmentationStep best{steps[start + 1].count + 1, start + 1, first};
        // All 256 base bytes are present as sorted children of the root.
        uint32_t node = token_trie_[0].first_child + first;
        for (size_t end = start + 1; end < word_bytes.size(); ++end) {
            const auto& current = token_trie_[node];
            if (current.child_count == 0) break;
            const auto byte = static_cast<unsigned char>(word_bytes[end]);
            const auto* children = token_trie_.data() + current.first_child;
            const auto* limit = children + current.child_count;
            const auto* next = children;
            if (current.child_count <= 4) {
                while (next != limit && next->byte != byte) ++next;
            } else {
                next = std::lower_bound(children, limit, byte,
                    [](const TokenTrieNode& child, unsigned char value) {
                        return child.byte < value;
                    });
            }
            if (next == limit || next->byte != byte) break;
            node = static_cast<uint32_t>(next - token_trie_.data());
            if (next->token_id < 0) continue;
            const size_t count = steps[end + 1].count + 1;
            // The first differing token ID determines the order of equal-cost paths.
            if (count < best.count || (count == best.count && next->token_id < best.token_id)) {
                best = {count, end + 1, next->token_id};
            }
        }
        steps[start] = best;
    }
    for (size_t pos = 0; pos < word_bytes.size(); pos = steps[pos].next) {
        output.push_back(steps[pos].token_id);
    }
}

void Tokenizer::encode_word_into(
    std::string_view word_bytes, std::vector<int32_t>& output) const {
    if (!fast_merge_order_) {
        encode_word_legacy(word_bytes, output);
        return;
    }

    auto& scratch = tl_scratch;
    scratch.tokens.clear();
    scratch.tokens.reserve(word_bytes.size());
    for (unsigned char byte : word_bytes) {
        scratch.tokens.push_back(static_cast<int32_t>(byte));
    }

    if (scratch.tokens.size() < 2 || merge_lookup_.empty()) {
        output.insert(output.end(), scratch.tokens.begin(), scratch.tokens.end());
        return;
    }

    const size_t count = scratch.tokens.size();
    scratch.previous.assign(count, kNoNode);
    scratch.next.assign(count, kNoNode);
    scratch.generation.assign(count, 0);
    for (uint32_t i = 0; i + 1 < count; ++i) {
        scratch.next[i] = i + 1;
        scratch.previous[i + 1] = i;
    }

    while (!scratch.heap.empty()) scratch.heap.pop();
    const size_t no_rank = std::numeric_limits<size_t>::max();

    auto enqueue = [&](uint32_t left_node, size_t completed_rank) {
        if (left_node == kNoNode || scratch.next[left_node] == kNoNode) return;
        const auto found = merge_lookup_.find(
            pair_key(scratch.tokens[left_node], scratch.tokens[scratch.next[left_node]]));
        if (found == merge_lookup_.end()) return;
        if (completed_rank != no_rank && found->second.rank <= completed_rank) return;
        scratch.heap.push({found->second.rank, left_node, scratch.generation[left_node]});
    };

    for (uint32_t i = 0; i + 1 < count; ++i) enqueue(i, no_rank);

    size_t completed_rank = no_rank;
    while (!scratch.heap.empty()) {
        const MergeHeapEntry first = scratch.heap.top();
        scratch.heap.pop();
        if (completed_rank != no_rank && first.rank <= completed_rank) continue;

        const size_t rank = first.rank;
        completed_rank = rank;

        auto merge_if_current = [&](const MergeHeapEntry& entry) {
            if (entry.left_node >= count || scratch.generation[entry.left_node] != entry.generation) {
                return;
            }
            const uint32_t left_node = entry.left_node;
            const uint32_t right_node = scratch.next[left_node];
            if (right_node == kNoNode) return;

            const auto found = merge_lookup_.find(
                pair_key(scratch.tokens[left_node], scratch.tokens[right_node]));
            if (found == merge_lookup_.end() || found->second.rank != rank) return;

            const uint32_t previous_node = scratch.previous[left_node];
            const uint32_t next_node = scratch.next[right_node];
            scratch.tokens[left_node] = found->second.result;
            scratch.next[left_node] = next_node;
            if (next_node != kNoNode) scratch.previous[next_node] = left_node;

            scratch.next[right_node] = kNoNode;
            scratch.previous[right_node] = kNoNode;
            ++scratch.generation[left_node];
            ++scratch.generation[right_node];
            if (previous_node != kNoNode) ++scratch.generation[previous_node];

            enqueue(previous_node, rank);
            enqueue(left_node, rank);
        };

        merge_if_current(first);
        while (!scratch.heap.empty() && scratch.heap.top().rank == rank) {
            const MergeHeapEntry entry = scratch.heap.top();
            scratch.heap.pop();
            merge_if_current(entry);
        }
    }

    for (uint32_t node = 0; node != kNoNode; node = scratch.next[node]) {
        output.push_back(scratch.tokens[node]);
    }
}

void Tokenizer::encode_word_legacy(
    std::string_view word_bytes, std::vector<int32_t>& output) const {
    std::vector<int32_t> tokens;
    tokens.reserve(word_bytes.size());
    for (unsigned char byte : word_bytes) tokens.push_back(static_cast<int32_t>(byte));

    for (const auto& [left, right, result] : merges_) {
        std::vector<int32_t> next;
        next.reserve(tokens.size());
        size_t i = 0;
        while (i < tokens.size()) {
            if (i + 1 < tokens.size() && tokens[i] == left && tokens[i + 1] == right) {
                next.push_back(result);
                i += 2;
            } else {
                next.push_back(tokens[i]);
                ++i;
            }
        }
        tokens.swap(next);
    }
    output.insert(output.end(), tokens.begin(), tokens.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> result;
    result.reserve(text.size() / 3);

    auto append_regular = [&](std::string_view segment) {
        if (segment.empty()) return;
        auto encode_piece = [&](std::string_view word) {
            if (min_tokens_) encode_min_tokens_into(word, result);
            else encode_word_into(word, result);
        };
        if (phrase_boundary_ == PhraseBoundary::Blocks) for_each_phrase_block(segment, min_tokens_, encode_piece);
        else if (phrase_boundary_ == PhraseBoundary::Lines) for_each_line_piece(segment, encode_piece);
        else for_each_pretokenized_view(segment, isolate_punctuation_, encode_piece);
    };

    if (special_trie_.empty()) {
        append_regular(text);
        return result;
    }

    const std::string_view input(text);
    size_t regular_start = 0;
    size_t cursor = 0;
    while (cursor < text.size()) {
        int32_t node = special_trie_[0].next[static_cast<unsigned char>(text[cursor])];
        if (node < 0) {
            ++cursor;
            continue;
        }

        size_t match_end = cursor;
        int32_t match_id = -1;
        size_t scan = cursor + 1;
        if (special_trie_[node].token_id >= 0) {
            match_end = scan;
            match_id = special_trie_[node].token_id;
        }
        while (scan < text.size()) {
            node = special_trie_[node].next[static_cast<unsigned char>(text[scan])];
            if (node < 0) break;
            ++scan;
            if (special_trie_[node].token_id >= 0) {
                match_end = scan;
                match_id = special_trie_[node].token_id;
            }
        }

        if (match_id < 0) {
            ++cursor;
            continue;
        }

        append_regular(input.substr(regular_start, cursor - regular_start));
        result.push_back(match_id);
        cursor = match_end;
        regular_start = cursor;
    }
    append_regular(input.substr(regular_start));
    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    size_t decoded_bytes = 0;
    const size_t max_decoded_bytes = std::string{}.max_size();
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
            throw std::out_of_range("token ID out of vocabulary range");
        }
        const size_t length = id_to_token_[id].size();
        if (length > max_decoded_bytes - decoded_bytes) {
            throw std::length_error("decoded text is too large");
        }
        decoded_bytes += length;
    }
    std::string result;
    result.reserve(decoded_bytes);
    for (int32_t id : ids) {
        result.append(id_to_token_[id]);
    }
    return result;
}

std::vector<std::vector<int32_t>> Tokenizer::encode_batch(
    const std::vector<std::string>& texts) const {
    std::vector<std::vector<int32_t>> result(texts.size());
    size_t total_bytes = 0;
    for (const auto& text : texts) total_bytes += text.size();
    const size_t worker_count = std::min<size_t>(
        {8, texts.size(), std::thread::hardware_concurrency()});
    if (texts.size() < 8 || total_bytes < 65536 || worker_count < 2) {
        for (size_t i = 0; i < texts.size(); ++i) result[i] = encode(texts[i]);
        return result;
    }

    std::atomic<size_t> next_index{0};
    std::exception_ptr first_error;
    std::mutex error_mutex;
    auto worker = [&]() {
        try {
            while (true) {
                const size_t i = next_index.fetch_add(1, std::memory_order_relaxed);
                if (i >= texts.size()) break;
                result[i] = encode(texts[i]);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!first_error) first_error = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(worker_count - 1);
    try {
        for (size_t i = 1; i < worker_count; ++i) threads.emplace_back(worker);
    } catch (...) {
        for (auto& thread : threads) thread.join();
        throw;
    }
    worker();
    for (auto& thread : threads) thread.join();
    if (first_error) std::rethrow_exception(first_error);
    return result;
}

std::string Tokenizer::id_to_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    return bytes_to_vocab_string(id_to_token_[id]);
}

int32_t Tokenizer::token_to_id(const std::string& token) const {
    const auto it = token_to_id_.find(token);
    return it == token_to_id_.end() ? -1 : it->second;
}

void Tokenizer::set_special_tokens(const std::vector<std::string>& tokens) {
    std::vector<SpecialTrieNode> specials;
    for (const auto& token : tokens) {
        const auto it = token_to_id_.find(token);
        if (it == token_to_id_.end() || token.empty()) continue;
        if (specials.empty()) specials.emplace_back();
        int32_t node = 0;
        for (unsigned char byte : token) {
            int32_t child = specials[node].next[byte];
            if (child < 0) {
                child = static_cast<int32_t>(specials.size());
                specials[node].next[byte] = child;
                specials.emplace_back();
            }
            node = child;
        }
        specials[node].token_id = it->second;
    }
    if (min_tokens_) token_trie_ = build_token_trie(specials);
    special_trie_ = std::move(specials);
}

} // namespace curriculum
