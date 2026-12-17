#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace curriculum {

/// Lossless byte-level BPE tokenizer for curriculum-trained vocabularies.
///
/// The Rust trainer and this C++ inference implementation share:
/// - the same deterministic pre-tokenization rules,
/// - numeric merge rules (left ID, right ID, result ID),
/// - byte-exact decoding.
class Tokenizer {
public:
    Tokenizer() = default;

    bool load(const std::string& vocab_path, const std::string& merges_path);
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    std::vector<std::vector<int32_t>> encode_batch(
        const std::vector<std::string>& texts) const;

    size_t vocab_size() const { return id_to_token_.size(); }

    /// Safe, printable token representation used by vocab.json.
    std::string id_to_token(int32_t id) const;

    /// Find an ID from literal token text/bytes. Returns -1 when absent.
    int32_t token_to_id(const std::string& token) const;

    void set_special_tokens(const std::vector<std::string>& tokens);
    /// Select "bpe" (default) or "min_tokens_v1" before encoding.
    void set_segmentation(std::string_view segmentation);
    void set_pre_tokenizer(std::string_view pre_tokenizer);

private:
    struct MergeInfo {
        size_t rank;
        int32_t result;
    };

    std::vector<std::string> id_to_token_; // raw token bytes
    std::unordered_map<std::string, int32_t> token_to_id_; // raw bytes -> ID

    // Ordered merge rules: left, right, result.
    std::vector<std::tuple<int32_t, int32_t, int32_t>> merges_;
    // Earliest rule for each pair. Results are unique in trained artifacts,
    // so later duplicate rules can never match after the first rule fires.
    std::unordered_map<uint64_t, MergeInfo> merge_lookup_;
    bool fast_merge_order_ = true;
    struct SpecialTrieNode {
        std::array<int32_t, 256> next;
        int32_t token_id = -1;

        SpecialTrieNode() { next.fill(-1); }
    };
    std::vector<SpecialTrieNode> special_trie_;

    // Each node's children occupy a contiguous range sorted by byte.
    struct TokenTrieNode {
        uint32_t first_child = 0;
        int32_t token_id = -1;
        uint16_t child_count = 0;
        unsigned char byte = 0;
    };
    bool min_tokens_ = false;
    bool isolate_punctuation_ = true;
    enum class PhraseBoundary { Fields, Lines, Blocks };
    PhraseBoundary phrase_boundary_ = PhraseBoundary::Fields;
    std::vector<TokenTrieNode> token_trie_;
    std::vector<TokenTrieNode> build_token_trie(const std::vector<SpecialTrieNode>& specials) const;
    void encode_min_tokens_into(std::string_view word_bytes, std::vector<int32_t>& output) const;
    void encode_word_into(std::string_view word_bytes, std::vector<int32_t>& output) const;
    void encode_word_legacy(std::string_view word_bytes, std::vector<int32_t>& output) const;

    bool load_vocab(const std::string& path);
    bool load_merges(const std::string& path);
};

} // namespace curriculum
