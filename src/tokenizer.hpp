// GPT-2 byte-level BPE tokenizer.
//
// Loads the compact binary format written by scripts/export_gpt2.py:
//   u32 magic 'GPT2' (0x47505432), u32 version = 1, u32 n_vocab, u32 n_merges, u32 eot_token
//   n_vocab  x { u16 length, <length> raw bytes }          (token id = position)
//   n_merges x { u32 left_id, u32 right_id, u32 merged_id } (in priority order)
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gpt {

class Tokenizer {
public:
    struct Merge {
        uint32_t left, right, result;
    };

    static Tokenizer load(const std::string& path);
    static Tokenizer from_tables(std::vector<std::string> vocab, std::vector<Merge> merges, int eot_token);

    std::vector<int> encode(std::string_view text) const;
    std::string decode(const std::vector<int>& ids) const;

    const std::string& token_bytes(int id) const { return vocab_.at(size_t(id)); }
    int vocab_size() const { return int(vocab_.size()); }
    int eot_token() const { return eot_; }

    // GPT-2's pre-tokenisation regex, implemented by hand:
    //   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    // Non-ASCII bytes (>= 0x80) are treated as letters, which is exact for almost all
    // text but differs from \p{L} for e.g. non-letter Unicode symbols and punctuation.
    static std::vector<std::string_view> pretokenize(std::string_view text);

private:
    void build();
    void encode_piece(std::string_view piece, std::vector<int>& out) const;

    std::vector<std::string> vocab_;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merge_map_;  // (left<<32|right) -> (rank, result)
    std::array<int, 256> byte_to_id_{};
    int eot_ = -1;
};

}  // namespace gpt
