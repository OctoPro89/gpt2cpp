#include "tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace gpt {
    namespace {
        constexpr uint32_t kTokMagic = 0x47505432;  // 'GPT2'

        inline bool is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
        inline bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
        inline bool is_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
        inline bool is_other(unsigned char c) { return !is_space(c) && !is_digit(c) && !is_letter(c); }

        template <typename T>
        T read_pod(std::istream& f) {
            T v;
            f.read(reinterpret_cast<char*>(&v), sizeof(T));
            if (!f) throw std::runtime_error("tokenizer file is truncated");
            return v;
        }
    }  // namespace

    Tokenizer Tokenizer::load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open tokenizer: " + path);
        if (read_pod<uint32_t>(f) != kTokMagic) throw std::runtime_error("bad tokenizer magic (use export_gpt2.py)");
        if (read_pod<uint32_t>(f) != 1) throw std::runtime_error("unsupported tokenizer version");
        const uint32_t n_vocab = read_pod<uint32_t>(f);
        const uint32_t n_merges = read_pod<uint32_t>(f);
        const uint32_t eot = read_pod<uint32_t>(f);
        std::vector<std::string> vocab(n_vocab);
        for (auto& tok : vocab) {
            const uint16_t len = read_pod<uint16_t>(f);
            tok.resize(len);
            f.read(tok.data(), len);
            if (!f) throw std::runtime_error("tokenizer file is truncated");
        }
        std::vector<Merge> merges(n_merges);
        for (auto& m : merges) {
            m.left = read_pod<uint32_t>(f);
            m.right = read_pod<uint32_t>(f);
            m.result = read_pod<uint32_t>(f);
        }
        return from_tables(std::move(vocab), std::move(merges), int(eot));
    }

    Tokenizer Tokenizer::from_tables(std::vector<std::string> vocab, std::vector<Merge> merges, int eot_token) {
        Tokenizer t;
        t.vocab_ = std::move(vocab);
        t.eot_ = eot_token;
        t.merge_map_.reserve(merges.size() * 2);
        uint32_t rank = 0;
        for (const Merge& m : merges) {
            if (m.left >= t.vocab_.size() || m.right >= t.vocab_.size() || m.result >= t.vocab_.size())
                throw std::runtime_error("merge refers to unknown token");
            t.merge_map_.emplace((uint64_t(m.left) << 32) | m.right, std::make_pair(rank++, m.result));
        }
        t.build();
        return t;
    }

    void Tokenizer::build() {
        byte_to_id_.fill(-1);
        for (size_t id = 0; id < vocab_.size(); ++id)
            if (vocab_[id].size() == 1) byte_to_id_[static_cast<unsigned char>(vocab_[id][0])] = int(id);
        for (int b = 0; b < 256; ++b)
            if (byte_to_id_[b] < 0) throw std::runtime_error("vocabulary lacks a single-byte token for byte " + std::to_string(b));
    }

    std::vector<std::string_view> Tokenizer::pretokenize(std::string_view s) {
        std::vector<std::string_view> out;
        const size_t n = s.size();
        size_t i = 0;
        auto uc = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
        while (i < n) {
            // Contractions.
            if (s[i] == '\'' && i + 1 < n) {
                const char c1 = s[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    out.push_back(s.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    const char c2 = s[i + 2];
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        out.push_back(s.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }
            // ` ?` followed by a run of letters, digits, or "other" characters.
            const size_t j = (s[i] == ' ' && i + 1 < n && !is_space(uc(i + 1))) ? i + 1 : i;
            if (j < n && !is_space(uc(j))) {
                size_t e = j;
                if (is_letter(uc(j)))
                    while (e < n && is_letter(uc(e))) ++e;
                else if (is_digit(uc(j)))
                    while (e < n && is_digit(uc(e))) ++e;
                else
                    while (e < n && is_other(uc(e))) ++e;
                out.push_back(s.substr(i, e - i));
                i = e;
                continue;
            }
            // Whitespace run: `\s+(?!\S)` leaves the final space for the next word; else `\s+`.
            size_t e = i;
            while (e < n && is_space(uc(e))) ++e;
            if (e < n && e - i > 1) --e;
            out.push_back(s.substr(i, e - i));
            i = e;
        }
        return out;
    }

    void Tokenizer::encode_piece(std::string_view piece, std::vector<int>& out) const {
        std::vector<int> ids;
        ids.reserve(piece.size());
        for (char c : piece) ids.push_back(byte_to_id_[static_cast<unsigned char>(c)]);
        while (ids.size() > 1) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max(), best_result = 0;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = merge_map_.find((uint64_t(uint32_t(ids[i])) << 32) | uint32_t(ids[i + 1]));
                if (it != merge_map_.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_result = it->second.second;
                    best_i = i;
                }
            }
            if (best_rank == std::numeric_limits<uint32_t>::max()) break;
            ids[best_i] = int(best_result);
            ids.erase(ids.begin() + std::ptrdiff_t(best_i) + 1);
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    std::vector<int> Tokenizer::encode(std::string_view text) const {
        std::vector<int> out;
        for (std::string_view piece : pretokenize(text)) encode_piece(piece, out);
        return out;
    }

    std::string Tokenizer::decode(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids)
            if (id >= 0 && id < vocab_size()) s += vocab_[size_t(id)];
        return s;
    }
}  // namespace gpt
