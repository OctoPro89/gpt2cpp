#include "data.hpp"

#include <fstream>
#include <stdexcept>

namespace gpt {
    namespace {
        constexpr int kDataMagic = 20240520;
    }

    std::vector<int> read_token_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open token file: " + path);
        int header[256];
        f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!f || header[0] != kDataMagic || header[1] != 1) throw std::runtime_error("bad token file header: " + path);
        const size_t n = size_t(header[2]);
        std::vector<uint16_t> raw(n);
        f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(n * sizeof(uint16_t)));
        if (size_t(f.gcount()) != n * sizeof(uint16_t)) throw std::runtime_error("token file is truncated: " + path);
        return std::vector<int>(raw.begin(), raw.end());
    }

    void write_token_file(const std::string& path, const std::vector<int>& tokens) {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write token file: " + path);
        int header[256] = {0};
        header[0] = kDataMagic;
        header[1] = 1;
        header[2] = int(tokens.size());
        f.write(reinterpret_cast<const char*>(header), sizeof(header));
        std::vector<uint16_t> raw(tokens.begin(), tokens.end());
        f.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size() * sizeof(uint16_t)));
    }

    DataLoader::DataLoader(const std::vector<int>& tokens, size_t begin, size_t end, int B, int T, uint64_t seed)
        : tokens_(tokens), begin_(begin), end_(end), B_(B), T_(T), rng_(seed) {
        if (end_ > tokens_.size() || end_ < begin_ || end_ - begin_ < size_t(T) + 2)
            throw std::runtime_error("not enough tokens for the requested sequence length");
    }

    void DataLoader::next_batch(std::vector<int>& inputs, std::vector<int>& targets) {
        inputs.resize(size_t(B_) * T_);
        targets.resize(size_t(B_) * T_);
        std::uniform_int_distribution<size_t> start(begin_, end_ - size_t(T_) - 1);
        for (int b = 0; b < B_; ++b) {
            const size_t s = start(rng_);
            for (int t = 0; t < T_; ++t) {
                inputs[size_t(b) * T_ + t] = tokens_[s + t];
                targets[size_t(b) * T_ + t] = tokens_[s + t + 1];
            }
        }
    }

}  // namespace gpt
