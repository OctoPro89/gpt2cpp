// Token datasets in the llm.c format: 256 x int32 header
// [20240520, 1, num_tokens, 0...] followed by uint16 token ids.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace gpt {

    std::vector<int> read_token_file(const std::string& path);
    void write_token_file(const std::string& path, const std::vector<int>& tokens);

    // Samples random (B, T) windows from a token stream: targets are inputs shifted by one.
    class DataLoader {
    public:
        DataLoader(const std::vector<int>& tokens, size_t begin, size_t end, int B, int T, uint64_t seed);
        void next_batch(std::vector<int>& inputs, std::vector<int>& targets);

    private:
        const std::vector<int>& tokens_;
        size_t begin_, end_;
        int B_, T_;
        std::mt19937_64 rng_;
    };

}  // namespace gpt
