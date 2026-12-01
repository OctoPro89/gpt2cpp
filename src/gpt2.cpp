#include "gpt2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

#include "ops.hpp"
#include "threadpool.hpp"

namespace gpt {
    namespace {
    constexpr int kMagic = 20240326;
    constexpr int kVersionFp32 = 3;

    void param_slots(ParameterTensors& p, float** out[kNumParamTensors]) {
        float** s[kNumParamTensors] = {&p.wte,      &p.wpe,      &p.ln1w, &p.ln1b, &p.qkvw,    &p.qkvb,
                                       &p.attprojw, &p.attprojb, &p.ln2w, &p.ln2b, &p.fcw,     &p.fcb,
                                       &p.fcprojw,  &p.fcprojb,  &p.lnfw, &p.lnfb};
        std::copy(s, s + kNumParamTensors, out);
    }

    void assign_params(ParameterTensors& p, float* base, const std::array<size_t, kNumParamTensors>& sizes) {
        float** slots[kNumParamTensors];
        param_slots(p, slots);
        size_t off = 0;
        for (int i = 0; i < kNumParamTensors; ++i) {
            *slots[i] = base + off;
            off += sizes[i];
        }
    }

    void assign_acts(ActivationTensors& a, float* base, const std::array<size_t, kNumActTensors>& sizes) {
        float** slots[kNumActTensors] = {&a.encoded,  &a.ln1,      &a.ln1_mean, &a.ln1_rstd, &a.qkv,      &a.atty,
                                         &a.att,      &a.attproj,  &a.residual2, &a.ln2,     &a.ln2_mean, &a.ln2_rstd,
                                         &a.fch,      &a.fch_gelu, &a.fcproj,   &a.residual3, &a.lnf,     &a.lnf_mean,
                                         &a.lnf_rstd, &a.logits,   &a.probs,    &a.losses};
        size_t off = 0;
        for (int i = 0; i < kNumActTensors; ++i) {
            *slots[i] = base + off;
            off += sizes[i];
        }
    }

    template <typename Arr>
    size_t sum_sizes(const Arr& arr) {
        size_t s = 0;
        for (size_t v : arr) s += v;
        return s;
    }

    void validate(const Config& c) {
        if (c.num_layers <= 0 || c.num_heads <= 0 || c.channels <= 0 || c.max_seq_len <= 0 || c.vocab_size <= 0 ||
            c.padded_vocab_size < c.vocab_size || c.channels % c.num_heads != 0)
            throw std::runtime_error("invalid model configuration");
    }

    }  // namespace

    std::array<size_t, kNumParamTensors> param_sizes(const Config& c) {
        const size_t Vp = c.padded_vocab_size, C = c.channels, maxT = c.max_seq_len, L = c.num_layers;
        return {Vp * C,         maxT * C,     L * C,         L * C,     L * 3 * C * C, L * 3 * C, L * C * C, L * C,
                L * C,          L * C,        L * 4 * C * C, L * 4 * C, L * C * 4 * C, L * C,     C,         C};
    }

    std::array<size_t, kNumActTensors> activation_sizes(const Config& c, int B_, int T_) {
        const size_t B = B_, T = T_, C = c.channels, L = c.num_layers, NH = c.num_heads, Vp = c.padded_vocab_size;
        return {B * T * C,         L * B * T * C,   L * B * T,         L * B * T,     L * B * T * 3 * C, L * B * T * C,
                L * B * NH * T * T, L * B * T * C,  L * B * T * C,     L * B * T * C, L * B * T,         L * B * T,
                L * B * T * 4 * C, L * B * T * 4 * C, L * B * T * C,   L * B * T * C, B * T * C,         B * T,
                B * T,             B * T * Vp,      B * T * Vp,        B * T};
    }

    // ------------------------------------------------------------ construction

    void GPT2::init_from_config(const Config& cfg) {
        validate(cfg);
        cfg_ = cfg;
        const auto sizes = param_sizes(cfg_);
        num_params_ = sum_sizes(sizes);
        params_mem_.assign(num_params_, 0.f);
        assign_params(params_, params_mem_.data(), sizes);
    }

    GPT2 GPT2::load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open checkpoint: " + path);
        int header[256];
        f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!f) throw std::runtime_error("checkpoint too small: " + path);
        if (header[0] != kMagic) throw std::runtime_error("bad checkpoint magic (is this an llm.c .bin file?)");
        if (header[1] != kVersionFp32)
            throw std::runtime_error("unsupported checkpoint version " + std::to_string(header[1]) +
                                     " (only fp32 / version 3 is supported)");
        Config cfg;
        cfg.max_seq_len = header[2];
        cfg.vocab_size = header[3];
        cfg.num_layers = header[4];
        cfg.num_heads = header[5];
        cfg.channels = header[6];
        cfg.padded_vocab_size = header[7];

        GPT2 m;
        m.init_from_config(cfg);
        f.read(reinterpret_cast<char*>(m.params_mem_.data()), std::streamsize(m.num_params_ * sizeof(float)));
        if (f.gcount() != std::streamsize(m.num_params_ * sizeof(float)))
            throw std::runtime_error("checkpoint is truncated: " + path);
        return m;
    }

    void GPT2::save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write checkpoint: " + path);
        int header[256] = {0};
        header[0] = kMagic;
        header[1] = kVersionFp32;
        header[2] = cfg_.max_seq_len;
        header[3] = cfg_.vocab_size;
        header[4] = cfg_.num_layers;
        header[5] = cfg_.num_heads;
        header[6] = cfg_.channels;
        header[7] = cfg_.padded_vocab_size;
        f.write(reinterpret_cast<const char*>(header), sizeof(header));
        f.write(reinterpret_cast<const char*>(params_mem_.data()), std::streamsize(num_params_ * sizeof(float)));
        if (!f) throw std::runtime_error("failed writing checkpoint: " + path);
    }

    GPT2 GPT2::random_init(const Config& cfg, uint64_t seed, float init_std) {
        GPT2 m;
        m.init_from_config(cfg);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.f, init_std);
        const auto sizes = param_sizes(cfg);
        const float proj_std = init_std / std::sqrt(2.0f * cfg.num_layers);
        float** slots[kNumParamTensors];
        param_slots(m.params_, slots);
        for (int i = 0; i < kNumParamTensors; ++i) {
            float* p = *slots[i];
            const bool is_ln_w = (p == m.params_.ln1w || p == m.params_.ln2w || p == m.params_.lnfw);
            const bool is_bias = (p == m.params_.ln1b || p == m.params_.ln2b || p == m.params_.lnfb ||
                                  p == m.params_.qkvb || p == m.params_.attprojb || p == m.params_.fcb ||
                                  p == m.params_.fcprojb);
            const bool is_proj = (p == m.params_.attprojw || p == m.params_.fcprojw);
            for (size_t j = 0; j < sizes[i]; ++j) {
                if (is_ln_w)
                    p[j] = 1.f;
                else if (is_bias)
                    p[j] = 0.f;
                else
                    p[j] = nd(rng) * (is_proj ? proj_std / init_std : 1.f);
            }
        }
        return m;
    }

    void GPT2::ensure_activations(int B, int T) {
        if (B == B_ && T == T_ && !acts_mem_.empty()) return;
        B_ = B;
        T_ = T;
        const auto sizes = activation_sizes(cfg_, B, T);
        const size_t total = sum_sizes(sizes);
        acts_mem_.assign(total, 0.f);
        assign_acts(acts_, acts_mem_.data(), sizes);
        grads_acts_mem_.clear();  // re-created lazily in backward()
        inputs_.assign(size_t(B) * T, 0);
        targets_.assign(size_t(B) * T, 0);
    }

    // forward

    float GPT2::forward(const int* inputs, const int* targets, int B, int T) {
        if (params_mem_.empty()) throw std::runtime_error("model not initialised");
        if (B <= 0 || T <= 0 || T > cfg_.max_seq_len) throw std::runtime_error("bad batch shape");
        const int V = cfg_.vocab_size, Vp = cfg_.padded_vocab_size, L = cfg_.num_layers, NH = cfg_.num_heads,
                  C = cfg_.channels;
        for (int i = 0; i < B * T; ++i) {
            if (inputs[i] < 0 || inputs[i] >= V) throw std::runtime_error("input token out of range");
            if (targets && (targets[i] < 0 || targets[i] >= V)) throw std::runtime_error("target token out of range");
        }
        ensure_activations(B, T);
        std::copy(inputs, inputs + size_t(B) * T, inputs_.begin());
        has_targets_ = targets != nullptr;
        if (targets) std::copy(targets, targets + size_t(B) * T, targets_.begin());

        const ParameterTensors& p = params_;
        ActivationTensors& a = acts_;
        const size_t BT = size_t(B) * T;
        const int N = int(BT);

        ops::encoder_forward(a.encoded, inputs_.data(), p.wte, p.wpe, B, T, C);
        for (int l = 0; l < L; ++l) {
            const float* residual = l == 0 ? a.encoded : a.residual3 + size_t(l - 1) * BT * C;

            const float* l_ln1w = p.ln1w + size_t(l) * C;
            const float* l_ln1b = p.ln1b + size_t(l) * C;
            const float* l_qkvw = p.qkvw + size_t(l) * 3 * C * C;
            const float* l_qkvb = p.qkvb + size_t(l) * 3 * C;
            const float* l_attprojw = p.attprojw + size_t(l) * C * C;
            const float* l_attprojb = p.attprojb + size_t(l) * C;
            const float* l_ln2w = p.ln2w + size_t(l) * C;
            const float* l_ln2b = p.ln2b + size_t(l) * C;
            const float* l_fcw = p.fcw + size_t(l) * 4 * C * C;
            const float* l_fcb = p.fcb + size_t(l) * 4 * C;
            const float* l_fcprojw = p.fcprojw + size_t(l) * C * 4 * C;
            const float* l_fcprojb = p.fcprojb + size_t(l) * C;

            float* l_ln1 = a.ln1 + size_t(l) * BT * C;
            float* l_ln1_mean = a.ln1_mean + size_t(l) * BT;
            float* l_ln1_rstd = a.ln1_rstd + size_t(l) * BT;
            float* l_qkv = a.qkv + size_t(l) * BT * 3 * C;
            float* l_atty = a.atty + size_t(l) * BT * C;
            float* l_att = a.att + size_t(l) * B * NH * T * T;
            float* l_attproj = a.attproj + size_t(l) * BT * C;
            float* l_residual2 = a.residual2 + size_t(l) * BT * C;
            float* l_ln2 = a.ln2 + size_t(l) * BT * C;
            float* l_ln2_mean = a.ln2_mean + size_t(l) * BT;
            float* l_ln2_rstd = a.ln2_rstd + size_t(l) * BT;
            float* l_fch = a.fch + size_t(l) * BT * 4 * C;
            float* l_fch_gelu = a.fch_gelu + size_t(l) * BT * 4 * C;
            float* l_fcproj = a.fcproj + size_t(l) * BT * C;
            float* l_residual3 = a.residual3 + size_t(l) * BT * C;

            ops::layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, N, C);
            ops::matmul_forward(l_qkv, l_ln1, l_qkvw, l_qkvb, N, C, 3 * C);
            ops::attention_forward(l_atty, l_att, l_qkv, B, T, C, NH);
            ops::matmul_forward(l_attproj, l_atty, l_attprojw, l_attprojb, N, C, C);
            ops::residual_forward(l_residual2, residual, l_attproj, BT * C);
            ops::layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, N, C);
            ops::matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, N, C, 4 * C);
            ops::gelu_forward(l_fch_gelu, l_fch, BT * 4 * C);
            ops::matmul_forward(l_fcproj, l_fch_gelu, l_fcprojw, l_fcprojb, N, 4 * C, C);
            ops::residual_forward(l_residual3, l_residual2, l_fcproj, BT * C);
        }
        const float* residual = a.residual3 + size_t(L - 1) * BT * C;
        ops::layernorm_forward(a.lnf, a.lnf_mean, a.lnf_rstd, residual, p.lnfw, p.lnfb, N, C);
        ops::matmul_forward(a.logits, a.lnf, p.wte, nullptr, N, C, Vp);

        if (targets) {
            ops::softmax_forward(a.probs, a.logits, N, V, Vp);
            ops::crossentropy_forward(a.losses, a.probs, targets_.data(), N, Vp);
            double s = 0;
            for (size_t i = 0; i < BT; ++i) s += a.losses[i];
            mean_loss_ = float(s / double(BT));
        } else {
            mean_loss_ = -1.f;
        }
        return mean_loss_;
    }

    // backward

    void GPT2::zero_grad() {
        if (grads_mem_.empty()) {
            grads_mem_.assign(num_params_, 0.f);
            assign_params(grads_, grads_mem_.data(), param_sizes(cfg_));
        } else {
            std::fill(grads_mem_.begin(), grads_mem_.end(), 0.f);
        }
    }

    void GPT2::backward() {
        if (!has_targets_) throw std::runtime_error("backward() needs a forward() call that had targets");
        if (grads_mem_.empty()) zero_grad();

        if (grads_acts_mem_.empty()) {
            grads_acts_mem_.assign(acts_mem_.size(), 0.f);
            assign_acts(grads_acts_, grads_acts_mem_.data(), activation_sizes(cfg_, B_, T_));
        } else {
            std::fill(grads_acts_mem_.begin(), grads_acts_mem_.end(), 0.f);
        }

        const int B = B_, T = T_, V = cfg_.vocab_size, Vp = cfg_.padded_vocab_size, L = cfg_.num_layers,
                  NH = cfg_.num_heads, C = cfg_.channels;
        const size_t BT = size_t(B) * T;
        const int N = int(BT);
        const ParameterTensors& p = params_;
        ParameterTensors& g = grads_;
        const ActivationTensors& a = acts_;
        ActivationTensors& ga = grads_acts_;

        ops::crossentropy_softmax_backward(ga.logits, 1.0f / float(BT), a.probs, targets_.data(), N, V, Vp);
        ops::matmul_backward(ga.lnf, g.wte, nullptr, ga.logits, a.lnf, p.wte, N, C, Vp);
        {
            const float* residual = a.residual3 + size_t(L - 1) * BT * C;
            float* dresidual = ga.residual3 + size_t(L - 1) * BT * C;
            ops::layernorm_backward(dresidual, g.lnfw, g.lnfb, ga.lnf, residual, p.lnfw, a.lnf_mean, a.lnf_rstd, N, C);
        }

        for (int l = L - 1; l >= 0; --l) {
            const float* residual = l == 0 ? a.encoded : a.residual3 + size_t(l - 1) * BT * C;
            float* dresidual = l == 0 ? ga.encoded : ga.residual3 + size_t(l - 1) * BT * C;

            const float* l_ln1w = p.ln1w + size_t(l) * C;
            const float* l_qkvw = p.qkvw + size_t(l) * 3 * C * C;
            const float* l_attprojw = p.attprojw + size_t(l) * C * C;
            const float* l_ln2w = p.ln2w + size_t(l) * C;
            const float* l_fcw = p.fcw + size_t(l) * 4 * C * C;
            const float* l_fcprojw = p.fcprojw + size_t(l) * C * 4 * C;

            float* dl_ln1w = g.ln1w + size_t(l) * C;
            float* dl_ln1b = g.ln1b + size_t(l) * C;
            float* dl_qkvw = g.qkvw + size_t(l) * 3 * C * C;
            float* dl_qkvb = g.qkvb + size_t(l) * 3 * C;
            float* dl_attprojw = g.attprojw + size_t(l) * C * C;
            float* dl_attprojb = g.attprojb + size_t(l) * C;
            float* dl_ln2w = g.ln2w + size_t(l) * C;
            float* dl_ln2b = g.ln2b + size_t(l) * C;
            float* dl_fcw = g.fcw + size_t(l) * 4 * C * C;
            float* dl_fcb = g.fcb + size_t(l) * 4 * C;
            float* dl_fcprojw = g.fcprojw + size_t(l) * C * 4 * C;
            float* dl_fcprojb = g.fcprojb + size_t(l) * C;

            const float* l_ln1 = a.ln1 + size_t(l) * BT * C;
            const float* l_ln1_mean = a.ln1_mean + size_t(l) * BT;
            const float* l_ln1_rstd = a.ln1_rstd + size_t(l) * BT;
            const float* l_qkv = a.qkv + size_t(l) * BT * 3 * C;
            const float* l_atty = a.atty + size_t(l) * BT * C;
            const float* l_att = a.att + size_t(l) * B * NH * T * T;
            const float* l_residual2 = a.residual2 + size_t(l) * BT * C;
            const float* l_ln2 = a.ln2 + size_t(l) * BT * C;
            const float* l_ln2_mean = a.ln2_mean + size_t(l) * BT;
            const float* l_ln2_rstd = a.ln2_rstd + size_t(l) * BT;
            const float* l_fch = a.fch + size_t(l) * BT * 4 * C;
            const float* l_fch_gelu = a.fch_gelu + size_t(l) * BT * 4 * C;

            float* dl_ln1 = ga.ln1 + size_t(l) * BT * C;
            float* dl_qkv = ga.qkv + size_t(l) * BT * 3 * C;
            float* dl_atty = ga.atty + size_t(l) * BT * C;
            float* dl_attproj = ga.attproj + size_t(l) * BT * C;
            float* dl_residual2 = ga.residual2 + size_t(l) * BT * C;
            float* dl_ln2 = ga.ln2 + size_t(l) * BT * C;
            float* dl_fch = ga.fch + size_t(l) * BT * 4 * C;
            float* dl_fch_gelu = ga.fch_gelu + size_t(l) * BT * 4 * C;
            float* dl_fcproj = ga.fcproj + size_t(l) * BT * C;
            float* dl_residual3 = ga.residual3 + size_t(l) * BT * C;

            ops::residual_backward(dl_residual2, dl_fcproj, dl_residual3, BT * C);
            ops::matmul_backward(dl_fch_gelu, dl_fcprojw, dl_fcprojb, dl_fcproj, l_fch_gelu, l_fcprojw, N, 4 * C, C);
            ops::gelu_backward(dl_fch, l_fch, dl_fch_gelu, BT * 4 * C);
            ops::matmul_backward(dl_ln2, dl_fcw, dl_fcb, dl_fch, l_ln2, l_fcw, N, C, 4 * C);
            ops::layernorm_backward(dl_residual2, dl_ln2w, dl_ln2b, dl_ln2, l_residual2, l_ln2w, l_ln2_mean, l_ln2_rstd,
                                    N, C);
            ops::residual_backward(dresidual, dl_attproj, dl_residual2, BT * C);
            ops::matmul_backward(dl_atty, dl_attprojw, dl_attprojb, dl_attproj, l_atty, l_attprojw, N, C, C);
            ops::attention_backward(dl_qkv, dl_atty, l_qkv, l_att, B, T, C, NH);
            ops::matmul_backward(dl_ln1, dl_qkvw, dl_qkvb, dl_qkv, l_ln1, l_qkvw, N, C, 3 * C);
            ops::layernorm_backward(dresidual, dl_ln1w, dl_ln1b, dl_ln1, residual, l_ln1w, l_ln1_mean, l_ln1_rstd, N, C);
        }

        ops::encoder_backward(g.wte, g.wpe, ga.encoded, inputs_.data(), B, T, C);
    }

    float GPT2::grad_norm() const {
        double s = 0;
        for (float v : grads_mem_) s += double(v) * v;
        return float(std::sqrt(s));
    }

    void GPT2::scale_grads(float s) {
        for (float& v : grads_mem_) v *= s;
    }

    void GPT2::update(float lr, float beta1, float beta2, float eps, float weight_decay, int step) {
        if (m_mem_.empty()) {
            m_mem_.assign(num_params_, 0.f);
            v_mem_.assign(num_params_, 0.f);
        }
        const float bc1 = 1.0f - std::pow(beta1, float(step));
        const float bc2 = 1.0f - std::pow(beta2, float(step));
        float* P = params_mem_.data();
        const float* G = grads_mem_.data();
        float* M = m_mem_.data();
        float* Vv = v_mem_.data();
        ThreadPool::global().parallel_for(
            num_params_,
            [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    const float gr = G[i];
                    const float m = beta1 * M[i] + (1.0f - beta1) * gr;
                    const float v = beta2 * Vv[i] + (1.0f - beta2) * gr * gr;
                    M[i] = m;
                    Vv[i] = v;
                    P[i] -= lr * ((m / bc1) / (std::sqrt(v / bc2) + eps) + weight_decay * P[i]);
                }
            },
            1 << 14);
    }

    // inference

    KVCache GPT2::make_cache() const {
        KVCache c;
        c.k.assign(cfg_.num_layers, std::vector<float>(size_t(cfg_.max_seq_len) * cfg_.channels, 0.f));
        c.v = c.k;
        c.length = 0;
        return c;
    }

    void GPT2::forward_cached(KVCache& cache, const int* tokens, int n, float* logits_out) const {
        if (n <= 0) throw std::runtime_error("forward_cached: no tokens");
        if (cache.k.size() != size_t(cfg_.num_layers)) throw std::runtime_error("cache does not match model");
        if (cache.length + n > cfg_.max_seq_len) throw std::runtime_error("context window exceeded");
        const int C = cfg_.channels, L = cfg_.num_layers, NH = cfg_.num_heads, Vp = cfg_.padded_vocab_size;
        const int pos0 = cache.length;
        const ParameterTensors& p = params_;

        const size_t nC = size_t(n) * C;
        std::vector<float> x(nC), x2(nC), ln(nC), qkv(nC * 3), atty(nC), proj(nC), fch(nC * 4), fcproj(nC);
        std::vector<float> mean(n), rstd(n);

        for (int i = 0; i < n; ++i) {
            if (tokens[i] < 0 || tokens[i] >= cfg_.vocab_size) throw std::runtime_error("token out of range");
            const float* w = p.wte + size_t(tokens[i]) * C;
            const float* pe = p.wpe + size_t(pos0 + i) * C;
            for (int c = 0; c < C; ++c) x[size_t(i) * C + c] = w[c] + pe[c];
        }
        for (int l = 0; l < L; ++l) {
            ops::layernorm_forward(ln.data(), mean.data(), rstd.data(), x.data(), p.ln1w + size_t(l) * C,
                                   p.ln1b + size_t(l) * C, n, C);
            ops::matmul_forward(qkv.data(), ln.data(), p.qkvw + size_t(l) * 3 * C * C, p.qkvb + size_t(l) * 3 * C, n, C,
                                3 * C);
            ops::attention_cached_forward(atty.data(), qkv.data(), cache.k[l].data(), cache.v[l].data(), pos0, n, C, NH);
            ops::matmul_forward(proj.data(), atty.data(), p.attprojw + size_t(l) * C * C, p.attprojb + size_t(l) * C, n,
                                C, C);
            ops::residual_forward(x2.data(), x.data(), proj.data(), nC);
            ops::layernorm_forward(ln.data(), mean.data(), rstd.data(), x2.data(), p.ln2w + size_t(l) * C,
                                   p.ln2b + size_t(l) * C, n, C);
            ops::matmul_forward(fch.data(), ln.data(), p.fcw + size_t(l) * 4 * C * C, p.fcb + size_t(l) * 4 * C, n, C,
                                4 * C);
            ops::gelu_forward(fch.data(), fch.data(), nC * 4);
            ops::matmul_forward(fcproj.data(), fch.data(), p.fcprojw + size_t(l) * C * 4 * C, p.fcprojb + size_t(l) * C,
                                n, 4 * C, C);
            ops::residual_forward(x.data(), x2.data(), fcproj.data(), nC);
        }
        // Only the last position's logits are needed.
        float m1, r1;
        ops::layernorm_forward(ln.data(), &m1, &r1, x.data() + size_t(n - 1) * C, p.lnfw, p.lnfb, 1, C);
        ops::matmul_forward(logits_out, ln.data(), p.wte, nullptr, 1, C, Vp);
        cache.length += n;
    }
}  // namespace gpt
