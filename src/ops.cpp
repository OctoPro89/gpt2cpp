#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "threadpool.hpp"

namespace gpt::ops {
    namespace {
        inline ThreadPool& pool() { return ThreadPool::global(); }

        // 8 independent accumulators let the compiler vectorise without -ffast-math.
        inline float dot(const float* a, const float* b, int n) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int i = 0;
            for (; i + 8 <= n; i += 8)
                for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
            float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            for (; i < n; ++i) s += a[i] * b[i];
            return s;
        }

        // y += a * x
        inline void axpy(float* y, const float* x, float a, int n) {
            for (int i = 0; i < n; ++i) y[i] += a * x[i];
        }

        // y += a0*x0 + a1*x1 + a2*x2 + a3*x3 : one pass over y instead of four.
        inline void axpy4(float* y, const float* x0, const float* x1, const float* x2, const float* x3, float a0, float a1,
                          float a2, float a3, int n) {
            for (int i = 0; i < n; ++i) y[i] += a0 * x0[i] + a1 * x1[i] + a2 * x2[i] + a3 * x3[i];
        }

        #if defined(__AVX2__)
        inline float hsum256(__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            return _mm_cvtss_f32(lo);
        }

        // 2 input rows x 4 weight rows tile. Eight accumulators stay in registers; each loaded vector is reused 2-4x.
        inline void dot_2x4(const float* x0, const float* x1, const float* w, int C, float r[2][4]) {
            const float* w0 = w;
            const float* w1 = w + C;
            const float* w2 = w + 2 * size_t(C);
            const float* w3 = w + 3 * size_t(C);
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            int i = 0;
            for (; i + 8 <= C; i += 8) {
                const __m256 xa = _mm256_loadu_ps(x0 + i), xb = _mm256_loadu_ps(x1 + i);
                __m256 w_ = _mm256_loadu_ps(w0 + i);
                a00 = _mm256_fmadd_ps(xa, w_, a00);
                a10 = _mm256_fmadd_ps(xb, w_, a10);
                w_ = _mm256_loadu_ps(w1 + i);
                a01 = _mm256_fmadd_ps(xa, w_, a01);
                a11 = _mm256_fmadd_ps(xb, w_, a11);
                w_ = _mm256_loadu_ps(w2 + i);
                a02 = _mm256_fmadd_ps(xa, w_, a02);
                a12 = _mm256_fmadd_ps(xb, w_, a12);
                w_ = _mm256_loadu_ps(w3 + i);
                a03 = _mm256_fmadd_ps(xa, w_, a03);
                a13 = _mm256_fmadd_ps(xb, w_, a13);
            }
            r[0][0] = hsum256(a00); r[0][1] = hsum256(a01); r[0][2] = hsum256(a02); r[0][3] = hsum256(a03);
            r[1][0] = hsum256(a10); r[1][1] = hsum256(a11); r[1][2] = hsum256(a12); r[1][3] = hsum256(a13);
            for (; i < C; ++i)
                for (int o = 0; o < 4; ++o) {
                    const float wv = w[size_t(o) * C + i];
                    r[0][o] += x0[i] * wv;
                    r[1][o] += x1[i] * wv;
                }
        }
        #endif

        constexpr float kGeluScale = 0.7978845608028654f;  // sqrt(2/pi)
    }  // namespace

    // encoder

    void encoder_forward(float* out, const int* inp, const float* wte, const float* wpe, int B, int T, int C) {
        pool().parallel_for(size_t(B) * T, [&](size_t b0, size_t b1) {
            for (size_t bt = b0; bt < b1; ++bt) {
                const float* w = wte + size_t(inp[bt]) * C;
                const float* p = wpe + (bt % T) * size_t(C);
                float* o = out + bt * C;
                for (int c = 0; c < C; ++c) o[c] = w[c] + p[c];
            }
        });
    }

    void encoder_backward(float* dwte, float* dwpe, const float* dout, const int* inp, int B, int T, int C) {
        // Scatter-add into shared rows: kept serial (cheap relative to matmuls).
        for (size_t bt = 0; bt < size_t(B) * T; ++bt) {
            const float* d = dout + bt * C;
            float* dw = dwte + size_t(inp[bt]) * C;
            float* dp = dwpe + (bt % T) * size_t(C);
            for (int c = 0; c < C; ++c) {
                dw[c] += d[c];
                dp[c] += d[c];
            }
        }
    }

    // layernorm

    void layernorm_forward(float* out, float* mean, float* rstd, const float* inp, const float* weight, const float* bias, int N, int C) {
        const float eps = 1e-5f;
        pool().parallel_for(N, [&](size_t n0, size_t n1) {
            for (size_t n = n0; n < n1; ++n) {
                const float* x = inp + n * C;
                float m = 0.f;
                for (int i = 0; i < C; ++i) m += x[i];
                m /= C;
                float v = 0.f;
                for (int i = 0; i < C; ++i) {
                    const float d = x[i] - m;
                    v += d * d;
                }
                v /= C;
                const float s = 1.0f / std::sqrt(v + eps);
                float* o = out + n * C;
                for (int i = 0; i < C; ++i) o[i] = (x[i] - m) * s * weight[i] + bias[i];
                mean[n] = m;
                rstd[n] = s;
            }
        });
    }

    void layernorm_backward(float* dinp, float* dweight, float* dbias, const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd, int N, int C) {
        std::mutex mtx;
        pool().parallel_for(N, [&](size_t n0, size_t n1) {
            std::vector<float> dw(C, 0.f), db(C, 0.f);  // per-chunk partial sums
            for (size_t n = n0; n < n1; ++n) {
                const float* d = dout + n * C;
                const float* x = inp + n * C;
                float* dx = dinp + n * C;
                const float m = mean[n], s = rstd[n];
                float dnorm_mean = 0.f, dnorm_norm_mean = 0.f;
                for (int i = 0; i < C; ++i) {
                    const float norm = (x[i] - m) * s;
                    const float dnorm = weight[i] * d[i];
                    dnorm_mean += dnorm;
                    dnorm_norm_mean += dnorm * norm;
                }
                dnorm_mean /= C;
                dnorm_norm_mean /= C;
                for (int i = 0; i < C; ++i) {
                    const float norm = (x[i] - m) * s;
                    const float dnorm = weight[i] * d[i];
                    db[i] += d[i];
                    dw[i] += norm * d[i];
                    dx[i] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
                }
            }
            std::lock_guard<std::mutex> lk(mtx);
            for (int i = 0; i < C; ++i) {
                dweight[i] += dw[i];
                dbias[i] += db[i];
            }
        });
    }

    // matmul

    void matmul_forward(float* out, const float* inp, const float* weight, const float* bias, int N, int C, int OC) {
        // Parallelise over output channels so single-row (decode) calls scale too.
        pool().parallel_for(
            OC,
            [&](size_t o0, size_t o1) {
                size_t o = o0;
    #if defined(__AVX2__)
                for (; o + 4 <= o1; o += 4) {
                    for (int n = 0; n < N; n += 2) {
                        const bool two = n + 1 < N;
                        const float* x0 = inp + size_t(n) * C;
                        float r[2][4];
                        dot_2x4(x0, two ? x0 + C : x0, weight + o * C, C, r);
                        float* y0 = out + size_t(n) * OC + o;
                        for (int j = 0; j < 4; ++j) y0[j] = bias ? r[0][j] + bias[o + j] : r[0][j];
                        if (two)
                            for (int j = 0; j < 4; ++j) y0[OC + j] = bias ? r[1][j] + bias[o + j] : r[1][j];
                    }
                }
    #endif
                for (int n = 0; n < N; ++n) {
                    const float* x = inp + size_t(n) * C;
                    float* y = out + size_t(n) * OC;
                    for (size_t oo = o; oo < o1; ++oo) {
                        const float v = dot(x, weight + oo * C, C);
                        y[oo] = bias ? v + bias[oo] : v;
                    }
                }
            },
            8);
    }

    void matmul_backward(float* dinp, float* dweight, float* dbias, const float* dout, const float* inp, const float* weight, int N, int C, int OC) {
        // dinp[n,:] += sum_o dout[n,o] * W[o,:]   (rows of dinp are owned per chunk)
        const size_t threads = pool().size();
        pool().parallel_for(
            N,
            [&](size_t n0, size_t n1) {
                int o = 0;
                for (; o + 4 <= OC; o += 4) {
                    const float* w = weight + size_t(o) * C;
                    for (size_t n = n0; n < n1; ++n) {
                        const float* d = dout + n * OC + o;
                        axpy4(dinp + n * C, w, w + C, w + 2 * size_t(C), w + 3 * size_t(C), d[0], d[1], d[2], d[3], C);
                    }
                }
                for (; o < OC; ++o)
                    for (size_t n = n0; n < n1; ++n) axpy(dinp + n * C, weight + size_t(o) * C, dout[n * OC + o], C);
            },
            (size_t(N) + threads - 1) / threads);

        // dweight[o,:] += sum_n dout[n,o] * inp[n,:]   (rows of dweight owned per chunk)
        pool().parallel_for(
            OC,
            [&](size_t o0, size_t o1) {
                for (size_t o = o0; o < o1; ++o) {
                    float* dw = dweight + o * C;
                    float db = 0.f;
                    int n = 0;
                    for (; n + 4 <= N; n += 4) {
                        const float* x = inp + size_t(n) * C;
                        const float d0 = dout[size_t(n) * OC + o], d1 = dout[size_t(n + 1) * OC + o],
                                    d2 = dout[size_t(n + 2) * OC + o], d3 = dout[size_t(n + 3) * OC + o];
                        axpy4(dw, x, x + C, x + 2 * size_t(C), x + 3 * size_t(C), d0, d1, d2, d3, C);
                        db += d0 + d1 + d2 + d3;
                    }
                    for (; n < N; ++n) {
                        const float d = dout[size_t(n) * OC + o];
                        axpy(dw, inp + size_t(n) * C, d, C);
                        db += d;
                    }
                    if (dbias) dbias[o] += db;
                }
            },
            8);
    }

    // attention

    void attention_forward(float* out, float* att, const float* qkv, int B, int T, int C, int NH) {
        const int C3 = 3 * C, hs = C / NH;
        const float scale = 1.0f / std::sqrt(float(hs));
        pool().parallel_for(size_t(B) * T * NH, [&](size_t i0, size_t i1) {
            for (size_t idx = i0; idx < i1; ++idx) {
                const int h = idx % NH;
                const int t = (idx / NH) % T;
                const int b = idx / (size_t(NH) * T);
                const float* q = qkv + (size_t(b) * T + t) * C3 + h * hs;
                float* a = att + ((size_t(b) * NH + h) * T + t) * T;

                float maxv = -1e30f;
                for (int t2 = 0; t2 <= t; ++t2) {
                    const float* k = qkv + (size_t(b) * T + t2) * C3 + C + h * hs;
                    a[t2] = dot(q, k, hs) * scale;
                    maxv = std::max(maxv, a[t2]);
                }
                float sum = 0.f;
                for (int t2 = 0; t2 <= t; ++t2) {
                    a[t2] = std::exp(a[t2] - maxv);
                    sum += a[t2];
                }
                const float inv = 1.0f / sum;
                for (int t2 = 0; t2 <= t; ++t2) a[t2] *= inv;
                for (int t2 = t + 1; t2 < T; ++t2) a[t2] = 0.f;

                float* o = out + (size_t(b) * T + t) * C + h * hs;
                std::memset(o, 0, sizeof(float) * hs);
                for (int t2 = 0; t2 <= t; ++t2) {
                    const float* v = qkv + (size_t(b) * T + t2) * C3 + 2 * C + h * hs;
                    axpy(o, v, a[t2], hs);
                }
            }
        });
    }

    void attention_backward(float* dqkv, const float* dout, const float* qkv, const float* att, int B, int T, int C, int NH) {
        const int C3 = 3 * C, hs = C / NH;
        const float scale = 1.0f / std::sqrt(float(hs));
        // One task per (batch, head): each owns its slice of dqkv, so no races.
        pool().parallel_for(size_t(B) * NH, [&](size_t i0, size_t i1) {
            std::vector<float> datt(T);
            for (size_t idx = i0; idx < i1; ++idx) {
                const int h = idx % NH;
                const int b = idx / NH;
                for (int t = 0; t < T; ++t) {
                    const float* q = qkv + (size_t(b) * T + t) * C3 + h * hs;
                    float* dq = dqkv + (size_t(b) * T + t) * C3 + h * hs;
                    const float* a = att + ((size_t(b) * NH + h) * T + t) * T;
                    const float* d = dout + (size_t(b) * T + t) * C + h * hs;

                    // out = sum_t2 a[t2] * v[t2]
                    for (int t2 = 0; t2 <= t; ++t2) {
                        const float* v = qkv + (size_t(b) * T + t2) * C3 + 2 * C + h * hs;
                        float* dv = dqkv + (size_t(b) * T + t2) * C3 + 2 * C + h * hs;
                        datt[t2] = dot(v, d, hs);
                        axpy(dv, d, a[t2], hs);
                    }
                    // softmax backward: dpre[j] = a[j] * (datt[j] - sum_i a[i] datt[i])
                    float s = 0.f;
                    for (int t2 = 0; t2 <= t; ++t2) s += a[t2] * datt[t2];
                    // preatt = scale * q.k
                    for (int t2 = 0; t2 <= t; ++t2) {
                        const float dpre = a[t2] * (datt[t2] - s) * scale;
                        const float* k = qkv + (size_t(b) * T + t2) * C3 + C + h * hs;
                        float* dk = dqkv + (size_t(b) * T + t2) * C3 + C + h * hs;
                        axpy(dq, k, dpre, hs);
                        axpy(dk, q, dpre, hs);
                    }
                }
            }
        });
    }

    void attention_cached_forward(float* out, const float* qkv, float* kcache, float* vcache, int pos0, int n, int C, int NH) {
        const int C3 = 3 * C, hs = C / NH;
        const float scale = 1.0f / std::sqrt(float(hs));
        for (int i = 0; i < n; ++i) {
            std::memcpy(kcache + size_t(pos0 + i) * C, qkv + size_t(i) * C3 + C, sizeof(float) * C);
            std::memcpy(vcache + size_t(pos0 + i) * C, qkv + size_t(i) * C3 + 2 * C, sizeof(float) * C);
        }
        pool().parallel_for(size_t(n) * NH, [&](size_t i0, size_t i1) {
            std::vector<float> a(pos0 + n);
            for (size_t idx = i0; idx < i1; ++idx) {
                const int h = idx % NH;
                const int i = idx / NH;
                const int p = pos0 + i;  // absolute position of this query
                const float* q = qkv + size_t(i) * C3 + h * hs;
                float maxv = -1e30f;
                for (int t2 = 0; t2 <= p; ++t2) {
                    a[t2] = dot(q, kcache + size_t(t2) * C + h * hs, hs) * scale;
                    maxv = std::max(maxv, a[t2]);
                }
                float sum = 0.f;
                for (int t2 = 0; t2 <= p; ++t2) {
                    a[t2] = std::exp(a[t2] - maxv);
                    sum += a[t2];
                }
                const float inv = 1.0f / sum;
                float* o = out + size_t(i) * C + h * hs;
                std::memset(o, 0, sizeof(float) * hs);
                for (int t2 = 0; t2 <= p; ++t2) axpy(o, vcache + size_t(t2) * C + h * hs, a[t2] * inv, hs);
            }
        });
    }

    //  elementwise ops

    void gelu_forward(float* out, const float* inp, size_t N) {
        pool().parallel_for(
            N,
            [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    const float x = inp[i];
                    const float cube = 0.044715f * x * x * x;
                    out[i] = 0.5f * x * (1.0f + std::tanh(kGeluScale * (x + cube)));
                }
            },
            2048);
    }

    void gelu_backward(float* dinp, const float* inp, const float* dout, size_t N) {
        pool().parallel_for(
            N,
            [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    const float x = inp[i];
                    const float cube = 0.044715f * x * x * x;
                    const float th = std::tanh(kGeluScale * (x + cube));
                    const float sech2 = 1.0f - th * th;
                    const float grad =
                        0.5f * (1.0f + th) + x * 0.5f * sech2 * kGeluScale * (1.0f + 3.0f * 0.044715f * x * x);
                    dinp[i] += grad * dout[i];
                }
            },
            2048);
    }

    void residual_forward(float* out, const float* a, const float* b, size_t N) {
        pool().parallel_for(
            N, [&](size_t i0, size_t i1) { for (size_t i = i0; i < i1; ++i) out[i] = a[i] + b[i]; }, 8192);
    }

    void residual_backward(float* da, float* db, const float* dout, size_t N) {
        pool().parallel_for(
            N,
            [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    da[i] += dout[i];
                    db[i] += dout[i];
                }
            },
            8192);
    }

    // softmax + CE loss

    void softmax_forward(float* probs, const float* logits, int N, int V, int Vp) {
        pool().parallel_for(N, [&](size_t n0, size_t n1) {
            for (size_t n = n0; n < n1; ++n) {
                const float* l = logits + n * Vp;
                float* p = probs + n * Vp;
                float maxv = -1e30f;
                for (int i = 0; i < V; ++i) maxv = std::max(maxv, l[i]);
                float sum = 0.f;
                for (int i = 0; i < V; ++i) {
                    p[i] = std::exp(l[i] - maxv);
                    sum += p[i];
                }
                const float inv = 1.0f / sum;
                for (int i = 0; i < V; ++i) p[i] *= inv;
                for (int i = V; i < Vp; ++i) p[i] = 0.f;
            }
        });
    }

    void crossentropy_forward(float* losses, const float* probs, const int* targets, int N, int Vp) {
        for (int n = 0; n < N; ++n) losses[n] = -std::log(probs[size_t(n) * Vp + targets[n]]);
    }

    void crossentropy_softmax_backward(float* dlogits, float dloss, const float* probs, const int* targets, int N, int V, int Vp) {
        pool().parallel_for(N, [&](size_t n0, size_t n1) {
            for (size_t n = n0; n < n1; ++n) {
                float* d = dlogits + n * Vp;
                const float* p = probs + n * Vp;
                for (int i = 0; i < V; ++i) d[i] += (p[i] - (i == targets[n] ? 1.0f : 0.0f)) * dloss;
            }
        });
    }
}  // namespace gpt::ops
