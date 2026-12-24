// 붓질 (ARCHITECTURE.md D-35). 화소마다 결을 따라 길쭉한 붓 자리를 여덟 갈래로 나누고, 색이 고른 갈래일수록 많이 섞는다. 경계는 남고 그 안은 한 붓으로 칠한 듯 모인다.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

/** in, out = 화소마다 색 3칸. way = 붓이 뻗은 각, lean = 얼마나 길쭉한가(0~1), size = 붓의 반지름(화소). 0.8보다 작으면 칠하지 않고 그대로 둔다 */
extern "C" void brush(int W, int H, const float *in, const float *way, const float *lean, const float *size, float *out, int threads) {
    std::atomic<int> next{0};
    std::vector<std::thread> T;
    for (int q = 0; q < threads; q++)
        T.emplace_back([&] {
            for (int y; (y = next++) < H;)
                for (int x = 0; x < W; x++) {
                    size_t p = (size_t)y * W + x;
                    float r = size[p], *o = out + 3 * p;
                    if (r < .8f) {
                        std::copy(in + 3 * p, in + 3 * p + 3, o);
                        continue;
                    }
                    float a = r * (1 + lean[p]), b = r / (1 + lean[p]), cs = std::cos(way[p]), sn = std::sin(way[p]);
                    int R = (int)std::ceil(a);
                    float m[8][4] = {}, square[8] = {};
                    for (int j = -R; j <= R; j++)
                        for (int i = -R; i <= R; i++) {
                            float u = (cs * i + sn * j) / a, v = (-sn * i + cs * j) / b, d = u * u + v * v;
                            if (d > 1) continue;
                            int X = std::min(W - 1, std::max(0, x + i)), Y = std::min(H - 1, std::max(0, y + j));
                            const float *c = in + 3 * ((size_t)Y * W + X);
                            float g = std::exp(-2 * d), all = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
                            int k = ((int)std::floor(std::atan2(v, u) * 1.2732395f + .5f) + 8) & 7;
                            for (int e = -1; e <= 1; e++) {
                                float w = d < .02f ? g * .33f : g * (e == 0 ? .6f : .2f);
                                int K = (k + e + 8) & 7;
                                for (int h = 0; h < 3; h++) m[K][h] += w * c[h];
                                m[K][3] += w;
                                square[K] += w * all;
                            }
                        }
                    float s[3] = {}, whole = 0;
                    for (int k = 0; k < 8; k++) {
                        if (m[k][3] <= 0) continue;
                        float vary = square[k] / m[k][3];
                        for (int h = 0; h < 3; h++) {
                            m[k][h] /= m[k][3];
                            vary -= m[k][h] * m[k][h];
                        }
                        float w = 1 / (1 + std::pow(std::max(vary, 0.f) * 2200.f, 4.f)) + 1e-9f;
                        for (int h = 0; h < 3; h++) s[h] += w * m[k][h];
                        whole += w;
                    }
                    for (int h = 0; h < 3; h++) o[h] = s[h] / whole;
                }
        });
    for (auto &t : T) t.join();
}

/** 가는 붓으로 획을 차례대로 긋는다. img = 화소마다 색 3칸(그 위에 바로 칠한다), path = 획마다 점 K개의 (x, y), half = 점마다 붓의 반지름, ink = 획마다 색 3칸과 짙기. 화소보다 가는 곳은 그만큼 옅어진다 */
extern "C" void pen(int W, int H, float *img, int N, int K, const float *path, const float *half, const float *ink) {
    std::vector<float> on((size_t)W * H, 0.f);
    std::vector<size_t> hit;
    for (int n = 0; n < N; n++) {
        const float *p = path + (size_t)n * K * 2, *r = half + (size_t)n * K, *c = ink + (size_t)n * 4;
        hit.clear();
        for (int k = 0; k + 1 < K; k++) {
            float ax = p[2 * k], ay = p[2 * k + 1], dx = p[2 * k + 2] - ax, dy = p[2 * k + 3] - ay, len = dx * dx + dy * dy, R = std::max(r[k], r[k + 1]) + 1;
            if (len < 1e-6f) continue;
            int x0 = std::max(0, (int)std::floor(std::min(ax, ax + dx) - R)), x1 = std::min(W - 1, (int)std::ceil(std::max(ax, ax + dx) + R));
            int y0 = std::max(0, (int)std::floor(std::min(ay, ay + dy) - R)), y1 = std::min(H - 1, (int)std::ceil(std::max(ay, ay + dy) + R));
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++) {
                    float t = std::min(1.f, std::max(0.f, ((x - ax) * dx + (y - ay) * dy) / len)), u = x - ax - t * dx, v = y - ay - t * dy, w = r[k] + (r[k + 1] - r[k]) * t;
                    float a = std::min(1.f, std::max(0.f, std::max(w, .5f) + .5f - std::sqrt(u * u + v * v))) * std::min(1.f, w * 2);
                    size_t q = (size_t)y * W + x;
                    if (a <= on[q]) continue;
                    if (on[q] == 0) hit.push_back(q);
                    on[q] = a;
                }
        }
        for (size_t q : hit) {
            float a = on[q] * c[3];
            for (int h = 0; h < 3; h++) img[3 * q + h] += (c[h] - img[3 * q + h]) * a;
            on[q] = 0;
        }
    }
}
