// 겉을 면으로 나누고 면마다 밝기를 한 번의 기울기로 편다 (ARCHITECTURE.md D-47). 무엇을 그렸는지는 모르고, 부분의 번호가 다르면 한 면으로 묶지 않는다.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
struct Core {
    float x, y, n[3], t;
    int part;
};
struct Sum {
    double k = 0, x = 0, y = 0, n[3] = {0, 0, 0}, t = 0;
};
template <class F> void rows(int h, F f) {
    int k = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> all;
    for (int i = 0; i < k; i++) all.emplace_back([=] { f(int64_t(h) * i / k, int64_t(h) * (i + 1) / k); });
    for (auto &t : all) t.join();
}
}

extern "C" int split(int w, int h, const float *t, const float *n, const int *part, float step, float turn, float light, int rounds, float *out, int *own) {
    int gw = int(w / step) + 1, gh = int(h / step) + 1;
    auto cell = [&](float x, float y) { return std::min(std::max(int(y / step), 0), gh - 1) * gw + std::min(std::max(int(x / step), 0), gw - 1); };
    std::vector<Core> core;
    std::vector<std::pair<int, Sum>> here;
    for (int j = 0; j < gh; j++)
        for (int i = 0; i < gw; i++) {                       // 칸마다, 그 칸에 든 부분마다 씨앗 하나
            here.clear();
            for (int y = int(j * step); y < std::min(h, int((j + 1) * step)); y++)
                for (int x = int(i * step); x < std::min(w, int((i + 1) * step)); x++) {
                    int64_t q = int64_t(y) * w + x;
                    if (part[q] < 0) continue;
                    auto at = std::find_if(here.begin(), here.end(), [&](auto &a) { return a.first == part[q]; });
                    if (at == here.end()) at = here.insert(here.end(), {part[q], Sum{}});
                    Sum &s = at->second;
                    s.k++, s.x += x, s.y += y, s.t += t[q];
                    for (int c = 0; c < 3; c++) s.n[c] += n[q * 3 + c];
                }
            for (auto &[p, s] : here) core.push_back({float(s.x / s.k), float(s.y / s.k), {float(s.n[0] / s.k), float(s.n[1] / s.k), float(s.n[2] / s.k)}, float(s.t / s.k), p});
        }
    std::vector<std::vector<int>> near(gw * gh);
    for (int round = 0; round < rounds; round++) {
        for (auto &v : near) v.clear();
        for (int k = 0; k < int(core.size()); k++) near[cell(core[k].x, core[k].y)].push_back(k);
        rows(h, [&](int a, int b) {
            for (int y = a; y < b; y++)
                for (int x = 0; x < w; x++) {
                    int64_t q = int64_t(y) * w + x;
                    own[q] = -1;
                    if (part[q] < 0) continue;
                    int i = std::min(int(x / step), gw - 1), j = std::min(int(y / step), gh - 1);
                    float best = 1e30f;
                    for (int v = std::max(j - 2, 0); v <= std::min(j + 2, gh - 1); v++)
                        for (int u = std::max(i - 2, 0); u <= std::min(i + 2, gw - 1); u++)
                            for (int k : near[v * gw + u]) {
                                const Core &c = core[k];
                                if (c.part != part[q]) continue;
                                float dx = (c.x - x) / step, dy = (c.y - y) / step, dt = (c.t - t[q]) * light, d = dx * dx + dy * dy + dt * dt;
                                for (int m = 0; m < 3; m++) {
                                    float e = (c.n[m] - n[q * 3 + m]) * turn;
                                    d += e * e;
                                }
                                if (d < best) best = d, own[q] = k;
                            }
                }
        });
        std::vector<Sum> sum(core.size());
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                int64_t q = int64_t(y) * w + x;
                if (own[q] < 0) continue;
                Sum &s = sum[own[q]];
                s.k++, s.x += x, s.y += y, s.t += t[q];
                for (int c = 0; c < 3; c++) s.n[c] += n[q * 3 + c];
            }
        for (size_t k = 0; k < core.size(); k++)
            if (sum[k].k) core[k] = {float(sum[k].x / sum[k].k), float(sum[k].y / sum[k].k), {float(sum[k].n[0] / sum[k].k), float(sum[k].n[1] / sum[k].k), float(sum[k].n[2] / sum[k].k)}, float(sum[k].t / sum[k].k), core[k].part};
    }
    struct Fit {
        double k = 0, xx = 0, xy = 0, yy = 0, xt = 0, yt = 0;
        float lo = 1e30f, hi = -1e30f;
    };
    std::vector<Fit> fit(core.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int64_t q = int64_t(y) * w + x;
            if (own[q] < 0) continue;
            Fit &f = fit[own[q]];
            const Core &c = core[own[q]];
            double a = (x - c.x) / step, b = (y - c.y) / step, v = t[q] - c.t;
            f.k++, f.xx += a * a, f.xy += a * b, f.yy += b * b, f.xt += a * v, f.yt += b * v;
            f.lo = std::min(f.lo, t[q]), f.hi = std::max(f.hi, t[q]);
        }
    rows(h, [&](int a_, int b_) {
        for (int y = a_; y < b_; y++)
            for (int x = 0; x < w; x++) {
                int64_t q = int64_t(y) * w + x;
                out[q] = t[q];
                if (own[q] < 0) continue;
                const Fit &f = fit[own[q]];
                const Core &c = core[own[q]];
                double e = .02 * f.k + 1e-6, xx = f.xx + e, yy = f.yy + e, det = xx * yy - f.xy * f.xy, ga = (f.xt * yy - f.yt * f.xy) / det, gb = (f.yt * xx - f.xt * f.xy) / det;
                out[q] = std::min(std::max(float(c.t + ga * (x - c.x) / step + gb * (y - c.y) / step), f.lo), f.hi);
            }
    });
    return int(core.size());
}
