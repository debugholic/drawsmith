// 결을 따라 스스로 잘게 나뉘는 붓. 큰 붓에서 작은 붓으로 내려가며, 아직 색이 다른 곳에만 획을 더한다.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Dice {                                                      // 자리마다 같은 값이 나오는 주사위
    uint64_t s;
    explicit Dice(uint64_t k) : s(k * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    float operator()() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return float((s * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.f;
    }
};
inline float gap(const float *a, const float *b) { return std::fabs(a[0] - b[0]) + std::fabs(a[1] - b[1]) + std::fabs(a[2] - b[2]); }
}

// aim: 칠할 색, wide: 이 붓의 굵기로 뭉갠 aim, busy: 그 굵기 안에서 색이 바뀌는 정도, way: 결, on: 칠할 자리
// set = 반지름, 길이(반지름의 배수), 촘촘함, 짙기, 머금기, 따르기, 경계, 무던함, 털자국, 색 흔들림, 빛깔 흔들림
extern "C" int64_t swell(int W, int H, float *img, const float *aim, const float *wide, const float *busy, const float *way, const float *on, const float *set, int64_t seed) {
    const float R = set[0], LONG = set[1], FULL = set[2], INK = set[3], PICK = set[4], NEAR = set[5], EDGE = set[6], EASY = set[7], HAIR = set[8], VARY = set[9], HUE = set[10];
    const float step = std::max(R * 1.05f / std::sqrt(FULL), 1.f);
    const int nx = int(W / step) + 1, ny = int(H / step) + 1, side = std::max(3, int(std::ceil(2 * R / 0.8f)));
    std::vector<int64_t> order(int64_t(nx) * ny);
    for (int64_t i = 0; i < int64_t(order.size()); i++) order[i] = i;
    Dice mix(seed + 17);
    for (int64_t i = int64_t(order.size()) - 1; i > 0; i--) std::swap(order[i], order[int64_t(mix() * (i + 1)) % (i + 1)]);
    std::vector<float> load(side * 3), tone(side), wet(side), px, py, dx, dy;
    int64_t count = 0;
    for (int64_t id : order) {
        Dice r(uint64_t(id) * 31 + seed);
        const float cx = (id % nx + r()) * step, cy = (id / nx + r()) * step;
        const int x = int(cx), y = int(cy);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const int64_t at = int64_t(y) * W + x;
        if (on[at] < .5f || busy[at] > EDGE || gap(img + at * 3, wide + at * 3) < EASY * (.6f + .8f * r())) continue;
        const float *ink = wide + at * 3;
        const float reach = R * LONG * (.6f + .7f * r()), pace = std::max(.6f, std::min(R * .3f, 2.f));
        px.clear(); py.clear(); dx.clear(); dy.clear();
        for (int half = 0; half < 2; half++) {                      // 뒤로 간 만큼 거꾸로 이어, 한 획으로 만든다
            float qx = cx, qy = cy, gx = way[at * 2] * (half ? 1 : -1), gy = way[at * 2 + 1] * (half ? 1 : -1);
            std::vector<float> ax, ay, bx, by;
            for (float d = 0; d < reach / 2; d += pace) {
                const int u = int(qx), v = int(qy);
                if (u < 0 || v < 0 || u >= W || v >= H) break;
                const int64_t k = int64_t(v) * W + u;
                if (on[k] < .5f || gap(wide + k * 3, ink) > EDGE * 1.6f) break;
                float hx = way[k * 2], hy = way[k * 2 + 1];
                if (hx * gx + hy * gy < 0) hx = -hx, hy = -hy;
                gx = gx * .7f + hx * .3f; gy = gy * .7f + hy * .3f;
                const float l = std::max(std::hypot(gx, gy), 1e-6f); gx /= l; gy /= l;
                ax.push_back(qx); ay.push_back(qy); bx.push_back(half ? gx : -gx); by.push_back(half ? gy : -gy);
                qx += gx * pace; qy += gy * pace;
            }
            if (!half) { std::reverse(ax.begin(), ax.end()); std::reverse(ay.begin(), ay.end()); std::reverse(bx.begin(), bx.end()); std::reverse(by.begin(), by.end()); }
            px.insert(px.end(), ax.begin(), ax.end()); py.insert(py.end(), ay.begin(), ay.end()); dx.insert(dx.end(), bx.begin(), bx.end()); dy.insert(dy.end(), by.begin(), by.end());
        }
        const int n = int(px.size());
        if (n < 2) continue;
        const float lift = 1 + VARY * (r() + r() + r() - 1.5f), warm = VARY * .35f * (r() - .5f) + HUE * (r() + r() - 1), moss = HUE > 0 ? HUE * .5f * (r() + r() - 1) : 0, fat = R * (.65f + .5f * r());
        const float tint[3] = {warm, moss, -warm * 1.4f};
        float slow = r() - .5f;
        for (int b = 0; b < side; b++) {                             // 털마다 머금은 색과 물기가 조금씩 다르다
            slow = slow * .55f + (r() - .5f) * .8f;
            tone[b] = lift * (1 + HAIR * slow); wet[b] = .55f + .45f * r();
            load[b * 3] = ink[0] * (tone[b] + warm); load[b * 3 + 1] = ink[1] * (tone[b] + moss); load[b * 3 + 2] = ink[2] * (tone[b] - warm * 1.4f);
        }
        const float pull = PICK * pace / std::max(R, 1.f);
        for (int i = 0; i < n; i++) {
            const float t = n > 1 ? float(i) / (n - 1) : 0, press = std::min({1.f, .35f + t * 4, .25f + (1 - t) * 2.4f}), w = fat * press;
            for (int b = 0; b < side; b++) {
                const float o = (2 * (b + .5f) / side - 1), ex = px[i] - dy[i] * o * w, ey = py[i] + dx[i] * o * w;
                const int u = int(ex), v = int(ey);
                if (u < 0 || v < 0 || u >= W || v >= H) continue;
                const int64_t k = int64_t(v) * W + u;
                if (on[k] <= 0) continue;
                const float off = gap(aim + k * 3, ink) / std::max(EDGE, 1e-3f), keep = std::exp(-off * off);       // 빛과 그늘이 갈리면 넘지 않는다
                float a = INK * (1 - o * o * o * o) * keep * on[k] * std::min(1.f, wet[b] * (1.25f - .5f * t));
                float *c = img + k * 3, *l = &load[b * 3];
                for (int q = 0; q < 3; q++) {
                    const float m = l[q] + (aim[k * 3 + q] * (tone[b] + tint[q]) - l[q]) * NEAR;
                    l[q] += (c[q] - l[q]) * pull;                    // 밑의 색을 머금고 간다
                    c[q] += (m - c[q]) * a;
                }
            }
        }
        count++;
    }
    return count;
}

// 주변색을 섞는 붓. 제 물감은 없고, 지나는 자리의 색을 끝에 머금어 옆으로 끌고 간다.
// set = 반지름, 길이(반지름의 배수), 촘촘함, 옮기는 정도, 머금는 빠르기, 넘지 않을 색 차이, 결에서 틀어지는 각(라디안)
extern "C" int64_t mingle(int W, int H, float *img, const float *way, const float *on, const float *set, int64_t seed) {
    const float R = set[0], LONG = set[1], FULL = set[2], MOVE = set[3], PICK = set[4], EDGE = set[5], TURN = set[6];
    const float step = std::max(R * 1.4f / std::sqrt(FULL), 1.f), pace = std::max(.7f, R * .22f);
    const int nx = int(W / step) + 1, ny = int(H / step) + 1, half = int(std::ceil(R)), side = 2 * half + 1;
    std::vector<int64_t> order(int64_t(nx) * ny);
    for (int64_t i = 0; i < int64_t(order.size()); i++) order[i] = i;
    Dice mix(seed + 29);
    for (int64_t i = int64_t(order.size()) - 1; i > 0; i--) std::swap(order[i], order[int64_t(mix() * (i + 1)) % (i + 1)]);
    std::vector<float> tip(size_t(side) * side), load(size_t(side) * side * 3);
    for (int v = 0; v < side; v++) for (int u = 0; u < side; u++) {   // 가장자리가 풀리는 둥근 끝
        const float d = std::hypot(float(u - half), float(v - half)) / (R + .5f), t = std::max(0.f, 1 - d * d);
        tip[size_t(v) * side + u] = t * t;
    }
    int64_t count = 0;
    for (int64_t id : order) {
        Dice r(uint64_t(id) * 37 + seed);
        float cx = (id % nx + r()) * step, cy = (id / nx + r()) * step;
        const int x = int(cx), y = int(cy);
        if (x < 0 || y < 0 || x >= W || y >= H || on[int64_t(y) * W + x] < .05f) continue;
        const float turn = TURN * (.6f + .6f * r()) * (r() < .5f ? -1 : 1), c0 = std::cos(turn), s0 = std::sin(turn), flip = r() < .5f ? -1 : 1, reach = R * LONG * (.6f + .8f * r());
        const float *g = way + (int64_t(y) * W + x) * 2;
        float gx = (g[0] * c0 - g[1] * s0) * flip, gy = (g[0] * s0 + g[1] * c0) * flip;
        cx -= gx * reach / 2; cy -= gy * reach / 2;
        bool first = true;
        for (float d = 0; d < reach; d += pace, cx += gx * pace, cy += gy * pace) {
            const int px = int(cx), py = int(cy);
            if (px < half || py < half || px >= W - half || py >= H - half) { if (first) continue; break; }
            const float press = std::min(1.f, std::min(d, reach - d) / (reach * .25f) + .15f);
            for (int v = 0; v < side; v++) for (int u = 0; u < side; u++) {
                const float w = tip[size_t(v) * side + u];
                if (w <= 0) continue;
                const int64_t k = int64_t(py + v - half) * W + px + u - half;
                float *c = img + k * 3, *l = &load[(size_t(v) * side + u) * 3];
                if (first) { l[0] = c[0]; l[1] = c[1]; l[2] = c[2]; continue; }
                const float off = gap(c, l) / EDGE, a = MOVE * w * press * on[k] * std::exp(-off * off);
                for (int q = 0; q < 3; q++) { const float old = c[q]; c[q] += (l[q] - old) * a; l[q] += (old - l[q]) * PICK; }
            }
            first = false;
        }
        count++;
    }
    return count;
}
