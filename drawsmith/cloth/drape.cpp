// 옷 입히기 (ARCHITECTURE.md D-32). 삼각형마다 날실·씨실·비틀림, 모서리마다 굽힘을 풀고 몸의 거리장에 부딪힌다.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>
struct V {
    float x, y, z;
};
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static float len(V a) { return std::sqrt(dot(a, a)); }
static float ease(float x) { return x = std::min(1.f, std::max(0.f, x)), x * x * (3 - 2 * x); }
/** 천과 셈의 값. drape.py의 WORK와 차례가 같아야 한다. */
struct Work {
    float weight, stretch, shear, stiff, friction, crease, seconds, space, thick;
    float root, bend_x, bend_z;   // 갈래의 뿌리 관절 높이와 가운데 관절 자리(m). root가 0이면 움직이지 않는다
    float lift[2], rest[2][2];    // 갈래를 든 정도(뿌리, 가운데), 마지막 자세(왼쪽, 오른쪽)의 굽힘. 라디안
    float root_band[2], bend_band[2], seat; // 관절 둘레에서 자세가 섞이는 높이(관절에서 위, 아래), 뿌리에서 몸통 밑바닥까지
    float slow;                   // 모아 쥔 천을 놓을 때 튀지 않게 천천히만 움직이는 시간(초)
};
struct Tri {
    int i[3];
    float a, b, c, d, area, pull, twist, long_[2];
};
struct Hinge {
    int i[4];
    float k[4], soft, area, set;
};
/** 몸의 거리장. 마디마다 제자리로 되돌려 찾는다. */
struct Body {
    const float *lo;
    const int *size;
    const float *S;
    const Work &w;
    float base[2] = {0, 0}, mid[2] = {0, 0};
    float still(V p, V &g) const {
        float X = (p.x - lo[0]) / lo[3], Y = (p.y - lo[1]) / lo[3], Z = (p.z - lo[2]) / lo[3];
        g = {0, 0, 1};
        if (X < 0 || Y < 0 || Z < 0) return 1;
        int i = X, j = Y, k = Z;
        if (i >= size[0] - 1 || j >= size[1] - 1 || k >= size[2] - 1) return 1;
        X -= i, Y -= j, Z -= k;
        const float *s = &S[((size_t)i * size[1] + j) * size[2] + k];
        int a = size[1] * size[2], b = size[2];
        float c00 = s[0] * (1 - Z) + s[1] * Z, c01 = s[b] * (1 - Z) + s[b + 1] * Z, c10 = s[a] * (1 - Z) + s[a + 1] * Z, c11 = s[a + b] * (1 - Z) + s[a + b + 1] * Z;
        g = {(c10 - c00) * (1 - Y) + (c11 - c01) * Y, (c01 - c00) * (1 - X) + (c11 - c10) * X,
             ((s[1] - s[0]) * (1 - Y) + (s[b + 1] - s[b]) * Y) * (1 - X) + ((s[a + 1] - s[a]) * (1 - Y) + (s[a + b + 1] - s[a + b]) * Y) * X};
        float l = len(g);
        g = l > 1e-9f ? g * (1 / l) : V{0, 0, 1};
        return (c00 * (1 - Y) + c01 * Y) * (1 - X) + (c10 * (1 - Y) + c11 * Y) * X;
    }
    float at(V p, V &g) const {
        if (w.root <= 0) return still(p, g);
        int s = p.x > 0 ? 0 : 1;
        float a = base[s], e = a - mid[s], ca = std::cos(a), sa = std::sin(a), ce = std::cos(e), se = std::sin(e);
        float ky = (w.bend_z - w.root) * sa, kz = (w.bend_z - w.root) * ca + w.root;
        auto undo = [&](float y0, float z0, float c, float sn, float back) { return V{p.x, (p.y - y0) * c - (p.z - z0) * sn, (p.y - y0) * sn + (p.z - z0) * c + back}; };
        V upper = undo(0, w.root, ca, sa, w.root), lower = undo(ky, kz, ce, se, w.bend_z), h;
        float up = w.bend_z;
        if (mid[s] < .33f) { // 조금 굽힌 자세는 마디 없이 매끈하게 이어 찾는다
            float k = ease((p.z - up - w.bend_band[0]) / (w.bend_band[1] - w.bend_band[0])), t = ease((p.z - w.root - w.root_band[0]) / (w.root_band[1] - w.root_band[0])), r = e * k * t + a * (1 - k) * t, cr = std::cos(r), sr = std::sin(r);
            float d = still(p * (1 - t) + (upper * (1 - k) + lower * k) * t, h);
            g = {h.x, h.y * cr + h.z * sr, -h.y * sr + h.z * cr};
            return d;
        }
        float best = still(p, g), c = w.root - w.seat - p.z;
        if (c > best) best = c, g = {0, 0, -1};
        auto take = [&](V q, float past, float co, float si) {
            float d = still(q, h);
            if (past > d || d >= best) return;
            best = d, g = {h.x, h.y * co + h.z * si, -h.y * si + h.z * co};
        };
        if (upper.z < w.root + .017f) take(upper, std::max(upper.z - w.root + .013f, up - .014f - upper.z), ca, sa);
        if (lower.z < up + w.bend_band[0]) take(lower, lower.z - up - .014f, ce, se);
        return best;
    }
};
extern "C" {
/** 천을 입힌다. x는 첫 자리를 받아 마지막 자리로 바꾼다. sheet = 삼각형마다 옷본 자리 여섯, kind = 1 붙든 허리단, 2부터는 뻣뻣한 단(굽힘의 배수), grow = 삼각형마다 가로·세로 배율, lead = 손으로 이끌 가로 자리(9 m 넘으면 두는 곳).
 * report = 남은 빠르기, 늘어난 비율 1%·50%·99%, 몸 안에 든 점의 수. */
void drape(const Work *work, int n, int m, V *x, const int *t, const float *sheet, const int *kind, const float *grow, const float *lead, const float *lo, const int *size, const float *S, float *report) {
    const Work &w = *work;
    Body body{lo, size, S, w};
    std::vector<V> p, v(n, V{0, 0, 0});
    std::vector<float> M(n, 0), W(n);
    std::vector<Tri> tr(m);
    std::map<std::pair<int, int>, std::pair<int, int>> seen;
    std::vector<Hinge> hinges;
    std::vector<std::vector<int>> ring(n), two(n);
    auto cot = [&](int k, int s) {
        const float *q = &sheet[6 * k];
        int a = (s + 1) % 3, b = (s + 2) % 3;
        float ax = q[2 * a] - q[2 * s], ay = q[2 * a + 1] - q[2 * s + 1], bx = q[2 * b] - q[2 * s], by = q[2 * b + 1] - q[2 * s + 1];
        return (ax * bx + ay * by) / std::max(1e-9f, std::fabs(ax * by - ay * bx));
    };
    for (int k = 0; k < m; k++) {
        const float *q = &sheet[6 * k];
        float x1 = q[2] - q[0], y1 = q[3] - q[1], x2 = q[4] - q[0], y2 = q[5] - q[1], D = x1 * y2 - x2 * y1;
        Tri &r = tr[k];
        for (int s = 0; s < 3; s++) r.i[s] = t[3 * k + s];
        r.a = y2 / D, r.b = -x2 / D, r.c = -y1 / D, r.d = x1 / D, r.area = std::fabs(D) / 2, r.long_[0] = grow[2 * k], r.long_[1] = grow[2 * k + 1];
        bool thick = kind[r.i[0]] && kind[r.i[1]] && kind[r.i[2]];
        r.pull = w.stretch * (thick ? 3 : 1), r.twist = w.shear * (thick ? 3 : 1);
        for (int s = 0; s < 3; s++) {
            int i = r.i[s], j = r.i[(s + 1) % 3];
            M[i] += w.weight * r.area / 3 * (thick ? 2.5f : 1);
            ring[i].push_back(j), ring[i].push_back(r.i[(s + 2) % 3]);
            auto old = seen.find(std::minmax(i, j));
            if (old == seen.end()) {
                seen[std::minmax(i, j)] = {k, s};
                continue;
            }
            int k0 = old->second.first, s0 = old->second.second, i0 = t[3 * k0 + s0], j0 = t[3 * k0 + (s0 + 1) % 3], si = i == i0 ? s : (s + 1) % 3, sj = si == s ? (s + 1) % 3 : s;
            float c01 = cot(k0, s0), c03 = cot(k0, (s0 + 1) % 3), c02 = cot(k, si), c04 = cot(k, sj), area = tr[k0].area + r.area, bend = w.stiff;
            if (kind[i0] && kind[j0]) bend *= kind[i0] == 1 ? 8 : kind[i0];
            const float *q0 = &sheet[6 * k0];
            if (std::hypot(q0[2 * s0] - q[2 * si], q0[2 * s0 + 1] - q[2 * si + 1]) > 1e-5f) bend *= 5; // 솔기는 여러 겹이라 뻣뻣하다
            hinges.push_back({{i0, j0, t[3 * k0 + (s0 + 2) % 3], t[3 * k + (s + 2) % 3]}, {c03 + c04, c01 + c02, -c01 - c03, -c02 - c04}, area / (3 * bend), area, 0});
        }
    }
    for (int i = 0; i < n; i++) {
        W[i] = 1 / M[i];
        auto &o = two[i];
        for (int j : ring[i]) {
            o.push_back(j);
            for (int k : ring[j]) o.push_back(k);
        }
        std::sort(o.begin(), o.end()), o.erase(std::unique(o.begin(), o.end()), o.end());
    }
    const int sub = 30;
    float dt = 1 / 60.f / sub, i2 = 1 / (dt * dt);
    uint32_t seed = 5;
    auto rnd = [&]() { return seed = seed * 1664525u + 1013904223u, (seed >> 8) / 16777216.f - .5f; };
    for (int i = 0; i < n; i++) x[i].x += .0008f * rnd(), x[i].y += .0012f * rnd();
    for (int k = 0; k < 60; k++)
        for (int i = 0; i < n; i++) {
            V g;
            float d = body.still(x[i], g);
            if (d < .004f) x[i] = x[i] + g * std::min(.004f, .004f - d);
        }
    p.assign(x, x + n);
    const int H = 1 << 16;
    std::vector<int> head(H), next(n), near, start(n + 1);
    float D = w.space * .62f, cell = D * 1.7f;
    auto key = [&](int X, int Y, int Z) { return ((unsigned)(X * 73856093) ^ (unsigned)(Y * 19349663) ^ (unsigned)(Z * 83492791)) & (H - 1); };
    int frames = w.seconds * 60;
    for (int fr = 0; fr < frames; fr++)
        for (int s = 0; s < sub; s++) {
            float now = fr / 60.f;
            if (s % 8 == 0) { // 스스로 닿을 만한 이웃
                std::fill(head.begin(), head.end(), -1);
                for (int i = 0; i < n; i++) {
                    unsigned k = key(std::floor(x[i].x / cell), std::floor(x[i].y / cell), std::floor(x[i].z / cell));
                    next[i] = head[k], head[k] = i;
                }
                near.clear();
                for (int i = 0; i < n; i++) {
                    start[i] = near.size();
                    int X = std::floor(x[i].x / cell), Y = std::floor(x[i].y / cell), Z = std::floor(x[i].z / cell);
                    for (int q = 0; q < 27; q++)
                        for (int j = head[key(X + q % 3 - 1, Y + q / 3 % 3 - 1, Z + q / 9 - 1)]; j >= 0; j = next[j])
                            if (j > i && dot(x[i] - x[j], x[i] - x[j]) < cell * cell && !std::binary_search(two[i].begin(), two[i].end(), j)) near.push_back(j);
                }
                start[n] = near.size();
            }
            if (w.root > 0) { // 함께 들었다 내리고(하나씩 들면 천이 한쪽으로 돌아간다) 마지막 자세로 선다
                float e = ease((now - 2.75f) / .35f);
                for (int l = 0; l < 2; l++) {
                    float t0 = .7f, up = ease((now - t0) / .45f) - ease((now - t0 - .55f) / .45f);
                    body.base[l] = w.lift[0] * up + w.rest[l][0] * e, body.mid[l] = w.lift[1] * up + w.rest[l][1] * e;
                }
            }
            float drag = now < .5f ? 18 : now > w.seconds - .4f ? 6 : 1.2f;
            float hands = 1 - ease((now - w.seconds + 1.6f) / .8f); // 매만지던 손은 마지막 0.8초에는 떠나 있다
            for (int i = 0; i < n; i++) {
                v[i] = v[i] * (1 - std::min(.9f, drag * dt)), v[i].z -= 9.81f * dt * std::min(1.f, .2f + now);
                if (hands > 0 && lead[i] < 9) v[i].x += (90 * hands * (lead[i] - x[i].x) - 8 * hands * v[i].x) * dt;
                p[i] = x[i], x[i] = x[i] + v[i] * dt;
                if (kind[i] == 1) x[i].z = p[i].z;
            }
            for (auto &r : tr) {
                V &x0 = x[r.i[0]], &x1 = x[r.i[1]], &x2 = x[r.i[2]];
                float w0 = W[r.i[0]], w1 = W[r.i[1]], w2 = W[r.i[2]];
                for (int q = 0; q < 2; q++) {
                    float a = q ? r.b : r.a, c = q ? r.d : r.c, o = -a - c;
                    V F = (x1 - x0) * a + (x2 - x0) * c;
                    float l = len(F);
                    if (l < 1e-9f) continue;
                    V g = F * ((l - r.long_[q]) / (l * (w0 * o * o + w1 * a * a + w2 * c * c + i2 / (r.pull * r.area))));
                    x0 = x0 - g * (w0 * o), x1 = x1 - g * (w1 * a), x2 = x2 - g * (w2 * c);
                }
                V e1 = x1 - x0, e2 = x2 - x0, U = e1 * r.a + e2 * r.c, Q = e1 * r.b + e2 * r.d, g1 = Q * r.a + U * r.b, g2 = Q * r.c + U * r.d, g0 = (g1 + g2) * -1;
                float k = dot(U, Q) / (w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + i2 / (r.twist * r.area));
                x0 = x0 - g0 * (k * w0), x1 = x1 - g1 * (k * w1), x2 = x2 - g2 * (k * w2);
            }
            for (auto &h : hinges) {
                V C{0, 0, 0};
                float den = h.soft * i2;
                for (int q = 0; q < 4; q++) C = C + x[h.i[q]] * h.k[q], den += W[h.i[q]] * h.k[q] * h.k[q];
                if (w.crease > 0) { // 세게 꺾인 자리는 펴도 자국이 남는다
                    V N = cross(x[h.i[2]] - x[h.i[3]], x[h.i[1]] - x[h.i[0]]);
                    float l = len(N);
                    if (l > 1e-12f) {
                        N = N * (1 / l);
                        float limit = h.area / 3 * 28.f, over = dot(C, N) - h.set;
                        if (now > .6f && std::fabs(over) > limit) h.set += (over - (over > 0 ? limit : -limit)) * w.crease;
                        C = C - N * h.set;
                    }
                }
                C = C * (1 / den);
                for (int q = 0; q < 4; q++) x[h.i[q]] = x[h.i[q]] - C * (W[h.i[q]] * h.k[q]);
            }
            for (int i = 0; i < n; i++)
                for (int q = start[i]; q < start[i + 1]; q++) {
                    int j = near[q];
                    V d = x[i] - x[j];
                    float l = len(d);
                    if (l >= D || l < 1e-9f) continue;
                    V k = d * (.5f * (D - l) / l);
                    x[i] = x[i] + k, x[j] = x[j] - k;
                    V r = ((x[i] - p[i]) - (x[j] - p[j])) * .12f;
                    x[i] = x[i] - r, x[j] = x[j] + r;
                }
            for (int i = 0; i < n; i++) {
                V g;
                float d = body.at(x[i], g);
                if (d < w.thick) {
                    float push = std::min(w.thick - d, .004f);
                    x[i] = x[i] + g * push;
                    V slip = x[i] - p[i];
                    slip = slip - g * dot(slip, g);
                    float l = len(slip);
                    if (l > 1e-9f) x[i] = x[i] - slip * std::min(1.f, w.friction * push / l);
                }
                if (kind[i] == 1) x[i].z = p[i].z;
                if (x[i].z < .002f) x[i] = {x[i].x - (x[i].x - p[i].x) * .25f, x[i].y - (x[i].y - p[i].y) * .25f, .002f};
                v[i] = (x[i] - p[i]) * (1 / dt);
                float l = len(v[i]);
                float most = now < w.slow ? .12f : now < w.slow + .3f ? .6f : 3;
                if (l > most) v[i] = v[i] * (most / l);
            }
        }
    double sum = 0;
    int in = 0;
    std::vector<float> l;
    for (auto &r : tr)
        for (int q = 0; q < 2; q++) l.push_back(len((x[r.i[1]] - x[r.i[0]]) * (q ? r.b : r.a) + (x[r.i[2]] - x[r.i[0]]) * (q ? r.d : r.c)) / r.long_[q]);
    std::sort(l.begin(), l.end());
    for (int i = 0; i < n; i++) {
        V g;
        sum += dot(v[i], v[i]), in += body.at(x[i], g) < 0;
    }
    report[0] = std::sqrt(sum / n), report[1] = l[l.size() / 100], report[2] = l[l.size() / 2], report[3] = l[l.size() * 99 / 100], report[4] = in;
}
/** 점 모음을 삼각형으로 나눈다(들로네). out은 2n개까지. 나눈 수를 돌려준다. */
int triangles(int n, const double *q, int *out) {
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    std::vector<std::array<double, 2>> p(n + 3);
    for (int i = 0; i < n; i++) p[i] = {q[2 * i], q[2 * i + 1]}, x0 = std::min(x0, p[i][0]), x1 = std::max(x1, p[i][0]), y0 = std::min(y0, p[i][1]), y1 = std::max(y1, p[i][1]);
    double s = std::max(x1 - x0, y1 - y0) * 50;
    p[n] = {x0 - s, y0 - s}, p[n + 1] = {x1 + s, y0 - s}, p[n + 2] = {(x0 + x1) / 2, y1 + s};
    struct Face {
        int v[3];
        double x, y, r;
    };
    auto face = [&](int a, int b, int c) {
        double bx = p[b][0] - p[a][0], by = p[b][1] - p[a][1], cx = p[c][0] - p[a][0], cy = p[c][1] - p[a][1], d = 2 * (bx * cy - by * cx), b2 = bx * bx + by * by, c2 = cx * cx + cy * cy,
               x = (cy * b2 - by * c2) / d, y = (bx * c2 - cx * b2) / d;
        return Face{{a, b, c}, x + p[a][0], y + p[a][1], x * x + y * y};
    };
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return p[a] < p[b]; }); // 왼쪽부터 넣으면 지나간 삼각형은 다시 보지 않아도 된다
    std::vector<Face> open{face(n, n + 1, n + 2)}, done;
    for (int i : order) {
        std::map<std::pair<int, int>, int> rim;
        std::vector<Face> keep;
        for (auto &f : open) {
            double dx = p[i][0] - f.x, dy = p[i][1] - f.y;
            if (dx > 0 && dx * dx > f.r) {
                done.push_back(f);
                continue;
            }
            if (dx * dx + dy * dy > f.r * (1 + 1e-12)) {
                keep.push_back(f);
                continue;
            }
            for (int k = 0; k < 3; k++) {
                int a = f.v[k], b = f.v[(k + 1) % 3];
                if (!rim.erase({b, a})) rim[{a, b}] = 1;
            }
        }
        for (auto &e : rim) keep.push_back(face(e.first.first, e.first.second, i));
        open.swap(keep);
    }
    done.insert(done.end(), open.begin(), open.end());
    int m = 0;
    for (auto &f : done)
        if (f.v[0] < n && f.v[1] < n && f.v[2] < n) {
            for (int k = 0; k < 3; k++) out[3 * m + k] = f.v[k];
            m++;
        }
    return m;
}
}
