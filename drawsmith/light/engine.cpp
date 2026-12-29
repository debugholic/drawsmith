// 빛 엔진: 삼각형으로 된 장면에 빛을 쏘아 그림을 만든다. 외부 라이브러리 없음.
// 순서 = 상자 나무(어디에 부딪히는지 빨리 찾기) → 하늘 사진에서 빛 고르기 → 재질에서 튕기기 → 화소마다 평균.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#else
#include <xmmintrin.h>
#endif
using std::max;
using std::min;
static const float PI = 3.14159265f;
struct V {
    float x, y, z;
};
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline V unit(V a) { return a * (1.f / std::sqrt(max(dot(a, a), 1e-20f))); }
static inline V mix(V a, V b, float t) { return a * (1 - t) + b * t; }
static inline float lum(V a) { return .2126f * a.x + .7152f * a.y + .0722f * a.z; }
static inline float big(V a) { return max(a.x, max(a.y, a.z)); }
static inline float smooth(float x, float a, float b) {
    float t = min(max((x - a) / (b - a), 0.f), 1.f);
    return t * t * (3 - 2 * t);
}
static inline void axes(V n, V &a, V &b) {
    float s = std::copysign(1.f, n.z), k = -1 / (s + n.z), c = n.x * n.y * k;
    a = {1 + s * n.x * n.x * k, s * c, -s * n.x};
    b = {c, s + n.y * n.y * k, -n.y};
}

// ---------- 고르게 퍼지는 무작위 수(Burley 2020: 소볼 수열을 화소마다 다르게 섞기)
static inline uint32_t hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static inline uint32_t rev(uint32_t x) {
    x = __builtin_bswap32(x);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    return ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
}
static inline uint32_t owen(uint32_t x, uint32_t s) {
    x = rev(x);
    x ^= x * 0x3d20adeau;
    x += s;
    x *= (s >> 16) | 1;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return rev(x);
}
struct Rnd {
    uint32_t i, s, d; // 몇 번째 빛줄기, 화소 씨앗, 몇 번째 쌍
    void two(float &a, float &b) {
        uint32_t h = hash(s + 0x9e3779b9u * ++d), k = owen(i, h), x = rev(k), y = 0;
        for (uint32_t v = 1u << 31, q = k; q; q >>= 1, v ^= v >> 1)
            if (q & 1) y ^= v;
        a = min((owen(x, hash(h ^ 0xa511e9b3u)) >> 8) * 0x1p-24f, .9999999f);
        b = min((owen(y, hash(h ^ 0x63d83595u)) >> 8) * 0x1p-24f, .9999999f);
    }
    float one() {
        float a, b;
        two(a, b);
        return a;
    }
};
// ---------- 무늬
static inline float grad(int x, int y, int z, float a, float b, float c) {
    uint32_t h = hash(x * 73856093u ^ hash(y * 19349663u ^ hash(z * 83492791u))) & 15;
    float u = h < 8 ? a : b, v = h < 4 ? b : (h == 12 || h == 14) ? a : c;
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
static float perlin(V p) {
    int x = (int)std::floor(p.x), y = (int)std::floor(p.y), z = (int)std::floor(p.z);
    float a = p.x - x, b = p.y - y, c = p.z - z;
    auto f = [](float t) { return t * t * t * (t * (t * 6 - 15) + 10); };
    auto l = [](float a, float b, float t) { return a + (b - a) * t; };
    float u = f(a), v = f(b), w = f(c);
    return .982f * l(l(l(grad(x, y, z, a, b, c), grad(x + 1, y, z, a - 1, b, c), u),
                       l(grad(x, y + 1, z, a, b - 1, c), grad(x + 1, y + 1, z, a - 1, b - 1, c), u), v),
                     l(l(grad(x, y, z + 1, a, b, c - 1), grad(x + 1, y, z + 1, a - 1, b, c - 1), u),
                       l(grad(x, y + 1, z + 1, a, b - 1, c - 1), grad(x + 1, y + 1, z + 1, a - 1, b - 1, c - 1), u), v),
                     w);
}
static float cloudy(V p, int oct) {
    float a = 1, s = 0, t = 0;
    for (int k = 0; k <= oct; k++) {
        s += a * perlin(p);
        t += a;
        a *= .65f;
        p = p * 2.f;
    }
    return .5f * s / t + .5f;
}
static float cells(V p) {
    int x = (int)std::floor(p.x), y = (int)std::floor(p.y), z = (int)std::floor(p.z);
    float m = 9;
    for (int i = -1; i < 2; i++)
        for (int j = -1; j < 2; j++)
            for (int k = -1; k < 2; k++) {
                uint32_t h = hash((x + i) * 73856093u ^ hash((y + j) * 19349663u ^ hash((z + k) * 83492791u)));
                V q{x + i + (h & 1023) / 1023.f - p.x, y + j + ((h >> 10) & 1023) / 1023.f - p.y,
                    z + k + ((h >> 20) & 1023) / 1023.f - p.z};
                m = min(m, dot(q, q));
            }
    return std::sqrt(m);
}

/** 가장 가까운 두 씨앗까지 거리의 차이: 칸과 칸이 맞닿은 금에서 0 */
static float seams(V p) {
    int x = (int)std::floor(p.x), y = (int)std::floor(p.y), z = (int)std::floor(p.z);
    float m = 9, s = 9;
    for (int i = -1; i < 2; i++)
        for (int j = -1; j < 2; j++)
            for (int k = -1; k < 2; k++) {
                uint32_t h = hash((x + i) * 73856093u ^ hash((y + j) * 19349663u ^ hash((z + k) * 83492791u)));
                V q{x + i + (h & 1023) / 1023.f - p.x, y + j + ((h >> 10) & 1023) / 1023.f - p.y,
                    z + k + ((h >> 20) & 1023) / 1023.f - p.z};
                float d = dot(q, q);
                if (d < m) {
                    s = m;
                    m = d;
                } else if (d < s)
                    s = d;
            }
    return std::sqrt(s) - std::sqrt(m);
}

struct Mat {
    float col[3], dark[3];
    float rough, metal, noise, nscale;
    int kind, tex;
    float bump, shadow, lo, hi, squash, lit, vary, gloss;
    float glow[3];
    int oct;
    float under[3];
    float shine;
    float coat, coat_rough, coat_even, cover;
    float grain, grain_deep;
}; // kind 0 보통 1 유리 2 천 3 레이스 4 은박 5 살갗 6 짠 천 7 머리카락 8 비치는 천
struct Round {
    V n[3], c[3];
}; // 꼭짓점마다의 방향과 색(사람 몸처럼 둥글고 색이 번지는 것에만 붙는다)
struct Tri {
    V a, e1, e2;
    int m;
    float r, lamp, warm, side;
    int round = -1;
}; // round = -2면 털이나 실 한 토막: a에서 a+e1까지, 굵기는 r에서 lamp로  // r 비침(잎은 밝기), lamp 켜지는 때, warm 전구색, side 옆면
struct Box {
    V lo;
    int left;
    V hi;
    int n;
}; // n>0이면 잎: left부터 n장
struct Mesh {
    std::vector<Tri> T;
    std::vector<Box> B;
    std::vector<Round> R;
};
struct Copy {
    int mesh;
    float c, s, k;
    V at;
    float rnd;
}; // 같은 모양을 여러 곳에 심은 것: 돌린 각, 크기, 자리, 저마다의 무작위 수
struct Tex {
    int w, h;
    const uint8_t *c, *b;
    float x0, x1, z0, z1, wrap;
};
struct Lamp {
    V at, power;
};
struct Hit {
    float t;
    int copy;
    const Tri *tri;
};
struct Scene {
    std::vector<Mesh> G;
    std::vector<Copy> C;
    std::vector<Box> B;
    std::vector<Mat> M;
    std::vector<Tex> X;
    std::vector<Lamp> L;
    float srgb[256];
    float night = 0;
    V sun{0, 0, 1}, heat{0, 0, 0};
    float disc = 0;
    int ew, eh;
    const float *env;
    std::vector<float> row, colm;
    double esum;
    float turn;
} S;
// ---------- 상자 나무
static inline V least(V a, V b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
static inline V most(V a, V b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
struct Span {
    V l{1e30f, 1e30f, 1e30f}, h{-1e30f, -1e30f, -1e30f};
    void add(V a, V b) {
        l = least(l, a);
        h = most(h, b);
    }
    float area() {
        V d = h - l;
        return d.x < 0 ? 0 : d.x * d.y + d.y * d.z + d.z * d.x;
    }
};
/** 물건마다의 상자(it)를 나무로 묶는다. id = 나무 순서로 늘어놓은 물건 번호 */
static void build(const std::vector<Span> &it, std::vector<int> &id, std::vector<Box> &B, int leaf) {
    int n = it.size();
    std::vector<V> c(n);
    id.resize(n);
    for (int i = 0; i < n; i++) {
        c[i] = (it[i].l + it[i].h) * .5f;
        id[i] = i;
    }
    B.clear();
    B.push_back({});
    struct J {
        int node, a, b;
    };
    std::vector<J> st{{0, 0, n}};
    const int K = 16;
    while (!st.empty()) {
        J j = st.back();
        st.pop_back();
        Span g, cb;
        for (int i = j.a; i < j.b; i++) {
            int k = id[i];
            g.add(it[k].l, it[k].h);
            cb.add(c[k], c[k]);
        }
        B[j.node].lo = g.l;
        B[j.node].hi = g.h;
        int cnt = j.b - j.a, ax = -1, cut = 0;
        float best = 1e30f;
        if (cnt > 1)
            for (int a = 0; a < 3; a++) {
                float l = (&cb.l.x)[a], w = (&cb.h.x)[a] - l;
                if (w < 1e-6f) continue;
                Span b[K];
                int q[K] = {};
                for (int i = j.a; i < j.b; i++) {
                    int k = id[i], z = min(K - 1, (int)(((&c[k].x)[a] - l) / w * K));
                    b[z].add(it[k].l, it[k].h);
                    q[z]++;
                }
                float R[K];
                Span r;
                int m = 0;
                for (int i = K - 1; i > 0; i--) {
                    if (q[i]) r.add(b[i].l, b[i].h);
                    m += q[i];
                    R[i] = r.area() * m;
                }
                Span L;
                m = 0;
                for (int i = 0; i < K - 1; i++) {
                    if (q[i]) L.add(b[i].l, b[i].h);
                    m += q[i];
                    if (!m || m == cnt) continue;
                    float s = L.area() * m + R[i + 1];
                    if (s < best) best = s, ax = a, cut = i;
                }
            }
        if (cnt <= 1 || (cnt <= leaf && best >= g.area() * (cnt - 1)) || (ax < 0 && cnt <= 8)) {
            B[j.node].left = j.a;
            B[j.node].n = cnt;
            continue;
        }
        int mid;
        if (ax < 0)
            mid = (j.a + j.b) / 2;
        else {
            float l = (&cb.l.x)[ax], w = (&cb.h.x)[ax] - l;
            mid = std::partition(&id[j.a], &id[0] + j.b,
                                 [&](int k) { return min(K - 1, (int)(((&c[k].x)[ax] - l) / w * K)) <= cut; }) -
                  &id[0];
        }
        int L = B.size();
        B[j.node].left = L;
        B[j.node].n = 0;
        B.push_back({});
        B.push_back({});
        st.push_back({L, j.a, mid});
        st.push_back({L + 1, mid, j.b});
    }
}
static void pack(Mesh &g) {
    int n = g.T.size();
    std::vector<Span> it(n);
    std::vector<int> id;
    for (int i = 0; i < n; i++) {
        Tri &t = g.T[i];
        if (t.round == -2) {
            V k{t.r, t.r, t.r}, l{t.lamp, t.lamp, t.lamp}, b = t.a + t.e1;
            it[i].add(t.a - k, t.a + k);
            it[i].add(b - l, b + l);
            continue;
        }
        it[i].add(t.a, t.a);
        it[i].add(t.a + t.e1, t.a + t.e1);
        it[i].add(t.a + t.e2, t.a + t.e2);
    }
    build(it, id, g.B, 4);
    std::vector<Tri> q(n);
    for (int i = 0; i < n; i++) q[i] = g.T[id[i]];
    g.T.swap(q);
}
static inline V spin(const Copy &c, V p) { return {c.c * p.x - c.s * p.y, c.s * p.x + c.c * p.y, p.z}; }
static inline V back(const Copy &c, V p) { return {c.c * p.x + c.s * p.y, -c.s * p.x + c.c * p.y, p.z}; }
static void place() {
    int n = S.C.size();
    std::vector<Span> it(n);
    std::vector<int> id;
    for (int i = 0; i < n; i++) {
        const Copy &c = S.C[i];
        const Box &b = S.G[c.mesh].B[0];
        for (int k = 0; k < 8; k++) {
            V p = spin(c, V{k & 1 ? b.hi.x : b.lo.x, k & 2 ? b.hi.y : b.lo.y, k & 4 ? b.hi.z : b.lo.z} * c.k) + c.at;
            it[i].add(p, p);
        }
    }
    build(it, id, S.B, 1);
    std::vector<Copy> q(n);
    for (int i = 0; i < n; i++) q[i] = S.C[id[i]];
    S.C.swap(q);
}
// 상자 하나를 세 축 한꺼번에 재는 네 칸짜리 셈. 인텔은 SSE, 애플 칩은 NEON을 쓴다
#if defined(__aarch64__) || defined(__arm64__)
typedef float32x4_t F4;
static inline F4 load4(const float *p) { return vld1q_f32(p); }
static inline void store4(float *p, F4 v) { vst1q_f32(p, v); }
static inline F4 slab(F4 p, F4 o, F4 k) { return vmulq_f32(vsubq_f32(p, o), k); }
static inline F4 min4(F4 a, F4 b) { return vminq_f32(a, b); }
static inline F4 max4(F4 a, F4 b) { return vmaxq_f32(a, b); }
#else
typedef __m128 F4;
static inline F4 load4(const float *p) { return _mm_loadu_ps(p); }
static inline void store4(float *p, F4 v) { _mm_storeu_ps(p, v); }
static inline F4 slab(F4 p, F4 o, F4 k) { return _mm_mul_ps(_mm_sub_ps(p, o), k); }
static inline F4 min4(F4 a, F4 b) { return _mm_min_ps(a, b); }
static inline F4 max4(F4 a, F4 b) { return _mm_max_ps(a, b); }
#endif
struct Ray {
    V o, d;
    F4 from, inv;
    Ray(V o_, V d_) : o(o_), d(d_) {
        auto f = [](float v) { return 1 / (std::fabs(v) < 1e-9f ? std::copysign(1e-9f, v) : v); };
        float a[4] = {o.x, o.y, o.z, 0}, b[4] = {f(d.x), f(d.y), f(d.z), 0};
        from = load4(a);
        inv = load4(b);
    }
};
static inline float enter(const Ray &r, const Box &b, float far_) {
    F4 l = slab(load4(&b.lo.x), r.from, r.inv), h = slab(load4(&b.hi.x), r.from, r.inv);
    float p[4], q[4];
    store4(p, min4(l, h));
    store4(q, max4(l, h));
    float n = max(max(p[0], p[1]), max(p[2], 0.f)), f = min(min(q[0], q[1]), min(q[2], far_));
    return n <= f ? n : 1e30f;
}
static inline bool strand(const Ray &r, const Tri &t, float &d) {
    float ll = dot(t.e1, t.e1);
    if (ll < 1e-20f) return false;
    float vv = dot(r.d, r.d);
    V w = t.a - r.o;
    float near = dot(w, r.d) / vv;
    V o = r.o + r.d * near - t.a; // 가까운 곳으로 옮겨 셈해야 가는 털도 정확하다
    float da = dot(r.d, t.e1) / ll, oa = dot(o, t.e1) / ll;
    V p = r.d - t.e1 * da, q = o - t.e1 * oa;
    float A = dot(p, p), B = dot(p, q), C = dot(q, q);
    if (A < 1e-12f * vv) return false;
    float s = min(max(oa - B / A * da, 0.f), 1.f), R = t.r + (t.lamp - t.r) * s, D = B * B - A * (C - R * R);
    if (D <= 0) return false;
    D = std::sqrt(D);
    float over = R * R / ll;
    for (int k = 0; k < 2; k++) {
        float z = (k ? D - B : -B - D) / A, h = oa + z * da;
        z += near;
        if (z < 1e-5f || z >= d) continue;
        if (h < 0 ? h * h > over : h > 1 && (h - 1) * (h - 1) > over) continue;
        d = z;
        return true;
    }
    return false;
}
static inline bool cut(const Ray &r, const Tri &t, float &d) {
    if (t.round == -2) return strand(r, t, d);
    V p = cross(r.d, t.e2);
    float det = dot(t.e1, p);
    if (std::fabs(det) < 1e-12f) return false;
    float k = 1 / det;
    V s = r.o - t.a;
    float u = dot(s, p) * k;
    if (u < 0 || u > 1) return false;
    V q = cross(s, t.e1);
    float v = dot(r.d, q) * k;
    if (v < 0 || u + v > 1) return false;
    float z = dot(t.e2, q) * k;
    if (z < 1e-5f || z >= d) return false;
    d = z;
    return true;
}
template <class F> static bool walk(const std::vector<Box> &B, const Ray &r, float &far_, F leaf) {
    int st[64], n = 0, k = 0;
    if (enter(r, B[0], far_) > 1e29f) return false;
    for (;;) {
        const Box &b = B[k];
        if (b.n) {
            for (int i = b.left; i < b.left + b.n; i++)
                if (leaf(i)) return true;
        } else {
            int a = b.left, c = a + 1;
            float x = enter(r, B[a], far_), y = enter(r, B[c], far_);
            if (x > y) {
                std::swap(x, y);
                std::swap(a, c);
            }
            if (x < 1e29f) {
                if (y < 1e29f) st[n++] = c;
                k = a;
                continue;
            }
        }
        if (!n) return false;
        k = st[--n];
    }
}
/** 심은 자리마다 빛줄기를 그 모양의 좌표로 옮겨 삼각형까지 내려간다 */
template <class F> static void sweep(const Ray &r, float &far_, F leaf) {
    walk(S.B, r, far_, [&](int i) {
        const Copy &c = S.C[i];
        const Mesh &g = S.G[c.mesh];
        float k = 1 / c.k;
        Ray q(back(c, r.o - c.at) * k, back(c, r.d) * k);
        return walk(g.B, q, far_, [&](int j) { return leaf(q, i, g.T[j]); });
    });
}
static Hit nearest(const Ray &r) {
    Hit h{1e30f, -1, nullptr};
    sweep(r, h.t, [&](const Ray &q, int i, const Tri &t) {
        if (cut(q, t, h.t)) {
            h.copy = i;
            h.tri = &t;
        }
        return false;
    });
    return h;
}
static float lace(V p) { return .75f - .5f * min(max((cells(p * 22.f) - .25f) / .25f, 0.f), 1.f); } // 실이 있는 비율
/** 비치는 천(kind 8)에서 실이 가리는 몫. cover = 똑바로 볼 때. 비스듬히 볼수록 실이 겹쳐 짙어진다. c = 겉의 방향과 시선이 이루는 각의 cos */
static inline float veil(float cover, float c) { return 1 - std::pow(1 - cover, 1 / max(std::fabs(c), .04f)); }
static const V TINT{.83f, .87f, .86f}, SHEEN{.92f, .96f, 1.f};
/** 빛까지 가는 길에 남는 빛(유리와 레이스는 일부를 통과시킨다) */
static V clear(const Ray &r, float far_ = 1e30f) {
    V w{1, 1, 1};
    sweep(r, far_, [&](const Ray &q, int, const Tri &t) {
        float d = far_;
        if (!cut(q, t, d)) return false;
        const Mat &m = S.M[t.m];
        if (m.kind == 1) {
            if (m.shadow) w = w * TINT * (1 - t.r);
            return false;
        }
        if (m.kind == 3) {
            w = w * (1 - lace(r.o + r.d * d));
            return false;
        }
        if (m.kind == 8 && t.round != -2) {
            w = w * (1 - veil(m.cover, dot(unit(cross(t.e1, t.e2)), unit(q.d))));
            return big(w) < 1e-4f;
        }
        w = {0, 0, 0};
        return true;
    });
    return w;
}
// ---------- 하늘
static inline V sky(V d, float *pdf = nullptr) {
    float u = .5f - (std::atan2(d.y, d.x) + S.turn) / (2 * PI);
    u -= std::floor(u);
    float th = std::acos(min(max(d.z, -1.f), 1.f));
    int x = min((int)(u * S.ew), S.ew - 1), y = min((int)(th / PI * S.eh), S.eh - 1);
    const float *p = S.env + 3 * (y * (size_t)S.ew + x);
    V c{p[0], p[1], p[2]};
    if (pdf) *pdf = (lum(c) + 1e-4f) / S.esum * S.ew * S.eh / (2 * PI * PI);
    return c;
}
static void skyprep() {
    S.row.assign(S.eh + 1, 0);
    S.colm.assign((size_t)S.eh * (S.ew + 1), 0);
    double tot = 0;
    std::vector<double> R(S.eh);
    for (int y = 0; y < S.eh; y++) {
        double s = std::sin((y + .5) * PI / S.eh), a = 0;
        float *c = &S.colm[(size_t)y * (S.ew + 1)];
        for (int x = 0; x < S.ew; x++) {
            const float *p = S.env + 3 * ((size_t)y * S.ew + x);
            a += lum({p[0], p[1], p[2]}) + 1e-4;
            c[x + 1] = a;
        }
        for (int x = 1; x <= S.ew; x++) c[x] /= a;
        R[y] = a * s;
        tot += a * s;
    }
    double a = 0;
    for (int y = 0; y < S.eh; y++) {
        a += R[y];
        S.row[y + 1] = a / tot;
    }
    S.esum = tot;
}
static V picksky(float a, float b, V &c, float &pdf) {
    int y = min((int)(std::upper_bound(S.row.begin(), S.row.end(), a) - S.row.begin()) - 1, S.eh - 1);
    float fy = (a - S.row[y]) / max(S.row[y + 1] - S.row[y], 1e-12f);
    const float *q = &S.colm[(size_t)y * (S.ew + 1)];
    int x = min((int)(std::upper_bound(q, q + S.ew + 1, b) - q) - 1, S.ew - 1);
    float fx = (b - q[x]) / max(q[x + 1] - q[x], 1e-12f);
    float th = (y + min(fy, .999f)) * PI / S.eh, ph = (.5f - (x + min(fx, .999f)) / S.ew) * 2 * PI - S.turn, s = std::sin(th);
    V d{s * std::cos(ph), s * std::sin(ph), std::cos(th)};
    const float *p = S.env + 3 * ((size_t)y * S.ew + x);
    c = {p[0], p[1], p[2]};
    pdf = (lum(c) + 1e-4f) / S.esum * S.ew * S.eh / (2 * PI * PI);
    return d;
}
// ---------- 그려 둔 앞면 그림
static inline void paint(const Tex &T, float px, float lz, V &c, float &gx, float &gz) {
    float u = (px - T.x0) / (T.x1 - T.x0) * T.w - .5f, v = (T.z1 - lz) / (T.z1 - T.z0) * T.h - .5f;
    auto X = [&](int i) { return min(max(i, 0), T.w - 1); };
    auto Y = [&](int i) { return min(max(i, 0), T.h - 1); };
    int x = (int)std::floor(u), y = (int)std::floor(v);
    float a = u - x, b = v - y;
    auto C = [&](int i, int j) {
        const uint8_t *q = T.c + 3 * ((size_t)Y(j) * T.w + X(i));
        return V{S.srgb[q[0]], S.srgb[q[1]], S.srgb[q[2]]};
    };
    c = mix(mix(C(x, y), C(x + 1, y), a), mix(C(x, y + 1), C(x + 1, y + 1), a), b);
    auto H = [&](float uu, float vv) {
        int i = (int)std::floor(uu), j = (int)std::floor(vv);
        float s = uu - i, t = vv - j;
        auto q = [&](int m, int n) { return (float)T.b[(size_t)Y(n) * T.w + X(m)]; };
        return ((q(i, j) * (1 - s) + q(i + 1, j) * s) * (1 - t) + (q(i, j + 1) * (1 - s) + q(i + 1, j + 1) * s) * t) / 255.f;
    };
    float m = (T.x1 - T.x0) / T.w;
    gx = (H(u + .9f, v) - H(u - .9f, v)) / (1.8f * m);
    gz = (H(u, v - .9f) - H(u, v + .9f)) / (1.8f * m);
}
// ---------- 반짝임(GGX)
static float D(float c, float a) {
    float k = c * c * (a * a - 1) + 1;
    return a * a / (PI * k * k);
}
static float G1(float c, float a) { return 2 * c / (c + std::sqrt(a * a + (1 - a * a) * c * c)); }
static V half(V v, V n, float a, float r1, float r2) {
    V x, y;
    axes(n, x, y);
    V l{dot(v, x), dot(v, y), dot(v, n)}, h = unit({a * l.x, a * l.y, l.z});
    float q = h.x * h.x + h.y * h.y;
    V t1 = q > 1e-10f ? V{-h.y, h.x, 0} * (1 / std::sqrt(q)) : V{1, 0, 0}, t2 = cross(h, t1);
    float r = std::sqrt(r1), p = 2 * PI * r2, a1 = r * std::cos(p), a2 = r * std::sin(p), s = .5f * (1 + h.z);
    a2 = (1 - s) * std::sqrt(max(0.f, 1 - a1 * a1)) + s * a2;
    V m = t1 * a1 + t2 * a2 + h * std::sqrt(max(0.f, 1 - a1 * a1 - a2 * a2));
    m = unit({a * m.x, a * m.y, max(1e-6f, m.z)});
    return x * m.x + y * m.y + n * m.z;
}
static V around(V n, float a, float b) {
    V x, y;
    axes(n, x, y);
    float r = std::sqrt(a), p = 2 * PI * b;
    return unit(x * (r * std::cos(p)) + y * (r * std::sin(p)) + n * std::sqrt(max(0.f, 1 - a)));
}

/** 둥근 몸: 꼭짓점 셋의 방향을 이어 그 자리의 방향을 구하고, 자리도 둥근 면 위로 살짝 옮긴다(각진 그늘이 비치지 않게) */
static V bend(const Tri &t, const Copy &cp, V &p, V &tone) {
    const Round &g = S.G[cp.mesh].R[t.round];
    V at = back(cp, p - cp.at) * (1 / cp.k), q = at - t.a;
    float aa = dot(t.e1, t.e1), ab = dot(t.e1, t.e2), bb = dot(t.e2, t.e2), qa = dot(q, t.e1), qb = dot(q, t.e2),
          k = 1 / (aa * bb - ab * ab), y = (bb * qa - ab * qb) * k, z = (aa * qb - ab * qa) * k, x = 1 - y - z;
    V e[3] = {t.a, t.a + t.e1, t.a + t.e2}, up{0, 0, 0};
    float w[3] = {x, y, z};
    for (int i = 0; i < 3; i++) {
        V m = g.n[i];
        float h = dot(at - e[i], m);
        if (h < 0) up = up - m * (h * w[i]);
    }
    p = spin(cp, at + up) * cp.k + cp.at;
    tone = g.c[0] * x + g.c[1] * y + g.c[2] * z;
    return unit(spin(cp, g.n[0] * x + g.n[1] * y + g.n[2] * z));
}

/** 살결의 높낮이(m). 엇갈린 잔금이 작은 판을 나누고(실측 깊이 0.03~0.06mm), 그 위에 모공(지름 0.2~0.4mm)과 완만한 굴곡이 있다.
 * pore, line = 자리마다 모공과 잔금이 도드라진 정도(0~1). dent = 파인 정도(때와 그늘이 끼어 조금 어둡다) */
static float skin(V q, float pore, float line, float *dent = nullptr) {
    V w = q + V{perlin(q * 300.f), perlin(q * 300.f + V{9, 2, 5}), perlin(q * 300.f + V{4, 8, 1})} * 9e-4f;
    float a = seams(w * 760.f), b = seams(w * 1650.f + V{3, 1, 7}), f = cells(w * (1050.f - 200.f * pore)),
          k = max(0.f, 1 - f * f / (.10f + .14f * pore));
    float net = std::exp(-a * a * 90) * .75f + std::exp(-b * b * 60) * .35f, hole = k * k;
    if (dent) *dent = min(1.f, net * line * .45f + hole * pore);
    return -net * line * 8e-5f - hole * pore * 3e-4f + perlin(q * 330.f) * 1.1e-4f * (.5f + pore) + perlin(q * 130.f) * 2.2e-4f +
           perlin(q * 3100.f) * 9e-6f;
}
static V relief(const Tri &t, const Copy &cp, V p, V n, float k, float *dent = nullptr) {
    V x, y, q = back(cp, p - cp.at), N = back(cp, n);
    axes(N, x, y);
    const float e = 6e-5f;
    float h = skin(q, t.lamp, t.warm, dent), a = skin(q + x * e, t.lamp, t.warm) - h, b = skin(q + y * e, t.lamp, t.warm) - h;
    return unit(n - spin(cp, x * a + y * b) * (k / e));
}
/** 가죽 겉의 높낮이(1 = 결의 깊이). q = 결 하나의 크기로 나눈 자리. 엇갈린 잔금이 고르지 않은 알갱이를 나누고, 그 밑에 알갱이 여럿 크기의 완만한 굴곡이 있다 */
static float hide(V q) {
    V w = q + V{perlin(q * .7f), perlin(q * .7f + V{9, 2, 5}), perlin(q * .7f + V{4, 8, 1})} * .6f;
    float a = seams(w), b = seams(w * 2.1f + V{3, 1, 7});
    return -.7f * std::exp(-a * a * 30) - .3f * std::exp(-b * b * 22) + 1.6f * perlin(q * .23f) + .8f * perlin(q * .5f + V{7, 7, 2});
}
static V around_strand(const Tri &t, const Copy &cp, V p) {
    V q = back(cp, p - cp.at) * (1 / cp.k) - t.a;
    return unit(spin(cp, q - t.e1 * (dot(q, t.e1) / dot(t.e1, t.e1))));
}
/** 짠 천의 결. u, v = 천 위의 자리(m), how = 1 평직 2 능직 3 수자직 4 편직, size = 실 사이(m).
 * (su, sv) = 실의 둥근 등 때문에 면이 기운 정도, warp = 날실이 위에 있으면 1, deep = 실 사이 골의 깊이(0~1) */
struct Weave {
    float su, sv, warp, deep, tone;
};
static Weave weave(float u, float v, int how, float size) {
    u /= size, v /= size;
    if (how == 4) { // 코마다 두 가닥이 V 꼴로 선다
        v *= 1.25f;
        float i = std::floor(u), x = u - i - .5f, side = x < 0 ? -1.f : 1.f, k = std::fabs(x), w = v - k * 1.5f, j = std::floor(w),
              a = (k - .25f) * 4, b = (w - j) * 2 - 1, r = min(1.f, max(a * a, b * b));
        float ply = std::sin((a * 1.2f + b * 2.2f) * 5.f) * .16f;
        return {side * (a * .8f - ply), b * .9f + ply, 1, r * r, (hash((uint32_t)(int)i * 7919u ^ (uint32_t)(int)j) & 255) / 255.f};
    }
    int i = (int)std::floor(u), j = (int)std::floor(v);
    auto up = [&](int i, int j) {
        auto m = [](int a, int b) { return ((a % b) + b) % b; };
        return how == 1 ? m(i + j, 2) == 0 : how == 2 ? m(i - j, 4) != 0 : m(i * 3 + j, 8) != 0;
    };
    float a = (u - i) * 2 - 1, b = (v - j) * 2 - 1;
    bool w = up(i, j);
    if (!w) std::swap(a, b);
    int s = b > 0 ? 1 : -1;
    bool dive = w ? !up(i, j + s) : up(i + s, j); // 실이 이웃 실 밑으로 들어가는 쪽
    float along = dive ? b * std::fabs(b) * .8f : 0, ply = std::sin((a + b * 1.4f + (w ? j : i) * 2.8f) * 6.f) * .12f,
          across = a * .75f + ply, deep = min(1.f, a * a * a * a + (dive ? b * b * b * b : 0));
    float tone = (hash((uint32_t)((w ? i : j) * 2 + w) * 2654435761u) & 255) / 255.f;
    return w ? Weave{across, along, 1, deep, tone} : Weave{along, across, 0, deep, tone};
}
/** 머리카락 한 올(kind 7)이 빛을 퍼뜨리는 셈: 겉에서 튀는 빛, 뚫고 나가는 빛, 속에서 한 번 튀어 나오는 빛, 나머지.
 * 바탕 = Marschner 외 2003, Chiang 외 2016. x = 올이 뻗은 쪽, z = 보는 쪽, h = 올의 한가운데에서 비켜 맞은 정도(-1~1) */
struct Fibre {
    V x, y, z;
    float so, co, go, gt, s, var[4], so_[3], co_[3];
    V A[4];
    float P[4];
    static float bessel(float x) {
        float v = 0, t = 1;
        for (int i = 0; i < 10; i++) {
            v += t;
            t *= x * x / (4 * (i + 1.f) * (i + 1.f));
        }
        return v;
    }
    static float along(float si, float ci, float so, float co, float v) {
        float a = ci * co / v, b = si * so / v;
        if (v <= .1f) {
            float l = a > 12 ? a + .5f * (-std::log(2 * PI) + std::log(1 / a) + 1 / (8 * a)) : std::log(bessel(a));
            return std::exp(l - b - 1 / v + .6931f + std::log(1 / (2 * v)));
        }
        return std::exp(-b) * bessel(a) / (std::sinh(1 / v) * 2 * v);
    }
    static float cdf(float x, float s) { return 1 / (1 + std::exp(-x / s)); }
    float round(float phi, int p) const {
        float d = phi - (2 * p * gt - 2 * go + p * PI);
        d = std::remainder(d, 2 * PI);
        float e = std::exp(-std::fabs(d) / s);
        return e / (s * (1 + e) * (1 + e)) / (cdf(PI, s) - cdf(-PI, s));
    }
    Fibre() {}
    Fibre(V t, V n, V v, V col, float rough) {
        x = t;
        so = min(max(dot(v, x), -.9999f), .9999f);
        co = std::sqrt(1 - so * so);
        z = unit(v - x * so);
        y = cross(x, z);
        float h = min(max(-dot(n, y), -.999f), .999f);
        go = std::asin(h);
        const float eta = 1.55f, bm = rough, bn = .3f;
        float st = so / eta, ct = std::sqrt(1 - st * st), ep = std::sqrt(eta * eta - so * so) / co, sg = h / ep, cg = std::sqrt(1 - sg * sg);
        gt = std::asin(sg);
        const float den = 5.969f - .215f * bn + 2.532f * bn * bn - 10.73f * bn * bn * bn + 5.574f * bn * bn * bn * bn + .245f * bn * bn * bn * bn * bn;
        auto sig = [&](float c) { float l = std::log(max(c, .001f)) / den; return l * l; };
        float len = 2 * cg / ct;
        V T{std::exp(-sig(col.x) * len), std::exp(-sig(col.y) * len), std::exp(-sig(col.z) * len)};
        float c0 = co * std::sqrt(1 - h * h), r0 = .0465f, f = r0 + (1 - r0) * std::pow(1 - c0, 5.f);
        A[0] = {f, f, f};
        A[1] = T * ((1 - f) * (1 - f));
        A[2] = A[1] * T * f;
        auto rest = [&](float a, float t) { return a * f * t / max(1 - f * t, 1e-3f); };
        A[3] = {rest(A[2].x, T.x), rest(A[2].y, T.y), rest(A[2].z, T.z)};
        float tot = 0;
        for (int i = 0; i < 4; i++) tot += P[i] = lum(A[i]);
        for (float &q : P) q /= tot;
        var[0] = .726f * bm + .812f * bm * bm + 3.7f * std::pow(bm, 20.f);
        var[0] *= var[0];
        var[1] = .25f * var[0];
        var[2] = var[3] = 4 * var[0];
        s = .626657f * (.265f * bn + 1.194f * bn * bn + 5.372f * std::pow(bn, 22.f));
        // 겉 비늘이 뿌리 쪽으로 기운 만큼(2.5도) 반짝임의 자리가 옮는다
        const float al[3] = {2 * .0436f, -.0436f, -4 * .0436f};
        for (int i = 0; i < 3; i++) {
            so_[i] = so * std::cos(al[i]) - co * std::sin(al[i]);
            co_[i] = std::fabs(co * std::cos(al[i]) + so * std::sin(al[i]));
        }
    }
    V eval(V l, float &pdf) const {
        float si = min(max(dot(l, x), -.9999f), .9999f), ci = std::sqrt(1 - si * si), phi = std::atan2(dot(l, y), dot(l, z));
        V f{0, 0, 0};
        pdf = 0;
        for (int p = 0; p < 4; p++) {
            float m = p < 3 ? along(si, ci, so_[p], co_[p], var[p]) * round(phi, p) : along(si, ci, so, co, var[3]) / (2 * PI);
            f = f + A[p] * m;
            pdf += P[p] * m;
        }
        return f;
    }
    V pick(float u, float r1, float r2, float r3) const {
        int p = 0;
        while (p < 3 && u >= P[p]) u -= P[p++];
        float a = p < 3 ? so_[p] : so, c = p < 3 ? co_[p] : co, v = var[p];
        float k = 1 + v * std::log(max(r1, 1e-5f) + (1 - r1) * std::exp(-2 / v)), q = std::sqrt(max(0.f, 1 - k * k)) * std::cos(2 * PI * r2);
        float si = min(max(-k * a + q * c, -.9999f), .9999f), ci = std::sqrt(1 - si * si), phi = 2 * PI * r3;
        if (p < 3) {
            float lo = cdf(-PI, s), t = lo + r3 * (cdf(PI, s) - lo);
            phi = 2 * p * gt - 2 * go + p * PI + min(max(-s * std::log(1 / min(max(t, 1e-6f), .999999f) - 1), -PI), PI);
        }
        return x * si + z * (ci * std::cos(phi)) + y * (ci * std::sin(phi));
    }
};
struct Out {
    V c;
    float a;
    V alb, n;
    float far;
};
static Out trace(V o, V d, Rnd &R, int depth) {
    Out out{{0, 0, 0}, 1, {0, 0, 0}, {0, 0, 0}, 1e6f};
    float run = 0;
    V w{1, 1, 1};
    float pb = 0;
    bool spec = true, soft = false, seen = false, glint = false;
    int pass = 0;
    for (int b = 0; b <= depth;) {
        Ray r(o, d);
        Hit h = nearest(r);
        if (!h.tri) {
            if (b == 0 && !soft && spec && pb == 0) {
                if (pass == 0)
                    out.a = 0;
                else
                    out.c = out.c + sky(d) * w;
                return out;
            }
            float pl;
            V c = sky(d, &pl);
            if (spec && !glint && S.disc > 0 && dot(d, S.sun) > std::cos(S.disc)) {
                V e = S.heat * (1 / (PI * S.disc * S.disc));
                float g = big(e);
                c = c + e * min(1.f, 60.f / g);
            }
            float k = spec ? 1 : pb * pb / (pb * pb + pl * pl);
            c = c * w * k;
            if (b > 0) {
                float m = big(c);
                if (m > 6) c = c * (6 / m);
            }
            out.c = out.c + c;
            return out;
        }
        const Tri &t = *h.tri;
        const Copy &cp = S.C[h.copy];
        const Mat &m = S.M[t.m];
        V p = o + d * h.t, ng = t.round == -2 ? around_strand(t, cp, p) : unit(spin(cp, cross(t.e1, t.e2)));
        const float gap =
            (m.kind == 1 && t.round >= 0 ? 2e-5f : 2e-4f) +
            (m.kind == 1 && t.round >= 0 ? 6e-7f : 1.5e-6f) * max(std::fabs(p.x), max(std::fabs(p.y), std::fabs(p.z)));
        run += h.t;
        if (out.far > 9e5f) out.far = run;
        if (dot(ng, d) > 0) ng = ng * -1.f;
        V n = ng, v = d * -1.f;
        float r1, r2;
        if (m.kind == 1) {
            if (t.round >= 0) {
                V k = p, tone;
                n = bend(t, cp, k, tone);
                if (dot(n, ng) < 0) n = n * -1.f;
                if (dot(n, v) < .02f) n = ng;
            }
            bool go = soft;
            // 둥근 유리에 맺히는 해(눈동자의 반짝임)는 튀는 빛줄기로는 거의 못 맞히므로 바로 셈한다
            if (!soft && t.round >= 0 && S.disc > 0) {
                glint = true;
                V hh = unit(S.sun + v);
                float a = .02f, nl = dot(n, S.sun), nv = dot(n, v);
                if (nl > 0 && nv > 0) {
                    float D_ = D(max(dot(n, hh), 0.f), a);
                    if (D_ > .01f) {
                        V k = clear(Ray(p + ng * gap, S.sun));
                        V c = w * S.heat * k * ((t.r + (1 - t.r) * std::pow(1 - max(dot(v, hh), 0.f), 5.f)) * D_ / (4 * nv));
                        float mx = big(c);
                        if (mx > 400) c = c * (400 / mx);
                        out.c = out.c + c;
                    }
                }
            }
            if (!go) {
                float f = t.r;
                if (t.round >= 0) f += (1 - f) * std::pow(1 - max(dot(n, v), 0.f), 5.f);
                go = R.one() >= f;
            } else
                w = w * (1 - t.r);
            if (go) {
                w = w * TINT;
                o = p - ng * gap;
                if (++pass > 12) return out;
                continue;
            }
            if (m.bump > 0) {
                auto f = [&](V q) { return cloudy(q * 1.3f, 2); };
                float e = .05f, c0 = f(p);
                V g{(f({p.x + e, p.y, p.z}) - c0) / e, (f({p.x, p.y + e, p.z}) - c0) / e, (f({p.x, p.y, p.z + e}) - c0) / e};
                g = (g - n * dot(g, n)) * m.bump;
                n = unit(n - g);
            }
            R.two(r1, r2);
            float a = m.gloss * m.gloss;
            V hh = half(v, n, a, r1, r2);
            V l = hh * (2 * dot(v, hh)) - v;
            if (dot(l, ng) <= 0) return out;
            w = w * SHEEN * G1(max(dot(n, l), 1e-4f), a);
            if (!seen) {
                seen = true;
                out.alb = out.alb + SHEEN;
                out.n = ng;
            }
            o = p + ng * gap;
            d = l;
            spec = true;
            pb = 1;
            b++;
            continue;
        }
        if (m.kind == 3) {
            float k = lace(p);
            if (R.one() >= k) {
                o = p - ng * gap;
                if (++pass > 12) return out;
                continue;
            }
        }
        if (m.kind == 8 && t.round != -2) {
            V k = p, tone, g = t.round >= 0 ? bend(t, cp, k, tone) : ng;
            if (R.one() >= veil(m.cover, dot(g, v))) {
                o = p - ng * gap;
                if (++pass > 12) return out;
                continue;
            }
        }
        V col{m.col[0], m.col[1], m.col[2]};
        if (t.round >= 0) {
            V tone;
            n = bend(t, cp, p, tone);
            if (m.kind == 6) { // 꼭짓점 색 자리에 천 위의 자리(m)가 들어 있다
                const Round &g = S.G[cp.mesh].R[t.round];
                V a = g.c[1] - g.c[0], b = g.c[2] - g.c[0];
                float k = a.x * b.y - a.y * b.x;
                bool back = dot(n, v) < 0;
                if (std::fabs(k) > 1e-14f && !soft) {
                    V U = unit(spin(cp, (t.e1 * b.y - t.e2 * a.y) * (1 / k))), W = unit(spin(cp, (t.e2 * a.x - t.e1 * b.x) * (1 / k)));
                    if (back) n = n * -1.f;
                    Weave q = weave(tone.x, tone.y, m.oct, m.nscale);
                    V thread = mix({m.dark[0], m.dark[1], m.dark[2]}, col, back ? 1 - q.warp : q.warp);
                    // 셋째 값 = 물 빠짐(0보다 크면 닳은 정도, 작으면 덜 바랜 솔기 그늘). 실의 등부터 바랜다
                    float fade = min(max(tone.z, 0.f), 1.5f) * (1 - .6f * q.deep) * (.75f + .5f * q.tone);
                    thread = mix(thread, V{.36f, .43f, .52f}, min(.9f, fade)) * (1 + max(-.8f, min(0.f, tone.z)));
                    float worn = m.noise * (perlin(V{tone.x * (q.warp > 0 ? 900.f : 60.f), tone.y * (q.warp > 0 ? 60.f : 900.f), 3}) + (q.tone - .5f));
                    col = thread * (1 + worn) * (1 - .75f * q.deep);
                    n = unit(n + U * (q.su * m.bump) + W * (q.sv * m.bump));
                    if (m.vary > 0) { // 고르지 않은 실: 굵기가 제각각인 날실, 비스듬한 능선, 군데군데 비치는 씨실
                        float x = tone.x + perlin(V{tone.x * 90.f, tone.y * 45.f, 9}) * .0011f, y = tone.y, wear = min(1.f, max(0.f, tone.z));
                        float a = perlin(V{x * 1350.f, y * 300.f, 1}), b = perlin(V{(x + y * .7f) * 820.f, (y - x * .7f) * 330.f, 5}),
                              c = perlin(V{x * 260.f, y * 100.f, 7}), e = perlin(V{x * 700.f, y * 120.f, 11}), g = 1.0f * a + .9f * b + .5f * c + .55f * e;
                        float pale = max(0.f, g - .22f) * m.vary;
                        col = col * max(.25f, 1 + 1.15f * m.vary * g);
                        col = mix(col, V{.33f, .40f, .50f}, min(.6f, pale * (.13f + .62f * wear)));
                        n = unit(n + U * (m.vary * .42f * (perlin(V{x * 820.f, y * 300.f, 21}) + .6f * perlin(V{x * 300.f, y * 190.f, 23}))) +
                                 W * (m.vary * .42f * (perlin(V{x * 520.f, y * 430.f, 25}) + .6f * perlin(V{x * 210.f, y * 230.f, 27}))));
                    }
                }
            } else
                col = col * tone;
            if (dot(n, ng) < 0) n = n * -1.f;
            if (dot(n, v) < .02f) n = unit(n + v * (.02f - dot(n, v)));
        }
        const V even = n; // 잔 요철을 넣기 전의 방향
        // 둥근 몸의 잔 요철. 몸에 붙은 자리(m)로 셈해 움직여도 미끄러지지 않는다
        if (m.kind == 5 && m.bump > 0 && t.round >= 0 && !soft) {
            float dent;
            n = relief(t, cp, p, n, m.bump, &dent);
            col = col * V{1 - .35f * dent, 1 - .55f * dent, 1 - .6f * dent};
            if (dot(n, v) < .02f) n = unit(n + v * (.02f - dot(n, v)));
        } else if (m.bump > 0 && m.kind != 6 && m.tex < 0 && t.round >= 0 && !soft) {
            V q = back(cp, p - cp.at);
            auto f = [&](V a) { return cloudy(a * m.nscale, m.oct); };
            float e = .25f / m.nscale, c0 = f(q);
            V g{f({q.x + e, q.y, q.z}) - c0, f({q.x, q.y + e, q.z}) - c0, f({q.x, q.y, q.z + e}) - c0};
            g = spin(cp, g * (m.bump / e));
            g = g - n * dot(g, n);
            n = unit(n - g);
            if (dot(n, v) < .02f) n = unit(n + v * (.02f - dot(n, v)));
        }
        if (m.grain > 0 && t.round >= 0 && !soft) {
            const float e = .06f;
            V q = back(cp, p - cp.at) * (1 / m.grain), x, y, N = back(cp, n);
            axes(N, x, y);
            float h = hide(q), k = m.grain_deep / (m.grain * e);
            n = unit(n - spin(cp, x * (hide(q + x * e) - h) + y * (hide(q + y * e) - h)) * k);
            if (dot(n, ng) < .02f) n = unit(n + ng * (.02f - dot(n, ng)));
            if (dot(n, v) < .02f) n = unit(n + v * (.02f - dot(n, v)));
        }
        if (m.tex >= 0) {
            const Tex &T = S.X[m.tex];
            V q = back(cp, p - cp.at) * (1 / cp.k);
            float gx, gz;
            paint(T, t.side > 0 ? q.y + T.wrap : q.x, q.z, col, gx, gz);
            if (!soft) {
                V g = spin(cp, t.side > 0 ? V{0, gx, gz} : V{gx, 0, gz}) * m.bump;
                g = g - ng * dot(g, ng);
                n = unit(ng - g);
                if (dot(n, v) < .02f) n = ng;
            }
        } else if (m.noise > 0 && m.kind != 6)
            col = mix(col, {m.dark[0], m.dark[1], m.dark[2]},
                      m.noise * smooth(cloudy({p.x * m.nscale, p.y * m.nscale, p.z * m.nscale * m.squash}, soft ? 3 : m.oct),
                                       m.lo, m.hi));
        if (m.vary > 0) {
            float g = cp.rnd * 7.3f;
            g -= std::floor(g);
            float hi = big(col), sat = 1 + m.vary * (-.25f + .35f * g);
            col = (V{hi, hi, hi} - (V{hi, hi, hi} - col) * sat) * (1 + m.vary * (-.16f + .24f * cp.rnd));
        }
        if (m.kind == 2 && t.r > 0 && t.round != -2) col = col * (.45f + 1.1f * t.r);
        if (m.lit > 0 && t.lamp > 0 && t.round != -2) {
            float l = t.lamp + cp.rnd;
            l -= std::floor(l);
            if (l < S.night * .55f) {
                V e = mix(V{1, .5f, .2f}, V{1, .8f, .55f}, t.warm) * col * w * (m.lit * (.5f + 1.2f * t.warm));
                if (b > 0) {
                    float mx = big(e);
                    if (mx > 5) e = e * (5 / mx);
                }
                out.c = out.c + e;
            }
        }
        if (m.glow[0] > 0) {
            V e = V{m.glow[0], m.glow[1], m.glow[2]} * w;
            if (b > 0) {
                float mx = big(e);
                if (mx > 1) e = e * (1 / mx);
            }
            out.c = out.c + e;
        }
        if (m.kind == 4 && !soft) {
            auto f = [&](V q) {
                V e{cloudy(q * 5.f, 1), cloudy(q * 5.f + V{31, 7, 3}, 1), cloudy(q * 5.f + V{5, 17, 43}, 1)};
                return cells(e * 2.f);
            };
            float e = .01f, c0 = f(p);
            V g{(f({p.x + e, p.y, p.z}) - c0) / e, (f({p.x, p.y + e, p.z}) - c0) / e, (f({p.x, p.y, p.z + e}) - c0) / e};
            g = (g - ng * dot(g, ng)) * .10f;
            n = unit(ng - g);
            if (dot(n, v) < .05f) n = ng;
        }
        if (!seen) {
            seen = true;
            out.alb = out.alb + w * col;
            out.n = n;
        }
        bool cl = m.kind == 2 || m.kind == 3;
        float shine = m.shine, a = max(m.rough * m.rough, .002f);
        if (m.kind == 5 && t.round >= 0) {
            a *= (1.2f - .55f * t.r) * (R.one() < .35f ? .4f : 1.f);
            shine *= .7f + .6f * t.r;
        } // 살갗의 번들거림은 넓은 것과 좁은 것 두 겹, 기름진 자리(t.r)일수록 좁고 밝다
        float nv = max(dot(n, v), 1e-3f);
        V F0 = mix({shine, shine, shine}, col, m.metal), Fv = F0 + (V{1, 1, 1} - F0) * std::pow(1 - nv, 5.f);
        V kd = cl ? col * .65f : col * (1 - m.metal) * (1 - Fv.y * (1 - m.metal));
        if (m.kind == 6) kd = kd * (1 + m.hi * std::pow(1 - nv, 3.f)), kd = {min(kd.x, .95f), min(kd.y, .95f), min(kd.z, .95f)};
        // 광택 막: 바탕 위에 얹힌 투명한 층. 겉에서 먼저 튀고, 남은 빛만 바탕에 닿는다. 막은 바탕의 잔 요철을 얼마쯤(coat_even) 메운다
        const bool coat = m.coat > 0 && !soft && !cl && m.kind != 7 && t.round != -2;
        V cn = n;
        float ca = 0, cv = 0, pc = 0, under = 1;
        bool film_on = coat;
        auto film = [&](float c) { return m.coat * (.04f + .96f * std::pow(1 - min(max(c, 0.f), 1.f), 5.f)); };
        if (coat) {
            cn = unit(mix(n, even, m.coat_even));
            if (dot(cn, v) < .02f) cn = unit(cn + v * (.02f - dot(cn, v)));
            ca = max(m.coat_rough * m.coat_rough, .002f);
            cv = max(dot(cn, v), 1e-3f);
            under = 1 - film(cv);
            pc = min(max(film(cv) / (film(cv) + under * (lum(Fv) + lum(kd))), .15f), .85f);
        }
        if (soft && !cl) kd = kd + F0 + V{.04f, .04f, .04f} * m.coat;
        float ps = (cl || soft) ? 0 : min(max(lum(Fv) / (lum(Fv) + lum(kd)), .12f), .95f);
        // 살갗: 겉에서 튀는 빛과, 살 안으로 스며들어 조금 옆에서 나오는 빛을 갈라 셈한다. 붉은빛이 가장 멀리 번진다
        if (m.kind == 5 && !soft) {
            float go = min(max(lum(Fv) * 1.6f, .15f), .7f);
            if (R.one() < go) {
                w = w * (1 / go);
                kd = {0, 0, 0};
                ps = 1;
            } else {
                w = w * (1 / (1 - go));
                ps = 0;
                film_on = false, pc = 0; // 막의 빛은 겉을 셈하는 쪽에서 한 번만 더한다
                R.two(r1, r2);
                int c = min(2, (int)(R.one() * 3));
                float z = max(1e-5f, 1 - r1), u = R.one(), len = (u < .25f ? 1 : 3) * -std::log(z) * m.under[c];
                auto den = [&](float q) { return (std::exp(-len / q) + std::exp(-len / (3 * q))) / (4 * q); };
                V f{den(m.under[0]), den(m.under[1]), den(m.under[2])};
                float mean = (f.x + f.y + f.z) / 3, top = 3 * len + 4 * m.under[0];
                V x, y;
                axes(ng, x, y);
                V at = p + x * (len * std::cos(2 * PI * r2)) + y * (len * std::sin(2 * PI * r2));
                V from = at + ng * top;
                Hit k = nearest(Ray(from, ng * -1.f));
                float gone = 0; // 살 위에 덮인 비치는 천은 지나친다
                for (int i = 0; i < 4 && k.tri && S.M[k.tri->m].kind == 8; i++) {
                    gone += k.t + 1e-5f;
                    k = nearest(Ray(from - ng * gone, ng * -1.f));
                }
                k.t += gone;
                if (k.tri && k.t < 2 * top && k.copy == h.copy && S.M[k.tri->m].kind == 5) {
                    const Tri &e = *k.tri;
                    p = at + ng * (top - k.t);
                    V g = unit(spin(cp, cross(e.e1, e.e2)));
                    if (dot(g, ng) < 0) g = g * -1.f;
                    ng = n = g;
                    if (e.round >= 0) {
                        V tone;
                        n = bend(e, cp, p, tone);
                        if (dot(n, ng) < 0) n = n * -1.f;
                        if (m.bump > 0) n = relief(e, cp, p, n, m.bump);
                    }
                    w = w * V{f.x / mean, f.y / mean, f.z / mean};
                }
            }
        }
        const bool fur = m.kind == 7 && t.round == -2;
        Fibre fib;
        if (fur) fib = Fibre(unit(spin(cp, t.e1)), ng, v, col, max(m.rough, .1f));
        const float thick = fur ? 2.2f * max(t.r, t.lamp) * cp.k : 0;            // 올을 뚫고 나간 자리
        auto off = [&](V l) { return fur && dot(l, ng) < 0 ? ng * (-thick - gap) : ng * (dot(l, ng) > 0 ? gap : -gap); };
        auto eval = [&](V l, float &pdf) {
            if (fur) return fib.eval(l, pdf);
            float nl = dot(n, l), gl = dot(ng, l);
            pdf = 0;
            if (cl) {
                pdf = std::fabs(nl) / PI * (nl > 0 ? .65f : .35f);
                return col * ((nl > 0 ? .65f : .35f) * std::fabs(nl) / PI);
            }
            V top{0, 0, 0};
            if (film_on && gl > 0) {
                float cl_ = dot(cn, l);
                if (cl_ > 0) {
                    V hh = unit(l + v);
                    float d_ = D(max(dot(cn, hh), 0.f), ca) * G1(cv, ca) / (4 * cv), f = film(dot(v, hh)) * d_ * G1(cl_, ca);
                    top = {f, f, f};
                    pdf = pc * d_;
                }
            }
            if (nl <= 0 || gl <= 0) return top;
            const float rest = coat ? 1 - pc : 1;
            pdf += rest * (1 - ps) * nl / PI;
            V f = kd * (nl / PI);
            if (ps > 0) {
                V hh = unit(l + v);
                float nh = dot(n, hh), d_ = D(nh, a), g1 = G1(nv, a);
                V F = F0 + (V{1, 1, 1} - F0) * std::pow(1 - max(dot(v, hh), 0.f), 5.f);
                f = f + F * (d_ * g1 * G1(nl, a) / (4 * nv));
                pdf += rest * ps * d_ * g1 / (4 * nv);
            }
            if (coat) f = f * (under * (1 - film(dot(cn, l)))) + top;
            return f;
        };
        // 하늘에서 한 방향을 골라 바로 받는 빛
        R.two(r1, r2);
        V lc;
        float pl;
        V l = picksky(r1, r2, lc, pl);
        float q;
        V f = eval(l, q);
        if (big(f) > 0) {
            V k = clear(Ray(p + off(l), l));
            if (big(k) > 0) {
                V c = w * f * lc * k * (pl / (pl * pl + q * q));
                if (b > 0) {
                    float mx = big(c);
                    if (mx > 6) c = c * (6 / mx);
                }
                out.c = out.c + c;
            }
        }
        auto lit = [&](V l, V e, float far_) {
            float q_;
            V f = eval(l, q_);
            if (big(f) <= 0) return;
            V k = clear(Ray(p + off(l), l), far_);
            if (big(k) <= 0) return;
            V c = w * f * e * k;
            if (b > 0) {
                float mx = big(c);
                if (mx > 6) c = c * (6 / mx);
            }
            out.c = out.c + c;
        };
        // 해: 작은 원판 안의 한 점을 골라 그림자 끝이 살짝 번지게 한다
        if (S.disc > 0) {
            R.two(r1, r2);
            V x, y;
            axes(S.sun, x, y);
            float q = S.disc * std::sqrt(r1), h_ = 2 * PI * r2;
            lit(unit(S.sun + x * (q * std::cos(h_)) + y * (q * std::sin(h_))), S.heat, 1e30f);
        }
        // 가로등: 가깝고 밝은 것일수록 자주 고른다
        if (!S.L.empty()) {
            float tot = 0, acc = 0;
            for (const Lamp &z : S.L) {
                V e = z.at - p;
                tot += 1 / (dot(e, e) + 1);
            }
            float u = R.one() * tot;
            for (const Lamp &z : S.L) {
                V e = z.at - p;
                float d2 = dot(e, e), pr = 1 / (d2 + 1);
                acc += pr;
                if (acc >= u) {
                    if (d2 < 3600.f) {
                        float len = std::sqrt(d2);
                        lit(e * (1 / len), z.power * (tot / (pr * 4 * PI * max(d2, .1f))), len - .35f);
                    }
                    break;
                }
            }
        }
        if (b == depth) return out;
        // 다음으로 튈 방향
        float pick = R.one();
        R.two(r1, r2);
        const bool over = coat && pick < pc;
        if (coat && !over) pick = (pick - pc) / (1 - pc);
        if (over) {
            V hh = half(v, cn, ca, r1, r2);
            d = hh * (2 * dot(v, hh)) - v;
        } else if (fur)
            d = fib.pick(pick, r1, r2, R.one());
        else if (cl)
            d = around(pick < .65f ? n : n * -1.f, r1, r2);
        else if (pick < ps) {
            V hh = half(v, n, a, r1, r2);
            d = hh * (2 * dot(v, hh)) - v;
        } else
            d = around(n, r1, r2);
        f = eval(d, q);
        if (q <= 1e-9f || big(f) <= 0) return out;
        w = w * f * (1 / q);
        pb = q;
        spec = false;
        soft = true;
        o = p + off(d);
        b++;
        if (b > 1) {
            float k = min(big(w), .95f);
            if (R.one() >= k) return out;
            w = w * (1 / k);
        }
    }
    return out;
}
extern "C" {
void set_materials(int n, const Mat *m) {
    S = Scene();
    S.M.assign(m, m + n);
    for (int i = 0; i < 256; i++) {
        float v = i / 255.f;
        S.srgb[i] = v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
    }
}
/** 넣어 둔 모양과 자리는 두고 재질표만 갈아 끼운다. 수가 같아야 한다 */
void change_materials(int n, const Mat *m) { S.M.assign(m, m + n); }
/** 모양 하나. f = 면마다 비침·켜지는 때·전구색·옆면, round = 면마다 꼭짓점 방향 9·색 9(없으면 빈 것, 방향이 0이면 각진 면) */
int add_mesh(int n, const float *tri, const int *m, const float *f, const float *round) {
    Mesh g;
    g.T.resize(n);
    for (int i = 0; i < n; i++) {
        const float *q = tri + 9 * i, *r = f + 4 * i;
        V a{q[0], q[1], q[2]}, b{q[3], q[4], q[5]}, c{q[6], q[7], q[8]};
        g.T[i] = {a, b - a, c - a, m[i], r[0], r[1], r[2], r[3]};
        if (round && (round[18 * i] || round[18 * i + 1] || round[18 * i + 2])) {
            Round o;
            for (int k = 0; k < 3; k++) {
                const float *z = round + 18 * i + 3 * k;
                o.n[k] = {z[0], z[1], z[2]};
                o.c[k] = {z[9], z[10], z[11]};
            }
            g.T[i].round = g.R.size();
            g.R.push_back(o);
        }
    }
    pack(g);
    S.G.push_back(std::move(g));
    return S.G.size() - 1;
}
/** 털과 실. ab = 토막마다 시작 3·끝 3·시작 굵기·끝 굵기 */
int add_strands(int n, const float *ab, const int *m) {
    Mesh g;
    g.T.resize(n);
    for (int i = 0; i < n; i++) {
        const float *q = ab + 8 * i;
        V a{q[0], q[1], q[2]}, b{q[3], q[4], q[5]};
        g.T[i] = {a, b - a, {0, 0, 0}, m[i], q[6], q[7], 0, 0, -2};
    }
    pack(g);
    S.G.push_back(std::move(g));
    return S.G.size() - 1;
}
/** 심기. at = 자리 3, 각도, 크기, 무작위 수 */
void set_copies(int n, const int *mesh, const float *at) {
    S.C.resize(n);
    for (int i = 0; i < n; i++) {
        const float *q = at + 6 * i;
        S.C[i] = {mesh[i], std::cos(q[3]), std::sin(q[3]), q[4], {q[0], q[1], q[2]}, q[5]};
    }
    place();
}
void add_paint(int w, int h, const uint8_t *c, const uint8_t *b, const float *k) {
    S.X.push_back({w, h, c, b, k[0], k[1], k[2], k[3], k[4]});
}
void set_sky(int w, int h, const float *e, float turn) {
    S.ew = w;
    S.eh = h;
    S.env = e;
    S.turn = turn;
    skyprep();
}
void set_sun(const float *d, const float *e, float disc) {
    S.sun = {d[0], d[1], d[2]};
    S.heat = {e[0], e[1], e[2]};
    S.disc = disc;
}
void set_night(float on, int n, const float *l) {
    S.night = on;
    S.L.resize(n);
    for (int i = 0; i < n; i++) {
        const float *q = l + 6 * i;
        S.L[i] = {{q[0], q[1], q[2]}, {q[3], q[4], q[5]}};
    }
}
/** cam = 자리 3, 화소(0,0) 방향 3, 가로 한 화소 3, 세로 한 화소 3. lens = 렌즈 구멍의 반지름(m, 0이면 어디나 또렷함), focus = 또렷한 거리(m). out = 화소마다 색3·덮임1·바탕색3·방향3·흔들림1·거리1·공기에 가려진 몫1.
 * haze = 공기에 묻히는 거리(m, 0이면 맑음). 빛줄기마다 줄여야 가까운 것과 먼 것이 만나는 가장자리에 검은 선이 생기지 않는다 */
long render(int W, int H, const float *cam, float lens, float focus, float haze, int spp, int first, int depth, int threads,
            float *out) {
    V o{cam[0], cam[1], cam[2]}, c{cam[3], cam[4], cam[5]}, dx{cam[6], cam[7], cam[8]}, dy{cam[9], cam[10], cam[11]};
    std::atomic<int> next{0};
    std::vector<std::thread> T;
    for (int k = 0; k < threads; k++)
        T.emplace_back([&] {
            for (int y; (y = next++) < H;)
                for (int x = 0; x < W; x++) {
                    V s{0, 0, 0}, al{0, 0, 0}, nn{0, 0, 0};
                    float a = 0, m2 = 0, m1 = 0, fr = 0, lost = 0;
                    for (int i = 0; i < spp; i++) {
                        Rnd R{(uint32_t)(first + i), hash(x + hash(y * 65537u + 11)), 0};
                        float u, v;
                        R.two(u, v);
                        auto tent = [](float t) { return .62f * (t < .5f ? std::sqrt(2 * t) - 1 : 1 - std::sqrt(2 - 2 * t)); };
                        V eye = o, to = c + dx * (x + .5f + tent(u)) + dy * (y + .5f + tent(v));
                        if (lens > 0) {
                            R.two(u, v);
                            V a = unit(dx), b = unit(dy);
                            float r = lens * std::sqrt(u);
                            V k = a * (r * std::cos(2 * PI * v)) + b * (r * std::sin(2 * PI * v));
                            eye = o + k;
                            to = to * focus - k;
                        }
                        Out q = trace(eye, unit(to), R, depth);
                        if (haze > 0 && q.a > 0) {
                            float g = 1 - std::exp(-min(q.far, 20000.f) / haze);
                            q.c = q.c * (1 - g);
                            lost += g;
                        }
                        s = s + q.c;
                        a += q.a;
                        al = al + q.alb;
                        nn = nn + q.n;
                        if (q.a > 0) fr += 1 / q.far;
                        float g = lum(q.c);
                        m1 += g;
                        m2 += g * g;
                    }
                    float *p = out + 13 * ((size_t)y * W + x), k = 1.f / spp;
                    p[12] = lost * k;
                    p[0] = s.x * k;
                    p[1] = s.y * k;
                    p[2] = s.z * k;
                    p[3] = a * k;
                    p[4] = al.x * k;
                    p[5] = al.y * k;
                    p[6] = al.z * k;
                    p[7] = nn.x * k;
                    p[8] = nn.y * k;
                    p[9] = nn.z * k;
                    p[10] = max(0.f, m2 * k - m1 * k * m1 * k) * k;
                    p[11] = a > 0 ? a / max(fr, 1e-9f) : 1e6f;
                }
        });
    for (auto &t : T) t.join();
    return 0;
}
}
extern "C" {
/** 넓은 면으로 모으기: 가까우면서 값이 비슷한 화소끼리만 섞는다. in, out = 화소마다 C칸, reach = 반지름, tone = 비슷하다고 볼 차이, space = 거리의 폭 */
void gather(int W, int H, int C, const float *in, float *out, int reach, float tone, float space, int threads) {
    std::atomic<int> next{0};
    std::vector<std::thread> T;
    for (int q = 0; q < threads; q++)
        T.emplace_back([&] {
            std::vector<float> s(C);
            for (int y; (y = next++) < H;)
                for (int x = 0; x < W; x++) {
                    const float *p = in + ((size_t)y * W + x) * C;
                    float all = 0;
                    std::fill(s.begin(), s.end(), 0.f);
                    for (int b = -reach; b <= reach; b++)
                        for (int a = -reach; a <= reach; a++) {
                            int X = x + a, Y = y + b;
                            if (X < 0 || Y < 0 || X >= W || Y >= H || a * a + b * b > reach * reach) continue;
                            const float *r = in + ((size_t)Y * W + X) * C;
                            float d = 0;
                            for (int c = 0; c < C; c++) d += (r[c] - p[c]) * (r[c] - p[c]);
                            float e = d / (2 * tone * tone) + (a * a + b * b) / (2 * space * space);
                            if (e > 8) continue;
                            float w = std::exp(-e);
                            for (int c = 0; c < C; c++) s[c] += w * r[c];
                            all += w;
                        }
                    float *o = out + ((size_t)y * W + x) * C;
                    for (int c = 0; c < C; c++) o[c] = s[c] / all;
                }
        });
    for (auto &x : T) x.join();
}
/** 점 줄이기(학습한 필터 아님): 바탕색을 나눠 빛만 남긴 뒤, 같은 면·비슷한 밝기끼리만 섞고 다시 칠한다. in = render의 13칸, out = 색3 */
void calm(int W, int H, const float *in, float *out, float k, int levels, int threads) {
    size_t N = (size_t)W * H;
    std::vector<V> c(N), t(N), al(N), nn(N);
    std::vector<float> v(N), u(N);
    for (size_t i = 0; i < N; i++) {
        const float *p = in + 13 * i;
        al[i] = {p[4] + .02f, p[5] + .02f, p[6] + .02f};
        nn[i] = {p[7], p[8], p[9]};
        c[i] = {p[0] / al[i].x, p[1] / al[i].y, p[2] / al[i].z};
        float l = lum(al[i]);
        v[i] = p[10] / (l * l);
    }
    auto rows = [&](auto f) {
        std::atomic<int> next{0};
        std::vector<std::thread> T;
        for (int q = 0; q < threads; q++)
            T.emplace_back([&] {
                for (int y; (y = next++) < H;) f(y);
            });
        for (auto &x : T) x.join();
    };
    static const float K[3] = {.375f, .25f, .0625f};
    for (int L = 0; L < levels; L++) {
        int s = 1 << L;
        rows([&](int y) {
            for (int x = 0; x < W; x++) {
                size_t i = (size_t)y * W + x;
                float vb = 0, wb = 0;
                for (int b = -1; b < 2; b++)
                    for (int a = -1; a < 2; a++) {
                        int X = min(max(x + a, 0), W - 1), Y = min(max(y + b, 0), H - 1);
                        float w = (a ? .5f : 1) * (b ? .5f : 1);
                        vb += w * v[(size_t)Y * W + X];
                        wb += w;
                    }
                vb /= wb;
                float li = lum(c[i]), sd = k * std::sqrt(vb) + 1e-4f, W0 = 0, vv = 0;
                V s0{0, 0, 0};
                for (int b = -2; b < 3; b++)
                    for (int a = -2; a < 3; a++) {
                        int X = x + a * s, Y = y + b * s;
                        if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
                        size_t j = (size_t)Y * W + X;
                        V dn = nn[i] - nn[j], da = al[i] - al[j];
                        float e = std::fabs(li - lum(c[j])) / sd + dot(dn, dn) * 30.f + dot(da, da) * (L ? 180.f : 60.f);
                        if (e > 8) continue;
                        float w = K[std::abs(a)] * K[std::abs(b)] * std::exp(-e);
                        s0 = s0 + c[j] * w;
                        vv += w * w * v[j];
                        W0 += w;
                    }
                t[i] = s0 * (1 / W0);
                u[i] = vv / (W0 * W0);
            }
        });
        c.swap(t);
        v.swap(u);
    }
    for (size_t i = 0; i < N; i++) {
        V q = c[i] * al[i];
        out[3 * i] = q.x;
        out[3 * i + 1] = q.y;
        out[3 * i + 2] = q.z;
    }
}
}
// ---------- 구름: 얇은 층을 빛줄기로 훑어 두께와 그늘을 잰다
extern "C" void clouds(int w, int h, const float *dir, const float *vol, const float *sun, float time, float *out, int threads) {
    const int N = 64;
    auto n3 = [&](float x, float y, float z) {
        auto f = [&](float v, int &i, int &j, float &t) {
            v -= std::floor(v / N) * N;
            i = (int)v;
            if (i >= N) i = N - 1;
            t = v - i;
            j = (i + 1) % N;
        };
        int a, b, c, d, e, g;
        float u, v, q;
        f(x, a, b, u);
        f(y, c, d, v);
        f(z, e, g, q);
        auto V_ = [&](int i, int j, int k) { return vol[(k * N + j) * N + i]; };
        auto l = [](float s, float t, float k) { return s + (t - s) * k; };
        return l(l(l(V_(a, c, e), V_(b, c, e), u), l(V_(a, d, e), V_(b, d, e), u), v),
                 l(l(V_(a, c, g), V_(b, c, g), u), l(V_(a, d, g), V_(b, d, g), u), v), q);
    };
    auto dens = [&](float x, float y, float z, int o) {
        float q = (z - 1500) / 950;
        if (q <= 0 || q >= 1) return 0.f;
        float X = x + time * 60, g = n3(X / 5200 + 3, y / 5200, time * .01f + 1), s = 0, a = .5f, p = X / 1150, r = y / 1150,
              t = z / 1000 + time * .02f;
        for (int i = 0; i < o; i++) {
            s += a * n3(p, r, t);
            p = p * 2.03f + 7.1f;
            r = r * 2.03f + 3.3f;
            t = t * 2.03f + 1.7f;
            a *= .5f;
        }
        float e = min(max(q - .12f, 0.f), 1.f);
        return min(max((s - .60f + .16f * (g - .5f) - .22f * std::pow(e, 1.1f)) * 11, 0.f), 1.f) * min(q * 9, 1.f);
    };
    std::atomic<int> next{0};
    std::vector<std::thread> T;
    for (int k = 0; k < threads; k++)
        T.emplace_back([&] {
            for (int y; (y = next++) < h;)
                for (int x = 0; x < w; x++) {
                    const float *d = dir + 3 * (y * w + x);
                    float *o = out + 2 * (y * w + x), tr = 1, c = 0;
                    o[0] = o[1] = 0;
                    float t0 = 1500 / d[2], t1 = 2450 / d[2];
                    if (t0 > 70000) continue;
                    const int n = 34;
                    float j = (hash(x + hash(y + 9)) >> 8) * 0x1p-24f, st = (t1 - t0) / n;
                    for (int i = 0; i < n; i++) {
                        float t = t0 + st * (i + j), X = d[0] * t, Y = d[1] * t, Z = d[2] * t, q = dens(X, Y, Z, 7);
                        if (q <= 0) continue;
                        float sh = 0;
                        for (float k : {90.f, 240.f, 480.f}) sh += dens(X + sun[0] * k, Y + sun[1] * k, Z + sun[2] * k, 3);
                        float li = std::exp(-sh * 1.15f) * .85f + .15f * std::exp(-sh * .25f),
                              al = 1 - std::exp(-q * st * .0045f);
                        c += tr * al * li;
                        tr *= 1 - al;
                    }
                    o[0] = 1 - tr;
                    o[1] = c;
                }
        });
    for (auto &t : T) t.join();
}

// ---------- 가까운 점 찾기(kd 나무)
struct Near {
    const float *p;
    int dim;
    std::vector<int> id;
    void split(int a, int b, int axis) {
        if (b - a <= 8) return;
        int m = (a + b) / 2;
        std::nth_element(id.begin() + a, id.begin() + m, id.begin() + b, [&](int i, int j) {
            float u = p[(size_t)i * dim + axis], v = p[(size_t)j * dim + axis];
            return u < v || (u == v && i < j);
        });
        split(a, m, (axis + 1) % dim);
        split(m + 1, b, (axis + 1) % dim);
    }
    void find(const float *q, int a, int b, int axis, int k, float *d, int *w) const {
        auto look = [&](int i) {
            float s = 0;
            for (int c = 0; c < dim; c++) {
                float e = p[(size_t)i * dim + c] - q[c];
                s += e * e;
            }
            if (!(s < d[k - 1])) return;
            int z = k - 1;
            for (; z > 0 && d[z - 1] > s; z--) {
                d[z] = d[z - 1];
                w[z] = w[z - 1];
            }
            d[z] = s;
            w[z] = i;
        };
        if (b - a <= 8) {
            for (int i = a; i < b; i++) look(id[i]);
            return;
        }
        int m = (a + b) / 2;
        look(id[m]);
        float e = q[axis] - p[(size_t)id[m] * dim + axis];
        int next = (axis + 1) % dim;
        if (e < 0) {
            find(q, a, m, next, k, d, w);
            if (e * e < d[k - 1]) find(q, m + 1, b, next, k, d, w);
        } else {
            find(q, m + 1, b, next, k, d, w);
            if (e * e < d[k - 1]) find(q, a, m, next, k, d, w);
        }
    }
};
/** 점 n개 가운데 물음 m개마다 가장 가까운 k개. far 안에 없으면 거리는 1e30, 번호는 n */
extern "C" void nearest_points(int n, int dim, const float *p, int m, const float *q, int k, float far_, float *dist, int *which,
                               int threads) {
    Near t{p, dim, std::vector<int>(n)};
    for (int i = 0; i < n; i++) t.id[i] = i;
    t.split(0, n, 0);
    std::atomic<int> next{0};
    std::vector<std::thread> T;
    for (int z = 0; z < threads; z++)
        T.emplace_back([&] {
            for (int a; (a = next.fetch_add(256)) < m;)
                for (int i = a; i < min(a + 256, m); i++) {
                    float *d = dist + (size_t)i * k;
                    int *w = which + (size_t)i * k;
                    for (int c = 0; c < k; c++) {
                        d[c] = far_ * far_;
                        w[c] = n;
                    }
                    t.find(q + (size_t)i * dim, 0, n, 0, k, d, w);
                    for (int c = 0; c < k; c++) d[c] = w[c] == n ? 1e30f : std::sqrt(d[c]);
                }
        });
    for (auto &x : T) x.join();
}
