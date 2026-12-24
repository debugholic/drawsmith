// 입힌 옷을 제 무게로 다시 늘어뜨린다 (ARCHITECTURE.md D-45). 길이를 지키는 끈으로 이은 천이 몸의 거리장과 제 몸에 부딪혀 멎는다.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
struct V {
    float x, y, z;
};
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float len(V a) { return std::sqrt(dot(a, a)); }
/** 두 점을 잇는 끈. pull은 늘어났을 때, push는 눌렸을 때 되돌리는 몫(0~1). hang.py의 LINK와 차례가 같아야 한다. */
struct Link {
    int a, b;
    float rest, pull, push;
};
/** 몸의 거리장. 밖이면 멀다고 본다. */
struct Field {
    const float *lo;
    const int *size;
    const float *S;
    float at(V p) const {
        float X = (p.x - lo[0]) / lo[3], Y = (p.y - lo[1]) / lo[3], Z = (p.z - lo[2]) / lo[3];
        if (X < 0 || Y < 0 || Z < 0) return 1;
        int i = X, j = Y, k = Z;
        if (i >= size[0] - 1 || j >= size[1] - 1 || k >= size[2] - 1) return 1;
        X -= i, Y -= j, Z -= k;
        const float *s = &S[((size_t)i * size[1] + j) * size[2] + k];
        int a = size[1] * size[2], b = size[2];
        float c00 = s[0] * (1 - Z) + s[1] * Z, c01 = s[b] * (1 - Z) + s[b + 1] * Z, c10 = s[a] * (1 - Z) + s[a + 1] * Z, c11 = s[a + b] * (1 - Z) + s[a + b + 1] * Z;
        return (c00 * (1 - Y) + c01 * Y) * (1 - X) + (c10 * (1 - Y) + c11 * Y) * X;
    }
    V out(V p) const {
        float e = lo[3] * .6f;
        V n{at({p.x + e, p.y, p.z}) - at({p.x - e, p.y, p.z}), at({p.x, p.y + e, p.z}) - at({p.x, p.y - e, p.z}), at({p.x, p.y, p.z + e}) - at({p.x, p.y, p.z - e})};
        return n * (1 / (len(n) + 1e-9f));
    }
};
static int64_t key(int a, int b, int c) { return ((int64_t)(a + 4096) << 40) | ((int64_t)(b + 4096) << 20) | (c + 4096); }
extern "C" {
/** work = 초, 천끼리의 두께(m), 살과의 마찰(0~1), 공기에 멎는 빠르기. pin 1은 붙든 점, 0과 1 사이는 제자리로 끌리는 정도. gap은 몸에서 뜨는 거리(m). */
void hang(const float *work, int n, int links, V *x, const float *pin, const float *gap, const Link *link, const float *lo, const int *size, const float *S, float *speed) {
    const int SUB = 6, TURN = 10;
    const float dt = 1.f / 60 / SUB, thick = work[1], slip = work[2], damp = work[3], cell = thick * 1.5f;
    Field body{lo, size, S};
    std::vector<V> home(x, x + n), p(n), v(n, {0, 0, 0}), apart(n);
    std::vector<std::vector<int>> tied(n), near(n);
    for (int e = 0; e < links; e++) tied[link[e].a].push_back(link[e].b), tied[link[e].b].push_back(link[e].a);
    for (auto &t : tied) std::sort(t.begin(), t.end());
    int steps = std::lround(work[0] * 60) * SUB;
    for (int s = 0; s < steps; s++) {
        float g = 9.8f * std::min(1.f, 2 * s * dt);
        for (int i = 0; i < n; i++) {
            v[i] = v[i] * (1 - damp * dt), v[i].z -= g * dt;
            p[i] = pin[i] >= 1 ? home[i] : x[i] + v[i] * dt;
        }
        if (s % 3 == 0) { // 천끼리 가까운 짝
            auto at = [&](float q) { return (int)std::floor(q / cell); };
            std::unordered_map<int64_t, std::vector<int>> grid;
            grid.reserve(n * 2);
            for (int i = 0; i < n; i++) grid[key(at(p[i].x), at(p[i].y), at(p[i].z))].push_back(i);
            for (int i = 0; i < n; i++) {
                near[i].clear();
                int A = at(p[i].x), B = at(p[i].y), C = at(p[i].z);
                for (int a = -1; a < 2; a++)
                    for (int b = -1; b < 2; b++)
                        for (int c = -1; c < 2; c++) {
                            auto e = grid.find(key(A + a, B + b, C + c));
                            if (e == grid.end()) continue;
                            for (int j : e->second)
                                if (j != i && near[i].size() < 10 && len(home[i] - home[j]) > thick * 1.8f && !std::binary_search(tied[i].begin(), tied[i].end(), j)) near[i].push_back(j);
                        }
            }
        }
        for (int r = 0; r < TURN; r++) {
            for (int e = 0; e < links; e++) {
                const Link &k = link[e];
                float wa = pin[k.a] < 1, wb = pin[k.b] < 1;
                if (wa + wb == 0) continue;
                V d = p[k.b] - p[k.a];
                float l = len(d) + 1e-9f, w = (l > k.rest ? k.pull : k.push) * (l - k.rest) / l / (wa + wb);
                p[k.a] = p[k.a] + d * (w * wa), p[k.b] = p[k.b] - d * (w * wb);
            }
            for (int i = 0; i < n; i++) {
                V a{0, 0, 0};
                int hit = 0;
                for (int j : near[i]) {
                    V d = p[i] - p[j];
                    float l = len(d) + 1e-9f;
                    if (l < thick) a = a + d * ((thick - l) / l * .5f), hit++;
                }
                apart[i] = hit > 1 ? a * (1.f / hit) : a;
            }
            for (int i = 0; i < n; i++) {
                if (pin[i] >= 1) continue;
                p[i] = p[i] + apart[i];
                p[i] = p[i] + (home[i] - p[i]) * pin[i];
                float d = body.at(p[i]);
                if (d >= gap[i]) continue;
                V o = body.out(p[i]);
                p[i] = p[i] + o * (gap[i] - d);
                V m = p[i] - x[i];
                m = m - o * dot(m, o);
                p[i] = p[i] - m * slip;
            }
        }
        for (int i = 0; i < n; i++) {
            v[i] = (p[i] - x[i]) * (1 / dt);
            float l = len(v[i]);
            if (l > 1.5f) v[i] = v[i] * (1.5f / l);
            x[i] = p[i];
        }
    }
    *speed = 0;
    for (auto &a : v) *speed = std::max(*speed, len(a));
}
}
