// 입은 채 굽혔다 펴면 천이 어디에서 접히는가 (ARCHITECTURE.md D-45). 천 대롱 하나를 뼈 둘레에 두르고 뼈를 굽힌다. 천은 제 몸과도 부딪힌다.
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
struct Link {
    int a, b;
    float rest, hold;
};
static int64_t key(int a, int b, int c) { return ((int64_t)(a + 4096) << 40) | ((int64_t)(b + 4096) << 20) | (c + 4096); }
extern "C" {
/** size = 줄, 칸(한 바퀴), 장면 수, 관절 수. work = 굽힘에 버티는 힘, 천끼리의 두께, 살과의 마찰, 비틀림에 버티는 힘, 무게, 멎는 빠르기.
    sheet = 옷본 위 자리(둘레, 길이), round = 줄마다 한 바퀴의 길이. tied = 천이 붙들린 뼈(-1이면 풀림), local = 그 뼈에서 본 자리.
    joint = 장면마다 관절의 (자리, 반지름), turn = 장면마다 관절 아래 뼈의 축. */
void bend(const int *size, const float *work, V *x, const float *sheet, const float *round, const int *tied, const V *local, const float *joint, const float *turn) {
    const int m = size[0], n = size[1], frames = size[2], K = size[3], N = m * n, SUB = 6, TURN = 7;
    const float stiff = work[0], thick = work[1], slip = work[2], shear = work[3], weight = work[4], damp = work[5], dt = 1.f / 60 / SUB, cell = thick * 1.6f;
    auto id = [&](int i, int j) { return i * n + ((j % n) + n) % n; };
    std::vector<Link> link;
    auto tie = [&](int di, int dj, float hold, int apart) { // 한쪽부터 풀면 접힘이 쏠리므로 띄엄띄엄 돌아가며 잇는다
        for (int a = 0; a < apart; a++)
            for (int b = 0; b < apart; b++)
                for (int i = a; i < m; i += apart)
                    for (int j = b; j < n; j += apart) {
                        int k = i + di;
                        if (k >= m) continue;
                        const float *p = sheet + 2 * id(i, j), *q = sheet + 2 * id(k, j + dj);
                        float r = round[i], u = p[0] - q[0] - (p[0] - q[0] > r / 2 ? r : p[0] - q[0] < -r / 2 ? -r : 0), s = p[1] - q[1];
                        link.push_back({id(i, j), id(k, j + dj), std::sqrt(u * u + s * s), hold});
                    }
    };
    tie(1, 0, 1, 2), tie(0, 1, 1, 2), tie(1, 1, shear, 2), tie(1, -1, shear, 2);
    tie(2, 0, stiff, 4), tie(0, 2, stiff, 4), tie(4, 0, stiff * .5f, 8), tie(0, 4, stiff * .5f, 8);
    std::vector<V> p(N), v(N, {0, 0, 0}), apart(N), at(K);
    std::vector<float> wide(K), axis(9 * K);
    std::vector<std::vector<int>> near(N);
    for (int s = 0; s < frames * SUB; s++) {
        int f = s / SUB, was = std::max(f - 1, 0);
        float a = (s % SUB + 1.f) / SUB;
        for (int k = 0; k < K; k++) {
            auto mix = [&](const float *from, int c, int e) { return from[(was * K + k) * c + e] * (1 - a) + from[(f * K + k) * c + e] * a; };
            at[k] = {mix(joint, 4, 0), mix(joint, 4, 1), mix(joint, 4, 2)}, wide[k] = mix(joint, 4, 3);
            for (int e = 0; e < 9; e++) axis[9 * k + e] = mix(turn, 9, e);
        }
        for (int i = 0; i < N; i++) v[i] = v[i] * (1 - damp), v[i].z -= weight * dt, p[i] = x[i] + v[i] * dt;
        if (s % 2 == 0) { // 천끼리 가까운 짝
            auto on = [&](float q) { return (int)std::floor(q / cell); };
            std::unordered_map<int64_t, std::vector<int>> grid;
            grid.reserve(N * 2);
            for (int i = 0; i < N; i++) grid[key(on(p[i].x), on(p[i].y), on(p[i].z))].push_back(i);
            for (int i = 0; i < N; i++) {
                near[i].clear();
                int A = on(p[i].x), B = on(p[i].y), C = on(p[i].z);
                for (int a = -1; a < 2; a++)
                    for (int b = -1; b < 2; b++)
                        for (int c = -1; c < 2; c++) {
                            auto e = grid.find(key(A + a, B + b, C + c));
                            if (e == grid.end()) continue;
                            for (int j : e->second) {
                                int di = std::abs(i / n - j / n), dj = std::abs(i % n - j % n);
                                if (di <= 3 && std::min(dj, n - dj) <= 3) continue;
                                if (near[i].size() < 12 && len(p[i] - p[j]) < cell) near[i].push_back(j);
                            }
                        }
            }
        }
        for (int r = 0; r < TURN; r++) {
            for (auto &k : link) {
                V d = p[k.b] - p[k.a];
                float l = len(d) + 1e-9f;
                d = d * ((l - k.rest) / l * .5f * k.hold);
                p[k.a] = p[k.a] + d, p[k.b] = p[k.b] - d;
            }
            for (int i = 0; i < N; i++) {
                V a{0, 0, 0};
                int hit = 0;
                for (int j : near[i]) {
                    V d = p[i] - p[j];
                    float l = len(d) + 1e-9f;
                    if (l < thick) a = a + d * ((thick - l) / l * .5f), hit++;
                }
                apart[i] = hit > 1 ? a * (1.f / hit) : a;
            }
            for (int i = 0; i < N; i++) {
                p[i] = p[i] + apart[i];
                float best = 1e9;
                V out{0, 0, 0};
                for (int k = 0; k + 1 < K; k++) {
                    V u = at[k + 1] - at[k];
                    float w = std::min(std::max(dot(p[i] - at[k], u) / dot(u, u), 0.f), 1.f);
                    V d = p[i] - (at[k] + u * w);
                    float l = len(d) + 1e-9f, gap = l - wide[k] * (1 - w) - wide[k + 1] * w;
                    if (gap < best) best = gap, out = d * (1 / l);
                }
                if (best < .0015f) {
                    p[i] = p[i] + out * (.0015f - best);
                    V go = p[i] - x[i];
                    p[i] = p[i] - (go - out * dot(go, out)) * slip;
                }
                if (tied[i] >= 0) {
                    const float *t = &axis[9 * tied[i]];
                    V l = local[i], o = at[tied[i]];
                    p[i] = p[i] + (V{o.x + t[0] * l.x + t[1] * l.y + t[2] * l.z, o.y + t[3] * l.x + t[4] * l.y + t[5] * l.z, o.z + t[6] * l.x + t[7] * l.y + t[8] * l.z} - p[i]) * .9f;
                }
            }
        }
        for (int i = 0; i < N; i++) {
            v[i] = (p[i] - x[i]) * (1 / dt);
            float l = len(v[i]);
            if (l > 2) v[i] = v[i] * (2 / l);
            x[i] = p[i];
        }
    }
}
}
