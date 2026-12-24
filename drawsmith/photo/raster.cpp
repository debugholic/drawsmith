// 삼각형을 화소마다 가장 가까운 것으로 칠한다. 깊이와 삼각형 번호만 남긴다 (ARCHITECTURE.md D-33).
#include <algorithm>
#include <cmath>
extern "C" void cover(int nf, const float* p, const int* f, const unsigned char* on, int w, int h, float* depth, int* face) {
    for (int i = 0; i < w * h; i++) depth[i] = 1e30f, face[i] = -1;
    for (int t = 0; t < nf; t++) {
        if (on && !on[t]) continue;
        const float *a = p + 3 * f[3 * t], *b = p + 3 * f[3 * t + 1], *c = p + 3 * f[3 * t + 2];
        float area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (!(std::fabs(area) > 1e-12f)) continue;
        int x0 = std::max(0, (int)std::ceil(std::min({a[0], b[0], c[0]}))), x1 = std::min(w - 1, (int)std::floor(std::max({a[0], b[0], c[0]})));
        int y0 = std::max(0, (int)std::ceil(std::min({a[1], b[1], c[1]}))), y1 = std::min(h - 1, (int)std::floor(std::max({a[1], b[1], c[1]})));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                float u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area;
                float v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area;
                if (u < -1e-5f || v < -1e-5f || u + v > 1.00001f) continue;
                float z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
                int i = y * w + x;
                if (z < depth[i]) depth[i] = z, face[i] = t;
            }
    }
}
