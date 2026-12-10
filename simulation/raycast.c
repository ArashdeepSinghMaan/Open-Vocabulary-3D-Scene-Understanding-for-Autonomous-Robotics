// Height-field ray caster for synthetic RGB-D rendering.
// For each pixel, march along the camera ray until it goes below the bilinear
// height field, then refine the hit with bisection. Returns optical-frame depth
// (z) and the world (x, y, z) hit point. Build: gcc -O3 -march=native -fopenmp -shared -fPIC
#include <math.h>

static inline float hbil(const float* H, int nr, int nc, float x0, float y0, float res, float x, float y) {
    float fx = (x - x0) / res - 0.5f, fy = (y - y0) / res - 0.5f;
    if (fx < 0) fx = 0; if (fy < 0) fy = 0;
    if (fx > nc - 1.001f) fx = nc - 1.001f; if (fy > nr - 1.001f) fy = nr - 1.001f;
    int c = (int)fx, r = (int)fy; float ax = fx - c, ay = fy - r;
    const float* p = H + (long)r * nc + c;
    return (1 - ay) * ((1 - ax) * p[0] + ax * p[1]) + ay * ((1 - ax) * p[nc] + ax * p[nc + 1]);
}

void raycast(const float* H, int nr, int nc, float x0, float y0, float res, float hmax,
             const double* R, const double* t, float fx, float fy, float cx, float cy, int W, int Hh,
             float tmin, float tmax, float* depth, float* hit) {
    float xmax = x0 + nc * res, ymax = y0 + nr * res;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int v = 0; v < Hh; ++v) {
        for (int u = 0; u < W; ++u) {
            float dc[3] = {(u - cx) / fx, (v - cy) / fy, 1.0f};
            float d[3];
            for (int i = 0; i < 3; ++i) d[i] = R[i*3+0]*dc[0] + R[i*3+1]*dc[1] + R[i*3+2]*dc[2];
            float ox = t[0], oy = t[1], oz = t[2];
            long k = (long)v * W + u;
            depth[k] = INFINITY; hit[3*k] = hit[3*k+1] = hit[3*k+2] = NAN;
            float s = tmin, prev = tmin;
            while (s < tmax) {
                float x = ox + s * d[0], y = oy + s * d[1], z = oz + s * d[2];
                if (x < x0 || y < y0 || x >= xmax || y >= ymax) break;
                if (d[2] >= 0 && z > hmax) break;
                if (z <= hbil(H, nr, nc, x0, y0, res, x, y)) {
                    float a = prev, b = s;
                    for (int it = 0; it < 10; ++it) {
                        float m = 0.5f * (a + b);
                        float zm = oz + m * d[2];
                        if (zm <= hbil(H, nr, nc, x0, y0, res, ox + m * d[0], oy + m * d[1])) b = m; else a = m;
                    }
                    depth[k] = b;
                    hit[3*k] = ox + b * d[0]; hit[3*k+1] = oy + b * d[1]; hit[3*k+2] = oz + b * d[2];
                    break;
                }
                prev = s;
                s += 0.004f + 0.0025f * s;
            }
        }
    }
}
