// All ties follow the CPU traversal order. Geometry uses double precision.
using Index = long long;

extern "C" __global__ void destinations(
    const double2 *centers, const double2 *lo, const double2 *hi,
    const int2 *groups, const double2 *cells, const double *field,
    int *out, int count, int ncells, int cold, int swaps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int *chosen = out + i * (cold + swaps);
    for (int mode = 0; mode < 2; ++mode) {
        double heat[4], dist[4];
        int k = mode ? swaps : cold;
        int begin = mode ? groups[i].x : 0;
        int end = mode ? groups[i].y : ncells;
        for (int t = 0; t < k; ++t) chosen[t] = -1;
        for (int j = begin; j < end; ++j) {
            double2 p = mode ? centers[j] : cells[j];
            if (mode ? j == i : (p.x < lo[i].x || p.y < lo[i].y ||
                                  p.x > hi[i].x || p.y > hi[i].y)) continue;
            double dx = p.x - centers[i].x, dy = p.y - centers[i].y;
            double h = mode ? 0 : field[j], d = dx * dx + dy * dy;
            int t = k;
            while (t && (chosen[t-1] < 0 || h < heat[t-1] ||
                         (h == heat[t-1] && d < dist[t-1]))) {
                if (t < k) {
                    chosen[t] = chosen[t-1];
                    heat[t] = heat[t-1];
                    dist[t] = dist[t-1];
                }
                --t;
            }
            if (t < k) { chosen[t] = j; heat[t] = h; dist[t] = d; }
        }
        chosen += k;
    }
}

__device__ double l1(double2 a, double2 b) {
    return fabs(a.x - b.x) + fabs(a.y - b.y);
}

extern "C" __global__ void features(
    const Index *starts, const Index *members, const double2 *targets, const double2 *xy,
    const Index *offsets, const Index *neighbors, const double *weights,
    const double *delta, float *attr, int count, double scale) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= count) return;
    double value = 0;
    for (int r = starts[c]; r < starts[c+1]; ++r) value += delta[r];
    for (int r = starts[c]; r < starts[c+1]; ++r) {
        int i = members[r];
        for (int e = offsets[i]; e < offsets[i+1]; ++e) {
            int j = neighbors[e];
            double2 other = xy[j];
            for (int a = starts[c]; a < starts[c+1]; ++a)
                if (members[a] == j) other = targets[a];
            value += weights[e] * (l1(targets[r], other) - l1(xy[i], xy[j])) / scale;
        }
    }
    attr[4*c + 2] = value;
}

extern "C" __global__ void nearest(
    const double2 *xy, const double2 *size, const double2 *targets,
    const Index *members, const Index *candidates, const Index *starts,
    const Index *netStarts, const Index *nets, Index *ids, bool *shared,
    int n, int rows) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 2 * rows) return;
    int row = t / 2, c = candidates[row], i = members[row];
    double2 p = (t & 1) ? targets[row] : xy[i];
    double best[16];
    int found[16];
    for (int a = 0; a < 16; ++a) { best[a] = 1e300; found[a] = -1; }
    for (int j = 0; j < n; ++j) {
        bool moved = false;
        for (int a = starts[c]; a < starts[c+1]; ++a) moved |= members[a] == j;
        if (moved) continue;
        double dx = fmax(0., fabs(xy[j].x - p.x) - (size[j].x + size[i].x) * .5);
        double dy = fmax(0., fabs(xy[j].y - p.y) - (size[j].y + size[i].y) * .5);
        double d = dx*dx + dy*dy;
        if (d >= best[15]) continue;
        int a = 15;
        while (a && d < best[a-1]) {
            found[a] = found[a-1];
            best[a] = best[a-1];
            --a;
        }
        found[a] = j;
        best[a] = d;
    }
    for (int a = 0; a < 16; ++a) {
        int j = found[a];
        ids[t*16+a] = j;
        bool common = false;
        if (j >= 0) {
            int l = netStarts[i], r = netStarts[j];
            while (l < netStarts[i+1] && r < netStarts[j+1]) {
                if (nets[l] == nets[r]) { common = true; break; }
                if (nets[l] < nets[r]) ++l; else ++r;
            }
        }
        shared[t*16+a] = common;
    }
}

// One thread per endpoint-neighbor pair. Match the 16-wide torch dot product tree.
extern "C" __global__ void relations(
    const float *x, const Index *group, const Index *moved, const float *attr,
    const Index *ids, const bool *shared, const float *q, const float *kv,
    float *features, float *dot, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    int e = t / 16, r = e / 2, i = moved[r], j = ids[t] < 0 ? 0 : ids[t];
    float *f = features + 20*t;
    #pragma unroll
    for (int a = 0; a < 2; ++a) {
        float delta = x[16*j+a] - ((e & 1) ? attr[5*r+2+a] : x[16*i+a]);
        float extent = (x[16*i+2+a] + x[16*j+2+a]) * 0.5f;
        float gap = fabsf(delta) / fmaxf(1e-12f, extent) - 1.f;
        f[a] = delta;
        f[2+a] = log1pf(fmaxf(0.f, gap));
        f[4+a] = fmaxf(0.f, -gap);
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float phase = 6.283185307179586f * delta * (1 << (2*l));
            sincosf(phase, f+14+3*a+l, f+8+3*a+l);
        }
    }
    f[6] = group[i] == group[j];
    f[7] = shared[t];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float p[16];
        #pragma unroll
        for (int a = 0; a < 16; ++a)
            p[a] = q[96*e+16*h+a] * kv[96*j+32+16*h+a];
        #pragma unroll
        for (int width = 8; width; width /= 2) {
            #pragma unroll
            for (int a = 0; a < width; ++a) p[a] += p[a+width];
        }
        dot[2*t+h] = p[0] * 0.25f;
    }
}

// The null neighbor participates in softmax but contributes no value.
extern "C" __global__ void context(
    const Index *ids, const float *kv, const float *weights, float *out, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    int e = t / 32, a = t % 32;
    float v[4] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int j = ids[16*e+k];
        if (j >= 0) v[k%4] += weights[34*e+2*k+a/16] * kv[96*j+64+a];
    }
    out[t] = v[0] + v[1] + v[2] + v[3];
}
