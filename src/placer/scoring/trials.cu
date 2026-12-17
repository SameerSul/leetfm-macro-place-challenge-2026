// Each block owns one candidate's routing state. Only integral routing weights
// use atomics. Wirelength uses a fixed reduction tree.
struct Move { double id, x, y; };
struct Cell { int x, y; };

__device__ void line(double *grid, int start, int stride, int a, int b, double w) {
    for (int k = min(a,b); k < max(a,b); ++k) atomicAdd(grid + start + stride*k, w);
}

__device__ void route2(double *h, double *v, int cols, Cell a, Cell b, double w) {
    line(h, a.y*cols, 1, a.x, b.x, w);
    line(v, b.x, cols, a.y, b.y, w);
}

__device__ void sortPair(Cell &a, Cell &b, bool byRow) {
    bool swap = byRow ? (a.y > b.y || (a.y == b.y && a.x > b.x))
                      : (a.x > b.x || (a.x == b.x && a.y > b.y));
    if (swap) { Cell tmp = a; a = b; b = tmp; }
}

__device__ void route3(double *h, double *v, int cols, Cell a, Cell b, Cell c, double w) {
    sortPair(a,b,false); sortPair(b,c,false); sortPair(a,b,false);
    if ((a.x < b.x && b.x < c.x && min(a.y,c.y) < b.y && b.y < max(a.y,c.y))
            || b.y == c.y) {
        route2(h,v,cols,a,b,w);
        route2(h,v,cols,b,c,w);
    } else if (a.x < b.x && b.x == c.x && a.y < b.y) {
        route2(h,v,cols,a,c,w);
    } else {
        int left = a.x, right = c.x;
        sortPair(a,b,true); sortPair(b,c,true); sortPair(a,b,true);
        line(h, b.y*cols, 1, left, right, w);
        line(v, a.x, cols, a.y, b.y, w);
        line(v, c.x, cols, b.y, c.y, w);
    }
}

__device__ double netRoute(
    const double2 *xy, const Move *moves, int width, int first, int end,
    const int *refs, const double2 *offset, double *h, double *v, int rows, int cols,
    double gw, double gh, double weight) {
    Cell cells[96];
    int count = 0;
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (int p = first; p < end; ++p) {
        int id = refs[p];
        double2 pt = xy[id];
        for (int k = 0; k < width; ++k)
            if (id == int(moves[k].id)) pt = make_double2(moves[k].x, moves[k].y);
        double x = pt.x + offset[p].x, y = pt.y + offset[p].y;
        xmin = fmin(xmin,x); xmax = fmax(xmax,x);
        ymin = fmin(ymin,y); ymax = fmax(ymax,y);
        Cell next = {min(cols-1,max(0,int(x/gw))), min(rows-1,max(0,int(y/gh)))};
        bool seen = false;
        for (int j = 0; j < count; ++j)
            seen |= cells[j].x == next.x && cells[j].y == next.y;
        if (!seen) cells[count++] = next;
    }
    if (count == 3) route3(h,v,cols,cells[0],cells[1],cells[2],weight);
    else for (int j = 1; j < count; ++j) route2(h,v,cols,cells[0],cells[j],weight);
    return (xmax-xmin) + (ymax-ymin);
}

extern "C" __global__ void routes(
    const Move *moves, int width, const double2 *xy, const int *offsets, const int *nets,
    const int *starts, const int *refs, const double2 *pinOffset, const double *weights,
    const double *base, double *raw, double *wl, const double *total, double scale,
    int rows, int cols, double gw, double gh, int radius, double hr, double vr) {
    int b = blockIdx.x, t = threadIdx.x, n = rows*cols;
    moves += b*width;
    double *h = raw + b*2*n, *v = h + n;
    for (int i = t; i < 2*n; i += blockDim.x) h[i] = base[i];
    __syncthreads();
    double change = 0;
    for (int m = 0; m < width; ++m) {
        int id = int(moves[m].id);
        for (int j = offsets[id]+t; j < offsets[id+1]; j += blockDim.x) {
            int net = nets[j], first = starts[net], end = starts[net+1];
            bool done = false;
            for (int k = 0; k < m; ++k)
                for (int p = first; p < end; ++p) done |= refs[p] == int(moves[k].id);
            if (done) continue;
            double w = weights[net];
            double old = netRoute(xy,moves,0,first,end,refs,pinOffset,h,v,rows,cols,gw,gh,-w);
            double next = netRoute(xy,moves,width,first,end,refs,pinOffset,h,v,rows,cols,gw,gh,w);
            change += w*(next-old);
        }
    }
    __shared__ double sums[128];
    sums[t] = change;
    for (int k = 64; k; k >>= 1) {
        __syncthreads();
        if (t < k) sums[t] += sums[t+k];
    }
    if (!t) wl[b] = (*total + sums[0])/scale;
    // Normalize each source once before neighboring cells sum the window.
    for (int i = t; i < n; i += blockDim.x) {
        int r = i/cols, c = i%cols;
        h[i] = (h[i]/hr)/(min(rows-1,r+radius)-max(0,r-radius)+1);
        v[i] = (v[i]/vr)/(min(cols-1,c+radius)-max(0,c-radius)+1);
    }
}

__device__ bool blocked(int cell, int count, double step, double lo, double hi) {
    int first = max(0,int(floor(lo/step))), last = min(count-1,int(floor(hi/step)));
    if (cell < first || cell > last) return false;
    if (cell != last || first == last) return true;
    return fabs((step*(first+1)-lo)-step) <= 1e-5 && fabs((hi-step*last)-step) <= 1e-5;
}

__device__ double smooth(const double *raw, int index, int axis, int stride,
                         int length, int radius) {
    double result = 0;
    for (int j = max(0,axis-radius); j <= min(length-1,axis+radius); ++j) {
        result += raw[index+(j-axis)*stride];
    }
    return result;
}

extern "C" __global__ void costs(
    const Move *moves, int width, const double2 *xy, const double2 *halfSize, int hard, const double *blockage,
    const double *base, const double *raw, double *congestion, double *density,
    int rows, int cols, double gw, double gh, int radius, double hr, double vr,
    double ha, double va, int total) {
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= total) return;
    int n = rows*cols, b = t/n, k = t%n, r = k/cols, c = k%cols;
    moves += b*width;
    raw += 2*b*n;
    double h = blockage[k], v = blockage[n+k], d = base[2*n+k];
    for (int sign = -1; sign <= 1; sign += 2) {
        for (int j = 0; j < width; ++j) {
            int id = int(moves[j].id);
            double2 p = sign < 0 ? xy[id] : make_double2(moves[j].x,moves[j].y);
            double2 half = halfSize[id];
            double x0 = p.x-half.x, x1 = p.x+half.x, y0 = p.y-half.y, y1 = p.y+half.y;
            double dx = fmax(0.,fmin((c+1)*gw,x1)-fmax(c*gw,x0));
            double dy = fmax(0.,fmin((r+1)*gh,y1)-fmax(r*gh,y0));
            d += sign*dx*dy;
            if (id < hard) {
                if (blocked(c,cols,gw,x0,x1)) h += sign*dy*ha;
                if (blocked(r,rows,gh,y0,y1)) v += sign*dx*va;
            }
        }
    }
    density[t] = d;
    congestion[2*b*n+k] = smooth(raw,k,r,cols,rows,radius) + h/hr;
    congestion[2*b*n+n+k] = smooth(raw+n,k,c,1,cols,radius) + v/vr;
}

// One block per candidate. Select the kth largest double a byte at a time,
// then sum values above the cutoff and just enough copies of the cutoff.
extern "C" __global__ void tails(const double *congestion, const double *density,
                                const double *wl, double *scores, int n, int k, double area) {
    using Key = unsigned long long;
    constexpr Key sign = 1ULL << 63;
    constexpr int slots = 18;  // Python falls back above 256 * slots values.
    int t = threadIdx.x, b = blockIdx.x;
    __shared__ double means[2], partial[256];
    __shared__ int histogram[256], warp_counts[8], digit, remaining;
    for (int grid = 0; grid < 2; ++grid) {
        int count = grid ? n : 2*n;
        const double *values = (grid ? density : congestion) + b*count;
        Key keys[slots];
        #pragma unroll
        for (int i = 0; i < slots; ++i) {
            int j = t + i*256;
            Key bits = j < count ? __double_as_longlong(values[j]) : 0;
            // Map signed doubles to increasing unsigned keys. Padding sorts last.
            keys[i] = j >= count ? 0 : (bits & sign ? ~bits : bits ^ sign);
        }
        int rank = k;
        Key prefix = 0, mask = 0;
        for (int shift = 56; shift >= 0; shift -= 8) {
            histogram[t] = 0;
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < slots; ++i) {
                Key key = keys[i];
                int bin = (key & mask) == prefix ? int((key >> shift) & 255) : -1;
                unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (bin >= 0 && (t & 31) == __ffs(peers) - 1)
                    atomicAdd(histogram + bin, __popc(peers));
            }
            __syncthreads();
            // Inclusive counts in descending byte order locate the winning bin.
            int size = histogram[255-t], end = size;
            for (int step = 1; step < 32; step *= 2) {
                int x = __shfl_up_sync(0xffffffffu, end, step);
                if ((t & 31) >= step) end += x;
            }
            if ((t & 31) == 31) warp_counts[t/32] = end;
            __syncthreads();
            for (int w = 0; w < t/32; ++w) end += warp_counts[w];
            if (end >= rank && end - size < rank) {
                digit = 255 - t;
                remaining = rank - (end - size);
            }
            __syncthreads();
            rank = remaining;
            prefix |= Key(digit) << shift;
            mask |= 255ULL << shift;
        }
        double cutoff = __longlong_as_double(prefix & sign ? prefix ^ sign : ~prefix);
        double sum = t == 0 ? cutoff * rank : 0.;
        #pragma unroll
        for (int i = 0; i < slots; ++i)
            if (keys[i] > prefix) sum += values[t + i*256];
        partial[t] = sum;
        for (int step = 128; step; step /= 2) {
            __syncthreads();
            if (t < step) partial[t] += partial[t+step];
        }
        if (t == 0) means[grid] = partial[0] / k;
        __syncthreads();
    }
    if (t == 0) scores[b] = wl[b] + .25*(means[1]/area) + .5*means[0];
}
