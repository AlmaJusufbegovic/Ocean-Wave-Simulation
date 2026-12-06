#include "ocean.h"
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <random>
static double relDiff(const std::vector<cd>& a, const std::vector<cd>& b) {
    double m = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, double(std::abs(a[i] - b[i]))); r = std::max(r, double(std::abs(a[i]))); }
    return m / r;
}
int main() {
    std::printf("AVX2 dostupan: %s\n", cpuHasAvx2() ? "da" : "ne");
    std::mt19937 g(5); std::normal_distribution<float> d;
    for (size_t n : {4, 8, 16, 64, 256, 1024}) {
        std::vector<cd> x(n); for (auto& v : x) v = cd(d(g), d(g));
        const FftPlan& p = fftPlan(n);
        auto s = x, v = x, si = x, vi = x;
        gSimd = false; fftPlanned(s.data(), p, false); fftPlanned(si.data(), p, true);
        gSimd = true;  fftPlanned(v.data(), p, false); fftPlanned(vi.data(), p, true);
        auto ref = dft_naive(x);
        std::printf("1D n=%zu: SIMD vs skalarno fwd %.1e inv %.1e | SIMD vs naivni DFT %.1e\n", n, relDiff(s, v), relDiff(si, vi), relDiff(v, ref));
    }
    for (size_t N : {8, 64, 256}) {
        std::vector<cd> x(N * N); for (auto& v : x) v = cd(d(g), d(g));
        auto a = x, b = x, c = x;
        gSimd = false; fft2d_fast(a, N, true, false);
        gSimd = true;  fft2d_fast(b, N, true, false);
        gUseOmp = true; omp_set_num_threads(4); fft2d_fast(c, N, true, false); gUseOmp = false;
        std::printf("2D N=%zu: SIMD vs skalarno %.1e | SIMD OpenMP vs SIMD seq %g\n", N, relDiff(a, b), relDiff(b, c));
    }
    using clk = std::chrono::high_resolution_clock;
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (size_t N : {128, 256, 512}) {
        std::vector<cd> x(N * N); for (auto& v : x) v = cd(d(g), d(g));
        std::vector<double> t0, t1, t2;
        for (int r = 0; r < 15; ++r) {
            auto a = x; auto s = clk::now(); fft2d(a, N, true); auto e = clk::now(); t0.push_back(std::chrono::duration<double, std::milli>(e - s).count());
            gSimd = false; auto b = x; s = clk::now(); fft2d_fast(b, N, true, false); e = clk::now(); t1.push_back(std::chrono::duration<double, std::milli>(e - s).count());
            gSimd = true;  auto c = x; s = clk::now(); fft2d_fast(c, N, true, false); e = clk::now(); t2.push_back(std::chrono::duration<double, std::milli>(e - s).count());
        }
        std::printf("fft2d 1 nit N=%zu: stara %.2f | brza (skalarno) %.2f | brza + SIMD %.2f ms  (SIMD/skalarno %.2fx, ukupno %.2fx)\n",
                    N, med(t0), med(t1), med(t2), med(t1) / med(t2), med(t0) / med(t2));
    }
}
