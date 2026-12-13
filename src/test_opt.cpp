#include "ocean.h"
#include <omp.h>
#include <cstdio>
#include <random>
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, double(std::fabs(a[i] - b[i]))); r = std::max(r, double(std::fabs(a[i]))); }
    return r > 0 ? m / r : m;
}
int main() {
    // sincos tacnost
    std::vector<float> x(1 << 16), s(x.size()), c(x.size());
    std::mt19937 g(1); std::uniform_real_distribution<float> d(-8000.0f, 8000.0f);
    for (auto& v : x) v = d(g);
    sincosAvx2Array(x.data(), s.data(), c.data(), x.size());
    double es = 0, ec = 0;
    for (size_t i = 0; i < x.size(); ++i) { es = std::max(es, std::fabs(double(s[i]) - std::sin(double(x[i])))); ec = std::max(ec, std::fabs(double(c[i]) - std::cos(double(x[i])))); }
    std::printf("sincos8: max |greska| sin %.2e cos %.2e (|x| <= 8000)\n", es, ec);
    // fuzirani FFT
    gSimd = true;
    for (size_t n : {8, 16, 64, 256, 1024}) {
        std::vector<cd> in(n); std::mt19937 g2(3); std::normal_distribution<float> nd;
        for (auto& v : in) v = cd(nd(g2), nd(g2));
        const FftPlan& p = fftPlan(n);
        for (bool inv : {false, true}) {
            auto a = in, b = in;
            gOpt.fftFused = false; fftPlanned(a.data(), p, inv);
            gOpt.fftFused = true;  fftPlanned(b.data(), p, inv);
            double m = 0, r = 0; for (size_t i = 0; i < n; ++i) { m = std::max(m, double(std::abs(a[i] - b[i]))); r = std::max(r, double(std::abs(a[i]))); }
            std::printf("fuzirani FFT n=%zu %s: razlika naspram dosadasnje %.2e\n", n, inv ? "inv" : "fwd", m / r);
        }
    }
    gOpt.fftFused = false;
    // polja
    OceanParams p; p.N = 256; p.L = 400; p.windSpeed = 14; p.A = 1e-6f; p.band = 1; p.splitLo = 0.8f; p.splitHi = 1.4f;
    auto h0 = generateH0(p);
    gFastFft = true; gSimd = true; gUseOmp = false;
    setAllOpt(false);
    OceanWorkspace w0; const OceanFields ref = computeFieldsPackedWs(h0, p, 3.0f, w0);
    const OceanFields orig = computeFieldsPacked(h0, p, 3.0f);
    std::printf("Ws (sve OFF) naspram computeFieldsPacked: h %.1e dx %.1e (treba 0)\n", rel(ref.height, orig.height), rel(ref.dispX, orig.dispX));
    const char* names[5] = { "fftFused", "spectrum", "workspace", "foam", "colVec" };
    for (int k = 0; k < 5; ++k) {
        setAllOpt(false);
        (k == 0 ? gOpt.fftFused : k == 1 ? gOpt.spectrum : k == 2 ? gOpt.workspace : k == 3 ? gOpt.foam : gOpt.colVec) = true;
        OceanWorkspace w; const OceanFields f = computeFieldsPackedWs(h0, p, 3.0f, w);
        std::printf("samo %-9s: h %.1e sx %.1e sz %.1e dx %.1e dz %.1e\n", names[k], rel(ref.height, f.height), rel(ref.slopeX, f.slopeX), rel(ref.slopeZ, f.slopeZ), rel(ref.dispX, f.dispX), rel(ref.dispZ, f.dispZ));
    }
    setAllOpt(true);
    OceanWorkspace wa; const OceanFields fa = computeFieldsPackedWs(h0, p, 3.0f, wa);
    std::printf("sve ON naspram originala:   h %.1e sx %.1e sz %.1e dx %.1e dz %.1e\n", rel(orig.height, fa.height), rel(orig.slopeX, fa.slopeX), rel(orig.slopeZ, fa.slopeZ), rel(orig.dispX, fa.dispX), rel(orig.dispZ, fa.dispZ));
    gUseOmp = true; omp_set_num_threads(8);
    OceanWorkspace wb; const OceanFields fb = computeFieldsPackedWs(h0, p, 3.0f, wb);
    std::printf("sve ON, OpenMP naspram sekvencijalno: h %g dx %g (treba 0)\n", rel(fa.height, fb.height), rel(fa.dispX, fb.dispX));
    // pjena: identicno?
    gUseOmp = false;
    std::vector<float> fo1(256 * 256, 0.1f), fo2 = fo1;
    gOpt.foam = false; updateFoam(orig, p, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, fo1);
    gOpt.foam = true;  updateFoam(orig, p, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, fo2);
    std::printf("updateFoam bez %% naspram originala: %g (treba 0)\n", rel(fo1, fo2));
    // kaskada 1
    OceanParams p1 = p; p1.N = 128; p1.L = 40; p1.band = 2; auto h1 = generateH0(p1);
    setAllOpt(false); OceanWorkspace w1a; const std::vector<float> r1 = computeSlopesRGInto(h1, p1, 3.0f, w1a);
    const std::vector<float> r1o = computeSlopesRG(h1, p1, 3.0f);
    setAllOpt(true); OceanWorkspace w1b; const std::vector<float>& r2 = computeSlopesRGInto(h1, p1, 3.0f, w1b);
    std::printf("kaskada 1: Ws OFF naspram originala %g, sve ON naspram originala %.1e\n", rel(r1, r1o), rel(r1o, r2));
}