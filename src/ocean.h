#pragma once
#include "fft.h"
#include <chrono>
#include <random>

struct OceanParams {
    size_t N = 256;          // rezolucija (stepen dvojke)
    float  L = 250.0f;       // fizicka velicina mreze u metrima
    float  A = 5e-7f;        // amplituda (skalira visinu valova)
    float  windSpeed = 12.0f;
    float  windDirX = 1.0f, windDirZ = 0.0f;
    float  g = 9.81f;
    unsigned seed = 42;
    // Frekventni pojas (kaskade): band 0 = cijeli spektar, 1 = niske frekvencije (k < split),
    // 2 = visoke frekvencije (k > split). Prijelaz je gladak (cos/sin), pa je zbir snaga
    // dvije kaskade tacno jednak snazi originalnog spektra.
    int   band = 0;
    float splitLo = 0.0f, splitHi = 0.0f;   // rad/m
};

// 0..N/2-1 -> 0..N/2-1,  N/2..N-1 -> -N/2..-1
inline int freqIndex(size_t i, size_t N) {
    return i < N / 2 ? int(i) : int(i) - int(N);
}

inline float phillips(float kx, float kz, const OceanParams& p) {
    const float k2 = kx * kx + kz * kz;
    if (k2 < 1e-12f) return 0.0f;
    const float k = std::sqrt(k2);
    const float Lw = p.windSpeed * p.windSpeed / p.g;
    const float wl = std::sqrt(p.windDirX * p.windDirX + p.windDirZ * p.windDirZ);
    const float d = (kx * p.windDirX + kz * p.windDirZ) / (k * wl);
    const float l = Lw / 1000.0f;
    return p.A * std::exp(-1.0f / (k2 * Lw * Lw)) / (k2 * k2) * d * d * std::exp(-k2 * l * l);
}

// Tezina amplitude za pojas kaskade (w0^2 + w1^2 = 1).
inline float bandWeight(float k, const OceanParams& p) {
    if (p.band == 0) return 1.0f;
    float t = (k - p.splitLo) / std::max(p.splitHi - p.splitLo, 1e-6f);
    t = std::min(1.0f, std::max(0.0f, t));
    t = t * t * (3.0f - 2.0f * t);                       // smoothstep
    return p.band == 1 ? std::cos(0.5f * PI * t) : std::sin(0.5f * PI * t);
}

// h0(k): poziva se jednom. Ostaje SEKVENCIJALNO (generator slucajnih brojeva
// daje reproducibilan niz samo kad se poziva redom).
inline std::vector<cd> generateH0(const OceanParams& p) {
    const size_t N = p.N;
    std::mt19937 gen(p.seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<cd> h0(N * N);
    const float dk = 2.0f * PI / p.L;
    for (size_t r = 0; r < N; ++r)
        for (size_t c = 0; c < N; ++c) {
            const float kx = dk * float(freqIndex(c, N));
            const float kz = dk * float(freqIndex(r, N));
            const float kk = std::sqrt(kx * kx + kz * kz);
            const float amp = std::sqrt(0.5f * phillips(kx, kz, p)) * bandWeight(kk, p);
            h0[r * N + c] = cd(gauss(gen), gauss(gen)) * amp;
        }
    return h0;
}

// h(k,t) = h0(k) e^{i w t} + conj(h0(-k)) e^{-i w t}   (svaki element je nezavisan)
inline void spectrumAtTimeInto(const std::vector<cd>& h0, const OceanParams& p, float t, std::vector<cd>& h);
inline std::vector<cd> spectrumAtTime(const std::vector<cd>& h0, const OceanParams& p, float t) {
    std::vector<cd> h(p.N * p.N);
    spectrumAtTimeInto(h0, p, t, h);
    return h;
}
inline void spectrumAtTimeInto(const std::vector<cd>& h0, const OceanParams& p, float t, std::vector<cd>& h) {
    const size_t N = p.N;
    const int n = int(N);
    if (h.size() != N * N) h.resize(N * N);
    const float dk = 2.0f * PI / p.L;
#pragma omp parallel for if(gUseOmp)
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            const float kx = dk * float(freqIndex(size_t(c), N));
            const float kz = dk * float(freqIndex(size_t(r), N));
            const float w = std::sqrt(p.g * std::sqrt(kx * kx + kz * kz));
            const size_t rm = (N - size_t(r)) % N, cm = (N - size_t(c)) % N;
            const cd e = std::polar(1.0f, w * t);
            h[size_t(r) * N + size_t(c)] =
                h0[size_t(r) * N + size_t(c)] * e + std::conj(h0[rm * N + cm]) * std::conj(e);
        }
}

// Samo visine (koristi test_ocean). imagRatio = max|imag| / max|real| (test simetrije).
inline std::vector<float> computeHeights(const std::vector<cd>& h0, const OceanParams& p,
    float t, float* imagRatio = nullptr) {
    const size_t N = p.N;
    std::vector<cd> h = spectrumAtTime(h0, p, t);
    fft2d(h, N, true);
    std::vector<float> out(N * N);
    float maxRe = 0, maxIm = 0;
    for (size_t i = 0; i < N* N; ++i) {
        const cd v = h[i] * float(N * N);
        out[i] = v.real();
        maxRe = std::max(maxRe, std::abs(v.real()));
        maxIm = std::max(maxIm, std::abs(v.imag()));
    }
    if (imagRatio) *imagRatio = maxRe > 0 ? maxIm / maxRe : 0.0f;
    return out;
}

struct OceanFields {
    std::vector<float> height;
    std::vector<float> slopeX, slopeZ;
    std::vector<float> dispX, dispZ;
};

// Vremena (ms) po koracima jednog framea, za profilisanje.
struct FrameTimes {
    double spectrum = 0;   // h(k,t)
    double prep = 0;   // priprema spektara nagiba i pomaka
    double ifft = 0;   // 5 x inverzni 2D FFT
    double extract = 0;   // realni dio * N^2
};

inline OceanFields computeFields(const std::vector<cd>& h0, const OceanParams& p, float t,
    FrameTimes* tm = nullptr) {
    using clk = std::chrono::high_resolution_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
        };

    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;

    // 1) spektar u trenutku t
    const auto t0 = clk::now();
    const std::vector<cd> hk = spectrumAtTime(h0, p, t);
    const auto t1 = clk::now();

    // 2) priprema spektara polja
    std::vector<cd> hh = hk;
    std::vector<cd> sx(N * N), sz(N * N), dx(N * N), dz(N * N);
    const cd I(0.0f, 1.0f);
#pragma omp parallel for if(gUseOmp)
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            const size_t i = size_t(r) * N + size_t(c);
            const float kx = dk * float(freqIndex(size_t(c), N));
            const float kz = dk * float(freqIndex(size_t(r), N));
            const float k = std::sqrt(kx * kx + kz * kz);
            const cd v = hk[i];
            sx[i] = I * kx * v;
            sz[i] = I * kz * v;
            if (k > 1e-6f) {
                dx[i] = -I * (kx / k) * v;
                dz[i] = -I * (kz / k) * v;
            }
            else {
                dx[i] = 0.0f;
                dz[i] = 0.0f;
            }
        }
    const auto t2 = clk::now();

    // 3) pet inverznih 2D FFT-ova (svaki je interno paralelan)
    fft2d(hh, N, true);
    fft2d(sx, N, true);
    fft2d(sz, N, true);
    fft2d(dx, N, true);
    fft2d(dz, N, true);
    const auto t3 = clk::now();

    // 4) realni dio, pomnozen sa N^2
    auto toReal = [&](const std::vector<cd>& a) {
        std::vector<float> o(N * N);
        const int total = int(N * N);
        const float s = float(N * N);
#pragma omp parallel for if(gUseOmp)
        for (int i = 0; i < total; ++i) o[size_t(i)] = a[size_t(i)].real() * s;
        return o;
        };
    OceanFields f;
    f.height = toReal(hh);
    f.slopeX = toReal(sx);
    f.slopeZ = toReal(sz);
    f.dispX = toReal(dx);
    f.dispZ = toReal(dz);
    const auto t4 = clk::now();

    if (tm) {
        tm->spectrum += ms(t0, t1);
        tm->prep += ms(t1, t2);
        tm->ifft += ms(t2, t3);
        tm->extract += ms(t3, t4);
    }
    return f;
}

// ---------------------------------------------------------------------------
// Kalibracija amplitude: visina valova se zadaje preko rms visine (sigma).
// Za realizaciju iz generateH0 vrijedi E|h(k,t)|^2 = 2 P(k) w(k)^2, pa je
// varijansa visine u tacki: sigma^2 = 2 * sum_k P(k) w(k)^2.
// ---------------------------------------------------------------------------
inline double spectrumVariance(const OceanParams& p) {
    const size_t N = p.N;
    const float dk = 2.0f * PI / p.L;
    double sum = 0.0;
    for (size_t r = 0; r < N; ++r)
        for (size_t c = 0; c < N; ++c) {
            const float kx = dk * float(freqIndex(c, N));
            const float kz = dk * float(freqIndex(r, N));
            const float k = std::sqrt(kx * kx + kz * kz);
            const float w = bandWeight(k, p);
            sum += double(phillips(kx, kz, p)) * double(w) * double(w);
        }
    return 2.0 * sum;
}

// A za koju je rms visina (kaskade p) jednaka targetRms.
inline float amplitudeForRms(OceanParams p, float targetRms) {
    p.A = 1.0f;
    const double v = spectrumVariance(p);
    return v > 0 ? float(double(targetRms) * double(targetRms) / v) : 1.0f;
}

// ---------------------------------------------------------------------------
// Pakovani IFFT: dva REALNA polja se sakriju u jednu kompleksnu transformaciju.
// IFFT(A + i B) = a + i b, jer su spektri A i B Hermitovski simetricni.
// Umjesto 5 IFFT-ova po frejmu potrebna su 3: h, (nagibX + i nagibZ), (Dx + i Dz).
// Nyquistove frekvencije se u operatorima izvoda/pomaka postavljaju na 0 (nisu
// Hermitovski simetricne pa bi "curile" u drugo polje).
// ---------------------------------------------------------------------------
inline OceanFields computeFieldsPacked(const std::vector<cd>& h0, const OceanParams& p, float t,
    FrameTimes* tm = nullptr) {
    using clk = std::chrono::high_resolution_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
        };
    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;

    const auto t0 = clk::now();
    const std::vector<cd> hk = spectrumAtTime(h0, p, t);
    const auto t1 = clk::now();

    std::vector<cd> hh = hk, sp(N * N), dp(N * N);
    const cd I(0.0f, 1.0f);
#pragma omp parallel for if(gUseOmp)
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            const size_t i = size_t(r) * N + size_t(c);
            const float kx = dk * float(freqIndex(size_t(c), N));
            const float kz = dk * float(freqIndex(size_t(r), N));
            const float k = std::sqrt(kx * kx + kz * kz);
            const float kxd = (size_t(c) == N / 2) ? 0.0f : kx;
            const float kzd = (size_t(r) == N / 2) ? 0.0f : kz;
            const cd v = hk[i];
            sp[i] = (I * kxd - kzd) * v;                        // (i kx h) + i (i kz h)
            dp[i] = (k > 1e-6f) ? (kzd / k - I * (kxd / k)) * v : cd(0.0f, 0.0f);  // Dx + i Dz
        }
    const auto t2 = clk::now();

    fft2d(hh, N, true);
    fft2d(sp, N, true);
    fft2d(dp, N, true);
    const auto t3 = clk::now();

    OceanFields f;
    const int total = int(N * N);
    const float s = float(N * N);
    f.height.resize(N * N); f.slopeX.resize(N * N); f.slopeZ.resize(N * N);
    f.dispX.resize(N * N);  f.dispZ.resize(N * N);
#pragma omp parallel for if(gUseOmp)
    for (int i = 0; i < total; ++i) {
        const size_t u = size_t(i);
        f.height[u] = hh[u].real() * s;
        f.slopeX[u] = sp[u].real() * s;
        f.slopeZ[u] = sp[u].imag() * s;
        f.dispX[u] = dp[u].real() * s;
        f.dispZ[u] = dp[u].imag() * s;
    }
    const auto t4 = clk::now();
    if (tm) {
        tm->spectrum += ms(t0, t1);
        tm->prep += ms(t1, t2);
        tm->ifft += ms(t2, t3);
        tm->extract += ms(t3, t4);
    }
    return f;
}

// Samo nagibi, jedna IFFT; rezultat je interleaved (nagibX, nagibZ) po tacki, spreman za
// RG32F teksturu (kaskada sa sitnim detaljima).
inline std::vector<float> computeSlopesRG(const std::vector<cd>& h0, const OceanParams& p, float t) {
    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;
    const std::vector<cd> hk = spectrumAtTime(h0, p, t);
    std::vector<cd> sp(N * N);
    const cd I(0.0f, 1.0f);
#pragma omp parallel for if(gUseOmp)
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            const size_t i = size_t(r) * N + size_t(c);
            const float kxd = (size_t(c) == N / 2) ? 0.0f : dk * float(freqIndex(size_t(c), N));
            const float kzd = (size_t(r) == N / 2) ? 0.0f : dk * float(freqIndex(size_t(r), N));
            sp[i] = (I * kxd - kzd) * hk[i];
        }
    fft2d(sp, N, true);
    std::vector<float> rg(N * N * 2);
    const float s = float(N * N);
    for (size_t i = 0; i < N * N; ++i) {
        rg[2 * i] = sp[i].real() * s;
        rg[2 * i + 1] = sp[i].imag() * s;
    }
    return rg;
}

// ---------------------------------------------------------------------------
// Pjena preko Jacobijana (Tessendorf, jed. 45). x' = x + lambda D; J = det(dx'/dx).
// J < 1: povrsina se "skuplja", J < 0: preklapa se (talas se lomi). Pjena nastaje gdje je
// J ispod praga (bias), a zatim polako nestaje (vremenska konstanta tau, u sekundama).
// foam se cuva po tacki mreze (pomjera se zajedno sa tjemenom).
// ---------------------------------------------------------------------------
inline void updateFoam(const OceanFields& f, const OceanParams& p, float lambda, float dt,
    float bias, float gain, float tau, std::vector<float>& foam) {
    const size_t N = p.N;
    const int n = int(N);
    if (foam.size() != N * N) foam.assign(N * N, 0.0f);
    const float inv2dx = 1.0f / (2.0f * p.L / float(N));
    const float decay = tau > 0.0f ? std::exp(-dt / tau) : 0.0f;
    if (gOpt.foam) {
        // Isti racun kao dolje, ali bez cjelobrojnog dijeljenja (%): indeksi susjednih redova se racunaju
        // jednom po redu, a granicne kolone (c = 0 i c = n-1) obradjuju se posebno.
#pragma omp parallel for if(gUseOmp)
        for (int r = 0; r < n; ++r) {
            const size_t ru = size_t(r);
            const size_t rp = (r + 1 == n) ? 0 : size_t(r + 1);
            const size_t rm = (r == 0) ? size_t(n - 1) : size_t(r - 1);
            const float* dxr = &f.dispX[ru * N]; const float* dxp = &f.dispX[rp * N]; const float* dxm = &f.dispX[rm * N];
            const float* dzr = &f.dispZ[ru * N]; const float* dzp = &f.dispZ[rp * N]; const float* dzm = &f.dispZ[rm * N];
            float* fo = &foam[ru * N];
            auto cell = [&](size_t cu, size_t cp, size_t cm) {
                const float Dxx = (dxr[cp] - dxr[cm]) * inv2dx;
                const float Dxz = (dxp[cu] - dxm[cu]) * inv2dx;
                const float Dzx = (dzr[cp] - dzr[cm]) * inv2dx;
                const float Dzz = (dzp[cu] - dzm[cu]) * inv2dx;
                const float J = (1.0f + lambda * Dxx) * (1.0f + lambda * Dzz) - lambda * lambda * Dxz * Dzx;
                const float inst = std::min(1.0f, std::max(0.0f, (bias - J) * gain));
                fo[cu] = std::max(fo[cu] * decay, inst);
                };
            cell(0, 1 % N, N - 1);
            for (size_t cu = 1; cu + 1 < N; ++cu) cell(cu, cu + 1, cu - 1);
            if (N > 1) cell(N - 1, 0, N - 2);
        }
        return;
    }
#pragma omp parallel for if(gUseOmp)
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            const size_t rp = size_t((r + 1) % n), rm = size_t((r + n - 1) % n);
            const size_t cp = size_t((c + 1) % n), cm = size_t((c + n - 1) % n);
            const size_t ru = size_t(r), cu = size_t(c);
            const float Dxx = (f.dispX[ru * N + cp] - f.dispX[ru * N + cm]) * inv2dx;
            const float Dxz = (f.dispX[rp * N + cu] - f.dispX[rm * N + cu]) * inv2dx;
            const float Dzx = (f.dispZ[ru * N + cp] - f.dispZ[ru * N + cm]) * inv2dx;
            const float Dzz = (f.dispZ[rp * N + cu] - f.dispZ[rm * N + cu]) * inv2dx;
            const float J = (1.0f + lambda * Dxx) * (1.0f + lambda * Dzz) - lambda * lambda * Dxz * Dzx;
            const float inst = std::min(1.0f, std::max(0.0f, (bias - J) * gain));
            float& fo = foam[ru * N + cu];
            fo = std::max(fo * decay, inst);
        }
}

// ===========================================================================
// OPTIMIZACIJE (iskljucive se pojedinacno preko gOpt, vidi fft.h)
// ===========================================================================

// Reusable baferi izmedju frejmova (radni prostor).
struct OceanWorkspace {
    std::vector<cd> hk, hh, sp, dp;   // spektri (hk samo u skalarnom putu)
    OceanFields f;                    // izlazna polja kaskade 0
    std::vector<float> rg;            // izlaz kaskade 1 (interleaved nagibi)
};

#if OCEAN_X86
// ---- vektorski sin/cos (AVX2): 8 vrijednosti odjednom, greska oko 1e-7 za |x| <= 8192 ----
OCEAN_TARGET_AVX2
inline void sincos8(__m256 x, __m256& sOut, __m256& cOut) {
    const __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.636619772367581343f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i qi = _mm256_cvtps_epi32(qf);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(qf, _mm256_set1_ps(1.5703125f)));                    // Cody-Waite
    r = _mm256_sub_ps(r, _mm256_mul_ps(qf, _mm256_set1_ps(4.837512969970703125e-4f)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(qf, _mm256_set1_ps(7.549789948768648e-8f)));
    const __m256 z = _mm256_mul_ps(r, r);
    __m256 ps = _mm256_set1_ps(-1.9515295891e-4f);                                                 // sin(r), Cephes
    ps = _mm256_add_ps(_mm256_mul_ps(ps, z), _mm256_set1_ps(8.3321608736e-3f));
    ps = _mm256_add_ps(_mm256_mul_ps(ps, z), _mm256_set1_ps(-1.6666654611e-1f));
    ps = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(ps, z), r), r);
    __m256 pc = _mm256_set1_ps(2.443315711809948e-5f);                                             // cos(r), Cephes
    pc = _mm256_add_ps(_mm256_mul_ps(pc, z), _mm256_set1_ps(-1.388731625493765e-3f));
    pc = _mm256_add_ps(_mm256_mul_ps(pc, z), _mm256_set1_ps(4.166664568298827e-2f));
    pc = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(pc, z), z),
        _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(_mm256_set1_ps(0.5f), z)));
    const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2);
    const __m256 swapMask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(qi, one), one));
    const __m256 sres = _mm256_blendv_ps(ps, pc, swapMask);          // neparni kvadrant: sin <-> cos
    const __m256 cres = _mm256_blendv_ps(pc, ps, swapMask);
    const __m256 sSign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qi, two), 30));
    const __m256 cSign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(qi, one), two), 30));
    sOut = _mm256_xor_ps(sres, sSign);
    cOut = _mm256_xor_ps(cres, cSign);
}

// Za testove: sin/cos niza preko AVX2 (n mora biti djeljiv sa 8).
OCEAN_TARGET_AVX2
inline void sincosAvx2Array(const float* x, float* s, float* c, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        __m256 vs, vc;
        sincos8(_mm256_loadu_ps(x + i), vs, vc);
        _mm256_storeu_ps(s + i, vs);
        _mm256_storeu_ps(c + i, vc);
    }
}

// Osam kompleksnih brojeva iz odvojenih re i im vektora u dva interleaved vektora.
OCEAN_TARGET_AVX2
inline void interleave8(__m256 re, __m256 im, __m256& lo, __m256& hi) {
    const __m256 a = _mm256_unpacklo_ps(re, im);
    const __m256 b = _mm256_unpackhi_ps(re, im);
    lo = _mm256_permute2f128_ps(a, b, 0x20);
    hi = _mm256_permute2f128_ps(a, b, 0x31);
}

// y * w za 4 interleaved kompleksna broja (isti redoslijed operacija kao std::complex).
OCEAN_TARGET_AVX2
inline __m256 cmul4(__m256 y, __m256 w) {
    const __m256 wr = _mm256_moveldup_ps(w), wi = _mm256_movehdup_ps(w);
    return _mm256_addsub_ps(_mm256_mul_ps(y, wr), _mm256_mul_ps(_mm256_permute_ps(y, 0xB1), wi));
}

// Jedan red: h(k,t) = h0(k) e^{iwt} + conj(h0(-k)) e^{-iwt}, a odmah zatim (ako su izlazi zadani)
// spektri nagiba (spRow) i pomaka (dpRow). hhRow/spRow/dpRow mogu biti nullptr. mrow[c] = h0(-r,-c).
OCEAN_TARGET_AVX2
inline void spectrumRowAvx2(const cd* h0row, const cd* mrow, size_t N, float dk, float kz, float kzd,
    float g, float t, cd* hhRow, cd* spRow, cd* dpRow) {
    const int n = int(N), half = n / 2;
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256 vkz = _mm256_set1_ps(kz), vg = _mm256_set1_ps(g), vt = _mm256_set1_ps(t), vdk = _mm256_set1_ps(dk);
    const __m256 vkzd = _mm256_set1_ps(kzd), vkzdNeg = _mm256_set1_ps(-kzd);
    const __m256 conjMask = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 negZero = _mm256_set1_ps(-0.0f), eps = _mm256_set1_ps(1e-6f);
    for (int c0 = 0; c0 < n; c0 += 8) {
        const __m256i ci = _mm256_add_epi32(_mm256_set1_epi32(c0), lane);
        const __m256i lt = _mm256_cmpgt_epi32(_mm256_set1_epi32(half), ci);                    // c < N/2
        const __m256i fi = _mm256_blendv_epi8(_mm256_sub_epi32(ci, _mm256_set1_epi32(n)), ci, lt);
        const __m256 kx = _mm256_mul_ps(vdk, _mm256_cvtepi32_ps(fi));
        const __m256 kk = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(kx, kx), _mm256_mul_ps(vkz, vkz)));
        const __m256 phi = _mm256_mul_ps(_mm256_sqrt_ps(_mm256_mul_ps(vg, kk)), vt);
        __m256 sn, cs;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(negZero, phi), _mm256_set1_ps(8192.0f), _CMP_GT_OQ))) {
            alignas(32) float ph[8], ss[8], cc[8];                                           // veliki argumenti: skalarno
            _mm256_store_ps(ph, phi);
            for (int j = 0; j < 8; ++j) { ss[j] = std::sin(ph[j]); cc[j] = std::cos(ph[j]); }
            sn = _mm256_load_ps(ss); cs = _mm256_load_ps(cc);
        }
        else {
            sincos8(phi, sn, cs);
        }
        __m256 e0, e1;
        interleave8(cs, sn, e0, e1);
        const float* hp = reinterpret_cast<const float*>(h0row + c0);
        const float* mp = reinterpret_cast<const float*>(mrow + c0);
        const __m256 v0 = _mm256_add_ps(cmul4(_mm256_loadu_ps(hp), e0),
            _mm256_xor_ps(cmul4(_mm256_loadu_ps(mp), e0), conjMask));
        const __m256 v1 = _mm256_add_ps(cmul4(_mm256_loadu_ps(hp + 8), e1),
            _mm256_xor_ps(cmul4(_mm256_loadu_ps(mp + 8), e1), conjMask));
        if (hhRow) {
            float* o = reinterpret_cast<float*>(hhRow + c0);
            _mm256_storeu_ps(o, v0); _mm256_storeu_ps(o + 8, v1);
        }
        if (spRow || dpRow) {
            const __m256 isNy = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ci, _mm256_set1_epi32(half)));
            const __m256 kxd = _mm256_andnot_ps(isNy, kx);                                   // kx, osim na Nyquistu
            if (spRow) {                                                                     // (i kxd - kzd) * v
                __m256 f0, f1;
                interleave8(vkzdNeg, kxd, f0, f1);
                float* o = reinterpret_cast<float*>(spRow + c0);
                _mm256_storeu_ps(o, cmul4(v0, f0)); _mm256_storeu_ps(o + 8, cmul4(v1, f1));
            }
            if (dpRow) {                                                                     // (kzd/k - i kxd/k) * v
                const __m256 ok = _mm256_cmp_ps(kk, eps, _CMP_GT_OQ);
                const __m256 gre = _mm256_and_ps(ok, _mm256_div_ps(vkzd, kk));
                const __m256 gim = _mm256_and_ps(ok, _mm256_xor_ps(_mm256_div_ps(kxd, kk), negZero));
                __m256 g0, g1;
                interleave8(gre, gim, g0, g1);
                float* o = reinterpret_cast<float*>(dpRow + c0);
                _mm256_storeu_ps(o, cmul4(v0, g0)); _mm256_storeu_ps(o + 8, cmul4(v1, g1));
            }
        }
    }
}
#endif

// Pomocnik: priprema "ogledalnog" reda mrow[c] = h0(-r, -c).
inline void mirrorRow(const std::vector<cd>& h0, size_t N, int r, cd* mrow) {
    const size_t rm = (N - size_t(r)) % N;
    const cd* src = &h0[rm * N];
    mrow[0] = src[0];
    for (size_t c = 1; c < N; ++c) mrow[c] = src[N - c];
}

// Fuzirani prolaz (spektar + priprema) po redovima; izlazi mogu biti nullptr.
inline void spectrumPrepFused(const std::vector<cd>& h0, const OceanParams& p, float t,
    cd* hh, cd* sp, cd* dp) {
#if OCEAN_X86
    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;
#pragma omp parallel if(gUseOmp)
    {
        std::vector<cd> mrowLocal;
        cd* mrow;
        if (gOpt.workspace) {                       // bafer se zadrzava izmedju poziva (nema alokacija)
            static thread_local std::vector<cd> mrowTL;
            if (mrowTL.size() < N) mrowTL.resize(N);
            mrow = mrowTL.data();
        }
        else {
            mrowLocal.resize(N);
            mrow = mrowLocal.data();
        }
#pragma omp for
        for (int r = 0; r < n; ++r) {
            mirrorRow(h0, N, r, mrow);
            const float kz = dk * float(freqIndex(size_t(r), N));
            const float kzd = (size_t(r) == N / 2) ? 0.0f : kz;
            const size_t o = size_t(r) * N;
            spectrumRowAvx2(&h0[o], mrow, N, dk, kz, kzd, p.g, t,
                hh ? hh + o : nullptr, sp ? sp + o : nullptr, dp ? dp + o : nullptr);
        }
    }
#else
    (void)h0; (void)p; (void)t; (void)hh; (void)sp; (void)dp;
#endif
}

// Isto kao computeFieldsPacked, ali u radnom prostoru. Rezultat je referenca na ws.f.
inline const OceanFields& computeFieldsPackedWs(const std::vector<cd>& h0, const OceanParams& p, float t,
    OceanWorkspace& ws, FrameTimes* tm = nullptr) {
    using clk = std::chrono::high_resolution_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
        };
    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;
    const bool simd = gOpt.spectrum && cpuHasAvx2() && N >= 8;
    // bez radnog prostora: svaki frejm alocira nove nizove (kao u originalnoj verziji)
    auto prepareC = [&](std::vector<cd>& v) { if (gOpt.workspace) v.resize(N * N); else v = std::vector<cd>(N * N); };
    auto prepareF = [&](std::vector<float>& v) { if (gOpt.workspace) v.resize(N * N); else v = std::vector<float>(N * N); };

    const auto t0 = clk::now();
    prepareC(ws.hh); prepareC(ws.sp); prepareC(ws.dp);
    clk::time_point t1, t2;
    if (simd) {
        spectrumPrepFused(h0, p, t, ws.hh.data(), ws.sp.data(), ws.dp.data());
        t1 = t2 = clk::now();                                   // spektar i priprema su jedan prolaz
    }
    else {
        prepareC(ws.hk);
        spectrumAtTimeInto(h0, p, t, ws.hk);
        t1 = clk::now();
        ws.hh = ws.hk;
        const cd I(0.0f, 1.0f);
#pragma omp parallel for if(gUseOmp)
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c) {
                const size_t i = size_t(r) * N + size_t(c);
                const float kx = dk * float(freqIndex(size_t(c), N));
                const float kz = dk * float(freqIndex(size_t(r), N));
                const float k = std::sqrt(kx * kx + kz * kz);
                const float kxd = (size_t(c) == N / 2) ? 0.0f : kx;
                const float kzd = (size_t(r) == N / 2) ? 0.0f : kz;
                const cd v = ws.hk[i];
                ws.sp[i] = (I * kxd - kzd) * v;
                ws.dp[i] = (k > 1e-6f) ? (kzd / k - I * (kxd / k)) * v : cd(0.0f, 0.0f);
            }
        t2 = clk::now();
    }

    ifft2dRaw(ws.hh, N);
    ifft2dRaw(ws.sp, N);
    ifft2dRaw(ws.dp, N);
    const auto t3 = clk::now();

    OceanFields& f = ws.f;
    prepareF(f.height); prepareF(f.slopeX); prepareF(f.slopeZ); prepareF(f.dispX); prepareF(f.dispZ);
    const int total = int(N * N);
    const float s = ifft2dScale(N);
#pragma omp parallel for if(gUseOmp)
    for (int i = 0; i < total; ++i) {
        const size_t u = size_t(i);
        f.height[u] = ws.hh[u].real() * s;
        f.slopeX[u] = ws.sp[u].real() * s;
        f.slopeZ[u] = ws.sp[u].imag() * s;
        f.dispX[u] = ws.dp[u].real() * s;
        f.dispZ[u] = ws.dp[u].imag() * s;
    }
    const auto t4 = clk::now();
    if (tm) {
        tm->spectrum += ms(t0, t1);
        tm->prep += ms(t1, t2);
        tm->ifft += ms(t2, t3);
        tm->extract += ms(t3, t4);
    }
    return f;
}

// Isto kao computeSlopesRG, ali u radnom prostoru (kaskada 1). Rezultat je referenca na ws.rg.
inline const std::vector<float>& computeSlopesRGInto(const std::vector<cd>& h0, const OceanParams& p, float t,
    OceanWorkspace& ws) {
    const size_t N = p.N;
    const int n = int(N);
    const float dk = 2.0f * PI / p.L;
    const bool simd = gOpt.spectrum && cpuHasAvx2() && N >= 8;
    if (gOpt.workspace) { ws.sp.resize(N * N); ws.rg.resize(N * N * 2); }
    else { ws.sp = std::vector<cd>(N * N); ws.rg = std::vector<float>(N * N * 2); }
    if (simd) {
        spectrumPrepFused(h0, p, t, nullptr, ws.sp.data(), nullptr);
    }
    else {
        if (gOpt.workspace) ws.hk.resize(N * N); else ws.hk = std::vector<cd>(N * N);
        spectrumAtTimeInto(h0, p, t, ws.hk);
        const cd I(0.0f, 1.0f);
#pragma omp parallel for if(gUseOmp)
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c) {
                const size_t i = size_t(r) * N + size_t(c);
                const float kxd = (size_t(c) == N / 2) ? 0.0f : dk * float(freqIndex(size_t(c), N));
                const float kzd = (size_t(r) == N / 2) ? 0.0f : dk * float(freqIndex(size_t(r), N));
                ws.sp[i] = (I * kxd - kzd) * ws.hk[i];
            }
    }
    ifft2dRaw(ws.sp, N);
    const float s = ifft2dScale(N);
    for (size_t i = 0; i < N * N; ++i) {
        ws.rg[2 * i] = ws.sp[i].real() * s;
        ws.rg[2 * i + 1] = ws.sp[i].imag() * s;
    }
    return ws.rg;
}