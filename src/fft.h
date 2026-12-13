#pragma once
#include <complex>
#include <vector>
#include <cmath>
#include <utility>
#include <algorithm>
#include <map>

using cd = std::complex<float>;
constexpr float PI = 3.14159265358979f;

// Globalni prekidac: true = OpenMP paralelizacija ukljucena, false = sekvencijalno.
// (omogucava poredjenje obje verzije u ISTOM programu)
inline bool gUseOmp = false;

// Globalni prekidac: true = brza FFT (tablice, blokovi kolona, bez dijeljenja), false = stara FFT.
inline bool gFastFft = false;

// In-place radix-2 FFT jedne linije. a.size() mora biti stepen dvojke.
// inverse = true: inverzna transformacija, sa dijeljenjem sa N.
inline void fft(std::vector<cd>& a, bool inverse) {
    const size_t n = a.size();

    // 1) bit-reversal permutacija
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    // 2) butterfly prolazi
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = 2.0f * PI / float(len) * (inverse ? 1.0f : -1.0f);
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; ++k) {
                cd w = std::polar(1.0f, ang * float(k));
                cd u = a[i + k];
                cd v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }

    if (inverse)
        for (auto& x : a) x /= float(n);
}

// Spori referentni DFT (N^2), u double preciznosti, samo za testiranje.
inline std::vector<cd> dft_naive(const std::vector<cd>& x) {
    const size_t n = x.size();
    std::vector<cd> out(n);
    for (size_t k = 0; k < n; ++k) {
        std::complex<double> s = 0;
        for (size_t t = 0; t < n; ++t) {
            double ang = -2.0 * 3.14159265358979323846 * double(k) * double(t) / double(n);
            s += std::complex<double>(x[t]) * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        out[k] = cd(float(s.real()), float(s.imag()));
    }
    return out;
}

// 2D FFT nad nn x nn mrezom (row-major).
// Paralelizacija: redovi su medjusobno nezavisni, kolone su medjusobno nezavisne.
// Izmedju ta dva prolaza mora postojati barijera (implicitna na kraju "omp for").
inline void fft2d(std::vector<cd>& a, size_t nn, bool inverse) {
    const int n = int(nn);                  // OpenMP 2.0 (MSVC) trazi oznacen int kao brojac
#pragma omp parallel if(gUseOmp)
    {
        std::vector<cd> line(nn);           // svaka nit ima SVOJ privremeni niz

#pragma omp for
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) line[c] = a[size_t(r) * nn + size_t(c)];
            fft(line, inverse);
            for (int c = 0; c < n; ++c) a[size_t(r) * nn + size_t(c)] = line[c];
        }
        // <- barijera: kolone smiju poceti tek kad su svi redovi gotovi

#pragma omp for
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) line[r] = a[size_t(r) * nn + size_t(c)];
            fft(line, inverse);
            for (int r = 0; r < n; ++r) a[size_t(r) * nn + size_t(c)] = line[r];
        }
    }
}

// Spori referentni 2D DFT (N^4), samo za testiranje na malim N.
inline std::vector<cd> dft2d_naive(const std::vector<cd>& x, size_t n) {
    const double TWO_PI = 6.28318530717958647692;
    std::vector<cd> out(n * n);
    for (size_t u = 0; u < n; ++u)
        for (size_t v = 0; v < n; ++v) {
            std::complex<double> s = 0;
            for (size_t r = 0; r < n; ++r)
                for (size_t c = 0; c < n; ++c) {
                    double ang = -TWO_PI * double(u * r + v * c) / double(n);
                    s += std::complex<double>(x[r * n + c]) *
                        std::complex<double>(std::cos(ang), std::sin(ang));
                }
            out[u * n + v] = cd(float(s.real()), float(s.imag()));
        }
    return out;
}

// ===========================================================================
// BRZA FFT (optimizacije nastale na osnovu profilisanja u AMD uProf-u)
//   1) tablica twiddle faktora umjesto std::polar (sin/cos) u svakom leptiru,
//   2) tablica bit-reversal permutacije,
//   3) redovi se transformisu NA MJESTU (bez kopiranja u privremeni niz),
//   4) kolone se obradjuju u BLOKOVIMA od 8 (8 x 8 B = jedna keš linija),
//   5) bez dijeljenja sa N unutar FFT-a (za okean je potrebna cista suma).
// Rezultat je isti kao kod stare FFT (do na zaokruzivanje), osim normalizacije:
// fft2d_fast(a, n, true, false) odgovara  fft2d(a, n, true) * n^2.
// ===========================================================================
struct FftPlan {
    size_t n = 0;
    std::vector<unsigned> rev;   // bit-reversal permutacija
    // Twiddle faktori po fazama, UZASTOPNO u memoriji (pogodno za SIMD i keš):
    // za fazu sa half = len/2 vrijedi tw[half - 1 + k] = exp(-2 pi i k / len), k = 0..half-1.
    std::vector<cd> tw;
};

inline FftPlan makeFftPlan(size_t n) {
    FftPlan p;
    p.n = n;
    p.rev.resize(n);
    size_t bits = 0;
    while ((size_t(1) << bits) < n) ++bits;
    for (size_t i = 0; i < n; ++i) {
        size_t r = 0;
        for (size_t b = 0; b < bits; ++b)
            if (i & (size_t(1) << b)) r |= size_t(1) << (bits - 1 - b);
        p.rev[i] = unsigned(r);
    }
    p.tw.resize(n > 1 ? n - 1 : 1);
    for (size_t half = 1; half < n; half <<= 1) {
        const size_t len = half << 1;
        for (size_t k = 0; k < half; ++k) {
            const double ang = -2.0 * 3.14159265358979323846 * double(k) / double(len);
            p.tw[half - 1 + k] = cd(float(std::cos(ang)), float(std::sin(ang)));
        }
    }
    return p;
}

// Plan se pravi jednom po velicini. Poziva se IZVAN paralelnog regiona (nije thread-safe).
inline const FftPlan& fftPlan(size_t n) {
    static std::map<size_t, FftPlan> cache;
    auto it = cache.find(n);
    if (it == cache.end()) it = cache.emplace(n, makeFftPlan(n)).first;
    return it->second;
}

// Bit-reversal permutacija (tablica).
inline void fftBitReverse(cd* a, const FftPlan& p) {
    const size_t n = p.n;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = p.rev[i];
        if (i < j) std::swap(a[i], a[j]);
    }
}

// Jedna faza leptira (skalarno), len = 2 * half.
inline void fftStageScalar(cd* a, const FftPlan& p, size_t len, bool inverse) {
    const size_t n = p.n, half = len >> 1;
    const cd* tw = &p.tw[half - 1];
    const float sgn = inverse ? -1.0f : 1.0f;
    for (size_t i = 0; i < n; i += len) {
        for (size_t k = 0; k < half; ++k) {
            const float wr = tw[k].real(), wi = sgn * tw[k].imag();
            const cd x = a[i + k];
            const cd y = a[i + k + half];
            // v = y * w (rucno, bez poziva std::complex operatora)
            const float vr = y.real() * wr - y.imag() * wi;
            const float vi = y.real() * wi + y.imag() * wr;
            a[i + k] = cd(x.real() + vr, x.imag() + vi);
            a[i + k + half] = cd(x.real() - vr, x.imag() - vi);
        }
    }
}

// ===========================================================================
// SIMD (AVX2): obrada 4 kompleksna broja (8 floatova) istovremeno.
// Podaci su smjesteni naizmjenicno (re, im, re, im, ...). Mnozenje y * w za 4 broja:
//   wr = [wr0 wr0 wr1 wr1 ...]   (moveldup)       wi = [wi0 wi0 wi1 wi1 ...]   (movehdup)
//   ys = [yi0 yr0 yi1 yr1 ...]   (permute 0xB1)
//   v  = addsub(y * wr, ys * wi) = [yr wr - yi wi, yi wr + yr wi, ...]
// Za inverznu transformaciju predznak od wi se mijenja (konjugovani twiddle).
// Faze sa half = 1 i half = 2 (len = 2 i 4) ostaju skalarne (malo posla, kratke petlje).
// Koristi se samo ako procesor podrzava AVX2 (provjera u vrijeme izvrsavanja).
// ===========================================================================
#if defined(__x86_64__) || defined(_M_X64)
#define OCEAN_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define OCEAN_TARGET_AVX2
#else
#define OCEAN_TARGET_AVX2 __attribute__((target("avx2")))
#endif
#else
#define OCEAN_X86 0
#endif

// Globalni prekidac: true = koristi SIMD (AVX2) ako je dostupan.
inline bool gSimd = false;

// Prekidaci cetiri dodatne optimizacije (svaka se moze iskljuciti radi poredjenja):
//   fftFused  : prve dvije faze FFT-a spojene u jedan radix-4 prolaz koji cita u bit-reversal redoslijedu
//   spectrum  : AVX2 spektar (vektorski sin/cos) spojen sa pripremom spektara nagiba i pomaka u jedan prolaz
//   workspace : ponovna upotreba bafera izmedju frejmova (nema alokacija, nema stranicnih gresaka)
//   foam      : updateFoam bez operatora % (indeksi redova izvan petlje, granicne kolone posebno)
//   colVec    : kolone se obradjuju vertikalnim SIMD-om: blok kolona se kopira (uz bit-reversal redova) u tile
//               po redovima, a svaki leptir obradjuje 8 (ili 4) kolona odjednom; nema transponovanja
struct OptFlags { bool fftFused = false, spectrum = false, workspace = false, foam = false, colVec = false; };
inline OptFlags gOpt;
inline void setAllOpt(bool on) { gOpt.fftFused = gOpt.spectrum = gOpt.workspace = gOpt.foam = gOpt.colVec = on; }

inline bool cpuHasAvx2() {
#if OCEAN_X86
    static const bool value = []() -> bool {
#if defined(_MSC_VER)
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool avx = (info[2] & (1 << 28)) != 0;
        if (!osxsave || !avx) return false;
        if ((_xgetbv(0) & 6) != 6) return false;      // OS cuva YMM registre
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;             // AVX2
#else
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
#endif
        }();
    return value;
#else
    return false;
#endif
}

#if OCEAN_X86
OCEAN_TARGET_AVX2
inline void fftStagesAvx2(cd* a, const FftPlan& p, bool inverse) {
    const size_t n = p.n;
    fftStageScalar(a, p, 2, inverse);
    fftStageScalar(a, p, 4, inverse);
    float* f = reinterpret_cast<float*>(a);
    const __m256 sign = _mm256_set1_ps(inverse ? -0.0f : 0.0f);
    for (size_t len = 8; len <= n; len <<= 1) {
        const size_t half = len >> 1;
        const float* tw = reinterpret_cast<const float*>(&p.tw[half - 1]);
        for (size_t i = 0; i < n; i += len) {
            float* x = f + 2 * i;
            float* y = x + 2 * half;
            for (size_t k = 0; k < half; k += 4) {
                const __m256 w = _mm256_loadu_ps(tw + 2 * k);
                const __m256 wr = _mm256_moveldup_ps(w);
                const __m256 wi = _mm256_xor_ps(_mm256_movehdup_ps(w), sign);
                const __m256 xv = _mm256_loadu_ps(x + 2 * k);
                const __m256 yv = _mm256_loadu_ps(y + 2 * k);
                const __m256 ys = _mm256_permute_ps(yv, 0xB1);
                const __m256 v = _mm256_addsub_ps(_mm256_mul_ps(yv, wr), _mm256_mul_ps(ys, wi));
                _mm256_storeu_ps(x + 2 * k, _mm256_add_ps(xv, v));
                _mm256_storeu_ps(y + 2 * k, _mm256_sub_ps(xv, v));
            }
        }
    }
}
#endif

#if OCEAN_X86
// Spojeni prolaz: bit-reversal + faze len = 2 i 4 u jednom radix-4 prolazu (a -> buf, citanje u
// bit-reversal redoslijedu), zatim AVX2 faze len >= 8 na buf, a zadnja faza pise rezultat nazad u a.
// Time nestaju zasebni bit-reversal (zamjene) i dva skalarna prolaza.
OCEAN_TARGET_AVX2
inline void fftFusedAvx2(cd* a, const FftPlan& p, bool inverse) {
    const size_t n = p.n;
    static thread_local std::vector<cd> tlBuf;
    if (tlBuf.size() < n) tlBuf.resize(n);
    cd* buf = tlBuf.data();
    const unsigned* rev = p.rev.data();
    for (size_t i = 0; i < n; i += 4) {
        const cd x0 = a[rev[i]], x1 = a[rev[i + 1]], x2 = a[rev[i + 2]], x3 = a[rev[i + 3]];
        const float y0r = x0.real() + x1.real(), y0i = x0.imag() + x1.imag();
        const float y1r = x0.real() - x1.real(), y1i = x0.imag() - x1.imag();
        const float y2r = x2.real() + x3.real(), y2i = x2.imag() + x3.imag();
        const float y3r = x2.real() - x3.real(), y3i = x2.imag() - x3.imag();
        const float tr = inverse ? -y3i : y3i;          // w * y3, w = -i (direktna) ili +i (inverzna)
        const float ti = inverse ? y3r : -y3r;
        buf[i] = cd(y0r + y2r, y0i + y2i);
        buf[i + 2] = cd(y0r - y2r, y0i - y2i);
        buf[i + 1] = cd(y1r + tr, y1i + ti);
        buf[i + 3] = cd(y1r - tr, y1i - ti);
    }
    float* fb = reinterpret_cast<float*>(buf);
    float* fa = reinterpret_cast<float*>(a);
    const __m256 sign = _mm256_set1_ps(inverse ? -0.0f : 0.0f);
    for (size_t len = 8; len <= n; len <<= 1) {
        const size_t half = len >> 1;
        const float* tw = reinterpret_cast<const float*>(&p.tw[half - 1]);
        float* dst = (len == n) ? fa : fb;              // zadnja faza pise u izlaz
        for (size_t i = 0; i < n; i += len) {
            const float* x = fb + 2 * i;
            const float* y = x + 2 * half;
            float* dx = dst + 2 * i;
            float* dy = dx + 2 * half;
            for (size_t k = 0; k < half; k += 4) {
                const __m256 w = _mm256_loadu_ps(tw + 2 * k);
                const __m256 wr = _mm256_moveldup_ps(w);
                const __m256 wi = _mm256_xor_ps(_mm256_movehdup_ps(w), sign);
                const __m256 xv = _mm256_loadu_ps(x + 2 * k);
                const __m256 yv = _mm256_loadu_ps(y + 2 * k);
                const __m256 ys = _mm256_permute_ps(yv, 0xB1);
                const __m256 v = _mm256_addsub_ps(_mm256_mul_ps(yv, wr), _mm256_mul_ps(ys, wi));
                _mm256_storeu_ps(dx + 2 * k, _mm256_add_ps(xv, v));
                _mm256_storeu_ps(dy + 2 * k, _mm256_sub_ps(xv, v));
            }
        }
    }
}
#endif

#if OCEAN_X86
// Kolone, vertikalni SIMD. Blok od BC = 4*V susjednih kolona (jedan red bloka je BC kompleksnih brojeva,
// V 256-bitnih vektora) kopira se u tile po REDOVIMA, i to odmah u bit-reversal redoslijedu
// (tile[rev[r]]). Leptiri se zatim rade izmedju redova tile-a: jedan leptir obradjuje svih BC kolona,
// a twiddle faktor je isti za sve kolone (broadcast). Nema transponovanja, nema skalarnih faza.
template <int V>
OCEAN_TARGET_AVX2
inline void fftColumnBlockAvx2(cd* a, size_t nn, size_t c0, const FftPlan& p, bool inverse, cd* tile) {
    constexpr size_t BC = size_t(4 * V);
    const size_t n = p.n;
    for (size_t r = 0; r < n; ++r) {                         // ucitaj (red r -> red rev[r])
        const float* src = reinterpret_cast<const float*>(a + r * nn + c0);
        float* dst = reinterpret_cast<float*>(tile + size_t(p.rev[r]) * BC);
        for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_loadu_ps(src + 8 * v));
    }
    float* f = reinterpret_cast<float*>(tile);
    const __m256 sign = _mm256_set1_ps(inverse ? -0.0f : 0.0f);
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t half = len >> 1;
        const cd* tw = &p.tw[half - 1];
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < half; ++k) {
                float* x = f + 2 * (i + k) * BC;
                float* y = f + 2 * (i + k + half) * BC;
                const __m256 wr = _mm256_set1_ps(tw[k].real());
                const __m256 wi = _mm256_xor_ps(_mm256_set1_ps(tw[k].imag()), sign);
                for (int v = 0; v < V; ++v) {
                    const __m256 xv = _mm256_loadu_ps(x + 8 * v);
                    const __m256 yv = _mm256_loadu_ps(y + 8 * v);
                    const __m256 ys = _mm256_permute_ps(yv, 0xB1);
                    const __m256 t = _mm256_addsub_ps(_mm256_mul_ps(yv, wr), _mm256_mul_ps(ys, wi));
                    _mm256_storeu_ps(x + 8 * v, _mm256_add_ps(xv, t));
                    _mm256_storeu_ps(y + 8 * v, _mm256_sub_ps(xv, t));
                }
            }
    }
    for (size_t r = 0; r < n; ++r) {                         // vrati
        const float* src = reinterpret_cast<const float*>(tile + r * BC);
        float* dst = reinterpret_cast<float*>(a + r * nn + c0);
        for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_loadu_ps(src + 8 * v));
    }
}

// Mnozenje niza skalarom (AVX2); n je broj floatova (djeljiv sa 8).
OCEAN_TARGET_AVX2
inline void scaleArrayAvx2(float* p, size_t n, float s) {
    const __m256 vs = _mm256_set1_ps(s);
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_loadu_ps(p + i), vs));
}
#endif

// 1D FFT jedne linije od plan.n elemenata, na mjestu, BEZ normalizacije.
inline void fftPlanned(cd* a, const FftPlan& p, bool inverse) {
#if OCEAN_X86
    if (gSimd && gOpt.fftFused && p.n >= 8 && cpuHasAvx2()) {
        fftFusedAvx2(a, p, inverse);
        return;
    }
#endif
    fftBitReverse(a, p);
#if OCEAN_X86
    if (gSimd && p.n >= 8 && cpuHasAvx2()) {
        fftStagesAvx2(a, p, inverse);
        return;
    }
#endif
    for (size_t len = 2; len <= p.n; len <<= 1) fftStageScalar(a, p, len, inverse);
}

// 2D FFT nn x nn. normalize = true dijeli rezultat sa nn^2 (kao stara fft2d pri inverse = true).
inline void fft2d_fast(std::vector<cd>& a, size_t nn, bool inverse, bool normalize = false) {
    const FftPlan& plan = fftPlan(nn);          // izvan paralelnog regiona
    const int n = int(nn);
#if OCEAN_X86
    const bool colVec = gSimd && gOpt.colVec && n >= 8 && cpuHasAvx2();
    const int V = (n <= 256) ? 2 : 1;           // blok je 8 (V=2) ili 4 (V=1) kolone; tile je najvise 16 KB (stane u L1)
    const int Bc = colVec ? 4 * V : (n >= 8 ? 8 : n);
#else
    const bool colVec = false;
    const int Bc = n >= 8 ? 8 : n;              // blok kolona
#endif
    const int nb = n / Bc;
#pragma omp parallel if(gUseOmp)
    {
        std::vector<cd> tileLocal;
        cd* tile;
        if (gOpt.workspace) {                   // bafer se zadrzava izmedju poziva (nema alokacija po frejmu)
            static thread_local std::vector<cd> tileTL;
            if (tileTL.size() < size_t(Bc) * nn) tileTL.resize(size_t(Bc) * nn);
            tile = tileTL.data();
        }
        else {
            tileLocal.resize(size_t(Bc) * nn);  // privatni bafer svake niti (alokacija u svakom pozivu)
            tile = tileLocal.data();
        }

#pragma omp for
        for (int r = 0; r < n; ++r)
            fftPlanned(&a[size_t(r) * nn], plan, inverse);      // redovi na mjestu
        // barijera: kolone smiju poceti tek kad su svi redovi gotovi

#pragma omp for
        for (int cb = 0; cb < nb; ++cb) {
            const size_t c0 = size_t(cb) * size_t(Bc);
#if OCEAN_X86
            if (colVec) {                                         // vertikalni SIMD (bez transponovanja)
                if (V == 2) fftColumnBlockAvx2<2>(a.data(), nn, c0, plan, inverse, tile);
                else        fftColumnBlockAvx2<1>(a.data(), nn, c0, plan, inverse, tile);
                continue;
            }
#endif
            for (size_t r = 0; r < nn; ++r)                       // ucitaj blok kolona
                for (int j = 0; j < Bc; ++j)
                    tile[size_t(j) * nn + r] = a[r * nn + c0 + size_t(j)];
            for (int j = 0; j < Bc; ++j)
                fftPlanned(&tile[size_t(j) * nn], plan, inverse);
            for (size_t r = 0; r < nn; ++r)                       // vrati blok kolona
                for (int j = 0; j < Bc; ++j)
                    a[r * nn + c0 + size_t(j)] = tile[size_t(j) * nn + r];
        }
    }
    if (normalize) {
        const float inv = 1.0f / float(nn * nn);
        const size_t total = nn * nn;
#if OCEAN_X86
        if (gSimd && cpuHasAvx2() && (2 * total) % 4096 == 0) {     // AVX2, blokovi od 4096 floatova po niti
            float* f = reinterpret_cast<float*>(a.data());
            const int chunks = int((2 * total) / 4096);               // brojac ostaje int (OpenMP 2.0 u MSVC-u), a
#pragma omp parallel for if(gUseOmp)                      // pomaci se racunaju u size_t
            for (int ch = 0; ch < chunks; ++ch) scaleArrayAvx2(f + size_t(ch) * 4096, 4096, inv);
            return;
        }
#endif
        const int tot = int(total);
#pragma omp parallel for if(gUseOmp)
        for (int i = 0; i < tot; ++i) a[size_t(i)] *= inv;
    }
}

// Inverzna 2D FFT za okean: vraca CISTU SUMU (bez dijeljenja sa N^2) kada je gFastFft = true;
// inace radi stara fft2d (koja dijeli sa N^2), pa pozivalac mora pomnoziti sa N^2.
inline void ifft2dRaw(std::vector<cd>& a, size_t nn) {
    if (gFastFft) fft2d_fast(a, nn, true, false);
    else fft2d(a, nn, true);
}
// Faktor kojim treba pomnoziti rezultat ifft2dRaw da se dobije suma.
inline float ifft2dScale(size_t nn) { return gFastFft ? 1.0f : float(nn * nn); }