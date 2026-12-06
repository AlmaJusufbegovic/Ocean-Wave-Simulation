<<<<<<< Updated upstream
// Profilisanje i poredjenje: sekvencijalno vs OpenMP (1, 2, 4, 8 niti), za tri varijante:
//   "5 IFFT" : osnovna varijanta (computeFields)  - 5 inverznih 2D FFT-ova po frejmu
//   "3 IFFT" : pakovana varijanta (computeFieldsPacked) - dva realna polja u jednom IFFT-u
//   "frame"  : pun frame kao u viewer-u: pakovana kaskada 0 + pjena (Jacobijan) + kaskada 1 (nagibi)
// Mjeri se samo racunanje (bez OpenGL-a, bez pripreme tjemena).
// Pokretanje:  bench.exe          (puno mjerenje, oko 3 minute)
//              bench.exe quick    (brzi probni prolaz, N = 128 i 256)
=======
// Matematicki benchmark i profilisanje (BEZ vizualizacije: nema OpenGL-a, nema crtanja).
//
// Varijante (racunanje jednog frejma):
//   "5 IFFT"   osnovna (computeFields), stara FFT
//   "3 IFFT"   pakovana (computeFieldsPacked), stara FFT
//   "3 IFFT+"  pakovana, brza FFT (tablice, redovi na mjestu, kolone u blokovima, bez dijeljenja)
//   "3 IFFT++" pakovana, brza FFT + SIMD (AVX2)
//   "frame"    pun frame (pakovana kaskada 0 + pjena + kaskada 1), stara FFT
//   "frame+"   isto, brza FFT
//   "frame++"  isto, brza FFT + SIMD (AVX2)
//   "3 IFFT+++" / "frame+++"  sve cetiri dodatne optimizacije (vidi gOpt u fft.h): spojeni prolaz FFT-a,
//              AVX2 spektar + priprema, radni prostor (ponovna upotreba bafera), updateFoam bez %
//
// Nacini pokretanja:
//   bench.exe                      puno mjerenje vremena (nekoliko minuta)
//   bench.exe quick                brzi probni prolaz (N = 128 i 256)
//   bench.exe mem [N]              profil MEMORIJE: alokacije, stranicne greske, radni skup (N = 256 podrazumijevano)
//   bench.exe ablate [N]           doprinos svake od cetiri optimizacije (frame+++ sa po jednom iskljucenom)
//   bench.exe profile V N S T      samo JEDNA varijanta, N, S sekundi, T niti (za uProf; V = 5ifft, 3ifft, 3ifft+,
//                                  3ifft++, 3ifft+++, frame, frame+, frame++, frame+++), npr.  bench.exe profile frame++ 256 40 8
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#endif
>>>>>>> Stashed changes
#include "ocean.h"
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

// ===========================================================================
// Brojaci alokacija: zamjena globalnih operatora new/delete.
// Svaka alokacija dobije zaglavlje od 16 B sa velicinom (cuva poravnanje od 16 B).
// ===========================================================================
namespace memstat {
    static std::atomic<unsigned long long> calls{ 0 }, bigCalls{ 0 }, bytes{ 0 }, bigBytes{ 0 }, live{ 0 }, peak{ 0 };
    static const size_t HDR = 16;
    static const size_t BIG = 64 * 1024;   // "velika" alokacija: >= 64 KB (nizovi frejma)

    inline void* alloc(size_t n) {
        if (n > (size_t(-1) >> 2)) throw std::bad_alloc();      // zastita od preljeva
        void* raw = std::malloc(n + HDR);
        if (!raw) throw std::bad_alloc();
        *static_cast<size_t*>(raw) = n;
        calls.fetch_add(1, std::memory_order_relaxed);
        bytes.fetch_add(n, std::memory_order_relaxed);
        if (n >= BIG) {
            bigCalls.fetch_add(1, std::memory_order_relaxed);
            bigBytes.fetch_add(n, std::memory_order_relaxed);
        }
        const unsigned long long cur = live.fetch_add(n, std::memory_order_relaxed) + n;
        unsigned long long pk = peak.load(std::memory_order_relaxed);
        while (cur > pk && !peak.compare_exchange_weak(pk, cur, std::memory_order_relaxed)) {}
        return static_cast<char*>(raw) + HDR;
    }
    inline void release(void* p) {
        if (!p) return;
        char* raw = static_cast<char*>(p) - HDR;
        live.fetch_sub(*reinterpret_cast<size_t*>(raw), std::memory_order_relaxed);
        std::free(raw);
    }
    inline void resetWindow() {         // pocetak mjernog prozora; ziva memorija ostaje kao bazna vrijednost
        calls = 0; bigCalls = 0; bytes = 0; bigBytes = 0;
        peak = live.load();
    }
}
void* operator new(std::size_t n) { return memstat::alloc(n); }
void* operator new[](std::size_t n) { return memstat::alloc(n); }
void operator delete(void* p) noexcept { memstat::release(p); }
void operator delete[](void* p) noexcept { memstat::release(p); }
void operator delete(void* p, std::size_t) noexcept { memstat::release(p); }
void operator delete[](void* p, std::size_t) noexcept { memstat::release(p); }

// Brojaci operativnog sistema: stranicne greske (page faults) i radni skup.
struct OsMem {
    unsigned long long pageFaults = 0;
    double workingSetMB = 0, peakWorkingSetMB = 0;
};
static OsMem readOsMem() {
    OsMem m;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        m.pageFaults = pmc.PageFaultCount;
        m.workingSetMB = double(pmc.WorkingSetSize) / (1024.0 * 1024.0);
        m.peakWorkingSetMB = double(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
#else
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    m.pageFaults = (unsigned long long)ru.ru_minflt + (unsigned long long)ru.ru_majflt;
    m.peakWorkingSetMB = double(ru.ru_maxrss) / 1024.0;
    m.workingSetMB = m.peakWorkingSetMB;
#endif
    return m;
}

static volatile double g_sink = 0.0;   // sprjecava da kompajler odbaci rezultate

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Cfg { const char* name; bool omp; int threads; };
<<<<<<< Updated upstream
enum Variant { V_BASE = 0, V_PACKED = 1, V_FULL = 2 };
static const char* VLABEL[] = { "5 IFFT", "3 IFFT", "frame" };
=======
enum Variant { V_BASE = 0, V_PACKED, V_PACKED_FAST, V_PACKED_SIMD, V_PACKED_OPT, V_FULL, V_FULL_FAST, V_FULL_SIMD, V_FULL_OPT, NVAR };
static const char* VLABEL[NVAR] = { "5 IFFT", "3 IFFT", "3 IFFT+", "3 IFFT++", "3 IFFT+++", "frame", "frame+", "frame++", "frame+++" };
static const char* VNAME[NVAR] = { "5ifft", "3ifft", "3ifft+", "3ifft++", "3ifft+++", "frame", "frame+", "frame++", "frame+++" };
static const int VREF[NVAR] = { -1, -1, V_PACKED, V_PACKED_FAST, V_PACKED_SIMD, -1, V_FULL, V_FULL_FAST, V_FULL_SIMD };   // prethodni korak optimizacije

static bool isFull(Variant v) { return v == V_FULL || v == V_FULL_FAST || v == V_FULL_SIMD || v == V_FULL_OPT; }
static bool isOpt(Variant v) { return v == V_PACKED_OPT || v == V_FULL_OPT; }
static bool g_keepFlags = false;   // u nacinu ablate zastavice se postavljaju rucno
static void setFlags(Variant v) {
    if (g_keepFlags) return;
    gFastFft = !(v == V_BASE || v == V_PACKED || v == V_FULL);
    gSimd = (v == V_PACKED_SIMD || v == V_PACKED_OPT || v == V_FULL_SIMD || v == V_FULL_OPT);
    setAllOpt(isOpt(v));
}
>>>>>>> Stashed changes

struct Times {
    double spectrum = 0, prep = 0, ifft = 0, extract = 0, foam = 0, detail = 0;
    double total() const { return spectrum + prep + ifft + extract + foam + detail; }
};

// Sve sto treba za jedan N.
struct Setup {
    OceanParams p;                  // cijeli spektar (varijante 5 IFFT i 3 IFFT)
    std::vector<cd> h0;
    OceanParams p0, p1;             // kaskade (varijanta frame)
    std::vector<cd> h0a, h0b;
    std::vector<float> foam;
    OceanWorkspace wsP, ws0, ws1;   // radni prostori (varijante +++)
    explicit Setup(size_t N) {
        p.N = N;
        h0 = generateH0(p);
        p0.N = N; p0.L = 400.0f; p0.windSpeed = 14.0f; p0.band = 1; p0.splitLo = 0.8f; p0.splitHi = 1.4f;
        p0.A = amplitudeForRms(p0, 0.0214f * 14.0f * 14.0f / 4.0f);
        p1 = p0;
        p1.N = 128; p1.L = 40.0f; p1.seed = 1337; p1.band = 2;
        p1.A = p0.A * (400.0f / 40.0f) * (400.0f / 40.0f);
        h0a = generateH0(p0);
        h0b = generateH0(p1);
        foam.assign(N * N, 0.0f);
    }
};

static Times runOnce(Variant v, Setup& s, float t) {
    using clk = std::chrono::high_resolution_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
        };
<<<<<<< Updated upstream
=======
    setFlags(v);
>>>>>>> Stashed changes
    Times tm;
    FrameTimes ft;
    if (v == V_BASE) {
        const OceanFields f = computeFields(s.h0, s.p, t, &ft);
        g_sink = g_sink + double(f.height[0]);
    }
    else if (isOpt(v)) {
        const bool full = (v == V_FULL_OPT);
        const OceanFields& f = computeFieldsPackedWs(full ? s.h0a : s.h0, full ? s.p0 : s.p, t,
            full ? s.ws0 : s.wsP, &ft);
        g_sink = g_sink + double(f.height[0]);
        if (full) {
            const auto a = clk::now();
            updateFoam(f, s.p0, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, s.foam);
            const auto b = clk::now();
            const std::vector<float>& rg = computeSlopesRGInto(s.h0b, s.p1, t, s.ws1);
            const auto c = clk::now();
            g_sink = g_sink + double(rg[0]) + double(s.foam[0]);
            tm.foam = ms(a, b);
            tm.detail = ms(b, c);
        }
    }
    else {
<<<<<<< Updated upstream
        const OceanParams& p = (v == V_PACKED) ? s.p : s.p0;
        const std::vector<cd>& h0 = (v == V_PACKED) ? s.h0 : s.h0a;
=======
        const bool full = isFull(v);
        const OceanParams& p = full ? s.p0 : s.p;
        const std::vector<cd>& h0 = full ? s.h0a : s.h0;
>>>>>>> Stashed changes
        const OceanFields f = computeFieldsPacked(h0, p, t, &ft);
        g_sink = g_sink + double(f.height[0]);
        if (v == V_FULL) {
            const auto a = clk::now();
            updateFoam(f, s.p0, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, s.foam);
            const auto b = clk::now();
            const std::vector<float> rg = computeSlopesRG(s.h0b, s.p1, t);
            const auto c = clk::now();
            g_sink = g_sink + double(rg[0]) + double(s.foam[0]);
            tm.foam = ms(a, b);
            tm.detail = ms(b, c);
        }
    }
    tm.spectrum = ft.spectrum; tm.prep = ft.prep; tm.ifft = ft.ifft; tm.extract = ft.extract;
    return tm;
}

static double maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, double(std::fabs(a[i] - b[i])));
        r = std::max(r, double(std::fabs(a[i])));
    }
    return r > 0 ? m / r : m;
}

static int parseVariant(const char* name) {
    for (int i = 0; i < NVAR; ++i)
        if (std::strcmp(name, VNAME[i]) == 0) return i;
    return -1;
}

// ---------------------------------------------------------------------------
// Nacin "profile": samo jedna varijanta, fiksan N i trajanje (za uProf).
// ---------------------------------------------------------------------------
static int runProfile(int argc, char** argv) {
    const char* vname = argc > 2 ? argv[2] : "frame+++";
    const size_t N = argc > 3 ? size_t(std::atoi(argv[3])) : 256;
    const double seconds = argc > 4 ? std::atof(argv[4]) : 30.0;
    const int threads = argc > 5 ? std::atoi(argv[5]) : 8;
    const int vi = parseVariant(vname);
    if (vi < 0) {
        std::printf("Nepoznata varijanta '%s'. Dozvoljeno: 5ifft 3ifft 3ifft+ 3ifft++ 3ifft+++ frame frame+ frame++ frame+++\n", vname);
        return 1;
    }
    const Variant v = Variant(vi);
    Setup s(N);
    gUseOmp = threads > 1;
    omp_set_num_threads(threads > 1 ? threads : 1);
    std::printf("profile: varijanta %s, N=%zu, %.0f s, %d niti%s\n", VLABEL[vi], N, seconds, threads,
        (gSimd || v == V_PACKED_SIMD || v == V_FULL_SIMD) && !cpuHasAvx2() ? " (AVX2 nije dostupan)" : "");
    for (int i = 0; i < 20; ++i) runOnce(v, s, 1.0f);              // zagrijavanje
    using clk = std::chrono::high_resolution_clock;
    const auto t0 = clk::now();
    long frames = 0;
    Times acc;
    for (;;) {
        const Times tm = runOnce(v, s, 1.0f + 0.01f * float(frames % 1000));
        acc.spectrum += tm.spectrum; acc.prep += tm.prep; acc.ifft += tm.ifft; acc.extract += tm.extract;
        acc.foam += tm.foam; acc.detail += tm.detail;
        ++frames;
        if (std::chrono::duration<double>(clk::now() - t0).count() >= seconds) break;
    }
    const double total = std::chrono::duration<double>(clk::now() - t0).count();
    std::printf("frejmova: %ld, ukupno %.1f s, prosjek %.3f ms/frejm\n", frames, total, 1000.0 * total / double(frames));
    std::printf("po koracima (prosjek, ms): spektar %.3f, priprema %.3f, ifft %.3f, izvlacenje %.3f, pjena %.3f, detalji %.3f\n",
        acc.spectrum / double(frames), acc.prep / double(frames), acc.ifft / double(frames),
        acc.extract / double(frames), acc.foam / double(frames), acc.detail / double(frames));
    std::printf("checksum %g\n", double(g_sink));
    return 0;
}

// ---------------------------------------------------------------------------
// Nacin "mem": profil memorije (alokacije, stranicne greske, radni skup).
// ---------------------------------------------------------------------------
static int runMem(int argc, char** argv) {
    const size_t N = argc > 2 ? size_t(std::atoi(argv[2])) : 256;
    const int frames = 100, warm = 5;
    const double MB = 1024.0 * 1024.0;
    FILE* csv = std::fopen("bench_memory.csv", "w");
    if (csv)
        std::fprintf(csv, "N;varijanta;niti;alokacija_po_frejmu;MB_po_frejmu;velikih_po_frejmu;MB_u_velikim;vrh_zive_MB;promjena_zive_B;page_faults_po_frejmu;radni_skup_MB;vrh_radnog_skupa_MB\n");
    std::printf("PROFIL MEMORIJE: N=%zu, %d frejmova po redu (nakon %d zagrijavanja), bez OpenGL-a\n", N, frames, warm);
    std::printf("alok. = broj poziva new po frejmu; velike = alokacije >= 64 KB; vrh = najveca zivu memorija iznad bazne;\n");
    std::printf("promjena = zivo na kraju minus na pocetku (0 = nema curenja); PF = stranicne greske (page faults) po frejmu\n");
    std::printf("%-8s %2s | %7s %8s | %6s %8s | %8s %9s | %9s | %9s %9s\n", "var.", "ni", "alok.", "MB/frej", "velike", "MB velik.",
        "vrh MB", "promj. B", "PF/frejm", "RS MB", "RS max MB");
    for (int vi = 0; vi < NVAR; ++vi) {
        const Variant v = Variant(vi);
        for (int threads : {1, 8}) {
            Setup s(N);
            gUseOmp = threads > 1;
            omp_set_num_threads(threads);
            for (int i = 0; i < warm; ++i) runOnce(v, s, 1.0f);
            memstat::resetWindow();
            const unsigned long long liveBase = memstat::live.load();
            const OsMem o0 = readOsMem();
            for (int i = 0; i < frames; ++i) runOnce(v, s, 1.0f + 0.01f * float(i));
            const OsMem o1 = readOsMem();
            const double calls = double(memstat::calls.load()) / frames;
            const double mb = double(memstat::bytes.load()) / frames / MB;
            const double big = double(memstat::bigCalls.load()) / frames;
            const double bigMb = double(memstat::bigBytes.load()) / frames / MB;
            const double peakMb = double(memstat::peak.load() - liveBase) / MB;
            const long long delta = (long long)memstat::live.load() - (long long)liveBase;
            const double pf = double(o1.pageFaults - o0.pageFaults) / frames;
            std::printf("%-8s %2d | %7.1f %8.2f | %6.1f %8.2f | %8.2f %9lld | %9.1f | %9.1f %9.1f\n", VLABEL[vi], threads, calls, mb,
                big, bigMb, peakMb, delta, pf, o1.workingSetMB, o1.peakWorkingSetMB);
            if (csv)
                std::fprintf(csv, "%zu;%s;%d;%.2f;%.3f;%.2f;%.3f;%.3f;%lld;%.1f;%.1f;%.1f\n", N, VLABEL[vi], threads, calls, mb, big, bigMb,
                    peakMb, delta, pf, o1.workingSetMB, o1.peakWorkingSetMB);
        }
    }
    if (csv) std::fclose(csv);
    std::printf("Rezultati su snimljeni u bench_memory.csv (checksum %g)\n", double(g_sink));
    return 0;
}

// ---------------------------------------------------------------------------
// Nacin "ablate": doprinos svake od cetiri optimizacije. Mjeri se frame+++ (sve ukljuceno), zatim
// svaka optimizacija pojedinacno iskljucena i na kraju sve iskljuceno (= frame++).
// ---------------------------------------------------------------------------
static int runAblate(int argc, char** argv) {
    const size_t N = argc > 2 ? size_t(std::atoi(argv[2])) : 256;
    const int warm = 30, reps = 100, rounds = 5;
    std::printf("DOPRINOS OPTIMIZACIJA: N=%zu, %d zagrijavanja, %d ponavljanja u %d kruga (konfiguracije se smjenjuju), medijan (ms)\n",
        N, warm, reps, rounds);
    struct Row { const char* name; int off; };   // off: -1 = nista, 0..3 = iskljucena optimizacija, 9 = sve iskljuceno
    const Row rows[] = {
        { "frame+++ (sve ukljuceno)", -1 },
        { "bez spojenog prolaza FFT-a", 0 },
        { "bez AVX2 spektra + pripreme", 1 },
        { "bez radnog prostora", 2 },
        { "bez updateFoam bez %", 3 },
        { "sve iskljuceno (= frame++)", 9 },
    };
    const int NR = int(sizeof(rows) / sizeof(rows[0]));
    std::vector<double> res[2][NR];
    g_keepFlags = true;
    for (int round = -1; round < rounds; ++round) {         // krug -1 samo zagrijava procesor
        for (int ri = 0; ri < NR; ++ri)
            for (int ti = 0; ti < 2; ++ti) {
                const int threads = ti == 0 ? 1 : 8;
                gUseOmp = threads > 1;
                omp_set_num_threads(threads);
                Setup s(N);
                gFastFft = true; gSimd = true; setAllOpt(true);
                if (rows[ri].off == 9) setAllOpt(false);
                else if (rows[ri].off == 0) gOpt.fftFused = false;
                else if (rows[ri].off == 1) gOpt.spectrum = false;
                else if (rows[ri].off == 2) gOpt.workspace = false;
                else if (rows[ri].off == 3) gOpt.foam = false;
                std::vector<double> v;
                for (int i = 0; i < warm + reps; ++i) {
                    // putevi radnog prostora se koriste u svim redovima; bez optimizacije alociraju nove nizove
                    const Times tm = runOnce(V_FULL_OPT, s, 1.0f + 0.01f * float(i));
                    if (i >= warm) v.push_back(tm.total());
                }
                if (round >= 0) res[ti][ri].push_back(median(v));
            }
    }
    g_keepFlags = false;
    std::printf("%-34s | %9s %9s\n", "konfiguracija", "1 nit", "8 niti");
    double base[2] = { 0, 0 };
    for (int ri = 0; ri < NR; ++ri) {
        const double a1 = median(res[0][ri]), a8 = median(res[1][ri]);
        if (ri == 0) { base[0] = a1; base[1] = a8; }
        std::printf("%-34s | %6.2f ms %6.2f ms   (%+.1f%% / %+.1f%%)\n", rows[ri].name, a1, a8,
            100.0 * (a1 / base[0] - 1.0), 100.0 * (a8 / base[1] - 1.0));
    }
    std::printf("Postotak je promjena vremena naspram frame+++ (pozitivno = sporije bez te optimizacije). checksum %g\n", double(g_sink));
    setAllOpt(false); gSimd = false; gFastFft = false;
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "ablate") == 0) return runAblate(argc, argv);
    if (argc > 1 && std::strcmp(argv[1], "profile") == 0) return runProfile(argc, argv);
    if (argc > 1 && std::strcmp(argv[1], "mem") == 0) return runMem(argc, argv);

    const bool quick = (argc > 1 && std::strcmp(argv[1], "quick") == 0);
    const int warmup = quick ? 3 : 20;
    const int repsFinal = quick ? 5 : 30;
    const int repsWarmPass = quick ? 2 : 5;
    const std::vector<size_t> sizes = quick ? std::vector<size_t>{128, 256} : std::vector<size_t>{ 128, 256, 512 };
    const Cfg cfgs[] = {
        { "seq", false, 1 },
        { "omp", true, 1 },
        { "omp", true, 2 },
        { "omp", true, 4 },
        { "omp", true, 8 },
    };

    // ---- 1) provjere ispravnosti ----
    {
        std::printf("PROVJERE ISPRAVNOSTI (N=256), AVX2 %s\n", cpuHasAvx2() ? "dostupan" : "NIJE dostupan (++ varijante koriste skalarni kod)");
        Setup s(256);
        gUseOmp = false;
<<<<<<< Updated upstream
=======
        gFastFft = false; gSimd = false;
>>>>>>> Stashed changes
        const OceanFields a = computeFields(s.h0, s.p, 3.0f);
        const OceanFields b = computeFieldsPacked(s.h0, s.p, 3.0f);
        std::printf("  3 IFFT naspram 5 IFFT:               h=%.1e  nagibX=%.1e  nagibZ=%.1e  Dx=%.1e  Dz=%.1e\n",
            maxRelDiff(a.height, b.height), maxRelDiff(a.slopeX, b.slopeX), maxRelDiff(a.slopeZ, b.slopeZ),
            maxRelDiff(a.dispX, b.dispX), maxRelDiff(a.dispZ, b.dispZ));
<<<<<<< Updated upstream

        gUseOmp = true;
        omp_set_num_threads(8);
        const OceanFields a2 = computeFields(s.h0, s.p, 3.0f);
        const OceanFields b2 = computeFieldsPacked(s.h0, s.p, 3.0f);
        std::printf("  OpenMP naspram sekvencijalno, 5 IFFT: %g   3 IFFT: %g\n",
            std::max(maxRelDiff(a.height, a2.height), maxRelDiff(a.dispX, a2.dispX)),
            std::max(maxRelDiff(b.height, b2.height), maxRelDiff(b.dispX, b2.dispX)));
=======
        gFastFft = true;
        const OceanFields c = computeFieldsPacked(s.h0, s.p, 3.0f);
        std::printf("  brza FFT naspram stare FFT:          h=%.1e  nagibX=%.1e  nagibZ=%.1e  Dx=%.1e  Dz=%.1e\n",
            maxRelDiff(b.height, c.height), maxRelDiff(b.slopeX, c.slopeX), maxRelDiff(b.slopeZ, c.slopeZ),
            maxRelDiff(b.dispX, c.dispX), maxRelDiff(b.dispZ, c.dispZ));
        gSimd = true;
        const OceanFields d = computeFieldsPacked(s.h0, s.p, 3.0f);
        std::printf("  brza FFT + SIMD naspram brze FFT:    h=%.1e  nagibX=%.1e  nagibZ=%.1e  Dx=%.1e  Dz=%.1e\n",
            maxRelDiff(c.height, d.height), maxRelDiff(c.slopeX, d.slopeX), maxRelDiff(c.slopeZ, d.slopeZ),
            maxRelDiff(c.dispX, d.dispX), maxRelDiff(c.dispZ, d.dispZ));

        {   // cetiri dodatne optimizacije (+++) naspram brze FFT sa SIMD-om (++)
            gUseOmp = false; gFastFft = true; gSimd = true; setAllOpt(false);
            OceanWorkspace wsA, wsB;
            const OceanFields e = computeFieldsPacked(s.h0, s.p, 3.0f);
            setAllOpt(true);
            const OceanFields& o = computeFieldsPackedWs(s.h0, s.p, 3.0f, wsA);
            std::printf("  3 IFFT+++ naspram 3 IFFT++:          h=%.1e  nagibX=%.1e  nagibZ=%.1e  Dx=%.1e  Dz=%.1e\n",
                maxRelDiff(e.height, o.height), maxRelDiff(e.slopeX, o.slopeX), maxRelDiff(e.slopeZ, o.slopeZ),
                maxRelDiff(e.dispX, o.dispX), maxRelDiff(e.dispZ, o.dispZ));
            gUseOmp = true; omp_set_num_threads(8);
            const OceanFields& o8 = computeFieldsPackedWs(s.h0, s.p, 3.0f, wsB);
            std::printf("  3 IFFT+++, OpenMP naspram sekvencijalno: %g\n",
                std::max(maxRelDiff(o.height, o8.height), maxRelDiff(o.dispX, o8.dispX)));
            setAllOpt(false);
        }
        gUseOmp = true;
        omp_set_num_threads(8);
        gFastFft = false; gSimd = false;
        const OceanFields a2 = computeFields(s.h0, s.p, 3.0f);
        const OceanFields b2 = computeFieldsPacked(s.h0, s.p, 3.0f);
        gFastFft = true;
        const OceanFields c2 = computeFieldsPacked(s.h0, s.p, 3.0f);
        gSimd = true;
        const OceanFields d2 = computeFieldsPacked(s.h0, s.p, 3.0f);
        std::printf("  OpenMP naspram sekvencijalno: 5 IFFT: %g   3 IFFT: %g   3 IFFT+: %g   3 IFFT++: %g\n",
            std::max(maxRelDiff(a.height, a2.height), maxRelDiff(a.dispX, a2.dispX)),
            std::max(maxRelDiff(b.height, b2.height), maxRelDiff(b.dispX, b2.dispX)),
            std::max(maxRelDiff(c.height, c2.height), maxRelDiff(c.dispX, c2.dispX)),
            std::max(maxRelDiff(d.height, d2.height), maxRelDiff(d.dispX, d2.dispX)));
>>>>>>> Stashed changes

        // pjena i kaskada 1: sekvencijalno naspram OpenMP
        std::vector<float> foamSeq(256 * 256, 0.0f), foamOmp(256 * 256, 0.0f);
        gUseOmp = false; gFastFft = false; gSimd = false;
        const OceanFields f0 = computeFieldsPacked(s.h0a, s.p0, 3.0f);
        updateFoam(f0, s.p0, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, foamSeq);
        const std::vector<float> dSeq = computeSlopesRG(s.h0b, s.p1, 3.0f);
        gUseOmp = true;
        const OceanFields f1 = computeFieldsPacked(s.h0a, s.p0, 3.0f);
        updateFoam(f1, s.p0, 1.6f, 0.016f, 0.78f, 4.0f, 1.5f, foamOmp);
        const std::vector<float> dOmp = computeSlopesRG(s.h0b, s.p1, 3.0f);
        std::printf("  OpenMP naspram sekvencijalno, pjena: %g   kaskada 1 (nagibi): %g\n\n",
            maxRelDiff(foamSeq, foamOmp), maxRelDiff(dSeq, dOmp));
<<<<<<< Updated upstream
=======
        gFastFft = false; gSimd = false; setAllOpt(false);
>>>>>>> Stashed changes
    }

    // ---- 2) mjerenja vremena ----
    FILE* csv = std::fopen("bench_results.csv", "w");
    if (csv)
<<<<<<< Updated upstream
        std::fprintf(csv, "N;varijanta;nacin;niti;spektar_ms;priprema_ms;ifft_ms;izvlacenje_ms;pjena_ms;detalji_ms;ukupno_ms;ubrzanje;efikasnost;ubrzanje_naspram_osnovne_seq\n");

    std::printf("MJERENJE: %d zagrijavanja, %d ponavljanja, medijan, sve u ms%s\n", warmup, repsFinal, quick ? "  [quick]" : "");
    std::printf("Varijante: '5 IFFT' = osnovna, '3 IFFT' = pakovana, 'frame' = pakovana + pjena + kaskada 1\n");
    std::printf("'ubrz.' = naspram iste varijante sekvencijalno, 'vs osn.' = naspram osnovne (5 IFFT) sekvencijalne\n");
    std::printf("%-4s %-6s %-4s %2s | %6s %6s %7s %6s %6s %6s | %8s | %6s %5s | %7s\n",
        "N", "var.", "nac.", "ni", "spekt", "prip.", "ifft", "izvl.", "pjena", "detalj", "ukupno", "ubrz.", "efik.", "vs osn.");
=======
        std::fprintf(csv, "N;varijanta;nacin;niti;spektar_ms;priprema_ms;ifft_ms;izvlacenje_ms;pjena_ms;detalji_ms;ukupno_ms;ubrzanje;efikasnost;ubrzanje_naspram_osnovne_seq;naspram_prethodnog_koraka\n");

    std::printf("MJERENJE: %d zagrijavanja, %d ponavljanja, medijan, sve u ms%s\n", warmup, repsFinal, quick ? "  [quick]" : "");
    std::printf("Varijante: '5 IFFT' osnovna, '3 IFFT' pakovana, 'frame' pakovana + pjena + kaskada 1; '+' = brza FFT, '++' = brza FFT + SIMD\n");
    std::printf("'ubrz.' = naspram iste varijante sekvencijalno, 'vs osn.' = naspram osnovne sekvencijalne, 'korak' = naspram prethodnog koraka optimizacije\n");
    std::printf("%-4s %-8s %-4s %2s | %6s %6s %7s %6s %6s %6s | %8s | %6s %5s | %7s %6s\n",
        "N", "var.", "nac.", "ni", "spekt", "prip.", "ifft", "izvl.", "pjena", "detalj", "ukupno", "ubrz.", "efik.", "vs osn.", "korak");
>>>>>>> Stashed changes

    // prolaz 0 samo "zagrijava" procesor (frekvencija, kesevi) i ne ispisuje se
    for (int pass = 0; pass < 2; ++pass) {
        const bool show = (pass == 1);
        const int reps = show ? repsFinal : repsWarmPass;
        for (size_t N : sizes) {
            Setup s(N);
            double baseSeqTotal = 0;
            for (int vi = 0; vi < 3; ++vi) {
                const Variant v = Variant(vi);
                double seqTotal = 0;
                for (const Cfg& cfg : cfgs) {
                    gUseOmp = cfg.omp;
                    omp_set_num_threads(cfg.threads);
                    for (int i = 0; i < warmup; ++i) runOnce(v, s, 1.0f);

                    std::vector<double> vs, vp, vf, ve, vfo, vd, vt;
                    for (int i = 0; i < reps; ++i) {
                        const Times tm = runOnce(v, s, 1.0f + 0.01f * float(i));
                        vs.push_back(tm.spectrum); vp.push_back(tm.prep); vf.push_back(tm.ifft);
                        ve.push_back(tm.extract); vfo.push_back(tm.foam); vd.push_back(tm.detail);
                        vt.push_back(tm.total());
                    }
                    const double total = median(vt);
                    if (!cfg.omp) {
                        seqTotal = total;
                        if (v == V_BASE) baseSeqTotal = total;
                    }
                    const double speedup = seqTotal / total;
                    const double eff = cfg.omp ? speedup / cfg.threads : 1.0;
                    const double vsBase = baseSeqTotal / total;
                    if (!show) continue;

<<<<<<< Updated upstream
                    const bool full = (v == V_FULL);
                    char foamS[16], detS[16];
=======
                    const bool full = isFull(v);
                    const int ref = VREF[vi];
                    const double step = ref >= 0 ? totals[ref][ci] / total : 0.0;
                    char foamS[16], detS[16], stepS[16];
>>>>>>> Stashed changes
                    if (full) {
                        std::snprintf(foamS, sizeof(foamS), "%6.2f", median(vfo));
                        std::snprintf(detS, sizeof(detS), "%6.2f", median(vd));
                    }
                    else {
                        std::snprintf(foamS, sizeof(foamS), "%6s", "-");
                        std::snprintf(detS, sizeof(detS), "%6s", "-");
                    }
<<<<<<< Updated upstream
                    std::printf("%-4zu %-6s %-4s %2d | %6.2f %6.2f %7.2f %6.2f %s %s | %8.2f | %5.2fx %4.0f%% | %6.2fx\n",
                        N, VLABEL[vi], cfg.name, cfg.threads, median(vs), median(vp), median(vf), median(ve),
                        foamS, detS, total, speedup, eff * 100.0, vsBase);
=======
                    if (ref >= 0) std::snprintf(stepS, sizeof(stepS), "%5.2fx", step);
                    else std::snprintf(stepS, sizeof(stepS), "%6s", "-");
                    std::printf("%-4zu %-8s %-4s %2d | %6.2f %6.2f %7.2f %6.2f %s %s | %8.2f | %5.2fx %4.0f%% | %6.2fx %s\n",
                        N, VLABEL[vi], cfg.name, cfg.threads, median(vs), median(vp), median(vf), median(ve),
                        foamS, detS, total, speedup, eff * 100.0, vsBase, stepS);
>>>>>>> Stashed changes
                    if (csv)
                        std::fprintf(csv, "%zu;%s;%s;%d;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f\n", N, VLABEL[vi],
                            cfg.name, cfg.threads, median(vs), median(vp), median(vf), median(ve),
<<<<<<< Updated upstream
                            full ? median(vfo) : 0.0, full ? median(vd) : 0.0, total, speedup, eff, vsBase);
=======
                            full ? median(vfo) : 0.0, full ? median(vd) : 0.0, total, speedup, eff, vsBase,
                            ref >= 0 ? step : 0.0);
>>>>>>> Stashed changes
                }
                if (show) std::printf("\n");
            }
        }
    }
<<<<<<< Updated upstream
=======
    gFastFft = false; gSimd = false; setAllOpt(false);
>>>>>>> Stashed changes
    if (csv) std::fclose(csv);
    std::printf("Rezultati su snimljeni u bench_results.csv (checksum %g)\n", double(g_sink));
    return 0;
}