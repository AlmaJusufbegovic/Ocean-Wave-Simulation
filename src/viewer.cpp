// 3D prikaz okeana: simulacija se racuna na CPU, crta se u OpenGL-u.
//
// NOVI IZGLED (podrazumijevan; tipka H vraca prijasnji izgled radi poredjenja):
//   A) linearni HDR proracun, filmski tone mapping (ACES) + gama, manje sunce, izmaglica (aerosolno
//      slabljenje po kanalima) i bešavan prijelaz mora u horizont,
//   B) procedurni oblaci (fbm sum) u nebu i u odrazu na vodi,
//   C) cipkasta pjena (sum rastegnut niz vjetar, vezan za tacke mora), kapljice + magla prskanja,
//   D) rasipanje svjetlosti (SSS) sa sunèevim i ambijentalnim dijelom, providnost sa promjenljivom
//      dubinom dna (sprudovi i dublja voda), Beer-Lambert apsorpcija i kaustike.
//
// Upravljanje:
//   lijevi klik + povlacenje : rotacija kamere        kotacic misa : zoom
//   LIJEVO / DESNO           : brzina vjetra -/+ 1 m/s
//   GORE / DOLJE             : choppiness (lambda) +/- 0.1
//   [  i  ]                  : prag pjene (manje / vise pjene)
<<<<<<< Updated upstream
//   G                        : pjena on/off            D : sitni detalji (kaskada 1) on/off
//   B                        : rasipanje svjetlosti u talasima (SSS) on/off
//   T                        : providnost (plitka voda sa dnom) on/off
//   S                        : kapljice (prskanje) on/off
//   O                        : OpenMP on/off           F : wireframe        P : pauza     ESC : izlaz
=======
//   G pjena   D detalji   B rasipanje svjetlosti (SSS)   T providnost   S kapljice
//   H novi / prijasnji izgled   C oblaci   , i . ekspozicija -/+   - i = dubina dna -/+
//   O OpenMP   X brza FFT   V SIMD (AVX2)   K cetiri dodatne optimizacije (spektar, FFT, bafer, pjena)
//   F wireframe   P pauza   ESC izlaz
>>>>>>> Stashed changes

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <omp.h>

#include "ocean.h"

// ---------------- podesavanja ----------------
static constexpr size_t GRID = 256;        // kaskada 0: rezolucija mreze (geometrija)
static constexpr float  L0 = 400.0f;       // kaskada 0: velicina patch-a [m]
static constexpr size_t DETAIL_N = 128;    // kaskada 1: rezolucija (samo nagib u teksturi)
static constexpr float  L1 = 40.0f;        // kaskada 1: velicina patch-a [m]
static constexpr float  K_SPLIT_LO = 0.8f; // granica izmedju kaskada [rad/m]
static constexpr float  K_SPLIT_HI = 1.4f;
static constexpr float  SEA_DEPTH = 9.0f;     // dubina dna u starom izgledu [m]
static constexpr int    MAX_SPRAY = 24576;    // broj cestica (kapljice i magla)
static constexpr float  HS_PER_V2 = 0.0214f;  // znacajna visina Hs ~ 0.21 V^2/g (potpuno razvijeno more)
#define VERTEX_FLOATS 8                    // pozicija(3) + nagib(2) + pjena(1) + polozaj mirne tacke(2)

// ---------------- GLSL: PRIJASNJI izgled (tipka H) ----------------
static const char* OLD_SKY_FN = R"(
const float FOG = 0.0018;
vec3 skyColor(vec3 d, vec3 sunDir) {
    float h = clamp(d.y, 0.0, 1.0);
    vec3 horizon = vec3(0.72, 0.83, 0.92);
    vec3 zenith  = vec3(0.16, 0.36, 0.72);
    vec3 col = mix(horizon, zenith, pow(h, 0.45));
    float s = max(dot(d, sunDir), 0.0);
    col += vec3(1.0, 0.85, 0.6) * (pow(s, 600.0) * 4.0 + pow(s, 12.0) * 0.18);
    return col;
}
)";

static const char* SKY_VS = R"(#version 430 core
out vec2 vNdc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vNdc = p * 2.0 - 1.0;
    gl_Position = vec4(vNdc, 1.0, 1.0);
}
)";

static const char* OLD_SKY_FS_MAIN = R"(
in vec2 vNdc;
uniform mat4 uInvVP;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
out vec4 fragColor;
void main() {
    vec4 p = uInvVP * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(p.xyz / p.w - uCamPos);
    vec3 sun = normalize(uSunDir);
    vec3 col = skyColor(dir, sun);
    if (dir.y < 0.0) {                           // ispod horizonta: daleka voda iza zadnjeg patch-a
        float t = uCamPos.y / max(-dir.y, 1e-4);
        float fres = 0.02 + 0.98 * pow(1.0 - clamp(-dir.y, 0.0, 1.0), 5.0);
        vec3 refl = skyColor(vec3(dir.x, -dir.y, dir.z), sun);
        vec3 water = mix(vec3(0.01, 0.08, 0.14), refl, fres);
        vec3 fogC = skyColor(normalize(vec3(dir.x, 0.05, dir.z)), sun);
        col = mix(water, fogC, 1.0 - exp(-t * FOG));
    }
    fragColor = vec4(col, 1.0);
}
)";

static const char* OLD_OCEAN_VS = R"(#version 430 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aSlope;
layout(location = 2) in float aFoam;
uniform mat4 uVP;
uniform vec3 uOffset;
out vec3 vWorld;
out vec2 vSlope;
out float vFoam;
out float vHeight;
void main() {
    vec3 w = aPos + uOffset;
    vWorld = w;
    vSlope = aSlope;
    vFoam = aFoam;
    vHeight = aPos.y;
    gl_Position = uVP * vec4(w, 1.0);
}
)";

static const char* OLD_OCEAN_FS_MAIN = R"(
in vec3 vWorld;
in vec2 vSlope;
in float vFoam;
in float vHeight;
uniform sampler2D uDetail;
uniform float uDetailL;
uniform int uUseDetail;
uniform int uUseFoam;
uniform int uSSS;
uniform int uShallow;
uniform float uDepth;
uniform float uTime;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform float uHs;
out vec4 fragColor;

float hash21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
               mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}
float caustics(vec2 p, float t) {            // animirani svijetli "kaustici" na dnu
    float c = sin(p.x * 1.7 + t * 0.9 + sin(p.y * 1.3 + t * 0.6));
    c += sin(p.y * 1.9 - t * 0.7 + sin(p.x * 1.1 - t * 0.5));
    c += sin((p.x + p.y) * 1.3 + t * 0.4);
    return pow(clamp(0.5 + c / 5.0, 0.0, 1.0), 4.0);
}

void main() {
    vec2 s1 = vec2(0.0);
    if (uUseDetail != 0) s1 = texture(uDetail, vWorld.xz / uDetailL).rg;   // mipmape = antialiasing
    vec3 N = normalize(vec3(-(vSlope.x + s1.x), 1.0, -(vSlope.y + s1.y)));
    vec3 V = normalize(uCamPos - vWorld);
    vec3 L = normalize(uSunDir);

    float NdV = max(dot(N, V), 0.0);
    float fres = 0.02 + 0.98 * pow(1.0 - NdV, 5.0);              // Schlickova aproksimacija
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);                                              // odraz ne ide ispod horizonta
    vec3 sky = skyColor(R, L);

    float diff = max(dot(N, L), 0.0);
    float crest = smoothstep(-0.5, 1.0, vHeight / max(uHs, 0.1));

    // ---- boja vode ispod povrsine ----
    vec3 water;
    if (uShallow == 0) {                                         // duboko more
        vec3 deep = vec3(0.01, 0.07, 0.13);
        vec3 shallowC = vec3(0.02, 0.30, 0.38);
        water = mix(deep, shallowC, clamp(0.15 + 0.35 * diff + 0.5 * crest, 0.0, 1.0));
    } else {                                                     // providna voda: vidi se dno
        vec3 T = refract(-V, N, 1.0 / 1.333);
        float tt = (T.y < -0.05) ? min((-uDepth - vWorld.y) / T.y, 80.0) : 80.0;   // put do dna
        vec3 fp = vWorld + T * tt;
        float sand = 0.7 + 0.3 * vnoise(fp.xz * 0.35) + 0.15 * vnoise(fp.xz * 1.7);
        vec3 floorCol = vec3(0.80, 0.72, 0.52) * sand;
        floorCol *= 0.60 + 1.0 * caustics(fp.xz * 1.6, uTime);
        vec3 absorb = vec3(0.32, 0.075, 0.045);                  // crvena se apsorbuje najbrze
        vec3 att = exp(-absorb * tt);                            // Beer-Lambert
        vec3 lightAtt = exp(-absorb * uDepth);
        vec3 body = vec3(0.005, 0.20, 0.27) * (0.5 + 0.5 * diff);
        water = floorCol * att * lightAtt * 1.4 + body * (vec3(1.0) - att);
    }

    // ---- rasipanje svjetlosti kroz vrhove talasa (SSS aproksimacija) ----
    float sss = 0.0;
    if (uSSS != 0) {
        vec3 Hs = normalize(L + N * 0.35);
        float thick = smoothstep(0.1, 1.0, 0.45 + 0.7 * vHeight / max(uHs, 0.1));
        sss = pow(clamp(dot(V, -Hs), 0.0, 1.0), 4.0) * thick;
    }

    float foam = 0.0;
    if (uUseFoam != 0) {
        float breakup = clamp(length(s1) * 6.0, 0.0, 1.0);      // sitni detalji "kidaju" rub pjene
        foam = smoothstep(0.35, 0.65, vFoam + (breakup - 0.5) * 0.5);
    }
    vec3 col = mix(water, sky, fres * (1.0 - foam));
    col += vec3(0.05, 0.45, 0.35) * sss * 1.6 * (1.0 - foam);
    vec3 foamCol = vec3(0.92, 0.95, 0.97) * (0.70 + 0.30 * diff);
    col = mix(col, foamCol, foam);

    float dist = length(uCamPos - vWorld);
    vec3 fogDir = normalize(vec3(-V.x, 0.05, -V.z));
    col = mix(col, skyColor(fogDir, L), 1.0 - exp(-dist * FOG));
    fragColor = vec4(col, 1.0);
}
)";

static const char* SPRAY_VS = R"(#version 430 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aSize;
layout(location = 2) in float aAlpha;
uniform mat4 uVP;
uniform float uPxPerUnit;
out float vAlpha;
void main() {
    vAlpha = aAlpha;
    if (aAlpha <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 1.0; return; }
    vec4 p = uVP * vec4(aPos, 1.0);
    gl_Position = p;
    gl_PointSize = max(aSize * uPxPerUnit / max(p.w, 0.1), 1.5);
}
)";

static const char* SPRAY_FS = R"(#version 430 core
in float vAlpha;
out vec4 fragColor;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    fragColor = vec4(0.93, 0.97, 1.0, (1.0 - r2) * vAlpha * 0.95);
}
)";


// ---------------- GLSL: NOVI izgled ----------------
static const char* NEW_COMMON = R"(
const float PI = 3.14159265;
uniform float uTime;
uniform int uClouds;
uniform vec2 uWindDir;
uniform float uExposure;

vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }                   // iz "ekranskih" u linearne boje

// ---- sum (PCG hash, value noise, fbm) ----
uvec2 pcg2d(uvec2 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v ^= v >> 16u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v ^= v >> 16u;
    return v;
}
float hash12(vec2 p) { return float(pcg2d(uvec2(ivec2(floor(p)))).x) * (1.0 / 4294967295.0); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
               mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p, int oct) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; ++i) {
        s += a * vnoise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p;
        a *= 0.5;
    }
    return s;
}

// ---- tone mapping (ACES, Narkowicz) + gama ----
vec3 acesFilm(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
vec3 finalColor(vec3 hdr, float exposure) { return pow(acesFilm(hdr * exposure), vec3(1.0 / 2.2)); }

// ---- ekstinkcija atmosfere po kanalima (plava se rasprsuje najvise) ----
const vec3 EXT = vec3(0.0026, 0.0030, 0.0038);

// ---- nebo: gradijent, aureola, oblaci, sunce (HDR) ----
// reflect = true: sunce se razmaze u "loptu" (odraz sunca na hrapavoj vodi), bez treperenja
vec3 skyRadiance(vec3 d, vec3 sunDir, int oct, bool refl) {
    float h = clamp(d.y, 0.0, 1.0);
    vec3 horizon = lin(vec3(0.70, 0.80, 0.90));
    vec3 zenith  = lin(vec3(0.13, 0.30, 0.68));
    vec3 col = mix(horizon, zenith, pow(h, 0.5));
    float s = max(dot(d, sunDir), 0.0);
    col += lin(vec3(1.0, 0.85, 0.62)) * (pow(s, 24.0) * 0.22 + pow(s, 6.0) * 0.06);   // aureola
    float cloudAmt = 0.0;
    if (uClouds != 0 && d.y > 0.0) {
        vec2 cp = d.xz / (d.y + 0.10) * 0.8 + uTime * 0.012 * uWindDir;
        float dens = fbm(cp * 1.3, oct);
        cloudAmt = smoothstep(0.52, 0.74, dens) * smoothstep(0.0, 0.14, d.y);
        vec2 toSun = sunDir.xz / max(sunDir.y, 0.25) * 0.07;
        float dens2 = fbm((cp + toSun) * 1.3, oct);
        float lit = clamp(0.55 + (dens - dens2) * 3.5, 0.0, 1.0);          // osvijetljen sa strane sunca
        vec3 cloudCol = mix(lin(vec3(0.40, 0.45, 0.56)), lin(vec3(1.0, 0.97, 0.93)) * 1.7, lit);
        cloudCol += lin(vec3(1.0, 0.80, 0.50)) * pow(s, 10.0) * 0.7;        // svijetli rub oko sunca
        col = mix(col, cloudCol, cloudAmt * (refl ? 0.65 : 0.92));
    }
    if (refl) col += lin(vec3(1.0, 0.92, 0.78)) * (pow(s, 900.0) * 30.0 + pow(s, 120.0) * 0.5) * (1.0 - cloudAmt);
    else      col += lin(vec3(1.0, 0.92, 0.78)) * smoothstep(0.99992, 0.99997, s) * 60.0 * (1.0 - cloudAmt);
    return col;
}

// ---- daleka voda iza zadnje plocice (ispod horizonta) ----
vec3 farWater(vec3 dir, vec3 cam, vec3 sunDir) {
    float t = cam.y / max(-dir.y, 1e-4);
    float fres = 0.02 + 0.98 * pow(1.0 - clamp(-dir.y, 0.0, 1.0), 5.0);
    vec3 refl = skyRadiance(vec3(dir.x, -dir.y, dir.z), sunDir, 3, true);
    vec3 water = mix(lin(vec3(0.02, 0.14, 0.22)), refl, fres);
    vec3 fogCol = skyRadiance(normalize(vec3(dir.x, 0.04, dir.z)), sunDir, 3, true);
    vec3 fogT = exp(-t * EXT);
    return water * fogT + fogCol * (1.0 - fogT);
}
)";

static const char* NEW_SKY_FS_MAIN = R"(
in vec2 vNdc;
uniform mat4 uInvVP;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
out vec4 fragColor;
void main() {
    vec4 p = uInvVP * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(p.xyz / p.w - uCamPos);
    vec3 sun = normalize(uSunDir);
    vec3 col = dir.y >= 0.0 ? skyRadiance(dir, sun, 5, false) : farWater(dir, uCamPos, sun);
    fragColor = vec4(finalColor(col, uExposure), 1.0);
}
)";

static const char* NEW_OCEAN_VS = R"(#version 430 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aSlope;
layout(location = 2) in float aFoam;
layout(location = 3) in vec2 aRest;
uniform mat4 uVP;
uniform vec3 uOffset;
out vec3 vWorld;
out vec2 vSlope;
out float vFoam;
out float vHeight;
out vec2 vRest;
void main() {
    vec3 w = aPos + uOffset;
    vWorld = w;
    vSlope = aSlope;
    vFoam = aFoam;
    vHeight = aPos.y;
    vRest = aRest + uOffset.xz;
    gl_Position = uVP * vec4(w, 1.0);
}
)";

static const char* NEW_OCEAN_FS_MAIN = R"(
in vec3 vWorld;
in vec2 vSlope;
in float vFoam;
in float vHeight;
in vec2 vRest;
uniform sampler2D uDetail;
uniform float uDetailL;
uniform int uUseDetail;
uniform int uUseFoam;
uniform int uSSS;
uniform int uShallow;
uniform float uDepthScale;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform float uHs;
out vec4 fragColor;

// batimetrija: sprudovi (plitko) i dublja voda, glatke prijelaze daje sum velikih razmjera
float waterDepth(vec2 p) {
    float n = fbm(p * 0.010 + vec2(3.7, 1.3), 4);
    return mix(1.2, 24.0, smoothstep(0.30, 0.72, n)) * uDepthScale;
}
float caustics(vec2 p, float t) {            // mreza svijetlih linija na dnu (greben suma)
    float a = 1.0 - abs(2.0 * vnoise(p + vec2(t * 0.30, t * 0.20)) - 1.0);
    float b = 1.0 - abs(2.0 * vnoise(p * 1.7 - vec2(t * 0.25, -t * 0.30)) - 1.0);
    return clamp(pow(a, 10.0) + pow(b, 10.0), 0.0, 1.0);
}

void main() {
    vec2 s1 = vec2(0.0);
    if (uUseDetail != 0) s1 = texture(uDetail, vWorld.xz / uDetailL).rg;       // mipmape = antialiasing
    vec3 Nn = normalize(vec3(-(vSlope.x + s1.x), 1.0, -(vSlope.y + s1.y)));
    vec3 toCam = uCamPos - vWorld;
    float dist = length(toCam);
    vec3 V = toCam / dist;
    vec3 N = normalize(mix(Nn, vec3(0.0, 1.0, 0.0), 0.3 * (1.0 - exp(-dist * 0.0015))));   // manje treperenja na daljini
    vec3 L = normalize(uSunDir);

    float NdV = max(dot(N, V), 0.001);
    float fres = 0.02 + 0.98 * pow(1.0 - NdV, 5.0);                            // Schlickova aproksimacija
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);
    vec3 sky = skyRadiance(R, L, 3, true);

    float diff = max(dot(N, L), 0.0);
    float crest = smoothstep(-0.5, 1.0, vHeight / max(uHs, 0.1));
    vec3 sunI = lin(vec3(1.0, 0.93, 0.82)) * 3.0;

    // ---- boja vode ispod povrsine ----
    vec3 bodyDeep = lin(vec3(0.012, 0.085, 0.145));
    vec3 bodyShal = lin(vec3(0.030, 0.300, 0.380));
    vec3 body = mix(bodyDeep, bodyShal, clamp(0.10 + 0.45 * diff + 0.45 * crest, 0.0, 1.0)) * (1.1 + 0.5 * diff);
    vec3 water = body;
    if (uShallow != 0) {                                                       // providna voda: vidi se dno
        vec3 T = refract(-V, N, 1.0 / 1.333);
        float t = 80.0;
        vec3 hit = vWorld + T * 80.0;
        if (T.y < -0.05) {
            float D = waterDepth(vWorld.xz);
            for (int i = 0; i < 4; ++i) {                                      // sjeciste zraka sa promjenljivim dnom
                t = min((-D - vWorld.y) / T.y, 80.0);
                hit = vWorld + T * t;
                D = waterDepth(hit.xz);
            }
        }
        float Dh = waterDepth(hit.xz);
        float sand = 0.7 + 0.3 * vnoise(hit.xz * 0.35) + 0.15 * vnoise(hit.xz * 1.7);
        vec3 floorCol = lin(vec3(0.80, 0.72, 0.52)) * sand;
        floorCol *= 0.55 + 1.3 * caustics(hit.xz * 1.6, uTime) * exp(-Dh / 6.0);   // kaustike slabe s dubinom
        vec3 absorb = vec3(0.32, 0.075, 0.045);                                // crvena se apsorbuje najbrze
        vec3 att = exp(-absorb * t);                                           // Beer-Lambert
        vec3 lightAtt = exp(-absorb * Dh);
        water = floorCol * (0.5 + 0.8 * max(L.y, 0.0)) * 2.2 * att * lightAtt + body * (vec3(1.0) - att);
    }

    // ---- rasipanje svjetlosti kroz vrhove talasa (SSS): sunceva + ambijentalna komponenta ----
    vec3 sss = vec3(0.0);
    if (uSSS != 0) {
        vec3 Hs = normalize(L + N * 0.35);
        float thick = smoothstep(0.1, 1.0, 0.45 + 0.7 * vHeight / max(uHs, 0.1));
        float sunPart = pow(clamp(dot(V, -Hs), 0.0, 1.0), 3.0) * thick;
        float ambPart = pow(1.0 - NdV, 2.0) * thick * 0.35;                    // vidljivo iz svih smjerova
        sss = lin(vec3(0.05, 0.55, 0.45)) * (sunPart * 2.2 + ambPart * 0.6);
    }

    // ---- cipkasta pjena: sum vezan za tacku mora, rastegnut niz vjetar ----
    float foam = 0.0;
    if (uUseFoam != 0 && vFoam > 0.02) {
        vec2 wd = normalize(uWindDir);
        vec2 pw = vec2(dot(vRest, wd), dot(vRest, vec2(-wd.y, wd.x)));
        vec2 q = pw * vec2(0.22, 0.65);
        float lace = fbm(q * 3.0, 5) * 0.6 + vnoise(pw * 7.0) * 0.4;
        float fine = length(s1) * 4.0;
        float thr = 1.0 - 1.15 * vFoam;
        float a = smoothstep(thr, thr + 0.30, lace + (fine - 0.2) * 0.25) * smoothstep(0.0, 0.15, vFoam);
        foam = a * (0.65 + 0.35 * clamp((lace - 0.2) * 2.0, 0.0, 1.0));          // gusta jezgra, rjedji rubovi
    }
    vec3 foamCol = lin(vec3(0.86, 0.91, 0.95)) * (0.55 + sunI * 0.22 * max(L.y, 0.0) + 0.35 * diff);

    vec3 col = mix(water, sky, fres * (1.0 - foam)) + sss * (1.0 - foam);
    col = mix(col, foamCol, foam);

    // ---- atmosfersko slabljenje (po kanalima), isti model kao daleka voda ----
    vec3 fogT = exp(-dist * EXT);
    vec3 fogCol = skyRadiance(normalize(vec3(-V.x, 0.04, -V.z)), L, 3, true);
    col = col * fogT + fogCol * (1.0 - fogT);
    fragColor = vec4(finalColor(col, uExposure), 1.0);
}
)";

static GLuint compileShader(GLenum type, const std::string& src) {
    GLuint s = glCreateShader(type);
    const char* c = src.c_str();
    glShaderSource(s, 1, &c, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, 2048, nullptr, log);
        std::printf("Greska u shaderu:\n%s\n", log);
        std::exit(1);
    }
    return s;
}

static GLuint makeProgram(const std::string& vs, const std::string& fs) {
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, 2048, nullptr, log);
        std::printf("Greska pri linkanju:\n%s\n", log);
        std::exit(1);
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

// ---------------- stanje kamere i unosa ----------------
static float gYaw = 0.8f, gPitch = 0.35f, gDist = 120.0f;
static bool gDragging = false, gWireframe = false, gPaused = false;
static bool gFoamOn = true, gDetailOn = true, gSSSOn = true, gShallowOn = false, gSprayOn = true;
static bool gNewLook = true, gClouds = true;
static double gLastX = 0, gLastY = 0;
static float gLambda = 1.6f;
static float gWind = 14.0f;
static float gFoamBias = 0.78f;
static float gExposure = 0.8f;
static float gDepthScale = 1.0f;
static bool gWindChanged = false;

static void onMouseButton(GLFWwindow* w, int button, int action, int) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        gDragging = (action == GLFW_PRESS);
        glfwGetCursorPos(w, &gLastX, &gLastY);
    }
}

static void onCursor(GLFWwindow*, double x, double y) {
    if (gDragging) {
        gYaw += float(x - gLastX) * 0.005f;
        gPitch += float(y - gLastY) * 0.005f;
        gPitch = std::clamp(gPitch, 0.03f, 1.5f);
    }
    gLastX = x;
    gLastY = y;
}

static void onScroll(GLFWwindow*, double, double dy) {
    gDist *= std::pow(0.9f, float(dy));
    gDist = std::clamp(gDist, 5.0f, 1500.0f);
}

static void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
    if (key == GLFW_KEY_UP) gLambda += 0.1f;
    if (key == GLFW_KEY_DOWN) gLambda = std::max(0.0f, gLambda - 0.1f);
    if (key == GLFW_KEY_LEFT_BRACKET) gFoamBias = std::max(0.3f, gFoamBias - 0.05f);
    if (key == GLFW_KEY_RIGHT_BRACKET) gFoamBias = std::min(1.0f, gFoamBias + 0.05f);
    if (key == GLFW_KEY_RIGHT) { gWind = std::min(25.0f, gWind + 1.0f); gWindChanged = true; }
    if (key == GLFW_KEY_LEFT) { gWind = std::max(5.0f, gWind - 1.0f); gWindChanged = true; }
    if (key == GLFW_KEY_COMMA) gExposure = std::max(0.2f, gExposure / 1.1f);
    if (key == GLFW_KEY_PERIOD) gExposure = std::min(5.0f, gExposure * 1.1f);
    if (key == GLFW_KEY_MINUS) gDepthScale = std::max(0.3f, gDepthScale / 1.15f);
    if (key == GLFW_KEY_EQUAL) gDepthScale = std::min(4.0f, gDepthScale * 1.15f);
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_F) gWireframe = !gWireframe;
    if (key == GLFW_KEY_P) gPaused = !gPaused;
    if (key == GLFW_KEY_O) gUseOmp = !gUseOmp;
    if (key == GLFW_KEY_G) gFoamOn = !gFoamOn;
    if (key == GLFW_KEY_D) gDetailOn = !gDetailOn;
    if (key == GLFW_KEY_B) gSSSOn = !gSSSOn;
    if (key == GLFW_KEY_T) gShallowOn = !gShallowOn;
    if (key == GLFW_KEY_S) gSprayOn = !gSprayOn;
<<<<<<< Updated upstream
=======
    if (key == GLFW_KEY_X) gFastFft = !gFastFft;
    if (key == GLFW_KEY_V) gSimd = !gSimd;
    if (key == GLFW_KEY_K) setAllOpt(!gOpt.workspace);
    if (key == GLFW_KEY_H) gNewLook = !gNewLook;
    if (key == GLFW_KEY_C) gClouds = !gClouds;
>>>>>>> Stashed changes
}

// Parametri obje kaskade za zadanu brzinu vjetra. Visina valova se kalibrise tako da
// znacajna visina bude Hs = HS_PER_V2 * V^2 (rms visina = Hs / 4).
static void setupCascades(float wind, OceanParams& p0, OceanParams& p1,
    std::vector<cd>& h0a, std::vector<cd>& h0b) {
    p0 = OceanParams();
    p0.N = GRID; p0.L = L0; p0.windSpeed = wind; p0.seed = 42;
    p0.band = 1; p0.splitLo = K_SPLIT_LO; p0.splitHi = K_SPLIT_HI;
    p0.A = amplitudeForRms(p0, HS_PER_V2 * wind * wind / 4.0f);

    p1 = p0;
    p1.N = DETAIL_N; p1.L = L1; p1.seed = 1337; p1.band = 2;
    // Isti fizicki spektar u obje kaskade: varijansa po celiji ~ P(k) * dk^2, dk = 2pi/L,
    // pa se A skalira sa (L0/L1)^2.
    p1.A = p0.A * (L0 / L1) * (L0 / L1);

    h0a = generateH0(p0);
    h0b = generateH0(p1);
}

// Lokacije uniforma (isti skup za stari i novi program; nedostajuce imaju -1 i ignorisu se)
struct OceanLocs { GLint vp, off, cam, sun, hs, det, detL, useDet, useFoam, sss, shallow, depth, time, exposure, clouds, windDir, depthScale; };
static OceanLocs getOceanLocs(GLuint p) {
    OceanLocs l;
    l.vp = glGetUniformLocation(p, "uVP");           l.off = glGetUniformLocation(p, "uOffset");
    l.cam = glGetUniformLocation(p, "uCamPos");      l.sun = glGetUniformLocation(p, "uSunDir");
    l.hs = glGetUniformLocation(p, "uHs");           l.det = glGetUniformLocation(p, "uDetail");
    l.detL = glGetUniformLocation(p, "uDetailL");    l.useDet = glGetUniformLocation(p, "uUseDetail");
    l.useFoam = glGetUniformLocation(p, "uUseFoam"); l.sss = glGetUniformLocation(p, "uSSS");
    l.shallow = glGetUniformLocation(p, "uShallow"); l.depth = glGetUniformLocation(p, "uDepth");
    l.time = glGetUniformLocation(p, "uTime");       l.exposure = glGetUniformLocation(p, "uExposure");
    l.clouds = glGetUniformLocation(p, "uClouds");   l.windDir = glGetUniformLocation(p, "uWindDir");
    l.depthScale = glGetUniformLocation(p, "uDepthScale");
    return l;
}
struct SkyLocs { GLint invVP, cam, sun, time, exposure, clouds, windDir; };
static SkyLocs getSkyLocs(GLuint p) {
    SkyLocs l;
    l.invVP = glGetUniformLocation(p, "uInvVP");     l.cam = glGetUniformLocation(p, "uCamPos");
    l.sun = glGetUniformLocation(p, "uSunDir");      l.time = glGetUniformLocation(p, "uTime");
    l.exposure = glGetUniformLocation(p, "uExposure"); l.clouds = glGetUniformLocation(p, "uClouds");
    l.windDir = glGetUniformLocation(p, "uWindDir");
    return l;
}

int main() {
    using clk = std::chrono::high_resolution_clock;
    auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };

    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* win = glfwCreateWindow(1280, 720, "Ocean", nullptr, nullptr);
    if (!win) {
        std::printf("Ne mogu napraviti prozor\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(0);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::printf("glewInit nije uspio\n");
        return 1;
    }
    glfwSetMouseButtonCallback(win, onMouseButton);
    glfwSetCursorPosCallback(win, onCursor);
    glfwSetScrollCallback(win, onScroll);
    glfwSetKeyCallback(win, onKey);
    gUseOmp = true;
<<<<<<< Updated upstream
=======
    gFastFft = true;   // brza FFT (tablice, blokovi kolona); tipka X vraca staru za poredjenje
    gSimd = true;      // SIMD (AVX2) u FFT-u, ako je dostupan; tipka V ga iskljucuje
    setAllOpt(true);   // spojeni prolaz FFT-a, AVX2 spektar, radni prostor, updateFoam bez %; tipka K ih iskljucuje
>>>>>>> Stashed changes

    // programi: prijasnji izgled (STARI) i novi izgled (NOVI)
    const std::string oldSkyFn = OLD_SKY_FN;
    const std::string common = NEW_COMMON;
    GLuint skyOld = makeProgram(SKY_VS, "#version 430 core\n" + oldSkyFn + OLD_SKY_FS_MAIN);
    GLuint oceanOld = makeProgram(OLD_OCEAN_VS, "#version 430 core\n" + oldSkyFn + OLD_OCEAN_FS_MAIN);
    GLuint skyNew = makeProgram(SKY_VS, "#version 430 core\n" + common + NEW_SKY_FS_MAIN);
    GLuint oceanNew = makeProgram(NEW_OCEAN_VS, "#version 430 core\n" + common + NEW_OCEAN_FS_MAIN);
    GLuint sprayProg = makeProgram(SPRAY_VS, SPRAY_FS);
    const GLint spVP = glGetUniformLocation(sprayProg, "uVP");
    const GLint spPx = glGetUniformLocation(sprayProg, "uPxPerUnit");
    const OceanLocs locOld = getOceanLocs(oceanOld), locNew = getOceanLocs(oceanNew);
    const SkyLocs skyLocOld = getSkyLocs(skyOld), skyLocNew = getSkyLocs(skyNew);

    // ---- simulacija ----
    OceanParams p0, p1;
    std::vector<cd> h0a, h0b;
    setupCascades(gWind, p0, p1, h0a, h0b);
    const size_t N = p0.N;
    const unsigned n = unsigned(N);
    const float dx = p0.L / float(N);
    std::vector<float> foam;
    OceanWorkspace ws0, ws1;   // radni prostori kaskada 0 i 1 (bafer se ponovo koristi u svakom frejmu)

    // ---- mesh (N+1) x (N+1) tjemena; zadnji red/kolona su kopija prvih ----
    const unsigned M = n + 1;
    std::vector<unsigned> idx;
    idx.reserve(N * N * 6);
    for (unsigned r = 0; r < n; ++r)
        for (unsigned c = 0; c < n; ++c) {
            const unsigned i00 = r * M + c, i01 = r * M + c + 1;
            const unsigned i10 = (r + 1) * M + c, i11 = (r + 1) * M + c + 1;
            idx.insert(idx.end(), { i00, i10, i01, i01, i10, i11 });
        }

    // tjeme: pozicija (3) + nagib kaskade 0 (2) + pjena (1) + polozaj mirne tacke (2)
    const GLsizei stride = VERTEX_FLOATS * sizeof(float);
    GLuint vao = 0, vbo = 0, ebo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ebo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(size_t(M) * M * VERTEX_FLOATS * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(idx.size() * sizeof(unsigned)), idx.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, stride, (void*)(5 * sizeof(float)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));
    std::vector<float> verts(size_t(M) * M * VERTEX_FLOATS);

    GLuint skyVao = 0;
    glGenVertexArrays(1, &skyVao);

    // ---- tekstura nagiba kaskade 1 (RG32F, REPEAT, mipmape) ----
    GLuint detailTex = 0;
    glGenTextures(1, &detailTex);
    glBindTexture(GL_TEXTURE_2D, detailTex);
    int levels = 1;
    for (size_t s = DETAIL_N; s > 1; s >>= 1) ++levels;
    glTexStorage2D(GL_TEXTURE_2D, levels, GL_RG32F, GLsizei(DETAIL_N), GLsizei(DETAIL_N));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    if (GLEW_EXT_texture_filter_anisotropic) glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0f);

    // ---- kapljice i magla prskanja: prsten od MAX_SPRAY cestica ----
    std::vector<float> spPos(size_t(MAX_SPRAY) * 3, 0.0f), spVel(size_t(MAX_SPRAY) * 3, 0.0f);
    std::vector<float> spLife(MAX_SPRAY, 0.0f), spSize(MAX_SPRAY, 0.0f), spAlpha(MAX_SPRAY, 1.0f);
    std::vector<float> sprayBuf(size_t(MAX_SPRAY) * 5, 0.0f);
    int spNext = 0;
    unsigned rng = 12345u;
    bool sprayWasOn = true;
    GLuint sprayVao = 0, sprayVbo = 0;
    glGenVertexArrays(1, &sprayVao);
    glGenBuffers(1, &sprayVbo);
    glBindVertexArray(sprayVao);
    glBindBuffer(GL_ARRAY_BUFFER, sprayVbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(sprayBuf.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(4 * sizeof(float)));
    glEnable(GL_PROGRAM_POINT_SIZE);

    glEnable(GL_DEPTH_TEST);

    float simTime = 0.0f;
    auto last = clk::now();
    double computeAccum = 0.0, titleTimer = 0.0;
    int frames = 0;

    while (!glfwWindowShouldClose(win)) {
        const auto now = clk::now();
        const float dt = std::chrono::duration<float>(now - last).count();
        last = now;
        const float dtSim = gPaused ? 0.0f : dt;
        simTime += dtSim;

        if (gWindChanged) {                      // promjena vjetra: novi spektri, pjena se brise
            setupCascades(gWind, p0, p1, h0a, h0b);
            foam.assign(N * N, 0.0f);
            gWindChanged = false;
        }

        // ---- 1) simulacija na CPU ----
        const auto c0 = clk::now();
        const OceanFields& f = computeFieldsPackedWs(h0a, p0, simTime, ws0);
        updateFoam(f, p0, gLambda, dtSim, gFoamBias, 4.0f, 1.5f, foam);

        const int Ni = int(N);
#pragma omp parallel for if(gUseOmp)
        for (int r = 0; r <= Ni; ++r)
            for (int c = 0; c <= Ni; ++c) {
                const size_t i = (size_t(r) % N) * N + (size_t(c) % N);
                const size_t o = (size_t(r) * M + size_t(c)) * VERTEX_FLOATS;
                const float rx = float(c) * dx - 0.5f * p0.L, rz = float(r) * dx - 0.5f * p0.L;
                verts[o + 0] = rx + gLambda * f.dispX[i];
                verts[o + 1] = f.height[i];
                verts[o + 2] = rz + gLambda * f.dispZ[i];
                verts[o + 3] = f.slopeX[i];
                verts[o + 4] = f.slopeZ[i];
                verts[o + 5] = foam[i];
                verts[o + 6] = rx;                 // mirna tacka: pjena se pomjera sa vodom
                verts[o + 7] = rz;
            }
        const std::vector<float>* detail = nullptr;
        if (gDetailOn) detail = &computeSlopesRGInto(h0b, p1, simTime, ws1);

        // kapljice i magla: nastaju gdje se talas upravo lomi (jaka pjena), lete balisticki
        if (!gSprayOn && sprayWasOn) {
            std::fill(spLife.begin(), spLife.end(), 0.0f);
            std::fill(sprayBuf.begin(), sprayBuf.end(), 0.0f);
        }
        sprayWasOn = gSprayOn;
        if (gSprayOn) {
            auto rnd = [&rng]() {
                rng = rng * 1664525u + 1013904223u;
                return float((rng >> 8) & 0xFFFFu) / 65536.0f;
                };
            if (dtSim > 0.0f) {
                const float pEmit = std::min(1.0f, 6.0f * dtSim);
                const float wx = p0.windDirX, wz = p0.windDirZ;
                for (size_t r = 0; r < N; ++r)
                    for (size_t c = 0; c < N; ++c) {
                        if (foam[r * N + c] < 0.85f) continue;
                        if (rnd() > pEmit) continue;
                        const bool mist = rnd() < 0.3f;                  // 30% magla (velike, prozirne)
                        const size_t o = (r * M + c) * VERTEX_FLOATS;
                        const size_t k = size_t(spNext);
                        spNext = (spNext + 1) % MAX_SPRAY;
                        spPos[3 * k + 0] = verts[o + 0] + (rnd() - 0.5f) * 0.6f;
                        spPos[3 * k + 1] = verts[o + 1] + 0.1f;
                        spPos[3 * k + 2] = verts[o + 2] + (rnd() - 0.5f) * 0.6f;
                        const float along = mist ? 0.5f + 1.2f * rnd() : 1.5f + 2.5f * rnd();
                        const float across = (rnd() - 0.5f) * (mist ? 1.0f : 2.5f);
                        spVel[3 * k + 0] = wx * along - wz * across;
                        spVel[3 * k + 1] = mist ? 0.8f + 1.7f * rnd() : 2.0f + 4.0f * rnd();
                        spVel[3 * k + 2] = wz * along + wx * across;
                        spLife[k] = mist ? 0.9f + 1.0f * rnd() : 0.6f + 0.7f * rnd();
                        spSize[k] = mist ? 0.5f + 0.6f * rnd() : 0.05f + 0.08f * rnd();
                        spAlpha[k] = mist ? 0.16f : 1.0f;
                    }
            }
            const float gdt = dtSim;
#pragma omp parallel for if(gUseOmp)
            for (int i = 0; i < MAX_SPRAY; ++i) {
                const size_t u = size_t(i);
                float* b = &sprayBuf[u * 5];
                if (spLife[u] <= 0.0f) { b[3] = 0.0f; b[4] = 0.0f; continue; }
                spVel[3 * u + 1] -= 9.81f * gdt;
                spVel[3 * u + 0] *= 1.0f - 0.4f * gdt;
                spVel[3 * u + 2] *= 1.0f - 0.4f * gdt;
                for (int a = 0; a < 3; ++a) spPos[3 * u + size_t(a)] += spVel[3 * u + size_t(a)] * gdt;
                spLife[u] -= gdt;
                b[0] = spPos[3 * u + 0]; b[1] = spPos[3 * u + 1]; b[2] = spPos[3 * u + 2];
                b[3] = spSize[u];
                b[4] = std::min(1.0f, std::max(0.0f, spLife[u] * 2.0f)) * spAlpha[u];
            }
        }
        const auto c1 = clk::now();
        computeAccum += ms(c1 - c0);

        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(verts.size() * sizeof(float)), verts.data());
        if (gDetailOn) {
            glBindTexture(GL_TEXTURE_2D, detailTex);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(DETAIL_N), GLsizei(DETAIL_N), GL_RG, GL_FLOAT, detail->data());
            glGenerateMipmap(GL_TEXTURE_2D);
        }

        // ---- 2) crtanje ----
        int w = 0, h = 0;
        glfwGetFramebufferSize(win, &w, &h);
        if (h == 0) h = 1;
        glViewport(0, 0, w, h);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        const glm::vec3 cam = gDist * glm::vec3(std::cos(gPitch) * std::cos(gYaw),
            std::sin(gPitch),
            std::cos(gPitch) * std::sin(gYaw));
        const glm::mat4 view = glm::lookAt(cam, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::mat4 proj = glm::perspective(glm::radians(50.0f), float(w) / float(h), 0.5f, 6000.0f);
        const glm::mat4 vp = proj * view;
        const glm::vec3 sun = glm::normalize(glm::vec3(-0.55f, 0.32f, -0.75f));
        const glm::vec2 wind = glm::normalize(glm::vec2(p0.windDirX, p0.windDirZ));

        const GLuint skyP = gNewLook ? skyNew : skyOld;
        const GLuint oceanP = gNewLook ? oceanNew : oceanOld;
        const SkyLocs& sl = gNewLook ? skyLocNew : skyLocOld;
        const OceanLocs& ol = gNewLook ? locNew : locOld;

        // nebo (fullscreen trougao, bez dubine)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDisable(GL_DEPTH_TEST);
        glUseProgram(skyP);
        glUniformMatrix4fv(sl.invVP, 1, GL_FALSE, glm::value_ptr(glm::inverse(vp)));
        glUniform3f(sl.cam, cam.x, cam.y, cam.z);
        glUniform3f(sl.sun, sun.x, sun.y, sun.z);
        glUniform1f(sl.time, simTime);
        glUniform1f(sl.exposure, gExposure);
        glUniform1i(sl.clouds, gClouds ? 1 : 0);
        glUniform2f(sl.windDir, wind.x, wind.y);
        glBindVertexArray(skyVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glEnable(GL_DEPTH_TEST);

        // okean: 3 x 3 kopije patch-a
        glPolygonMode(GL_FRONT_AND_BACK, gWireframe ? GL_LINE : GL_FILL);
        glUseProgram(oceanP);
        glUniformMatrix4fv(ol.vp, 1, GL_FALSE, glm::value_ptr(vp));
        glUniform3f(ol.cam, cam.x, cam.y, cam.z);
        glUniform3f(ol.sun, sun.x, sun.y, sun.z);
        glUniform1f(ol.hs, HS_PER_V2 * gWind * gWind);
        glUniform1f(ol.detL, L1);
        glUniform1i(ol.useDet, gDetailOn ? 1 : 0);
        glUniform1i(ol.useFoam, gFoamOn ? 1 : 0);
        glUniform1i(ol.sss, gSSSOn ? 1 : 0);
        glUniform1i(ol.shallow, gShallowOn ? 1 : 0);
        glUniform1f(ol.depth, SEA_DEPTH);
        glUniform1f(ol.depthScale, gDepthScale);
        glUniform1f(ol.time, simTime);
        glUniform1f(ol.exposure, gExposure);
        glUniform1i(ol.clouds, gClouds ? 1 : 0);
        glUniform2f(ol.windDir, wind.x, wind.y);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, detailTex);
        glUniform1i(ol.det, 0);
        glBindVertexArray(vao);
        for (int tz = -1; tz <= 1; ++tz)
            for (int tx = -1; tx <= 1; ++tx) {
                glUniform3f(ol.off, float(tx) * p0.L, 0.0f, float(tz) * p0.L);
                glDrawElements(GL_TRIANGLES, GLsizei(idx.size()), GL_UNSIGNED_INT, nullptr);
            }

        if (gSprayOn) {                                   // kapljice i magla: meko, prozirno, bez upisa dubine
            glBindBuffer(GL_ARRAY_BUFFER, sprayVbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(sprayBuf.size() * sizeof(float)), sprayBuf.data());
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            glUseProgram(sprayProg);
            glUniformMatrix4fv(spVP, 1, GL_FALSE, glm::value_ptr(vp));
            glUniform1f(spPx, float(h) / (2.0f * std::tan(glm::radians(50.0f) * 0.5f)));
            glBindVertexArray(sprayVao);
            glDrawArrays(GL_POINTS, 0, MAX_SPRAY);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();

        // ---- 3) naslov prozora ----
        ++frames;
        titleTimer += dt;
        if (titleTimer >= 0.5) {
<<<<<<< Updated upstream
            char title[320];
            std::snprintf(title, sizeof(title),
                "Ocean | %zu+%zu | %.0f FPS | CPU %.1f ms | OpenMP %s (%d) | vjetar %.0f m/s | lambda %.1f | pjena %s (prag %.2f) | detalji %s | SSS %s | providnost %s | kapljice %s",
=======
            char title[560];
            std::snprintf(title, sizeof(title),
                "Ocean | %zu+%zu | %.0f FPS | CPU %.1f ms | OpenMP %s (%d) | vjetar %.0f m/s | lambda %.1f | pjena %s (prag %.2f) | detalji %s | SSS %s | providnost %s | kapljice %s | brza FFT %s | SIMD %s | optimizacije %s | izgled %s | oblaci %s | ekspozicija %.2f",
>>>>>>> Stashed changes
                N, DETAIL_N, double(frames) / titleTimer, computeAccum / frames,
                gUseOmp ? "ON" : "OFF", gUseOmp ? omp_get_max_threads() : 1,
                double(gWind), double(gLambda), gFoamOn ? "ON" : "OFF", double(gFoamBias),
                gDetailOn ? "ON" : "OFF", gSSSOn ? "ON" : "OFF", gShallowOn ? "ON" : "OFF",
<<<<<<< Updated upstream
                gSprayOn ? "ON" : "OFF");
=======
                gSprayOn ? "ON" : "OFF", gFastFft ? "ON" : "OFF",
                (gSimd && cpuHasAvx2()) ? "ON" : "OFF", gOpt.workspace ? "ON" : "OFF", gNewLook ? "NOVI" : "STARI", gClouds ? "ON" : "OFF", double(gExposure));
>>>>>>> Stashed changes
            glfwSetWindowTitle(win, title);
            titleTimer = 0.0;
            computeAccum = 0.0;
            frames = 0;
        }
    }
    glfwTerminate();
    return 0;
}