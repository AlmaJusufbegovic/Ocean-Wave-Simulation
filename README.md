# Simulacija okeana u realnom vremenu 

Interaktivna simulacija površine okeana zasnovana na Tessendorfovom spektralnom pristupu (Phillipsov spektar + 2D inverzna FFT). Cijela simulacija računa se na **CPU-u** (C++, OpenMP, AVX2), a prikaz je u **OpenGL 4.3** uz GLSL shadere.

Projekat uključuje i detaljan izvještaj o razvoju izgleda, paralelizaciji i profilisanju (AMD uProf, Intel VTune): `PRS Prvi Dio Projekta - Cjelokupni izvještaj.pdf`.

<img width="649" height="346" alt="image" src="https://github.com/user-attachments/assets/4f3e79e1-ea49-4e20-94bd-797d6ddef6f2" />

## Mogućnosti

- Spektralna simulacija: Phillipsov spektar, disperzija, Hermitova simetrija, kalibracija amplitude iz brzine vjetra
- Dvije kaskade: geometrijska (N = 256, L = 400 m) i kaskada detalja (N = 128, L = 40 m)
- Choppy talasi, pjena iz Jacobijana, kapljice prskanja
- Izgled u shaderu: HDR + ACES tone mapping, procedurno nebo i oblaci, Fresnel, rasipanje svjetlosti (SSS), providnost sa promjenljivom dubinom i kaustikama
- CPU optimizacije: OpenMP, brza FFT (tablice twiddle faktora), AVX2 SIMD, vektorski spektar, radni prostor bez alokacija, vertikalna vektorizacija kolona
- Alati: `bench.exe` (mjerenja i ablacija), testovi ispravnosti, Python skripta za provjeru polja

## Zahtjevi

- Windows 10/11
- Visual Studio sa MSVC kompajlerom (razvijano u Visual Studiju 2026) i podrškom za CMake
- Grafička kartica sa OpenGL 4.3 (core profil)
- Procesor sa AVX2 (preporučeno); ako ga nema, koristi se skalarni kod

## Izgradnja

Iz Visual Studija: *File → Open → Folder*, izabrati konfiguraciju `default` (Release) ili `profil` (RelWithDebInfo sa simbolima), zatim *Build → Rebuild All*.

Iz komandne linije (Developer Command Prompt):

```bat
cmake --preset profil
cmake --build build-profil --config RelWithDebInfo
```

Za običnu izgradnju koristiti preset `default` i `--config Release`.

Izgradnjom nastaju: `ocean_viewer.exe`, `bench.exe` i testovi (`test_ocean`, `test_fields`, `test_fft_fast`, `test_fft_simd`, `test_opt`). Izvršne datoteke pokretati iz foldera izgradnje.

## Pokretanje

```bat
ocean_viewer.exe
```

Naslov prozora prikazuje stanje prekidača, FPS i vrijeme računanja po frejmu.

| Taster | Funkcija |
|---|---|
| Lijevi klik + povlačenje | Rotacija kamere |
| Kotačić miša | Zum |
| ← / → | Brzina vjetra ±1 m/s (automatska rekalibracija amplitude) |
| ↑ / ↓ | Choppiness λ ±0.1 |
| `[` / `]` | Prag pjene (0.3–1.0) |
| `G` | Pjena |
| `D` | Kaskada detalja |
| `B` | Rasipanje svjetlosti (SSS) |
| `T` | Providnost |
| `S` | Kapljice |
| `C` | Oblaci |
| `H` | Novi / prijašnji izgled |
| `,` / `.` | Ekspozicija −/+ |
| `-` / `=` | Dubina dna −/+ |
| `O` | OpenMP |
| `X` | Brza FFT |
| `V` | SIMD (AVX2) |
| `K` | Dodatne optimizacije (varijanta +++) |
| `F` | Žičani prikaz |
| `P` | Pauza |
| `Esc` | Izlaz |

## Benchmark i testovi

```bat
bench.exe                              :: puno mjerenje svih varijanti (medijan, uz provjere)
bench.exe quick                        :: brzo mjerenje
bench.exe profile frame+++ 256 40 4    :: varijanta, N, trajanje (s), broj niti
bench.exe mem 256                      :: alokacije, stranične greške, radni skup
bench.exe ablate 256                   :: doprinos svake dodatne optimizacije

test_opt.exe                           :: svaka optimizacija naspram originala
test_fft_simd.exe                      :: SIMD FFT naspram skalarne i naivnog DFT-a
test_ocean.exe && test_fields.exe      :: izvoz polja (float32)
python plot_heights.py                 :: prikaz izvezenih polja
```

Oznake varijanti: `5 IFFT`, `3 IFFT`, `frame`, `frame+` (brza FFT), `frame++` (+ SIMD), `frame+++` (+ dodatne optimizacije, uključujući `colVec`).

> Na procesoru sa 4 logičke niti u `runAblate` postaviti broj niti na 4 (`const int threads = ti == 0 ? 1 : 8;`).

## Profilisanje

Izgraditi konfiguraciju `profil`, zatim:

- **AMD uProf:** Select Profile Target → Application, `build-profil\bench.exe`, opcije `profile frame+++ 256 40 8`, tip *Time based hotspots*, pokrenuti kao administrator.
- **Intel VTune:** analize *Hotspots* (User-Mode Sampling), *Threading* ili *Memory Access*; opcije `profile frame+++ 256 40 4`.

Vremena po koracima uzimati iz terminala (bez profilera), a profilere koristiti za raspodjelu po funkcijama.

## Rezultati (vrijeme računanja frejma, N = 256)

| Procesor | frame (početak) | frame+++ | Ubrzanje |
|---|---|---|---|
| AMD Ryzen 5 7520U, 1 nit | 27.88 ms | 2.47 ms | 11.3× |
| AMD Ryzen 5 7520U, 8 niti | 7.80 ms | 1.24 ms | 6.3× |
| Intel Core i5-7200U, 1 nit | 45.38 ms | 2.37 ms (sa colVec) | 19.1× |
| Intel Core i5-7200U, 4 niti | 21.72 ms | 1.19 ms (sa colVec) | 18.3× |

Ubrzanja su računata unutar iste sesije mjerenja; apsolutna vremena variraju između sesija. Detalji su u izvještaju.

## Struktura repozitorijuma

```
├── docs/
│   └── gpu/
│       └── GPU_paralelizacija.docx    
│   └── izvjestaji/
│       ├── Izvjestaj_4_Profilisanje_Intel.pdf  
│       ├── Ocean Wave SImulation - Izvještaj za 2. sedmicu.pdf
|       ...
|       └── izvjestaj_cetvrti_zadatak.pdf
|   ├── PRS Prvi Dio Projekta - Cjelokupni izvještaj.pdf
├── src/
│   ├── bench.cpp     
│   ├── fft.h                         
│   ├── ocean.h       
│   ├── test_fft.cpp
│   ├── test_fft2d.cpp
│   ├── test_fft_fast.cpp
│   ├── test_fft_simd.cpp
│   ├── test_fields.cpp
│   ├── test_ocean.cpp
│   ├── test_opt.cpp
│   ├── viewer.cpp
├── vspkg/
├── .gitignore  
├── CMakeLists.txt
├── CMakePresents.json
├── README.md   
└── vcpkg.json                   
```

## Poznata ograničenja

- Prikaz je ograničen grafikom (oko 18–21 FPS na integrisanoj Radeon 610M), a ne računanjem
- Model visinskog polja ne opisuje prevrtanje talasa; pjena i kapljice su empirijske
- AVX2 putanja radi samo na x86-64; drugdje se koristi skalarni kod
- Za N = 512 izvlačenje polja ograničeno je propusnošću memorije

## Licenca

Projekat je rađen u sklopu pohađanja kursa *Paralelizacija računarskih sistema* na *Elektrotehničkom fakultetu u Sarajevu* u prvom semestru drugog ciklusa na odsjeku *Računarstvo i Informatika*

## Autori
Ovaj projekat su razvile:
 * Alma Jusufbegović
 * Hana Mahmutović
