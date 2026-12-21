# C3 Raytracer

A direct port of the C raytracer (`raytracer.c`) to the [C3 programming language](https://c3-lang.org/), built for the **RayTracingComparision** repository.

It renders the exact same frozen 138-sphere scene (`scene_data.c3`) with a thin-lens camera model and four material types (`MAT_LAMBERTIAN`, `MAT_METAL`, `MAT_DIELECTRIC`, and `MAT_CHECKER`).

---

## Project Structure

```text
raytracer/
├── project.json          # C3 project configuration
└── src/
    ├── main.c3           # Raytracer logic, math/Vec3 helpers, PRNG, renderer, CLI
    └── scene_data.c3     # Frozen 138-sphere scene and camera constants (module raytracer)
```

---

## Prerequisites

- **C3 Compiler (`c3c`)** — install from the [C3 documentation / releases](https://c3-lang.org/).
- On Windows, `c3c` automatically uses the MSVC SDK if available (or you can configure your preferred linker/SDK).

Verify your installation:

```bash
c3c --version
```

---

## How to Build and Run

### Release Build (Recommended for Benchmarking)

Always pass `-O3` when benchmarking or rendering at higher resolutions. By default, `c3c run` compiles in debug mode (`-O0`), which is significantly slower.

```bash
c3c run -O3
```

You can also pass CLI arguments to the compiled executable after building:

```bash
c3c build -O3
./build/raytracer --width 400 --height 225 --samples 20 --depth 20 --out render.ppm
```

On Windows PowerShell:

```powershell
.\build\raytracer.exe --width 400 --height 225 --samples 20 --depth 20 --out render.ppm
```

### Debug Build

```bash
c3c run
```

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--width` | `400` | Output image width in pixels |
| `--height` | `225` | Output image height in pixels |
| `--samples` | `20` | Samples per pixel (anti-aliasing / path tracing quality) |
| `--depth` | `20` | Maximum ray bounce depth |
| `--out` | `render.ppm` | Output file path (ASCII PPM `P3` format) |

### Output

The renderer writes a standard `P3` PPM image to `--out` and prints timing breakdowns to `stdout`:

```text
scene_setup_seconds: 0.0000
render_seconds:      6.4649
file_write_seconds:  0.0070
total_seconds:       6.4719
```

---

## Benchmark Comparison

Rendered on the same machine at **400×225**, **20 samples per pixel**, **max depth 20** (138 spheres, single-threaded):

| Implementation | Command | Total Time |
| :--- | :--- | :--- |
| **C** | `gcc -O3 raytracer.c -o raytracer_c -lm` | **~5.00s** |
| **C3 (Release)** | `c3c run -O3` | **6.47s** |
| **C3 (Debug)** | `c3c run` (`-O0`) | **41.00s** |

> **Note:** The gap between debug C3 (`41s`) and release C3 (`6.47s`) is purely compiler optimization (`-O0` vs. `-O3`). The remaining difference between GCC (`~5s`) and C3 (`6.47s`) comes down to backend and runtime differences (GCC vs. LLVM, MSVC runtime `sprintf`/`math` libraries, and inlining heuristics).

---

## Key C → C3 Changes

This port stays structurally faithful to `raytracer.c` while taking advantage of C3's core quality-of-life features:

1. **Modules instead of header files**
   - `src/main.c3` and `src/scene_data.c3` both declare `module raytracer;` and compile together automatically—no `#include "scene_data.h"`, header guards, or Makefiles required.
2. **Slices & `foreach`**
   - Replaced `(const Sphere *spheres, int count)` with a C3 slice `Sphere[] spheres` and iterated with `foreach (&s : spheres)`.
3. **Struct methods**
   - Converted `ray_at`, `material_scatter`, `sphere_hit`, and `camera_get_ray` into methods (`Ray.at`, `Material.scatter`, `Sphere.hit`, `Camera.get_ray`).
4. **Deterministic cleanup with `defer`**
   - Added `defer free(rows);` and `defer (void)f.close();` right next to allocation/open calls.
5. **Explicit optional error handling (`!!`)**
   - Used `file::open(out_path, "w")!!` and `io::fprintf(...)!!` instead of manual `NULL`/`-1` checks.
6. **Direct C interop**
   - Used `import libc;` to call `libc::sprintf`, `libc::fputs`, and `libc::fputc` directly with zero glue code.
7. **Self-contained `Vec3` & PRNG**
   - Includes a lightweight `Vec3` struct with inline vector operations and a fast `xorshift64` PRNG (`random_double()`).
8. **Native types & CLI parsing**
   - Uses `bool` (`true`/`false`), `String`, and `String[] args` with a `switch` statement instead of `strcmp`.

---

## Notes on Contributing / `.gitignore`

If committing this port to a repository, avoid tracking build outputs and rendered images by ignoring:

```gitignore
build/
*.exe
*.ppm
```