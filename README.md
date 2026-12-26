# chroma-dsp-headers

Minimal, zero-dependency, MIT-licensed C++17 single-header audio DSP primitives built for real-time audio callbacks.

Every header is self-contained, allocation-free in `process()`, lock-free, and verified on Windows (MSVC), Linux (GCC), and macOS (Clang) with warnings treated as errors (`/W4 /WX` and `-Wall -Wextra -Wpedantic -Werror`).

## Headers

| Header | Primitive | Highlights |
| --- | --- | --- |
| [`include/chroma_dsp/adaa_clipper.hpp`](include/chroma_dsp/adaa_clipper.hpp) | 1st- and 2nd-order ADAA Tanh and Cubic Soft Clippers | Exact `1e-5` epsilon guard, double-precision antiderivatives, unity small-signal gain, strict `[-1, 1]` bounds |
| [`include/chroma_dsp/lr4_sub_mono.hpp`](include/chroma_dsp/lr4_sub_mono.hpp) | 48 dB/oct Cascaded 4th-Order Linkwitz-Riley Sub-Bass Mono Anchor | Exact 0 dB flat all-pass sum, 0-degree inter-band phase alignment, phase-safe anti-phase mono anchor |
| [`include/chroma_dsp/bs1770_meter.hpp`](include/chroma_dsp/bs1770_meter.hpp) | Lock-Free ITU-R BS.1770-4 Loudness and 4x True-Peak Meter | Sample-rate-adaptive K-weighting biquads, drift-free 400 ms / 3.0 s sub-block ring, 48-tap polyphase FIR true peak |
| [`include/chroma_dsp/hadamard_fdn.hpp`](include/chroma_dsp/hadamard_fdn.hpp) | 16x16 Prime-Length FWHT Feedback Delay Network Diffuser | Unitary `1/4` Fast Walsh-Hadamard mixing (`O(N log N)`), mutually prime delay lines, provable BIBO damping guard |

## Design Invariants

- Standard C++17 only (`<algorithm>`, `<array>`, `<atomic>`, `<cmath>`, `<cstddef>`).
- Zero heap allocations in `process()` and `processBlock()`.
- No mutexes, exceptions, I/O, or dynamic memory inside audio processing paths.
- Subnormal flushing on recursive filter states for steady real-time CPU load.
- Verified at 44.1 kHz, 48 kHz, and 96 kHz sample rates.

## Quick Usage

Drop any header from `include/chroma_dsp/` into your project, or link the CMake `chroma_dsp::chroma_dsp` interface target.

### 1. 2nd-Order ADAA Soft Clipper (`adaa_clipper.hpp`)

```cpp
#include "chroma_dsp/adaa_clipper.hpp"

chroma_dsp::Adaa2TanhClipper clipper;
clipper.setDrive(2.0f);
clipper.setUnityGainNormalization(true); // Keeps small-signal gain at 1.0

for (std::size_t i = 0; i < numSamples; ++i) {
    buffer[i] = clipper.process(buffer[i]);
}
```

Available aliases: `Adaa1TanhClipper`, `Adaa2TanhClipper`, `Adaa1CubicClipper`, `Adaa2CubicClipper`.

### 2. 48 dB/oct Linkwitz-Riley Sub-Bass Mono Anchor (`lr4_sub_mono.hpp`)

```cpp
#include "chroma_dsp/lr4_sub_mono.hpp"

chroma_dsp::LR4SubMono subAnchor;
subAnchor.prepare(48000.0, 120.0); // 120 Hz crossover

subAnchor.processBlock(left, right, numSamples);
```

### 3. ITU-R BS.1770-4 K-Weighted Loudness and 4x True Peak (`bs1770_meter.hpp`)

```cpp
#include "chroma_dsp/bs1770_meter.hpp"

chroma_dsp::BS1770Meter meter;
meter.prepare(48000.0);

// Audio thread:
meter.processBlock(left, right, numSamples);

// GUI thread (lock-free atomic readouts):
const float momentaryLufs = meter.momentaryLufs();
const float shortTermLufs = meter.shortTermLufs();
const float truePeakDbTp  = meter.truePeakDbTp();
```

### 4. 16x16 Prime-Length FWHT FDN Reverb Core (`hadamard_fdn.hpp`)

```cpp
#include "chroma_dsp/hadamard_fdn.hpp"

chroma_dsp::HadamardFDN<4096> reverb;
reverb.prepare(48000.0);
reverb.setRt60(2.4f);
reverb.setDamping(0.30f);
reverb.setMix(0.35f);

reverb.processBlock(left, right, numSamples);
```

## Math Notes

### ADAA1 and ADAA2 (`adaa_clipper.hpp`)
- **First order**: Evaluates `y[n] = (F1(x[n]) - F1(x[n-1])) / (x[n] - x[n-1])` with fallback `f(0.5 * (x[n] + x[n-1]))` whenever `|dx| < 1e-5`.
- **Second order**: Convolves the continuous piecewise-linear signal with a unit triangular kernel via two symmetric half-integrals anchored at `x[n-1]`:
  `I(x_end, x_mid) = ((F2(x_end) - F2(x_mid)) / dx - F1(x_mid)) / dx`, falling back to `0.5 * f((x_end + 2 * x_mid) / 3)` when `|dx| < 1e-5`. Splitting around `x[n-1]` avoids the `(x[n] - x[n-2])` denominator singularity at waveform peaks and troughs.
- **Tanh `F2(x)`**: Uses a 13-term Horner Maclaurin polynomial for `|x| <= 0.5` and the exact dilogarithm identity `0.5*x^2 - x*ln(2) + pi^2/24 + 0.5*Li2(-exp(-2|x|))` for `|x| > 0.5`, matching to `< 1e-16` at the boundary.
- **Cubic clipper**: Canonical C1 curve `f(x) = x - (4/27) x^3` for `|x| <= 1.5` and `sgn(x)` beyond, with exact polynomial antiderivatives `F1` and `F2` and `f'(0) = 1.0`.

### 48 dB/oct Linkwitz-Riley Crossover (`lr4_sub_mono.hpp`)
- Each band cascades two 4th-order Butterworth stages (four TDF-II biquads with `Q1 = 1 / (2 cos(pi/8))` and `Q2 = 1 / (2 cos(3pi/8))`), yielding an 8th-order Linkwitz-Riley (48 dB/oct) crossover whose discrete-time bilinear sum `H_LP(z) + H_HP(z)` is an exact 0.000 dB flat all-pass across the entire Nyquist band.
- In `PhaseSafeAnchor` mode (default), in-phase and uncorrelated low-band audio sums linearly as `0.5 * (lowL + lowR)`. When low-band correlation drops negative (anti-phase sub-bass), a smoothed polarity blend aligns the channels before summing so sub energy anchors to `+1.000` mono correlation instead of cancelling, while high-band stereo content above cutoff remains untouched.

### ITU-R BS.1770-4 Loudness and True Peak (`bs1770_meter.hpp`)
- Computes Stage 1 acoustic head-model high-shelf pre-filter and Stage 2 RLB high-pass coefficients analytically for arbitrary sample rates, reproducing the exact ITU-R BS.1770-4 48 kHz table coefficients.
- Momentary loudness integrates over 40 ring-buffered 10 ms energy blocks (400 ms total) with direct summation for zero floating-point drift over long sessions.
- True-peak detection runs a 4-phase, 48-tap (12 taps per phase) Kaiser-windowed sinc FIR (`beta = 6.5`) per channel, catching inter-sample overs such as `+3.01 dBTP` on an `fs / 4` sine wave at 45-degree phase.

### 16x16 FWHT Feedback Delay Network (`hadamard_fdn.hpp`)
- `fwht16` executes 4 butterfly stages (64 additions/subtractions) followed by uniform `1/4 = 1/sqrt(16)` scaling. Because `H_16^T H_16 = I_16`, L2 vector energy is preserved identically.
- Sixteen mutually co-prime delay lengths are scaled to the host sample rate and snapped to distinct primes during `prepare()`.
- Each feedback loop combines an RT60 gain capped at `0.9985`, a unity-bounded 1-pole low-pass damper, and a unity-bounded 5 Hz DC blocker (`g = (1 + r) / 2`), keeping the closed-loop operator norm strictly below 1 for provable BIBO stability.

## Building and Running Tests

With CMake:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release
```

Or compile the standalone test binary directly with GCC, Clang, or MSVC:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/test_dsp_headers.cpp -o test_dsp_headers
./test_dsp_headers
```

## Used in Production

These DSP building blocks are extracted from the engine work behind [Chroma Audio](https://haidood.github.io/chroma-release/), an independent 38-plugin native C++ audio suite (26 Windows x64 VST3/VST2 and 12 Universal macOS AU/VST3 plugins):

- **Full 38-plugin desktop suite**: [haidood.github.io/chroma-release](https://haidood.github.io/chroma-release/)
- **5 permanently free plugins** (ChromaWidener, ChromaTransientShaper, ChromaShave, Chroma27, ChromaMirror): [haidood.github.io/chroma-release/free-vst-plugins](https://haidood.github.io/chroma-release/free-vst-plugins/)
- **Browser Mix Doctor and Sub-Fixer tool** (client-side LUFS, true peak, crest factor, and sub-bass phase diagnostics): [haidood.github.io/chroma-release/tools/mix-doctor](https://haidood.github.io/chroma-release/tools/mix-doctor/)
- **Package managers**: [Homebrew tap (`haidood/homebrew-chroma-audio`)](https://github.com/haidood/homebrew-chroma-audio) and [Scoop bucket (`haidood/scoop-chroma-audio`)](https://github.com/haidood/scoop-chroma-audio)

## License

MIT License. See [LICENSE](LICENSE).
