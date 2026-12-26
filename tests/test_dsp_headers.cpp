// tests/test_dsp_headers.cpp
// MIT License (c) 2026 Chroma Audio LLC
//
// Standalone C++17 verification suite for chroma-dsp-headers.
// Verifies numerical stability (zero NaN/Inf across 44.1 / 48 / 96 kHz),
// ADAA1/ADAA2 unity gain and strict bounding, 48 dB/oct Linkwitz-Riley
// sub-bass mono anchoring and high-band stereo preservation, ITU-R BS.1770-4
// K-weighted loudness and 4x true peak accuracy, and 16x16 FWHT unitary energy
// norm + BIBO stability over 48,000 samples.

#include "chroma_dsp/adaa_clipper.hpp"
#include "chroma_dsp/bs1770_meter.hpp"
#include "chroma_dsp/hadamard_fdn.hpp"
#include "chroma_dsp/lr4_sub_mono.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr std::array<double, 3> kSampleRates = { 44100.0, 48000.0, 96000.0 };

int gFailures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
        gFailures += 1;
    }
}

bool isFinite(float x) {
    return std::isfinite(x);
}

bool isPrimeNumber(std::size_t n) {
    if (n < 2) {
        return false;
    }
    if (n == 2 || n == 3) {
        return true;
    }
    if ((n % 2 == 0) || (n % 3 == 0)) {
        return false;
    }
    for (std::size_t d = 5; d * d <= n; d += 6) {
        if ((n % d == 0) || (n % (d + 2) == 0)) {
            return false;
        }
    }
    return true;
}

double pearsonCorrelation(const std::vector<float>& a, const std::vector<float>& b, std::size_t startIdx) {
    double sumAB = 0.0;
    double sumAA = 0.0;
    double sumBB = 0.0;
    for (std::size_t i = startIdx; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        sumAB += va * vb;
        sumAA += va * va;
        sumBB += vb * vb;
    }
    const double denom = std::sqrt(sumAA * sumBB);
    if (denom <= 1.0e-18) {
        return 0.0;
    }
    return sumAB / denom;
}

double rmsValue(const std::vector<float>& x, std::size_t startIdx) {
    double sumSq = 0.0;
    std::size_t count = 0;
    for (std::size_t i = startIdx; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        sumSq += v * v;
        count += 1;
    }
    if (count == 0) {
        return 0.0;
    }
    return std::sqrt(sumSq / static_cast<double>(count));
}

template <typename ClipperT>
void runAdaaSuiteForType(const std::string& label) {
    for (double fs : kSampleRates) {
        ClipperT clipper;
        clipper.setDrive(1.0f);
        clipper.setUnityGainNormalization(true);

        // 1. Unity small-signal gain on low-amplitude 100 Hz sine.
        const double ampSmall = 1.0e-3;
        const std::size_t nSmall = static_cast<std::size_t>(fs * 0.1);
        double peakSmall = 0.0;
        bool allFinite = true;
        for (std::size_t i = 0; i < nSmall; ++i) {
            const float x = static_cast<float>(
                ampSmall * std::sin(2.0 * kPi * 100.0 * static_cast<double>(i) / fs));
            const float y = clipper.process(x);
            if (!isFinite(y)) {
                allFinite = false;
            }
            if (i > 256) {
                peakSmall = std::max(peakSmall, static_cast<double>(std::fabs(y)));
            }
        }
        const double gainSmall = peakSmall / ampSmall;
        check(allFinite, label + " finite on small sine at " + std::to_string(static_cast<int>(fs)));
        check(std::fabs(gainSmall - 1.0) < 0.01,
              label + " small-signal unity gain expected ~1.0, got " + std::to_string(gainSmall));

        // 2. Unity small-signal gain preserved under drive = 4.0 when normalized.
        clipper.reset();
        clipper.setDrive(4.0f);
        clipper.setUnityGainNormalization(true);
        double peakDrivenSmall = 0.0;
        for (std::size_t i = 0; i < nSmall; ++i) {
            const float x = static_cast<float>(
                ampSmall * std::sin(2.0 * kPi * 100.0 * static_cast<double>(i) / fs));
            const float y = clipper.process(x);
            if (!isFinite(y)) {
                allFinite = false;
            }
            if (i > 256) {
                peakDrivenSmall = std::max(peakDrivenSmall, static_cast<double>(std::fabs(y)));
            }
        }
        const double gainDrivenSmall = peakDrivenSmall / ampSmall;
        check(std::fabs(gainDrivenSmall - 1.0) < 0.01,
              label + " driven small-signal unity gain expected ~1.0, got " + std::to_string(gainDrivenSmall));

        // 3. Strict boundedness |y| <= 1.0 under extreme drive and epsilon-guard steps.
        clipper.reset();
        clipper.setDrive(1.0f);
        clipper.setUnityGainNormalization(false);
        double peakHot = 0.0;
        const std::size_t nHot = static_cast<std::size_t>(fs * 0.2);
        for (std::size_t i = 0; i < nHot; ++i) {
            const float x = static_cast<float>(
                25.0 * std::sin(2.0 * kPi * 1234.5 * static_cast<double>(i) / fs));
            const float y = clipper.process(x);
            if (!isFinite(y)) {
                allFinite = false;
            }
            peakHot = std::max(peakHot, static_cast<double>(std::fabs(y)));
        }

        // Exercise exact epsilon guard (< 1e-5 consecutive difference) at multiple levels.
        const std::array<float, 5> dcLevels = { 0.0f, 0.25f, 1.5f, -3.0f, 50.0f };
        for (float lv : dcLevels) {
            for (int k = 0; k < 8; ++k) {
                const float x = lv + static_cast<float>(k) * 1.0e-7f;
                const float y = clipper.process(x);
                if (!isFinite(y)) {
                    allFinite = false;
                }
                peakHot = std::max(peakHot, static_cast<double>(std::fabs(y)));
            }
        }

        check(allFinite, label + " finite on hot/epsilon sweep at " + std::to_string(static_cast<int>(fs)));
        check(peakHot <= 1.000001,
              label + " bounded <= 1.0 violated, got " + std::to_string(peakHot));
        check(peakHot > 0.99,
              label + " expected saturation near 1.0 on hot sine, got " + std::to_string(peakHot));
    }
}

void testAdaaClippers() {
    std::cout << "Running ADAA clipper tests...\n";
    runAdaaSuiteForType<chroma_dsp::Adaa1TanhClipper>("Adaa1Tanh");
    runAdaaSuiteForType<chroma_dsp::Adaa2TanhClipper>("Adaa2Tanh");
    runAdaaSuiteForType<chroma_dsp::Adaa1CubicClipper>("Adaa1Cubic");
    runAdaaSuiteForType<chroma_dsp::Adaa2CubicClipper>("Adaa2Cubic");
}

void testLr4SubMono() {
    std::cout << "Running LR4/48dB Sub-Mono tests...\n";
    for (double fs : kSampleRates) {
        chroma_dsp::LR4SubMono subMono;
        subMono.prepare(fs, 120.0);

        const std::size_t n = static_cast<std::size_t>(fs * 0.5);
        const std::size_t settle = static_cast<std::size_t>(fs * 0.15);

        // 1. Inverted-phase 60 Hz stereo sine (input corr = -1.0) -> exact +1.000 mono.
        std::vector<float> inL(n), inR(n), outL(n), outR(n);
        for (std::size_t i = 0; i < n; ++i) {
            const float s = static_cast<float>(
                0.5 * std::sin(2.0 * kPi * 60.0 * static_cast<double>(i) / fs));
            inL[i]  = s;
            inR[i]  = -s;
            outL[i] = inL[i];
            outR[i] = inR[i];
        }

        const double inputCorr60 = pearsonCorrelation(inL, inR, settle);
        check(inputCorr60 < -0.999, "60 Hz test input correlation should be -1.0");

        subMono.processBlock(outL.data(), outR.data(), n);

        bool allFinite = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (!isFinite(outL[i]) || !isFinite(outR[i])) {
                allFinite = false;
            }
        }
        check(allFinite, "LR4SubMono finite on 60 Hz at " + std::to_string(static_cast<int>(fs)));

        const double outCorr60 = pearsonCorrelation(outL, outR, settle);
        const double outRms60L = rmsValue(outL, settle);
        const double inRms60L  = rmsValue(inL, settle);
        check(outCorr60 > 0.9999,
              "LR4SubMono 60 Hz inverted sine should lock to +1.000 corr, got " + std::to_string(outCorr60));
        check(outRms60L > 0.90 * inRms60L,
              "LR4SubMono 60 Hz sub-bass energy should be preserved without cancellation");

        // 2. 2 kHz inverted-phase stereo sine preserves stereo separation (corr = -1.0).
        subMono.reset();
        for (std::size_t i = 0; i < n; ++i) {
            const float s = static_cast<float>(
                0.5 * std::sin(2.0 * kPi * 2000.0 * static_cast<double>(i) / fs));
            outL[i] = s;
            outR[i] = -s;
        }
        subMono.processBlock(outL.data(), outR.data(), n);
        const double outCorr2k = pearsonCorrelation(outL, outR, settle);
        check(outCorr2k < -0.999,
              "LR4SubMono 2 kHz inverted stereo must remain -1.0, got " + std::to_string(outCorr2k));

        // 3. Hard-panned 2 kHz stereo sine (L only) preserves L/R channel separation.
        subMono.reset();
        for (std::size_t i = 0; i < n; ++i) {
            outL[i] = static_cast<float>(
                0.5 * std::sin(2.0 * kPi * 2000.0 * static_cast<double>(i) / fs));
            outR[i] = 0.0f;
        }
        subMono.processBlock(outL.data(), outR.data(), n);
        const double rms2kL = rmsValue(outL, settle);
        const double rms2kR = rmsValue(outR, settle);
        check(rms2kL > 0.34 && (rms2kR / rms2kL) < 1.0e-4,
              "LR4SubMono hard-panned 2 kHz must keep R bleed < -80 dB");

        // 4. Flat 0.00 dB all-pass sum at crossover frequency (120 Hz mono sine).
        subMono.reset();
        for (std::size_t i = 0; i < n; ++i) {
            const float s = static_cast<float>(
                0.5 * std::sin(2.0 * kPi * 120.0 * static_cast<double>(i) / fs));
            inL[i]  = s;
            outL[i] = s;
            outR[i] = s;
        }
        subMono.processBlock(outL.data(), outR.data(), n);
        const double gainDb = 20.0 * std::log10(rmsValue(outL, settle) / rmsValue(inL, settle));
        check(std::fabs(gainDb) < 0.05,
              "LR4SubMono crossover sum flatness at 120 Hz expected 0.00 dB, got " + std::to_string(gainDb));
    }
}

void testBs1770Meter() {
    std::cout << "Running ITU-R BS.1770 meter tests...\n";
    for (double fs : kSampleRates) {
        chroma_dsp::BS1770Meter meter;
        meter.prepare(fs);

        // 1. -20 dBFS (peak = 0.1) 997 Hz stereo sine -> exact -20.0 LUFS (+-0.5 dB).
        const double amp = std::pow(10.0, -20.0 / 20.0); // 0.1
        const std::size_t n = static_cast<std::size_t>(fs * 1.2); // > 400 ms window
        for (std::size_t i = 0; i < n; ++i) {
            const float s = static_cast<float>(
                amp * std::sin(2.0 * kPi * 997.0 * static_cast<double>(i) / fs));
            meter.process(s, s);
        }

        const float lufs   = meter.momentaryLufs();
        const float tpDbTp = meter.truePeakDbTp();
        check(isFinite(lufs) && isFinite(tpDbTp),
              "BS1770Meter outputs finite at " + std::to_string(static_cast<int>(fs)));
        check(std::fabs(lufs - (-20.0f)) <= 0.5f,
              "BS1770Meter -20 dBFS 997 Hz stereo expected -20.0 +- 0.5 LUFS, got " + std::to_string(lufs));
        check(std::fabs(tpDbTp - (-20.0f)) <= 0.15f,
              "BS1770Meter -20 dBFS 997 Hz true peak expected -20.0 dBTP, got " + std::to_string(tpDbTp));

        // 2. Inter-sample true-peak detection on steady-state fs/4 sine at 45 deg:
        //    Sample values alternate +1, +1, -1, -1 (0.0 dBFS sample peak),
        //    while continuous true peak is sqrt(2) = +3.01 dBTP.
        meter.reset();
        const double scale = std::sqrt(2.0);
        for (std::size_t i = 0; i < 256; ++i) {
            if (i == 32) {
                // Clear onset Gibbs transient once the 12-tap FIR is filled.
                meter.resetPeakHold();
            }
            const float s = static_cast<float>(
                scale * std::sin(2.0 * kPi * 0.25 * static_cast<double>(i) + 0.25 * kPi));
            meter.process(s, s);
        }
        const float ispLin = meter.truePeakLinear();
        check(ispLin > 1.40f && ispLin < 1.43f,
              "BS1770Meter 4x true peak should detect sqrt(2) inter-sample peak, got " + std::to_string(ispLin));
    }
}

void testHadamardFdn() {
    std::cout << "Running 16x16 FWHT Hadamard FDN tests...\n";

    // 1. Exact L2 energy norm preservation and involution property for fwht16.
    const std::array<std::array<double, 16>, 3> testVectors = {{
        { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
        { 0.1, -0.5, 0.9, -1.2, 0.3, 0.7, -0.4, 1.5,
          -0.8, 0.2, 1.1, -0.6, 0.4, -1.3, 0.8, -0.2 },
        { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
          -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0 }
    }};

    for (std::size_t vIdx = 0; vIdx < testVectors.size(); ++vIdx) {
        const auto orig = testVectors[vIdx];
        auto y = orig;
        chroma_dsp::fwht16(y);

        double energyIn  = 0.0;
        double energyOut = 0.0;
        for (std::size_t i = 0; i < 16; ++i) {
            energyIn  += orig[i] * orig[i];
            energyOut += y[i] * y[i];
        }
        check(std::fabs(energyOut - energyIn) < 1.0e-5,
              "fwht16 double L2 energy norm mismatch on vector " + std::to_string(vIdx));

        // Verify float overload too.
        std::array<float, 16> yf{};
        double energyInF = 0.0;
        for (std::size_t i = 0; i < 16; ++i) {
            yf[i] = static_cast<float>(orig[i]);
            energyInF += static_cast<double>(yf[i]) * static_cast<double>(yf[i]);
        }
        chroma_dsp::fwht16(yf);
        double energyOutF = 0.0;
        for (std::size_t i = 0; i < 16; ++i) {
            energyOutF += static_cast<double>(yf[i]) * static_cast<double>(yf[i]);
        }
        check(std::fabs(energyOutF - energyInF) < 1.0e-4,
              "fwht16 float L2 energy norm mismatch on vector " + std::to_string(vIdx));

        // Involution: H_16 (H_16 x) == x.
        chroma_dsp::fwht16(y);
        double maxRoundTripErr = 0.0;
        for (std::size_t i = 0; i < 16; ++i) {
            maxRoundTripErr = std::max(maxRoundTripErr, std::fabs(y[i] - orig[i]));
        }
        check(maxRoundTripErr < 1.0e-12,
              "fwht16 involution H(H(x)) == x failed on vector " + std::to_string(vIdx));
    }

    // 2. Prime delay lengths and 48,000-sample BIBO stability across 44.1 / 48 / 96 kHz.
    auto fdn = std::make_unique<chroma_dsp::HadamardFDN<4096>>();
    for (double fs : kSampleRates) {
        fdn->prepare(fs);
        fdn->setRt60(2.5f);
        fdn->setDamping(0.3f);
        fdn->setMix(1.0f);

        const auto& lengths = fdn->delayLengths();
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            check(isPrimeNumber(lengths[i]),
                  "HadamardFDN delay length must be prime: " + std::to_string(lengths[i]));
            if (i > 0) {
                check(lengths[i] > lengths[i - 1],
                      "HadamardFDN delay lengths must be strictly distinct");
            }
        }

        // Impulse response decay check over 48,000 samples.
        bool allFinite = true;
        double maxPeak = 0.0;
        double earlyEnergy = 0.0;
        double lateEnergy  = 0.0;
        constexpr std::size_t kSamples = 48000;
        for (std::size_t i = 0; i < kSamples; ++i) {
            float l = (i == 0) ? 1.0f : 0.0f;
            float r = (i == 0) ? -1.0f : 0.0f;
            fdn->process(l, r);
            if (!isFinite(l) || !isFinite(r)) {
                allFinite = false;
            }
            const double p = std::max(std::fabs(l), std::fabs(r));
            maxPeak = std::max(maxPeak, p);
            if (i >= 1000 && i < 12000) {
                earlyEnergy += static_cast<double>(l) * l + static_cast<double>(r) * r;
            }
            if (i >= 40000) {
                lateEnergy += static_cast<double>(l) * l + static_cast<double>(r) * r;
            }
        }
        check(allFinite, "HadamardFDN impulse finite at " + std::to_string(static_cast<int>(fs)));
        check(maxPeak < 4.0, "HadamardFDN impulse peak bounded < 4.0");
        check(earlyEnergy > 1.0e-4, "HadamardFDN impulse produces audible diffused tail");
        check(lateEnergy < earlyEnergy, "HadamardFDN tail decays monotonically over time");

        // Continuous bounded-input drive over 48,000 samples (deterministic LCG noise).
        fdn->reset();
        fdn->setRt60(10.0f);
        fdn->setDamping(0.05f);
        std::uint32_t rng = 0x12345678U;
        double maxDrivenPeak = 0.0;
        for (std::size_t i = 0; i < kSamples; ++i) {
            rng = rng * 1664525U + 1013904223U;
            const float nL = (static_cast<float>(rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
            rng = rng * 1664525U + 1013904223U;
            const float nR = (static_cast<float>(rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
            float l = nL;
            float r = nR;
            fdn->process(l, r);
            if (!isFinite(l) || !isFinite(r)) {
                allFinite = false;
            }
            maxDrivenPeak = std::max(maxDrivenPeak, static_cast<double>(std::max(std::fabs(l), std::fabs(r))));
        }
        check(allFinite, "HadamardFDN BIBO drive finite at " + std::to_string(static_cast<int>(fs)));
        check(maxDrivenPeak < 16.0,
              "HadamardFDN BIBO drive stayed bounded, peak=" + std::to_string(maxDrivenPeak));
    }
}

} // namespace

int main() {
    testAdaaClippers();
    testLr4SubMono();
    testBs1770Meter();
    testHadamardFdn();

    if (gFailures == 0) {
        std::cout << "ALL CHROMA DSP HEADER TESTS PASSED.\n";
        return 0;
    }

    std::cerr << "FAILED CHECKS: " << gFailures << "\n";
    return 1;
}
