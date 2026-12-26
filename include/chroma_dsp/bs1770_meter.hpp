// chroma_dsp/bs1770_meter.hpp
// MIT License (c) 2026 Chroma Audio LLC
//
// Lock-free ITU-R BS.1770-4 K-weighted loudness and 4x oversampled true-peak
// meter in header-only C++17.
//
// Features:
//   * Sample-rate-adaptive Stage 1 acoustic head-model high-shelf pre-filter
//     and Stage 2 RLB high-pass biquads (exact BS.1770-4 coefficients at 48 kHz,
//     bilinearly mapped for 44.1 / 88.2 / 96 / 192 kHz).
//   * 400 ms momentary loudness via 40 drift-free 10 ms energy sub-blocks
//     (zero heap allocations, O(1) per sample).
//   * 3.0 s short-term loudness via 30 drift-free 100 ms energy sub-blocks.
//   * 4x oversampled 48-tap (4 polyphase banks x 12 taps) Kaiser-windowed sinc
//     FIR true-peak detector per channel.
//   * Lock-free std::atomic<float> telemetry readouts safe for GUI polling.

#ifndef CHROMA_DSP_BS1770_METER_HPP
#define CHROMA_DSP_BS1770_METER_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>

namespace chroma_dsp {

class BS1770Meter {
public:
    static constexpr float kMinLufs = -120.0f;
    static constexpr float kMinDbTp = -120.0f;

    BS1770Meter() noexcept {
        prepare(48000.0);
    }

    void prepare(double sampleRate) noexcept {
        sampleRate_ = (sampleRate > 1000.0) ? sampleRate : 48000.0;
        subBlockSamples_ = static_cast<std::size_t>(
            std::max<long long>(1LL, std::llround(sampleRate_ * 0.010))); // 10 ms sub-blocks
        computeKWeightCoefficients(sampleRate_);
        reset();
    }

    void reset() noexcept {
        s1L_.reset();
        s1R_.reset();
        s2L_.reset();
        s2R_.reset();

        tpHistoryL_.fill(0.0f);
        tpHistoryR_.fill(0.0f);
        tpWriteIdx_ = 0;

        momentaryRing_.fill(0.0);
        momentaryIdx_   = 0;
        momentaryCount_ = 0;

        shortTermRing_.fill(0.0);
        shortTermIdx_   = 0;
        shortTermCount_ = 0;

        currentSubEnergy_ = 0.0;
        currentSubCount_  = 0;
        shortAccumEnergy_ = 0.0;
        shortAccumSubs_   = 0;

        momentaryLufs_.store(kMinLufs, std::memory_order_relaxed);
        shortTermLufs_.store(kMinLufs, std::memory_order_relaxed);
        truePeakLinear_.store(0.0f, std::memory_order_relaxed);
    }

    void resetPeakHold() noexcept {
        truePeakLinear_.store(0.0f, std::memory_order_relaxed);
    }

    void process(float left, float right) noexcept {
        // 1. 4x oversampled true-peak detection (pre-K-weighting, full bandwidth).
        const float peakSample = std::max(
            processTruePeakChannel(left, tpHistoryL_, tpWriteIdx_),
            processTruePeakChannel(right, tpHistoryR_, tpWriteIdx_));
        tpWriteIdx_ = (tpWriteIdx_ + 1) % kPolyTaps;

        const float prevPeak = truePeakLinear_.load(std::memory_order_relaxed);
        if (peakSample > prevPeak) {
            truePeakLinear_.store(peakSample, std::memory_order_relaxed);
        }

        // 2. K-weighting Stage 1 (pre-filter shelf) + Stage 2 (RLB high-pass).
        const double yL = s2L_.process(s1L_.process(static_cast<double>(left), s1_), s2_);
        const double yR = s2R_.process(s1R_.process(static_cast<double>(right), s1_), s2_);

        // Stereo ITU-R BS.1770 channel weights: G_L = 1.0, G_R = 1.0.
        currentSubEnergy_ += (yL * yL) + (yR * yR);
        currentSubCount_ += 1;

        if (currentSubCount_ >= subBlockSamples_) {
            const double subMeanSq =
                currentSubEnergy_ / static_cast<double>(currentSubCount_);

            momentaryRing_[momentaryIdx_] = subMeanSq;
            momentaryIdx_ = (momentaryIdx_ + 1) % kMomentarySubBlocks;
            if (momentaryCount_ < kMomentarySubBlocks) {
                momentaryCount_ += 1;
            }

            // Recompute exact 400 ms sliding mean square (zero floating-point drift).
            double sumM = 0.0;
            for (std::size_t i = 0; i < momentaryCount_; ++i) {
                sumM += momentaryRing_[i];
            }
            const double meanSqM = sumM / static_cast<double>(momentaryCount_);
            momentaryLufs_.store(energyToLufs(meanSqM), std::memory_order_relaxed);

            // Feed 100 ms buckets for 3.0 s short-term loudness.
            shortAccumEnergy_ += subMeanSq;
            shortAccumSubs_ += 1;
            if (shortAccumSubs_ >= 10) {
                shortTermRing_[shortTermIdx_] = shortAccumEnergy_ * 0.1;
                shortTermIdx_ = (shortTermIdx_ + 1) % kShortTermBlocks;
                if (shortTermCount_ < kShortTermBlocks) {
                    shortTermCount_ += 1;
                }

                double sumS = 0.0;
                for (std::size_t i = 0; i < shortTermCount_; ++i) {
                    sumS += shortTermRing_[i];
                }
                const double meanSqS = sumS / static_cast<double>(shortTermCount_);
                shortTermLufs_.store(energyToLufs(meanSqS), std::memory_order_relaxed);

                shortAccumEnergy_ = 0.0;
                shortAccumSubs_   = 0;
            }

            currentSubEnergy_ = 0.0;
            currentSubCount_  = 0;
        }
    }

    void processBlock(const float* left, const float* right, std::size_t numSamples) noexcept {
        if (left == nullptr || right == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < numSamples; ++i) {
            process(left[i], right[i]);
        }
    }

    // Lock-free telemetry getters (safe to poll from GUI or worker threads).
    float momentaryLufs() const noexcept {
        return momentaryLufs_.load(std::memory_order_relaxed);
    }

    float shortTermLufs() const noexcept {
        return shortTermLufs_.load(std::memory_order_relaxed);
    }

    float truePeakLinear() const noexcept {
        return truePeakLinear_.load(std::memory_order_relaxed);
    }

    float truePeakDbTp() const noexcept {
        const float p = truePeakLinear_.load(std::memory_order_relaxed);
        if (p <= 1.0e-6f) {
            return kMinDbTp;
        }
        return 20.0f * std::log10(p);
    }

private:
    static constexpr double      kPi                 = 3.141592653589793238462643383279502884;
    static constexpr std::size_t kMomentarySubBlocks = 40; // 40 x 10 ms = 400 ms
    static constexpr std::size_t kShortTermBlocks    = 30; // 30 x 100 ms = 3.0 s
    static constexpr std::size_t kPolyTaps           = 12; // 4 phases x 12 taps = 48-tap FIR

    struct BiquadCoeffs {
        double b0 = 1.0;
        double b1 = 0.0;
        double b2 = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
    };

    struct BiquadState {
        double z1 = 0.0;
        double z2 = 0.0;

        void reset() noexcept {
            z1 = 0.0;
            z2 = 0.0;
        }

        inline double process(double x, const BiquadCoeffs& c) noexcept {
            const double y = c.b0 * x + z1;
            z1 = c.b1 * x - c.a1 * y + z2;
            z2 = c.b2 * x - c.a2 * y;
            if (std::fabs(z1) < 1.0e-30) {
                z1 = 0.0;
            }
            if (std::fabs(z2) < 1.0e-30) {
                z2 = 0.0;
            }
            return y;
        }
    };

    static inline float energyToLufs(double meanSquare) noexcept {
        if (meanSquare <= 1.0e-12) {
            return kMinLufs;
        }
        const double lufs = -0.691 + 10.0 * std::log10(meanSquare);
        return (lufs < static_cast<double>(kMinLufs))
            ? kMinLufs
            : static_cast<float>(lufs);
    }

    void computeKWeightCoefficients(double fs) noexcept {
        // Stage 1: Acoustic head-model high-shelf pre-filter (+4 dB above 1682 Hz).
        const double f0_1 = 1681.974450955533;
        const double gDb  = 3.999843853973347;
        const double q1   = 0.7071752369554196;
        const double k1   = std::tan(kPi * f0_1 / fs);
        const double vh   = std::pow(10.0, gDb / 20.0);
        const double vb   = std::pow(vh, 0.4996667741545416);
        const double a0_1 = 1.0 + k1 / q1 + k1 * k1;

        s1_.b0 = (vh + vb * k1 / q1 + k1 * k1) / a0_1;
        s1_.b1 = (2.0 * (k1 * k1 - vh)) / a0_1;
        s1_.b2 = (vh - vb * k1 / q1 + k1 * k1) / a0_1;
        s1_.a1 = (2.0 * (k1 * k1 - 1.0)) / a0_1;
        s1_.a2 = (1.0 - k1 / q1 + k1 * k1) / a0_1;

        // Stage 2: Revised Low-frequency B-weighting (RLB) high-pass filter.
        const double f0_2 = 38.13547087602444;
        const double q2   = 0.5003270373238773;
        const double k2   = std::tan(kPi * f0_2 / fs);
        const double a0_2 = 1.0 + k2 / q2 + k2 * k2;

        s2_.b0 = 1.0;
        s2_.b1 = -2.0;
        s2_.b2 = 1.0;
        s2_.a1 = (2.0 * (k2 * k2 - 1.0)) / a0_2;
        s2_.a2 = (1.0 - k2 / q2 + k2 * k2) / a0_2;
    }

    // Evaluates all 4 polyphase outputs for one input sample and returns max |y|.
    // Phase 0 is exact unit delay at tap 5; Phases 1, 2, 3 interpolate at
    // +0.25, +0.50, and +0.75 sample offsets using a Kaiser (beta = 6.5) sinc.
    static inline float processTruePeakChannel(
        float sample,
        std::array<float, kPolyTaps>& history,
        std::size_t writeIdx) noexcept {
        static constexpr std::array<float, kPolyTaps> kPhase1 = {
            -0.00221921f,  0.00941558f, -0.02692782f,  0.06478462f,
            -0.15797627f,  0.89578308f,  0.28640779f, -0.09925100f,
             0.04226617f, -0.01643724f,  0.00491537f, -0.00076108f
        };
        static constexpr std::array<float, kPolyTaps> kPhase2 = {
            -0.00193151f,  0.00975664f, -0.02994709f,  0.07412563f,
            -0.17559226f,  0.62358859f,  0.62358859f, -0.17559226f,
             0.07412563f, -0.02994709f,  0.00975664f, -0.00193151f
        };
        static constexpr std::array<float, kPolyTaps> kPhase3 = {
            -0.00076108f,  0.00491537f, -0.01643724f,  0.04226617f,
            -0.09925100f,  0.28640779f,  0.89578308f, -0.15797627f,
             0.06478462f, -0.02692782f,  0.00941558f, -0.00221921f
        };

        history[writeIdx] = sample;

        // Phase 0: exact sample at delay = 5.
        const std::size_t idx0 = (writeIdx + kPolyTaps - 5) % kPolyTaps;
        float maxAbs = std::fabs(history[idx0]);

        float y1 = 0.0f;
        float y2 = 0.0f;
        float y3 = 0.0f;
        std::size_t idx = writeIdx;
        for (std::size_t k = 0; k < kPolyTaps; ++k) {
            const float x = history[idx];
            y1 += kPhase1[k] * x;
            y2 += kPhase2[k] * x;
            y3 += kPhase3[k] * x;
            idx = (idx == 0) ? (kPolyTaps - 1) : (idx - 1);
        }

        maxAbs = std::max(maxAbs, std::fabs(y1));
        maxAbs = std::max(maxAbs, std::fabs(y2));
        maxAbs = std::max(maxAbs, std::fabs(y3));
        return maxAbs;
    }

    double      sampleRate_      = 48000.0;
    std::size_t subBlockSamples_ = 480;

    BiquadCoeffs s1_{};
    BiquadCoeffs s2_{};
    BiquadState  s1L_{};
    BiquadState  s1R_{};
    BiquadState  s2L_{};
    BiquadState  s2R_{};

    std::array<float, kPolyTaps> tpHistoryL_{};
    std::array<float, kPolyTaps> tpHistoryR_{};
    std::size_t                  tpWriteIdx_ = 0;

    std::array<double, kMomentarySubBlocks> momentaryRing_{};
    std::size_t                             momentaryIdx_   = 0;
    std::size_t                             momentaryCount_ = 0;

    std::array<double, kShortTermBlocks> shortTermRing_{};
    std::size_t                          shortTermIdx_   = 0;
    std::size_t                          shortTermCount_ = 0;

    double      currentSubEnergy_ = 0.0;
    std::size_t currentSubCount_  = 0;
    double      shortAccumEnergy_ = 0.0;
    std::size_t shortAccumSubs_   = 0;

    std::atomic<float> momentaryLufs_{ kMinLufs };
    std::atomic<float> shortTermLufs_{ kMinLufs };
    std::atomic<float> truePeakLinear_{ 0.0f };
};

} // namespace chroma_dsp

#endif // CHROMA_DSP_BS1770_METER_HPP
