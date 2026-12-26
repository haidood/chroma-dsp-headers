// chroma_dsp/lr4_sub_mono.hpp
// MIT License (c) 2026 Chroma Audio LLC
//
// 48 dB/oct (cascaded 4th-order) Linkwitz-Riley stereo sub-bass mono anchor
// crossover in header-only C++17.
//
// Architecture:
//   * Low-pass and high-pass bands each cascade two 4th-order Butterworth
//     filters (4 biquads per band, Q1 = 1 / (2 cos(pi/8)), Q2 = 1 / (2 cos(3pi/8))),
//     forming an 8th-order Linkwitz-Riley (LR8) crossover with 48 dB/oct rolloff.
//   * Low and high bands share exact 0-degree relative phase at all frequencies
//     and sum to an exact 0.000 dB flat all-pass response across [0, fs/2].
//   * PhaseSafeAnchor mode smoothly tracks low-band L/R correlation and
//     polarity-aligns anti-phase sub-bass before mono summing so out-of-phase
//     low end anchors cleanly to +1.000 mono correlation instead of cancelling.
//   * Zero external dependencies, zero heap allocations, lock-free process().

#ifndef CHROMA_DSP_LR4_SUB_MONO_HPP
#define CHROMA_DSP_LR4_SUB_MONO_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace chroma_dsp {

enum class SubMonoMode {
    // Pure linear M/S sum below cutoff: sub = 0.5 * (lowL + lowR).
    MidOnly,
    // Default: behaves identically to MidOnly whenever low-band correlation >= 0,
    // and smoothly polarity-aligns anti-phase low-band content (corr < 0) to
    // avoid phase cancellation while locking sub-bass to +1.000 mono correlation.
    PhaseSafeAnchor
};

class LR4SubMono {
public:
    LR4SubMono() noexcept {
        prepare(48000.0, 120.0);
    }

    void prepare(double sampleRate, double cutoffHz = 120.0) noexcept {
        sampleRate_ = (sampleRate > 1000.0) ? sampleRate : 48000.0;
        // 10 ms time constants for smooth, zipper-free correlation tracking.
        const double tauSec = 0.010;
        envAlpha_ = std::exp(-1.0 / (tauSec * sampleRate_));
        polAlpha_ = std::exp(-1.0 / (tauSec * sampleRate_));
        setCutoff(cutoffHz);
        reset();
    }

    void setCutoff(double cutoffHz) noexcept {
        const double maxFc = 0.40 * sampleRate_;
        cutoffHz_ = std::clamp(cutoffHz, 20.0, maxFc);
        updateCoefficients();
    }

    double cutoffHz() const noexcept {
        return cutoffHz_;
    }

    void setMode(SubMonoMode mode) noexcept {
        mode_ = mode;
    }

    SubMonoMode mode() const noexcept {
        return mode_;
    }

    void reset() noexcept {
        for (std::size_t i = 0; i < 4; ++i) {
            lpL_[i].reset();
            lpR_[i].reset();
            hpL_[i].reset();
            hpR_[i].reset();
        }
        pLR_         = 0.0;
        pLL_         = 0.0;
        pRR_         = 0.0;
        polarityMix_ = 0.0;
        lastCorr_    = 1.0;
    }

    void process(float& left, float& right) noexcept {
        const double inL = static_cast<double>(left);
        const double inR = static_cast<double>(right);

        double lowL  = inL;
        double lowR  = inR;
        double highL = inL;
        double highR = inR;

        // Four cascaded 2nd-order TDF-II sections = two 4th-order Butterworth
        // stages = 8th-order Linkwitz-Riley (48 dB/oct, exact 0-deg alignment).
        for (std::size_t i = 0; i < 4; ++i) {
            lowL  = lpL_[i].process(lowL, lpCoeffs_[i]);
            lowR  = lpR_[i].process(lowR, lpCoeffs_[i]);
            highL = hpL_[i].process(highL, hpCoeffs_[i]);
            highR = hpR_[i].process(highR, hpCoeffs_[i]);
        }

        // Track short-term low-band stereo correlation.
        const double oneMinusA = 1.0 - envAlpha_;
        pLR_ = envAlpha_ * pLR_ + oneMinusA * (lowL * lowR);
        pLL_ = envAlpha_ * pLL_ + oneMinusA * (lowL * lowL);
        pRR_ = envAlpha_ * pRR_ + oneMinusA * (lowR * lowR);

        const double denom = std::sqrt(pLL_ * pRR_);
        double corr = 1.0;
        if (denom > 1.0e-18) {
            corr = std::clamp(pLR_ / denom, -1.0, 1.0);
        }
        lastCorr_ = corr;

        double subMono = 0.0;
        if (mode_ == SubMonoMode::MidOnly) {
            subMono = 0.5 * (lowL + lowR);
        } else {
            // Smoothly engage polarity alignment only when low band is genuinely
            // anti-phase (corr < -0.15). For corr >= 0, target = 0 (pure Mid sum).
            double targetFlip = 0.0;
            if (corr < -0.15) {
                targetFlip = std::clamp((-corr - 0.15) / 0.60, 0.0, 1.0);
            }
            polarityMix_ = polAlpha_ * polarityMix_ + (1.0 - polAlpha_) * targetFlip;

            // (1 - 2 * polarityMix_) moves smoothly from +1 (in-phase sum) to -1
            // (polarity-aligned sum) without collapsing through zero when L = -R.
            const double rightSign = 1.0 - 2.0 * polarityMix_;
            subMono = 0.5 * (lowL + rightSign * lowR);
        }

        left  = static_cast<float>(subMono + highL);
        right = static_cast<float>(subMono + highR);
    }

    void processBlock(float* left, float* right, std::size_t numSamples) noexcept {
        if (left == nullptr || right == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < numSamples; ++i) {
            process(left[i], right[i]);
        }
    }

    float lowBandCorrelation() const noexcept {
        return static_cast<float>(lastCorr_);
    }

private:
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
            // Flush subnormals to zero for steady real-time CPU performance.
            if (std::fabs(z1) < 1.0e-30) {
                z1 = 0.0;
            }
            if (std::fabs(z2) < 1.0e-30) {
                z2 = 0.0;
            }
            return y;
        }
    };

    static constexpr double kPi = 3.141592653589793238462643383279502884;
    // Exact 4th-order Butterworth section Q factors:
    //   Q1 = 1 / (2 cos(pi/8)), Q2 = 1 / (2 cos(3pi/8)).
    static constexpr double kButter4Q1 = 0.54119610014619698439972320536639;
    static constexpr double kButter4Q2 = 1.30656296487637652785664317342719;

    static inline BiquadCoeffs makeLowPass(double sampleRate, double fc, double q) noexcept {
        const double w0    = 2.0 * kPi * fc / sampleRate;
        const double cw    = std::cos(w0);
        const double sw    = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double invA0 = 1.0 / (1.0 + alpha);

        BiquadCoeffs c;
        c.b0 = (0.5 * (1.0 - cw)) * invA0;
        c.b1 = (1.0 - cw) * invA0;
        c.b2 = c.b0;
        c.a1 = (-2.0 * cw) * invA0;
        c.a2 = (1.0 - alpha) * invA0;
        return c;
    }

    static inline BiquadCoeffs makeHighPass(double sampleRate, double fc, double q) noexcept {
        const double w0    = 2.0 * kPi * fc / sampleRate;
        const double cw    = std::cos(w0);
        const double sw    = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double invA0 = 1.0 / (1.0 + alpha);

        BiquadCoeffs c;
        c.b0 = (0.5 * (1.0 + cw)) * invA0;
        c.b1 = (-(1.0 + cw)) * invA0;
        c.b2 = c.b0;
        c.a1 = (-2.0 * cw) * invA0;
        c.a2 = (1.0 - alpha) * invA0;
        return c;
    }

    void updateCoefficients() noexcept {
        const BiquadCoeffs lpQ1 = makeLowPass(sampleRate_, cutoffHz_, kButter4Q1);
        const BiquadCoeffs lpQ2 = makeLowPass(sampleRate_, cutoffHz_, kButter4Q2);
        const BiquadCoeffs hpQ1 = makeHighPass(sampleRate_, cutoffHz_, kButter4Q1);
        const BiquadCoeffs hpQ2 = makeHighPass(sampleRate_, cutoffHz_, kButter4Q2);

        // Two cascaded 4th-order Butterworth stages per band.
        lpCoeffs_ = { lpQ1, lpQ2, lpQ1, lpQ2 };
        hpCoeffs_ = { hpQ1, hpQ2, hpQ1, hpQ2 };
    }

    double      sampleRate_  = 48000.0;
    double      cutoffHz_    = 120.0;
    SubMonoMode mode_        = SubMonoMode::PhaseSafeAnchor;

    double envAlpha_    = 0.998;
    double polAlpha_    = 0.998;
    double pLR_         = 0.0;
    double pLL_         = 0.0;
    double pRR_         = 0.0;
    double polarityMix_ = 0.0;
    double lastCorr_    = 1.0;

    std::array<BiquadCoeffs, 4> lpCoeffs_{};
    std::array<BiquadCoeffs, 4> hpCoeffs_{};
    std::array<BiquadState, 4>  lpL_{};
    std::array<BiquadState, 4>  lpR_{};
    std::array<BiquadState, 4>  hpL_{};
    std::array<BiquadState, 4>  hpR_{};
};

} // namespace chroma_dsp

#endif // CHROMA_DSP_LR4_SUB_MONO_HPP
