// chroma_dsp/hadamard_fdn.hpp
// MIT License (c) 2026 Chroma Audio LLC
//
// 16x16 prime-length Fast Walsh-Hadamard Transform (FWHT) Feedback Delay
// Network (FDN) reverb diffuser core in header-only C++17.
//
// Stability and performance properties:
//   * Unitary 16x16 FWHT matrix with exact 1/4 = 1/sqrt(16) normalization:
//     H_16^T H_16 = I_16, preserving exact L2 vector energy (||y||_2 == ||x||_2).
//   * 16 mutually co-prime delay lengths scaled to sample rate to avoid
//     metallic modal clustering.
//   * Provable BIBO stability: each loop pairs a strictly contractive RT60
//     gain (<= 0.9985) with unity-bounded 1-pole low-pass damping and a
//     unity-bounded 5 Hz DC blocker, keeping total loop spectral radius < 1.
//   * Zero external dependencies, zero heap allocations, lock-free process().

#ifndef CHROMA_DSP_HADAMARD_FDN_HPP
#define CHROMA_DSP_HADAMARD_FDN_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace chroma_dsp {

// In-place unitary 16-point Fast Walsh-Hadamard Transform (O(N log N) with
// 64 add/sub ops and 16 multiplies by 1/4). Symmetric and involutory:
// fwht16(fwht16(x)) == x, and sum(y_i^2) == sum(x_i^2).
template <typename T>
inline void fwht16(std::array<T, 16>& x) noexcept {
    for (std::size_t stride = 1; stride < 16; stride <<= 1) {
        const std::size_t step = stride << 1;
        for (std::size_t i = 0; i < 16; i += step) {
            for (std::size_t j = 0; j < stride; ++j) {
                const T a = x[i + j];
                const T b = x[i + j + stride];
                x[i + j]          = a + b;
                x[i + j + stride] = a - b;
            }
        }
    }

    constexpr T kNorm = static_cast<T>(0.25); // 1 / sqrt(16)
    for (std::size_t i = 0; i < 16; ++i) {
        x[i] *= kNorm;
    }
}

template <std::size_t MaxDelaySamples = 4096>
class HadamardFDN {
public:
    static_assert(
        MaxDelaySamples >= 256 && ((MaxDelaySamples & (MaxDelaySamples - 1)) == 0),
        "MaxDelaySamples must be a power of two >= 256");

    static constexpr std::size_t kChannels   = 16;
    static constexpr std::size_t kDelayMask  = MaxDelaySamples - 1;
    static constexpr float       kMaxLoopGain = 0.9985f;

    HadamardFDN() noexcept {
        prepare(48000.0);
    }

    void prepare(double sampleRate) noexcept {
        sampleRate_ = (sampleRate > 1000.0) ? sampleRate : 48000.0;

        // 16 geometrically spaced prime delay lengths at 48 kHz (~9.6 ms to ~41.6 ms).
        static constexpr std::array<std::size_t, kChannels> kBasePrimes48k = {
            461,  509,  563,  619,
            683,  757,  839,  929,
            1031, 1151, 1279, 1423,
            1579, 1747, 1931, 1999
        };

        const double scale = sampleRate_ / 48000.0;
        std::size_t minAllowed = 31;
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
            const double scaled = static_cast<double>(kBasePrimes48k[ch]) * scale;
            std::size_t target = static_cast<std::size_t>(
                std::max<long long>(31LL, std::llround(scaled)));
            if (target < minAllowed) {
                target = minAllowed;
            }
            const std::size_t maxSafe = MaxDelaySamples - 2;
            if (target > maxSafe) {
                target = maxSafe;
            }
            std::size_t p = nextPrimeAtMost(target, maxSafe);
            // Guarantee strictly distinct prime lengths across all 16 channels.
            while (ch > 0 && p <= delayLengths_[ch - 1] && p + 2 <= maxSafe) {
                p = nextPrimeAtMost(delayLengths_[ch - 1] + 2, maxSafe);
            }
            delayLengths_[ch] = p;
            minAllowed = p + 2;
        }

        // Unity-bounded 5 Hz DC blocker: y[n] = g * (x[n] - x[n-1]) + r * y[n-1],
        // where g = (1 + r) / 2 guarantees |H_DC(e^{jw})| <= 1.0 at all frequencies.
        dcPole_ = static_cast<float>(std::exp(-2.0 * kFdnPi * 5.0 / sampleRate_));
        dcPole_ = std::clamp(dcPole_, 0.90f, 0.9998f);
        dcGain_ = 0.5f * (1.0f + dcPole_);

        updateFeedbackGains();
        reset();
    }

    void reset() noexcept {
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
            delayLines_[ch].fill(0.0f);
            writePos_[ch]  = 0;
            dampState_[ch] = 0.0f;
            dcPrevIn_[ch]  = 0.0f;
            dcPrevOut_[ch] = 0.0f;
        }
    }

    // Target RT60 decay time in seconds (clamped to [0.05, 60.0]).
    void setRt60(float seconds) noexcept {
        rt60Seconds_ = std::clamp(seconds, 0.05f, 60.0f);
        updateFeedbackGains();
    }

    float rt60() const noexcept {
        return rt60Seconds_;
    }

    // High-frequency 1-pole damping coefficient in [0.0, 0.95].
    void setDamping(float damping) noexcept {
        damping_ = std::clamp(damping, 0.0f, 0.95f);
    }

    float damping() const noexcept {
        return damping_;
    }

    // Dry/wet balance in [0.0, 1.0].
    void setMix(float wetMix) noexcept {
        wetMix_ = std::clamp(wetMix, 0.0f, 1.0f);
    }

    float mix() const noexcept {
        return wetMix_;
    }

    const std::array<std::size_t, kChannels>& delayLengths() const noexcept {
        return delayLengths_;
    }

    void process(float& left, float& right) noexcept {
        const float dryL = left;
        const float dryR = right;

        std::array<float, kChannels> tapped{};
        const float oneMinusDamp = 1.0f - damping_;

        // 1. Read delayed outputs, apply RT60 gain, 1-pole LP damping, and DC guard.
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
            const std::size_t readPos = (writePos_[ch] - delayLengths_[ch]) & kDelayMask;
            float s = delayLines_[ch][readPos] * feedbackGains_[ch];

            // 1-pole low-pass damping (|H(e^{jw})| <= 1.0 for all damping in [0, 0.95]).
            const float lp = oneMinusDamp * s + damping_ * dampState_[ch];
            dampState_[ch] = (std::fabs(lp) < 1.0e-20f) ? 0.0f : lp;

            // Unity-bounded DC blocker (|H_DC(e^{jw})| <= 1.0 everywhere).
            const float dcOut = dcGain_ * (dampState_[ch] - dcPrevIn_[ch]) + dcPole_ * dcPrevOut_[ch];
            dcPrevIn_[ch]  = dampState_[ch];
            dcPrevOut_[ch] = (std::fabs(dcOut) < 1.0e-20f) ? 0.0f : dcOut;

            tapped[ch] = dcPrevOut_[ch];
        }

        // 2. Mix via unitary 16x16 FWHT (exact 1/4 scaling, zero energy gain).
        std::array<float, kChannels> diffused = tapped;
        fwht16(diffused);

        // 3. Inject stereo input symmetrically across all 16 lines (1/4 norm)
        //    and write back with a gentle unity-small-signal ceiling guard.
        const float inL = dryL * 0.25f;
        const float inR = dryR * 0.25f;

        for (std::size_t ch = 0; ch < kChannels; ++ch) {
            const float sign = ((ch & 2U) == 0U) ? 1.0f : -1.0f;
            const float inj  = ((ch & 1U) == 0U) ? (sign * inL) : (sign * inR);
            const float fb   = softGuard(diffused[ch] + inj);

            delayLines_[ch][writePos_[ch]] = fb;
            writePos_[ch] = (writePos_[ch] + 1) & kDelayMask;
        }

        // 4. Decorrelated stereo wet tap (even channels -> L, odd -> R, 1/sqrt(8) norm).
        constexpr float kTapNorm = 0.35355339059327376f; // 1 / sqrt(8)
        float wetL = 0.0f;
        float wetR = 0.0f;
        for (std::size_t ch = 0; ch < kChannels; ch += 2) {
            const float polarity = ((ch & 2U) == 0U) ? 1.0f : -1.0f;
            wetL += polarity * tapped[ch];
            wetR += polarity * tapped[ch + 1];
        }
        wetL *= kTapNorm;
        wetR *= kTapNorm;

        const float dryGain = 1.0f - wetMix_;
        left  = dryGain * dryL + wetMix_ * wetL;
        right = dryGain * dryR + wetMix_ * wetR;
    }

    void processBlock(float* left, float* right, std::size_t numSamples) noexcept {
        if (left == nullptr || right == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < numSamples; ++i) {
            process(left[i], right[i]);
        }
    }

private:
    static inline bool isPrime(std::size_t n) noexcept {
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

    static inline std::size_t nextPrimeAtMost(std::size_t start, std::size_t upper) noexcept {
        std::size_t cand = (start < 3) ? 3 : ((start | 1U));
        while (cand <= upper) {
            if (isPrime(cand)) {
                return cand;
            }
            cand += 2;
        }
        cand = (upper | 1U);
        if (cand > upper) {
            cand -= 2;
        }
        while (cand >= 3) {
            if (isPrime(cand)) {
                return cand;
            }
            cand -= 2;
        }
        return 31;
    }

    // Unity small-signal soft ceiling at +-8.0 so extreme hot inputs stay BIBO-bounded.
    static inline float softGuard(float x) noexcept {
        if (std::fabs(x) < 1.0e-20f) {
            return 0.0f;
        }
        constexpr float kCeiling    = 8.0f;
        constexpr float kInvCeiling = 1.0f / kCeiling;
        return kCeiling * std::tanh(x * kInvCeiling);
    }

    void updateFeedbackGains() noexcept {
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
            const double delaySec = static_cast<double>(delayLengths_[ch]) / sampleRate_;
            const double exponent = -3.0 * delaySec / static_cast<double>(rt60Seconds_);
            const double g        = std::pow(10.0, exponent);
            feedbackGains_[ch]    = std::clamp(static_cast<float>(g), 0.0f, kMaxLoopGain);
        }
    }

    static constexpr double kFdnPi = 3.141592653589793238462643383279502884;

    double sampleRate_  = 48000.0;
    float  rt60Seconds_ = 2.4f;
    float  damping_     = 0.25f;
    float  wetMix_      = 0.5f;
    float  dcPole_      = 0.9993f;
    float  dcGain_      = 0.99965f;

    std::array<std::size_t, kChannels> delayLengths_{};
    std::array<float, kChannels>       feedbackGains_{};
    std::array<std::size_t, kChannels> writePos_{};
    std::array<float, kChannels>       dampState_{};
    std::array<float, kChannels>       dcPrevIn_{};
    std::array<float, kChannels>       dcPrevOut_{};

    std::array<std::array<float, MaxDelaySamples>, kChannels> delayLines_{};
};

} // namespace chroma_dsp

#endif // CHROMA_DSP_HADAMARD_FDN_HPP
