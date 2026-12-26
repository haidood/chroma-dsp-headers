// chroma_dsp/adaa_clipper.hpp
// MIT License (c) 2026 Chroma Audio LLC
//
// 1st- and 2nd-order Antiderivative Antialiasing (ADAA) tanh and cubic soft
// clippers in header-only C++17.
//
// Design invariants:
//   * Zero external dependencies (standard C++17 headers only).
//   * Zero heap allocations; real-time safe and lock-free in process().
//   * Internal antiderivatives evaluated in IEEE 754 double precision to
//     prevent finite-difference cancellation near the 1e-5 epsilon guard.
//   * Unity small-signal gain normalization (f'(0) = 1.0) and strict [-1, 1]
//     output bounding for all finite inputs.

#ifndef CHROMA_DSP_ADAA_CLIPPER_HPP
#define CHROMA_DSP_ADAA_CLIPPER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace chroma_dsp {

enum class ClipperShape {
    Tanh,
    Cubic
};

enum class AdaaOrder {
    First,
    Second
};

namespace detail {

constexpr double kAdaaEpsilon = 1.0e-5;
constexpr double kLn2         = 0.693147180559945309417232121458176568;
constexpr double kPiSqOver24  = 0.411233516712056609118103791847757636; // pi^2 / 24

// Tanh nonlinearity: f(x) = tanh(x), f'(0) = 1, |f(x)| < 1.
struct TanhTraits {
    static inline double f0(double x) noexcept {
        return std::tanh(x);
    }

    // F1(x) = int_0^x tanh(u) du = ln(cosh(x))
    // Overflow-safe form: |x| + ln(1 + exp(-2|x|)) - ln(2).
    static inline double f1(double x) noexcept {
        const double ax = std::fabs(x);
        return ax + std::log1p(std::exp(-2.0 * ax)) - kLn2;
    }

    // F2(x) = int_0^x ln(cosh(u)) du (odd function).
    // Uses 13-term Horner Maclaurin series for |x| <= 0.5 and the exact
    // dilogarithm identity for |x| > 0.5; boundary mismatch is < 1e-16.
    static inline double f2(double x) noexcept {
        const double ax = std::fabs(x);
        const double s  = (x < 0.0) ? -1.0 : 1.0;

        if (ax <= 0.5) {
            const double x2 = ax * ax;
            double acc = 2.26765029477620576e-08;
            acc = acc * x2 - 6.54638731388613892e-08;
            acc = acc * x2 + 1.91532370690305345e-07;
            acc = acc * x2 - 5.69355033913220147e-07;
            acc = acc * x2 + 1.72522643551340920e-06;
            acc = acc * x2 - 5.35233230533572931e-06;
            acc = acc * x2 + 1.71053716027260985e-05;
            acc = acc * x2 - 5.68156123711679247e-05;
            acc = acc * x2 + 1.98813532146865468e-04;
            acc = acc * x2 - 7.49559082892416249e-04;
            acc = acc * x2 + 3.17460317460317460e-03;
            acc = acc * x2 - 1.66666666666666664e-02;
            acc = acc * x2 + 1.66666666666666657e-01;
            return s * (ax * x2) * acc;
        }

        const double r = std::exp(-2.0 * ax);
        double li2 = 0.0;
        double rk  = -r;
        for (int k = 1; k <= 36; ++k) {
            const double kd = static_cast<double>(k);
            li2 += rk / (kd * kd);
            rk *= -r;
        }
        return s * (0.5 * ax * ax - ax * kLn2 + kPiSqOver24 + 0.5 * li2);
    }

    static inline bool bothSaturatedPositive(double a, double b) noexcept {
        return a >= 20.0 && b >= 20.0;
    }

    static inline bool bothSaturatedNegative(double a, double b) noexcept {
        return a <= -20.0 && b <= -20.0;
    }
};

// Canonical C1 cubic soft clipper:
//   f(x) = x - (4/27) x^3   for |x| <= 1.5
//   f(x) = sgn(x)           for |x| >  1.5
// Satisfies f(0) = 0, f'(0) = 1.0, f(1.5) = 1.0, f'(1.5) = 0.0, |f(x)| <= 1.0.
struct CubicTraits {
    static constexpr double kKnee = 1.5;

    static inline double f0(double x) noexcept {
        if (x >= kKnee) {
            return 1.0;
        }
        if (x <= -kKnee) {
            return -1.0;
        }
        return x - (4.0 / 27.0) * x * x * x;
    }

    static inline double f1(double x) noexcept {
        const double ax = std::fabs(x);
        if (ax <= kKnee) {
            const double x2 = ax * ax;
            return 0.5 * x2 - (x2 * x2) / 27.0;
        }
        return ax - (9.0 / 16.0);
    }

    static inline double f2(double x) noexcept {
        const double ax = std::fabs(x);
        const double s  = (x < 0.0) ? -1.0 : 1.0;
        if (ax <= kKnee) {
            const double x2 = ax * ax;
            return s * (ax * x2) * ((1.0 / 6.0) - x2 / 135.0);
        }
        return s * (0.5 * ax * ax - (9.0 / 16.0) * ax + (9.0 / 40.0));
    }

    static inline bool bothSaturatedPositive(double a, double b) noexcept {
        return a >= kKnee && b >= kKnee;
    }

    static inline bool bothSaturatedNegative(double a, double b) noexcept {
        return a <= -kKnee && b <= -kKnee;
    }
};

template <ClipperShape Shape>
struct ClipperTraitsSelector;

template <>
struct ClipperTraitsSelector<ClipperShape::Tanh> {
    using type = TanhTraits;
};

template <>
struct ClipperTraitsSelector<ClipperShape::Cubic> {
    using type = CubicTraits;
};

} // namespace detail

template <ClipperShape Shape = ClipperShape::Tanh, AdaaOrder Order = AdaaOrder::Second>
class AdaaClipper {
public:
    using Traits = typename detail::ClipperTraitsSelector<Shape>::type;

    static constexpr double kEpsilon = detail::kAdaaEpsilon;

    AdaaClipper() noexcept {
        reset();
    }

    void reset() noexcept {
        x1_    = 0.0;
        x2_    = 0.0;
        f1_x1_ = 0.0;
        f2_x1_ = 0.0;
        f2_x2_ = 0.0;
    }

    // Drive scales input before waveshaping (clamped to >= 1e-4).
    void setDrive(float drive) noexcept {
        const double d = static_cast<double>(drive);
        drive_    = (d < 1.0e-4) ? 1.0e-4 : d;
        invDrive_ = 1.0 / drive_;
    }

    float drive() const noexcept {
        return static_cast<float>(drive_);
    }

    // When enabled (default), output is divided by max(1.0, drive) so
    // small-signal gain stays exact unity (1.0) and |y| <= 1.0 for all drives.
    // When disabled, output reaches full +-1.0 saturation as drive increases.
    void setUnityGainNormalization(bool enabled) noexcept {
        unityGainNorm_ = enabled;
    }

    bool unityGainNormalization() const noexcept {
        return unityGainNorm_;
    }

    float process(float sample) noexcept {
        const double x0 = static_cast<double>(sample) * drive_;
        double y = 0.0;

        if constexpr (Order == AdaaOrder::First) {
            y = processFirstOrder(x0);
        } else {
            y = processSecondOrder(x0);
        }

        if (y > 1.0) {
            y = 1.0;
        } else if (y < -1.0) {
            y = -1.0;
        }

        if (unityGainNorm_ && drive_ > 1.0) {
            y *= invDrive_;
        }

        return static_cast<float>(y);
    }

    void processBlock(float* samples, std::size_t numSamples) noexcept {
        if (samples == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < numSamples; ++i) {
            samples[i] = process(samples[i]);
        }
    }

private:
    double processFirstOrder(double x0) noexcept {
        const double f1_x0 = Traits::f1(x0);
        double y = 0.0;

        if (Traits::bothSaturatedPositive(x0, x1_)) {
            y = 1.0;
        } else if (Traits::bothSaturatedNegative(x0, x1_)) {
            y = -1.0;
        } else {
            const double dx = x0 - x1_;
            if (std::fabs(dx) < kEpsilon) {
                y = Traits::f0(0.5 * (x0 + x1_));
            } else {
                y = (f1_x0 - f1_x1_) / dx;
            }
        }

        x1_    = x0;
        f1_x1_ = f1_x0;
        return y;
    }

    // Evaluates half of the 2nd-order triangular kernel integral:
    //   I(x_end, x_mid) = int_0^1 (1 - s) f(x_mid + s (x_end - x_mid)) ds
    // Using two half-integrals avoids the (x0 - x2) denominator singularity at
    // waveform extrema where x0 == x2 != x1.
    static inline double halfTriangleIntegral(
        double xEnd,
        double xMid,
        double f2End,
        double f2Mid,
        double f1Mid) noexcept {
        if (Traits::bothSaturatedPositive(xEnd, xMid)) {
            return 0.5;
        }
        if (Traits::bothSaturatedNegative(xEnd, xMid)) {
            return -0.5;
        }

        const double dx = xEnd - xMid;
        if (std::fabs(dx) < kEpsilon) {
            // Centroid of weight (1 - s) on [0, 1] is s = 1/3 -> (xEnd + 2*xMid)/3.
            return 0.5 * Traits::f0((xEnd + 2.0 * xMid) * (1.0 / 3.0));
        }

        const double d1 = (f2End - f2Mid) / dx;
        return (d1 - f1Mid) / dx;
    }

    double processSecondOrder(double x0) noexcept {
        const double f1_x0 = Traits::f1(x0);
        const double f2_x0 = Traits::f2(x0);

        const double iPlus  = halfTriangleIntegral(x0, x1_, f2_x0, f2_x1_, f1_x1_);
        const double iMinus = halfTriangleIntegral(x2_, x1_, f2_x2_, f2_x1_, f1_x1_);

        x2_    = x1_;
        f2_x2_ = f2_x1_;
        x1_    = x0;
        f1_x1_ = f1_x0;
        f2_x1_ = f2_x0;

        return iPlus + iMinus;
    }

    double drive_         = 1.0;
    double invDrive_      = 1.0;
    bool   unityGainNorm_ = true;

    double x1_    = 0.0;
    double x2_    = 0.0;
    double f1_x1_ = 0.0;
    double f2_x1_ = 0.0;
    double f2_x2_ = 0.0;
};

using Adaa1TanhClipper  = AdaaClipper<ClipperShape::Tanh, AdaaOrder::First>;
using Adaa2TanhClipper  = AdaaClipper<ClipperShape::Tanh, AdaaOrder::Second>;
using Adaa1CubicClipper = AdaaClipper<ClipperShape::Cubic, AdaaOrder::First>;
using Adaa2CubicClipper = AdaaClipper<ClipperShape::Cubic, AdaaOrder::Second>;

} // namespace chroma_dsp

#endif // CHROMA_DSP_ADAA_CLIPPER_HPP
