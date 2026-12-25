// Real and Accum are binary64. Positions are comoving Mpc/h; momenta store
// p=a^2 dx/dt; peculiar velocity is a dx/dt=p/a in km/s; accelerations store g.
#pragma once

// Input checks and numerical invariants rely on std::isfinite. Finite-math modes
// let the compiler assume that NaN and Inf never occur and fold those checks into
// constants, so they are refused.
#if defined(__FAST_MATH__) \
    || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "HYOWON requires IEEE NaN/Inf semantics; -ffast-math, -Ofast, and -ffinite-math-only are unsupported"
#endif

#include <cfloat>
#include <cstdint>
#include <cmath>

namespace hyowon {
namespace core {

using Real = double;
using Accum = double;

using ParticleId = std::uint64_t;

// Whether double expressions are evaluated in binary64 itself, without extra
// precision or range.
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD == 0
inline constexpr bool binary64_evaluation = true;
#else
inline constexpr bool binary64_evaluation = false;
#endif

// Compose two-argument hypot because some libc++ three-argument implementations use
// an unscaled intermediate sum of squares.
template <typename Floating>
inline Floating scale_safe_norm3(Floating x, Floating y, Floating z) {
    return std::hypot(std::hypot(x, y), z);
}

struct Vec3 {
    Real x, y, z;

    Vec3() : x(0), y(0), z(0) {}
    Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& rhs) const { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    Vec3 operator-(const Vec3& rhs) const { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    Vec3 operator*(Real scalar) const { return {x * scalar, y * scalar, z * scalar}; }
    Vec3 operator/(Real scalar) const { return {x / scalar, y / scalar, z / scalar}; }

    Vec3& operator+=(const Vec3& rhs) { x += rhs.x; y += rhs.y; z += rhs.z; return *this; }

    Real norm_squared() const { return x * x + y * y + z * z; }
    Real norm() const { return scale_safe_norm3(x, y, z); }
};

inline Vec3 operator*(Real scalar, const Vec3& v) {
    return v * scalar;
}

} // namespace core
} // namespace hyowon
